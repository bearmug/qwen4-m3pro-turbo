"""Execution-certificate sandbox for pure-Python snippets.

Two layers of defence:

1. ``check_python_safety`` - a static AST allow-list check. Imports must be in
   ``ALLOWED_MODULES``; dangerous builtins and dunder attribute access are
   rejected.
2. ``execute`` - runs the snippet in a separate interpreter (``python3 -I -S``)
   with an empty environment, a fresh temporary working directory, POSIX
   rlimits, a 2 s wall-clock timeout, and bounded stdout/stderr capture.

The snippet is passed as an argv element to a tiny bootstrap (``-c``) which
sets rlimits and then ``exec``s the code. (We avoid ``preexec_fn`` because it is
not safe to use from a multi-threaded process such as the HTTP server.)
"""

from __future__ import annotations

import ast
import hashlib
import os
import signal
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

MAX_SOURCE_BYTES = 64 * 1024
MAX_OUTPUT_BYTES = 64 * 1024
CPU_SECONDS = 2
WALL_TIMEOUT_S = 2.0
NOFILE_LIMIT = 16
AS_LIMIT_BYTES = 2 << 30  # best effort; macOS may ignore RLIMIT_AS

BLOCKED_MODULES = frozenset({
    "os", "sys", "subprocess", "socket", "http", "urllib", "pathlib", "shutil",
    "ctypes", "importlib", "builtins", "multiprocessing", "signal", "pty",
    "fcntl", "tempfile", "glob", "pickle", "marshal", "inspect", "webbrowser",
    "time", "io", "threading", "asyncio", "gc", "code", "codeop", "runpy",
    "select", "ssl", "ftplib", "smtplib", "telnetlib", "sysconfig", "site",
})

ALLOWED_MODULES = frozenset({
    "math", "cmath", "itertools", "functools", "collections", "heapq", "bisect",
    "re", "json", "copy", "fractions", "decimal",
    "dataclasses", "typing", "enum", "statistics", "datetime", "array",
    "queue", "random", "numbers", "textwrap", "abc", "keyword", "reprlib",
})

BLOCKED_BUILTINS = frozenset({
    "open", "exec", "eval", "compile", "__import__", "input", "breakpoint",
    "globals", "locals", "vars", "help", "exit", "quit", "dir",
    "getattr", "setattr", "delattr", "hasattr",
})

# Dunder variable names safe as standalone identifiers (e.g. `if __name__ == "__main__":`).
SAFE_DUNDER_NAMES = frozenset({"__name__", "__main__"})

# Attributes that expose frames, code objects, or dynamic formatting escapes.
FORBIDDEN_ATTRS = frozenset({
    "gi_frame", "gi_code", "gi_yieldfrom", "cr_frame", "cr_code", "cr_await",
    "ag_frame", "ag_code", "ag_await", "f_builtins", "f_globals", "f_locals",
    "f_back", "f_code", "tb_frame", "tb_next", "func_globals", "func_code",
    "im_func", "im_self", "format", "format_map",
})

POLICY: Dict[str, Any] = {
    "name": "py-isolated-v1",
    "interpreter_flags": ["-I", "-S", "-B"],
    "env": "empty",
    "cpu_seconds": CPU_SECONDS,
    "fsize_bytes": 0,
    "nofile": NOFILE_LIMIT,
    "as_bytes_best_effort": AS_LIMIT_BYTES,
    "wall_timeout_s": WALL_TIMEOUT_S,
    "stdout_cap_bytes": MAX_OUTPUT_BYTES,
    "max_source_bytes": MAX_SOURCE_BYTES,
}


@dataclass
class ExecutionCertificate:
    certificate_id: str
    mode: str
    source_sha256: str
    ok: bool
    exit_code: Optional[int]
    stdout: str
    stderr: str
    duration_ms: float
    policy: Dict[str, Any] = field(default_factory=lambda: dict(POLICY))
    timed_out: bool = False
    rejected_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Static safety check
# --------------------------------------------------------------------------- #

def _is_dunder(name: str) -> bool:
    return len(name) > 4 and name.startswith("__") and name.endswith("__")


def check_python_safety(code: str) -> Optional[str]:
    """Return ``None`` if ``code`` passes the allow-list, else a reason string."""
    if not isinstance(code, str):
        return "source must be a string"
    if len(code.encode("utf-8", "replace")) > MAX_SOURCE_BYTES:
        return f"source exceeds {MAX_SOURCE_BYTES} bytes"
    try:
        tree = ast.parse(code, filename="<snippet>", mode="exec")
    except SyntaxError as exc:
        return f"SyntaxError: {exc.msg} (line {exc.lineno})"
    except (ValueError, RecursionError) as exc:  # e.g. null bytes, deep nesting
        return f"unparseable source: {type(exc).__name__}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in BLOCKED_MODULES:
                    return f"blocked import: {alias.name}"
                if top not in ALLOWED_MODULES:
                    return f"import not allowed: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                return "relative imports are not allowed"
            top = (node.module or "").split(".")[0]
            if top in BLOCKED_MODULES:
                return f"blocked import: {node.module}"
            if top not in ALLOWED_MODULES:
                return f"import not allowed: {node.module}"
            for alias in node.names:
                name = alias.name
                if name == "*":
                    return "wildcard imports are not allowed"
                if (name.startswith("__")
                        or name.lstrip("_") in BLOCKED_MODULES
                        or name in BLOCKED_BUILTINS
                        or name in FORBIDDEN_ATTRS):
                    return f"blocked import member: {node.module}.{name}"
        elif isinstance(node, ast.Name):
            if node.id in BLOCKED_BUILTINS:
                return f"blocked builtin: {node.id}"
            if _is_dunder(node.id) and node.id not in SAFE_DUNDER_NAMES:
                return f"blocked dunder name: {node.id}"
        elif isinstance(node, ast.Attribute):
            if (node.attr.startswith("__")
                    or node.attr in FORBIDDEN_ATTRS
                    or node.attr.lstrip("_") in BLOCKED_MODULES):
                return f"blocked attribute: {node.attr}"
    return None


# --------------------------------------------------------------------------- #
# Isolated execution
# --------------------------------------------------------------------------- #

_BOOTSTRAP = (
    "import sys\n"
    "import resource\n"
    "for _n, _v in (('RLIMIT_CPU', 2), ('RLIMIT_FSIZE', 0),\n"
    "               ('RLIMIT_NOFILE', 16), ('RLIMIT_AS', 2 << 30)):\n"
    "    _r = getattr(resource, _n, None)\n"
    "    if _r is None:\n"
    "        continue\n"
    "    try:\n"
    "        resource.setrlimit(_r, (_v, _v))\n"
    "    except (ValueError, OSError):\n"
    "        pass\n"
    "_src = sys.argv[1]\n"
    "sys.argv = ['snippet.py']\n"
    "exec(compile(_src, '<snippet>', 'exec'), {'__name__': '__main__'})\n"
)


def _pump(fd: int, out: List[Tuple[bytes, bool]]) -> None:
    kept: List[bytes] = []
    kept_len = 0
    truncated = False
    while True:
        try:
            chunk = os.read(fd, 8192)
        except OSError:
            break
        if not chunk:
            break
        room = MAX_OUTPUT_BYTES - kept_len
        if room > 0:
            part = chunk[:room]
            kept.append(part)
            kept_len += len(part)
        if len(chunk) > max(room, 0):
            truncated = True  # keep draining so the child never blocks on a full pipe
    out.append((b"".join(kept), truncated))


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.kill()
    except (ProcessLookupError, OSError):
        pass


def execute(code: str, *, mode: str = "python_sandbox") -> ExecutionCertificate:
    """Safety-check then run ``code`` in an isolated subprocess."""
    cert_id = "cert_" + uuid.uuid4().hex[:16]
    src_bytes = code.encode("utf-8", "replace") if isinstance(code, str) else b""
    sha = hashlib.sha256(src_bytes).hexdigest()

    def rejected(reason: str) -> ExecutionCertificate:
        return ExecutionCertificate(
            certificate_id=cert_id, mode=mode, source_sha256=sha, ok=False,
            exit_code=None, stdout="", stderr="", duration_ms=0.0,
            rejected_reason=reason,
        )

    reason = check_python_safety(code)
    if reason is not None:
        return rejected(reason)

    workdir = tempfile.mkdtemp(prefix="exc_cert_")
    try:
        env: Dict[str, str] = {"PYTHONHASHSEED": "0"}  # the only env var
        cmd = [sys.executable, "-I", "-S", "-B", "-c", _BOOTSTRAP, code]
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            cmd, cwd=workdir, env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=True,  # own process group so we can kill children
        )
        out_box: List[Tuple[bytes, bool]] = []
        err_box: List[Tuple[bytes, bool]] = []
        threads = [
            threading.Thread(target=_pump, args=(proc.stdout.fileno(), out_box), daemon=True),
            threading.Thread(target=_pump, args=(proc.stderr.fileno(), err_box), daemon=True),
        ]
        for th in threads:
            th.start()

        timed_out = False
        try:
            proc.wait(timeout=WALL_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_group(proc)
            proc.wait()
        finally:
            _kill_group(proc)  # no stragglers, even on success
            for th in threads:
                th.join(timeout=2.0)
            proc.stdout.close()
            proc.stderr.close()
        duration_ms = (time.perf_counter() - t0) * 1000.0

        stdout_b, out_trunc = out_box[0] if out_box else (b"", False)
        stderr_b, err_trunc = err_box[0] if err_box else (b"", False)
        exit_code = proc.returncode
        cpu_killed = exit_code == -getattr(signal, "SIGXCPU", -1)
        timed_out = timed_out or cpu_killed

        rej: Optional[str] = None
        if out_trunc:
            rej = f"stdout exceeded {MAX_OUTPUT_BYTES} bytes"
        elif timed_out:
            rej = "timeout"
        ok = (rej is None and exit_code == 0)
        return ExecutionCertificate(
            certificate_id=cert_id, mode=mode, source_sha256=sha, ok=ok,
            exit_code=exit_code,
            stdout=stdout_b.decode("utf-8", "replace"),
            stderr=stderr_b.decode("utf-8", "replace")
            + ("\n[stderr truncated]" if err_trunc else ""),
            duration_ms=round(duration_ms, 3),
            timed_out=timed_out,
            rejected_reason=rej,
        )
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
