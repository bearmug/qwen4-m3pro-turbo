#!/usr/bin/env python3
"""Standalone stdlib-only LiveCodeBench v6 loader & verifier for Apple M3 Pro (and cloud).

Eliminates any external repo dependency when running Campaign #5 on a local Mac M3 Pro.
Matches `local-frontier-lab/task_loader.py` grading semantics byte-for-byte:
  - `materialize(ws)` writes `PROBLEM.md`, `solution.py`, `tests/test_public.py`, `tests/public_cases.json`
  - `check_public(ws)` runs `python3 tests/test_public.py` (NEVER touches hidden cases)
  - `check_hidden(ws)` grades on an isolated copy with `private_cases` (capped at 40, 35s timeout)
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Tuple
import urllib.request
import zlib

LCB_URL = "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/test6.jsonl"

_LCB_HARNESS_TEMPLATE = '''import json, subprocess, sys
from pathlib import Path

CASES_PATH = Path(__file__).parent / {cases_file!r}
MODE = {mode!r}
FN_NAME = {fn_name!r}

def norm(s: str) -> str:
    return "\\n".join(ln.rstrip() for ln in s.strip().splitlines())

def run_all():
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    if MODE == "stdin":
        for i, c in enumerate(cases):
            proc = subprocess.run(
                [sys.executable, "solution.py"],
                input=c["input"],
                capture_output=True,
                text=True,
                timeout=3.0,
            )
            if proc.returncode != 0:
                print(f"FAIL case {{i}}: exit={{proc.returncode}} stderr={{proc.stderr[-300:]}}")
                sys.exit(1)
            got = norm(proc.stdout)
            exp = norm(c["output"])
            if got != exp:
                print(f"FAIL case {{i}}: expected={{exp[:200]!r}} got={{got[:200]!r}}")
                sys.exit(1)
    else:
        import importlib.util
        spec = importlib.util.spec_from_file_location("solution", "solution.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        target = getattr(mod, FN_NAME, None)
        if target is None and hasattr(mod, "Solution"):
            target = getattr(mod.Solution(), FN_NAME, None)
        if target is None:
            print(f"FAIL: function/method {{FN_NAME}} not found in solution.py")
            sys.exit(1)
        for i, c in enumerate(cases):
            args = [json.loads(ln) for ln in c["input"].strip().splitlines()]
            exp = json.loads(c["output"].strip())
            got = target(*args)
            if got != exp:
                print(f"FAIL case {{i}}: args={{str(args)[:120]}} expected={{exp!r}} got={{got!r}}")
                sys.exit(1)
    print(f"PASS {{len(cases)}}/{{len(cases)}} cases")

if __name__ == "__main__":
    run_all()
'''


@dataclass
class LCBTask:
    task_id: str
    suite: str
    category: str
    prompt: str
    public_cmd: str
    raw: Dict[str, Any]

    def materialize(self, workspace: Path) -> None:
        workspace.mkdir(parents=True, exist_ok=True)
        (workspace / "PROBLEM.md").write_text(self.raw["problem_md"], encoding="utf-8")
        (workspace / "solution.py").write_text(self.raw["starter_file"], encoding="utf-8")
        (workspace / "tests").mkdir(exist_ok=True)
        (workspace / "tests" / "test_public.py").write_text(self.raw["public_test_py"], encoding="utf-8")
        (workspace / "tests" / "public_cases.json").write_text(
            json.dumps(self.raw["public_cases"], indent=2), encoding="utf-8"
        )

    def check_public(self, workspace: Path) -> Tuple[bool, str]:
        try:
            proc = subprocess.run(
                [sys.executable, "tests/test_public.py"],
                cwd=workspace,
                capture_output=True,
                text=True,
                timeout=35,
            )
            out = (proc.stdout + "\n" + proc.stderr).strip()
            return proc.returncode == 0, out[-2500:]
        except subprocess.TimeoutExpired:
            return False, "Public test command timed out (35s)"

    def check_hidden(self, workspace: Path) -> Tuple[bool, bool, str]:
        with tempfile.TemporaryDirectory(prefix=f"grade_{self.task_id}_") as td:
            copy_dir = Path(td) / "ws"
            shutil.copytree(
                workspace,
                copy_dir,
                ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"),
            )
            pub_ok, _ = self.check_public(copy_dir)
            (copy_dir / "tests" / "_hidden_cases.json").write_text(
                json.dumps(self.raw["private_cases"]), encoding="utf-8"
            )
            (copy_dir / "tests" / "test_hidden_runner.py").write_text(
                self.raw["hidden_test_py"], encoding="utf-8"
            )
            try:
                proc = subprocess.run(
                    [sys.executable, "tests/test_hidden_runner.py"],
                    cwd=copy_dir,
                    capture_output=True,
                    text=True,
                    timeout=35,
                )
                hid_ok = proc.returncode == 0
                tail = "" if hid_ok else (proc.stderr + "\n" + proc.stdout).strip()[-400:]
            except subprocess.TimeoutExpired:
                hid_ok, tail = False, "hidden verifier timed out"
            return pub_ok, hid_ok, tail


def _decode_lcb_private(priv_raw: str) -> List[Dict[str, Any]]:
    try:
        return json.loads(priv_raw)
    except Exception:
        return json.loads(pickle.loads(zlib.decompress(base64.b64decode(priv_raw.encode("utf-8")))))


def ensure_lcb_cache() -> Path:
    candidates = [
        Path(os.environ.get("QWEN4_LCB_CACHE", "")) if os.environ.get("QWEN4_LCB_CACHE") else None,
        Path.home() / ".cache" / "qwen4_c5" / "test6.jsonl",
        Path(__file__).resolve().parents[3] / "local-frontier-lab" / "data" / "test6.jsonl",
    ]
    for p in candidates:
        if p is not None and p.exists() and p.stat().st_size > 100_000:
            return p
    cache_path = Path.home() / ".cache" / "qwen4_c5" / "test6.jsonl"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(LCB_URL, headers={"User-Agent": "qwen4-c5-m3pro/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        cache_path.write_bytes(r.read())
    return cache_path


def load_lcb_v6_tasks(
    *,
    difficulties: Tuple[str, ...] = ("hard", "medium", "easy"),
    limit: int = 2000,
    seed: str = "c5-immutable-2026-12-29",
) -> List[LCBTask]:
    cache = ensure_lcb_cache()
    rows = []
    for line in cache.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("difficulty") not in difficulties:
            continue
        pub = json.loads(r["public_test_cases"])
        if not pub:
            continue
        testtype = pub[0].get("testtype", "stdin")
        if testtype not in ("stdin", "functional"):
            continue
        meta = json.loads(r.get("metadata") or "{}") if isinstance(r.get("metadata"), str) else (r.get("metadata") or {})
        fn_name = meta.get("func_name") or ""
        if testtype == "functional" and not fn_name:
            continue
        rows.append((r, pub, testtype, fn_name))

    by_diff: Dict[str, List[Any]] = {d: [] for d in difficulties}
    for item in rows:
        by_diff[item[0]["difficulty"]].append(item)
    for d in difficulties:
        by_diff[d].sort(
            key=lambda item: hashlib.sha256(f"{seed}:{item[0]['question_id']}".encode("utf-8")).hexdigest()
        )
    interleaved = []
    max_len = max((len(v) for v in by_diff.values()), default=0)
    for idx in range(max_len):
        for d in difficulties:
            if idx < len(by_diff[d]):
                interleaved.append(by_diff[d][idx])

    tasks: List[LCBTask] = []
    for r, pub, testtype, fn_name in interleaved[:limit]:
        priv = _decode_lcb_private(r["private_test_cases"])[:40]
        qid = f"lcb_{r['difficulty']}_{r['question_id']}"
        starter = (r.get("starter_code") or "").strip()
        if not starter:
            starter = (
                "import sys\n\n"
                "def solve() -> None:\n"
                "    data = sys.stdin.read().split()\n"
                "    # TODO: implement\n"
                "    pass\n\n"
                "if __name__ == '__main__':\n"
                "    solve()\n"
            )
        else:
            starter = starter + "\n"
        problem_md = f"# {r['question_title']} ({r['question_id']}, {r['difficulty']})\n\n{r['question_content']}\n"
        pub_py = _LCB_HARNESS_TEMPLATE.format(cases_file="public_cases.json", mode=testtype, fn_name=fn_name)
        hid_py = _LCB_HARNESS_TEMPLATE.format(cases_file="_hidden_cases.json", mode=testtype, fn_name=fn_name)
        mode_hint = (
            "Read from stdin and write the exact answer to stdout in `solution.py`."
            if testtype == "stdin"
            else f"Implement `{fn_name}` in `solution.py` matching the starter signature."
        )
        prompt = (
            f"Solve the problem described in `PROBLEM.md` by editing `solution.py`. "
            f"{mode_hint} Run `python3 tests/test_public.py` to verify against public test cases."
        )
        tasks.append(
            LCBTask(
                task_id=qid,
                suite="lcb_v6",
                category=f"lcb_{r['difficulty']}_{testtype}",
                prompt=prompt,
                public_cmd="python3 tests/test_public.py",
                raw={
                    "problem_md": problem_md,
                    "starter_file": starter,
                    "public_cases": pub,
                    "private_cases": priv,
                    "public_test_py": pub_py,
                    "hidden_test_py": hid_py,
                    "question_id": r["question_id"],
                    "difficulty": r["difficulty"],
                },
            )
        )
    return tasks
