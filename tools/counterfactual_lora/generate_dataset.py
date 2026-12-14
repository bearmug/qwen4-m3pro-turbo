#!/usr/bin/env python3
"""Experiment #3 dataset: zero-overlap counterfactual state-transition pairs + fresh compact preservation anchors.

* 10 orthogonal Python state-transition mutation families, 5 template lineages each (4 train lineages, 1 held-out
  validation lineage => validation pairs are grouped by template lineage and never share a template with training).
* Every pair is executed in an isolated CPython (`python3 -I -S -B`, 1 s timeout, twice) and kept only if both members run
  cleanly + deterministically and print DISTINCT NON-EMPTY stdout.  The compact witness (<= 64 reasoning tokens, <= 6
  explicit transitions) is generated from an in-process step trace and cross-checked against the isolated stdout.
* Rendered through the real Qwen4 low-effort chat encoder (`<think>` / `</think>` / `<|im_end|>` boundaries, exactly like
  tools/shorter_think/collect_compact_traces.py:63-87); sequences > 384 tokens are REJECTED (never truncated).
* Mandatory contamination firewall (canonical AST hash, alpha-renamed + literal-normalised skeleton hash, normalised prompt
  hash, function-spec fingerprint) against phase2_release_240 / phase2_fast_50 / qwen4_holdout_v1; evals/MANIFEST.sha256 is
  verified first.  Any collision => rejected + resampled; final dataset is re-audited and asserts ZERO collisions.
"""
from __future__ import annotations

import argparse
import ast
import builtins
import collections
import concurrent.futures as cf
import contextlib
import hashlib
import io
import itertools
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
EVALS = ROOT / "evals"
SEED = 20261301

THINK_OPEN_ID, IM_END_ID = 248068, 248046
REASONING_EFFORT = "low"
MAX_SEQ = 384
MAX_WITNESS_TOKENS = 64
MAX_TRANSITIONS = 6
PINNED_REPO = "mlx-community/Qwen4-35B-A3B-oQ3e-mtp"
PINNED_REV = "95e250a45e26d247056b33964ccea908bc3ac1cf"
TOKENIZER_FILES = ("tiktoken.model", "tokenizer_config.json", "encoding_qwen4.py")

# identical to evals/build_phase2_eval.py:40 / 1746-1750 (asserted by the unit tests)
JSON_RULE = "Reply with only a JSON object (no prose, no markdown code fences)"
TRACE_PROMPT_HEAD = "Here is a Python 3 program:\n\n```python\n"
TRACE_PROMPT_TAIL = ("```\n\nWhat exactly does it print to stdout? " + JSON_RULE + " of the form {\"stdout\": [\"line 1\", \"line 2\", ...]} "
                     "where each element is one printed line, as a string, exactly as printed (no trailing newline characters).")
TOOL_SYSTEM = ("You are a helpful assistant with access to tools. Call a tool only when it is actually needed to fulfil the request; "
               "otherwise answer directly.")

FAMILY_ORDER = ["alias", "pop_order", "slice_stop", "loop_exit", "dict_state", "short_circuit", "iter_consume", "closure_bind",
                "signed_div", "bitmask"]
ANCHOR_TYPES = ["tool_decision", "json_extract", "structured_reasoning", "code_gen"]
TRAIN_ANCHORS = {"tool_decision": 600, "json_extract": 500, "structured_reasoning": 500, "code_gen": 400}
VAL_ANCHORS = {"tool_decision": 60, "json_extract": 50, "structured_reasoning": 50, "code_gen": 40}


def log(msg: str) -> None:
    print(f"[cfl-data {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


# ==============================================================================================================
# evals integrity + contamination firewall
# ==============================================================================================================
class FirewallError(RuntimeError):
    pass


def verify_evals_manifest(evals_dir: Path = EVALS) -> dict:
    """Verify evals/MANIFEST.sha256 (every listed file present + hash-equal). Returns {filename: sha256}."""
    mp = Path(evals_dir) / "MANIFEST.sha256"
    if not mp.is_file():
        raise FirewallError(f"evals manifest missing: {mp}")
    entries = {}
    for line in mp.read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, _, fn = line.partition("  ")
            entries[fn.strip()] = h.strip()
    for need in ("phase2_release_240.json", "phase2_fast_50.json"):
        if need not in entries:
            raise FirewallError(f"manifest has no entry for {need}")
    for fn, h in entries.items():
        p = Path(evals_dir) / fn
        if not p.is_file():
            raise FirewallError(f"manifest file missing: {p}")
        actual = sha256_file(p)
        if actual != h:
            raise FirewallError(f"sha256 mismatch for {fn}: manifest {h} != actual {actual}")
    return entries


def holdout_candidates() -> list:
    out = []
    if os.environ.get("QWEN4_HOLDOUT_PATH"):
        out.append(Path(os.environ["QWEN4_HOLDOUT_PATH"]))
    out += [EVALS / "qwen4_holdout_v1.json", ROOT / "holdout_v1" / "qwen4_holdout_v1.json", Path("./holdout_v1/qwen4_holdout_v1.json")]
    return out


def find_holdout() -> "Path | None":
    for p in holdout_candidates():
        if p.is_file():
            return p
    return None


_BUILTIN_NAMES = frozenset(dir(builtins))


class _Skeleton(ast.NodeTransformer):
    """alpha-rename user identifiers (first-appearance order) + normalise literals; builtins / imported names / attribute
    names / keyword names are kept (they carry the semantics)."""

    def __init__(self, keep):
        self.keep = set(keep) | _BUILTIN_NAMES
        self.map = {}

    def _n(self, name):
        if name in self.keep:
            return name
        if name not in self.map:
            self.map[name] = f"v{len(self.map)}"
        return self.map[name]

    def visit_Name(self, node):
        node.id = self._n(node.id)
        return node

    def visit_arg(self, node):
        node.arg = self._n(node.arg)
        self.generic_visit(node)
        return node

    def visit_FunctionDef(self, node):
        node.name = self._n(node.name)
        self.generic_visit(node)
        return node

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        node.name = self._n(node.name)
        self.generic_visit(node)
        return node

    def visit_ExceptHandler(self, node):
        if node.name:
            node.name = self._n(node.name)
        self.generic_visit(node)
        return node

    def visit_Global(self, node):
        node.names = [self._n(n) for n in node.names]
        return node

    visit_Nonlocal = visit_Global

    def visit_Constant(self, node):
        v = node.value
        if isinstance(v, bool) or v is None or v is Ellipsis:
            return node
        if isinstance(v, int):
            node.value = 0
        elif isinstance(v, float):
            node.value = 0.0
        elif isinstance(v, complex):
            node.value = 0j
        elif isinstance(v, str):
            node.value = ""
        elif isinstance(v, bytes):
            node.value = b""
        return node


def _strip_docstrings(tree):
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)) and n.body:
            f = n.body[0]
            if isinstance(f, ast.Expr) and isinstance(f.value, ast.Constant) and isinstance(f.value.value, str):
                n.body = n.body[1:] or [ast.Pass()]
    return tree


def canonical_ast_hash(code: str) -> str:
    tree = _strip_docstrings(ast.parse(code))
    return sha256_bytes(ast.dump(tree, annotate_fields=False, include_attributes=False).encode())


def skeleton_hash(code: str) -> str:
    tree = _strip_docstrings(ast.parse(code))
    keep = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                keep.add((a.asname or a.name).split(".")[0])
        elif isinstance(n, ast.ImportFrom):
            for a in n.names:
                keep.add(a.asname or a.name)
    tree = _Skeleton(keep).visit(tree)
    return sha256_bytes(ast.dump(tree, annotate_fields=False, include_attributes=False).encode())


def normalize_prompt(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\d+", "0", s.lower())).strip()


def prompt_fingerprint(s: str) -> str:
    return sha256_bytes(normalize_prompt(s).encode())


_FENCE = re.compile(r"```(?:python|py|python3)?[ \t]*\r?\n(.*?)```", re.S | re.I)
_DEF_SIG = re.compile(r"\bdef\s+([A-Za-z_]\w*)\s*\(([^)]*)\)")


def spec_fingerprints(text: str) -> set:
    out = set()
    for m in _DEF_SIG.finditer(text):
        args = [a for a in (x.strip() for x in m.group(2).split(",")) if a]
        out.add((m.group(1), len(args)))
    return out


def code_blocks(text: str) -> list:
    blocks = [b for b in _FENCE.findall(text)]
    if not blocks:
        t = text.strip()
        if "\n" in t or t.startswith("def "):
            blocks.append(t)
    return blocks


def _walk_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _walk_strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_strings(v)


class Firewall:
    """Fingerprint index of the sealed/eval suites. `check_*` return a list of collision reasons ([] == clean)."""

    def __init__(self, suite_paths: dict):
        self.suite_paths = {k: str(v) for k, v in suite_paths.items()}
        self.ast = {}
        self.skel = {}
        self.prompt = {}
        self.spec = {}
        self.n_strings = 0
        self.suite_sha = {}
        for name, p in suite_paths.items():
            self.suite_sha[name] = sha256_file(Path(p))
            data = json.loads(Path(p).read_text(encoding="utf-8"))
            self._index(name, data)

    def _index(self, name, data):
        for s in _walk_strings(data):
            self.n_strings += 1
            for sig in spec_fingerprints(s):
                self.spec.setdefault(sig, name)
            for b in code_blocks(s):
                try:
                    self.ast.setdefault(canonical_ast_hash(b), name)
                    self.skel.setdefault(skeleton_hash(b), name)
                except (SyntaxError, ValueError, RecursionError):
                    pass
            if len(s) > 12:
                self.prompt.setdefault(prompt_fingerprint(s), name)
        # structured: grader.function names are spec fingerprints too
        stack = [data]
        while stack:
            o = stack.pop()
            if isinstance(o, dict):
                if isinstance(o.get("function"), str):
                    self.spec.setdefault((o["function"], None), name)
                stack.extend(o.values())
            elif isinstance(o, list):
                stack.extend(o)

    def check_code(self, code: str, strict: bool = True) -> list:
        reasons = []
        try:
            a, s = canonical_ast_hash(code), skeleton_hash(code)
        except (SyntaxError, ValueError):
            return ["unparseable"] if strict else []
        if a in self.ast:
            reasons.append(f"ast:{self.ast[a]}")
        if s in self.skel:
            reasons.append(f"skeleton:{self.skel[s]}")
        for sig in spec_fingerprints(code):
            if sig in self.spec or (sig[0], None) in self.spec:
                reasons.append(f"spec:{sig[0]}")
        return reasons

    def check_prompt(self, text: str) -> list:
        reasons = []
        if prompt_fingerprint(text) in self.prompt:
            reasons.append(f"prompt:{self.prompt[prompt_fingerprint(text)]}")
        for sig in spec_fingerprints(text):
            if sig in self.spec or (sig[0], None) in self.spec:
                reasons.append(f"spec:{sig[0]}")
        for b in _FENCE.findall(text):
            reasons += self.check_code(b, strict=False)
        return reasons

    def check_messages(self, messages: list) -> list:
        reasons = []
        for m in messages:
            if m.get("role") == "user":
                reasons += self.check_prompt(m["content"])
        reasons += self.check_prompt("\n".join(m["content"] for m in messages))
        return sorted(set(reasons))

    def summary(self) -> dict:
        return {"suites": self.suite_paths, "suite_sha256": self.suite_sha, "n_ast": len(self.ast), "n_skeleton": len(self.skel),
                "n_prompt": len(self.prompt), "n_spec": len(self.spec)}


def build_firewall(allow_missing_holdout: bool = False, evals_dir: Path = EVALS) -> "tuple[Firewall, dict]":
    manifest = verify_evals_manifest(evals_dir)
    paths = {"release": Path(evals_dir) / "phase2_release_240.json", "fast": Path(evals_dir) / "phase2_fast_50.json"}
    ho = find_holdout()
    if ho is None:
        if not allow_missing_holdout:
            raise FirewallError("qwen4_holdout_v1.json not found (looked in " + ", ".join(map(str, holdout_candidates())) +
                                "); set QWEN4_HOLDOUT_PATH or pass --allow-missing-holdout to proceed WITHOUT the holdout firewall")
        log("WARNING: holdout file missing -> firewall runs against release+fast only (recorded in manifest)")
    else:
        paths["holdout"] = ho
    return Firewall(paths), {"evals_manifest": manifest, "holdout_present": ho is not None}


# ==============================================================================================================
# real Qwen4 low-effort chat renderer
# ==============================================================================================================
def default_tokenizer_dir() -> Path:
    return Path(os.environ.get("QWEN4_TOKENIZER_DIR", str(Path.home() / ".cache" / "qwen4_cfl_tokenizer")))


def fetch_tokenizer(dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    for fn in TOKENIZER_FILES:
        p = dest / fn
        if p.is_file() and p.stat().st_size > 0:
            continue
        url = f"https://huggingface.co/{PINNED_REPO}/resolve/{PINNED_REV}/{fn}"
        log(f"fetching {url}")
        with urllib.request.urlopen(url, timeout=120) as r:
            data = r.read()
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, p)
    return dest


class Renderer:
    def __init__(self, model_dir: Path):
        sys.path.insert(0, str(ROOT / "tools"))
        import qwen4_chat_helper as H  # noqa: E402

        self.tok, enc_cls = H.load_encoding(Path(model_dir))
        self.enc = enc_cls(self.tok)
        self.think_close = self.tok.tokenize_segment("</think>", allow_special=True)[0]

    def count(self, text: str) -> int:
        return len(self.tok.tokenize_segment(text))

    def render(self, messages, tools, reasoning, content, tool_calls=None):
        """-> (prompt_ids, response_ids, think_close_index). Response ends exactly at <|im_end|>."""
        prompt = self.enc.render_tokens(messages, tools, add_generation_prompt=True, reasoning_effort=REASONING_EFFORT)
        asst = {"role": "assistant", "content": content or "", "reasoning_content": (reasoning or "").strip()}
        if tool_calls:
            asst["tool_calls"] = tool_calls
        full = self.enc.render_tokens(list(messages) + [asst], tools, add_generation_prompt=False, reasoning_effort=REASONING_EFFORT)
        if full[: len(prompt)] != prompt:
            raise ValueError("prompt/full prefix mismatch")
        resp = full[len(prompt):]
        while resp and resp[-1] != IM_END_ID:
            resp = resp[:-1]
        if not resp or prompt[-1] != THINK_OPEN_ID:
            raise ValueError("misaligned boundaries")
        return prompt, resp, resp.index(self.think_close)


def load_renderer(model_dir: "Path | None" = None, fetch: bool = True) -> Renderer:
    d = Path(model_dir) if model_dir else default_tokenizer_dir()
    if not all((d / f).is_file() for f in TOKENIZER_FILES):
        if not fetch:
            raise FileNotFoundError(f"tokenizer files missing in {d}")
        fetch_tokenizer(d)
    return Renderer(d)


# ==============================================================================================================
# isolated execution
# ==============================================================================================================
def run_isolated(code: str, timeout: float = 1.0) -> "tuple[bool, str]":
    """python3 -I -S -B -c code in a scratch cwd with an empty environment. Returns (ok, stdout)."""
    with tempfile.TemporaryDirectory(prefix="cfl_exec_") as td:
        try:
            p = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", code], capture_output=True, timeout=timeout, cwd=td,
                               env={}, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return False, ""
    if p.returncode != 0 or p.stderr:
        return False, ""
    try:
        return True, p.stdout.decode("utf-8")
    except UnicodeDecodeError:
        return False, ""


def run_deterministic(code: str) -> "tuple[bool, str]":
    ok1, o1 = run_isolated(code)
    if not ok1:
        return False, ""
    ok2, o2 = run_isolated(code)
    return (ok2 and o1 == o2), o1


# ==============================================================================================================
# counterfactual families: a template is f(rng, mut) -> steps; steps = [(code, [watch,...]), ...]
# watch: "expr" -> `expr=<value>` | "@out" -> printed text of that step
# ==============================================================================================================
POOL = ["a", "b", "c", "d", "e", "m", "n", "p", "q", "r", "s", "t", "u", "v", "w", "xs", "ys", "zs", "buf", "acc", "cur", "res", "tmp", "cnt",
        "tot", "seq", "arr", "lst", "stk", "out", "val", "key", "pos", "idx", "box", "row", "bag", "dq", "log", "hist"]
FN_POOL = ["f", "g", "h", "step", "probe", "check", "emit", "visit", "tick", "mark", "grab", "poke"]


def pick(r, k, exclude=()):
    return r.sample([x for x in POOL if x not in exclude], k)


def ints(r, n, lo=1, hi=9):
    return r.sample(range(lo, hi + 1), n)


def decoys(r, steps, used):
    """Insert 0-2 output-neutral decoy statements at random positions (fresh names only)."""
    free = [x for x in POOL if x not in used]
    r.shuffle(free)
    n = r.choice([0, 1, 1, 2])
    for i in range(n):
        nm = free[i]
        c = r.randint(2, 40)
        code = r.choice([f"{nm} = {c}", f"{nm} = [j * {c} for j in range({r.randint(2, 4)})]", f"{nm} = {{'k': {c}}}"])
        steps.insert(r.randint(0, max(0, len(steps) - 1)), (code, []))
    return steps


# ---- 1 aliasing: b = a  vs  b = a.copy() ------------------------------------------------------------------
def alias_0(r, mut):
    a, b = pick(r, 2)
    vals, k = ints(r, r.randint(2, 4)), r.randint(10, 19)
    asg = f"{b} = {a}.copy()" if mut else f"{b} = {a}"
    return [(f"{a} = {vals}", [a]), (asg, [f"alias::{b} is {a}"]), (f"{b}.append({k})", [a]), (f"print({a})", ["@out"])]


def alias_1(r, mut):
    a, b = pick(r, 2)
    ks = r.sample("xyzuvw", 2)
    d = {ks[0]: r.randint(1, 9), ks[1]: r.randint(1, 9)}
    k, v = ks[0], r.randint(10, 19)
    asg = f"{b} = {a}.copy()" if mut else f"{b} = {a}"
    return [(f"{a} = {d}", [a]), (asg, [f"alias::{b} is {a}"]), (f"{b}['{k}'] = {v}", []), (f"print({a}['{k}'])", ["@out"])]


def alias_2(r, mut):
    a, b = pick(r, 2)
    fn = r.choice(FN_POOL)
    vals, k = ints(r, 3), r.randint(10, 19)
    cp = "src.copy()" if mut else "src"
    code = f"def {fn}(src):\n    dst = {cp}\n    dst.append({k})\n    return len(dst)"
    return [(f"{a} = {vals}", []), (code, []), (f"{b} = {fn}({a})", [f"alias::{b} is {a}"]), (f"print({a})", ["@out"])]


def alias_3(r, mut):
    a, b = pick(r, 2)
    vals = ints(r, 3)
    i, c = r.randint(0, 2), r.randint(5, 9)
    asg = f"{b} = {a}.copy()" if mut else f"{b} = {a}"
    return [(f"{a} = {vals}", [a]), (asg, [f"alias::{b} is {a}"]), (f"{b}[{i}] += {c}", [b]), (f"print({a}[{i}])", ["@out"])]


def alias_4(r, mut):  # val lineage: nested lists, outer vs inner sharing
    a, b = pick(r, 2)
    x, y, k = ints(r, 3)
    asg = f"{b} = {a}.copy()" if mut else f"{b} = {a}"
    return [(f"{a} = [[{x}], [{y}]]", [a]), (asg, [f"alias::{b} is {a}"]), (f"{b}.append([{k}])", []), (f"{b}[0].append({k + 1})", [a]), (f"print({a})", ["@out"])]


# ---- 2 pop order: pop(0) vs pop() ---------------------------------------------------------------------------
def pop_0(r, mut):
    q, v = pick(r, 2)
    vals = ints(r, r.randint(3, 4))
    pp = "pop()" if mut else "pop(0)"
    return [(f"{q} = {vals}", [q]), (f"{v} = {q}.{pp}", [v]), (f"print({v}, {q})", ["@out"])]


def pop_1(r, mut):
    q, v = pick(r, 2)
    vals = ints(r, 4)
    pp = "pop()" if mut else "popleft()"
    return [("from collections import deque", []), (f"{q} = deque({vals})", []), (f"{v} = {q}.{pp}", [v]), (f"print({v}, list({q}))", ["@out"])]


def pop_2(r, mut):
    q, t = pick(r, 2)
    vals = ints(r, 4)
    k = r.randint(2, 3)
    pp = "pop()" if mut else "pop(0)"
    return [(f"{q} = {vals}", []), (f"{t} = 0", []), (f"for _ in range({k}):\n    {t} = {t} * 10 + {q}.{pp}", [t, q]), (f"print({t})", ["@out"])]


def pop_3(r, mut):
    q = pick(r, 1)[0]
    vals = ints(r, 4)
    pp = "pop()" if mut else "pop(0)"
    k = r.randint(1, 2)
    return [(f"{q} = {vals}", [q]), (f"for _ in range({k}):\n    {q}.append({q}.{pp})", [q]), (f"print({q})", ["@out"])]


def pop_4(r, mut):  # val: drain while below limit
    q, t = pick(r, 2)
    vals = ints(r, 5, 1, 9)
    lim = r.randint(8, 14)
    pp = "pop()" if mut else "pop(0)"
    return [(f"{q} = {vals}", [q]), (f"{t} = 0", []), (f"while {q} and {t} < {lim}:\n    {t} += {q}.{pp}", [t, q]), (f"print({t}, {q})", ["@out"])]


# ---- 3 slice bounds: stop vs stop+1 ---------------------------------------------------------------------------
def slice_0(r, mut):
    s = pick(r, 2)
    lst, o = s
    vals = ints(r, 6)
    i = r.randint(0, 2)
    j = r.randint(i + 1, 4)
    stop = f"{j} + 1" if mut else f"{j}"
    return [(f"{lst} = {vals}", [lst]), (f"{o} = {lst}[{i}:{stop}]", [o]), (f"print({o})", ["@out"])]


def slice_1(r, mut):
    w, o = pick(r, 2)
    word = "".join(r.sample("abcdefghijk", 7))
    i = r.randint(0, 2)
    j = r.randint(i + 1, 5)
    stop = f"{j + 1}" if mut else f"{j}"
    return [(f"{w} = '{word}'", []), (f"{o} = {w}[{i}:{stop}]", [o]), (f"print({o})", ["@out"])]


def slice_2(r, mut):
    lst, t = pick(r, 2)
    vals = ints(r, 6)
    k = r.randint(2, 4)
    stop = f"{k + 1}" if mut else f"{k}"
    return [(f"{lst} = {vals}", [lst]), (f"{t} = sum({lst}[:{stop}])", [t]), (f"print({t})", ["@out"])]


def slice_3(r, mut):
    lst = pick(r, 1)[0]
    vals = ints(r, 6)
    i = r.randint(0, 2)
    j = r.randint(i + 1, 3)
    stop = f"{j + 1}" if mut else f"{j}"
    return [(f"{lst} = {vals}", [lst]), (f"{lst}[{i}:{stop}] = []", [lst]), (f"print({lst})", ["@out"])]


def slice_4(r, mut):  # val: sliding windows
    lst, t = pick(r, 2)
    vals = ints(r, 5)
    w = r.randint(1, 2)
    stop = f"i + {w + 1}" if mut else f"i + {w}"
    return [(f"{lst} = {vals}", [lst]), (f"{t} = 0", []), (f"for i in range(3):\n    {t} += sum({lst}[i:{stop}])", [t]), (f"print({t})", ["@out"])]


# ---- 4 loop termination: break vs continue ---------------------------------------------------------------------
def loop_0(r, mut):
    xs, t, x = pick(r, 3)
    thr = r.randint(4, 6)
    vals = [r.randint(1, thr) for _ in range(2)] + [r.randint(thr + 1, 9)] + [r.randint(1, 9) for _ in range(2)]
    kw = "continue" if mut else "break"
    return [(f"{xs} = {vals}", [xs]), (f"{t} = 0", []), (f"for {x} in {xs}:\n    if {x} > {thr}:\n        {kw}\n    {t} += {x}", [t]), (f"print({t})", ["@out"])]


def loop_1(r, mut):
    i, t = pick(r, 2)
    m = r.randint(3, 4)
    n = r.randint(7, 10)
    kw = "continue" if mut else "break"
    return [(f"{i} = 0", []), (f"{t} = 0", []), (f"while {i} < {n}:\n    {i} += 1\n    if {i} % {m} == 0:\n        {kw}\n    {t} += {i}", [i, t]), (f"print({t})", ["@out"])]


def loop_2(r, mut):
    c = pick(r, 1)[0]
    a, b = r.randint(3, 4), r.randint(3, 4)
    m, rem = r.randint(3, 4), r.randint(0, 2)
    kw = "continue" if mut else "break"
    return [(f"{c} = 0", []), (f"for i in range({a}):\n    for j in range({b}):\n        if (i + j) % {m} == {rem}:\n            {kw}\n        {c} += 1", [c]), (f"print({c})", ["@out"])]


def loop_3(r, mut):
    xs, t, x = pick(r, 3)
    vals = [r.randint(1, 9) for _ in range(2)] + [-r.randint(1, 5)] + [r.randint(1, 9) for _ in range(2)]
    kw = "continue" if mut else "break"
    return [(f"{xs} = {vals}", [xs]), (f"{t} = 0", []), (f"for {x} in {xs}:\n    if {x} < 0:\n        {kw}\n    {t} += {x}\nelse:\n    {t} = -{t}", [t]), (f"print({t})", ["@out"])]


def loop_4(r, mut):  # val: collect words
    ws, o, w = pick(r, 3)
    pool = ["ox", "cat", "emu", "wolf", "bear", "lynx", "newt", "seal", "crab", "moth", "gnu", "yak"]
    lim = 3
    short = [x for x in pool if len(x) <= lim]
    long_ = [x for x in pool if len(x) > lim]
    vals = [r.choice(short), r.choice(long_), r.choice(short), r.choice(short)]
    kw = "continue" if mut else "break"
    return [(f"{ws} = {vals}", []), (f"{o} = []", []), (f"for {w} in {ws}:\n    if len({w}) > {lim}:\n        {kw}\n    {o}.append({w})", [o]), (f"print({o})", ["@out"])]


# ---- 5 dict state: get vs setdefault -------------------------------------------------------------------------
def dict_0(r, mut):
    d, v = pick(r, 2)
    k = r.choice("xyz")
    kd = {r.choice("pqr"): r.randint(1, 9)}
    c = r.randint(10, 19)
    m = "setdefault" if mut else "get"
    return [(f"{d} = {kd}", [d]), (f"{v} = {d}.{m}('{k}', {c})", [v]), (f"print({v}, len({d}))", ["@out"])]


def dict_1(r, mut):
    g = pick(r, 1)[0]
    pairs = [(r.choice("ab"), r.randint(1, 9)) for _ in range(3)]
    m = "setdefault" if mut else "get"
    return [(f"{g} = {{}}", []), (f"for k, x in {pairs}:\n    {g}.{m}(k, []).append(x)", [g]), (f"print({g})", ["@out"])]


def dict_2(r, mut):
    cfg = pick(r, 1)[0]
    c = r.randint(2, 9)
    m = "setdefault" if mut else "get"
    return [(f"{cfg} = {{'id': {r.randint(1, 9)}}}", []), (f"{cfg}.{m}('opts', {{}})['x'] = {c}", [cfg]), (f"print({cfg})", ["@out"])]


def dict_3(r, mut):
    d, ks = pick(r, 2)
    kk = r.sample("abcde", 3)
    c = r.randint(5, 9)
    m = "setdefault" if mut else "get"
    return [(f"{d} = {{'{kk[0]}': 1}}", []), (f"for k in {kk}:\n    {d}.{m}(k, {c})", [d]), (f"print(sorted({d}))", ["@out"])]


def dict_4(r, mut):  # val: accumulate defaults
    d, t = pick(r, 2)
    kk = r.sample("abcd", 3)
    st = r.randint(2, 5)
    m = "setdefault" if mut else "get"
    return [(f"{d} = {{'{kk[0]}': 1}}", []), (f"{t} = 0", []), (f"for k in {kk}:\n    {t} += {d}.{m}(k, {st})", [t]), (f"print({t}, sorted({d}))", ["@out"])]


# ---- 6 short-circuit: and vs or -----------------------------------------------------------------------------
def sc_0(r, mut):
    lg, fn, rr = pick(r, 3)
    x, y = ints(r, 2)
    op = "or" if mut else "and"
    code = f"def {FN_POOL[5]}(v):\n    {lg}.append(v)\n    return v"
    return [(f"{lg} = []", []), (code, []), (f"{rr} = {FN_POOL[5]}({x}) {op} {FN_POOL[5]}({y})", [rr, lg]), (f"print({rr}, {lg})", ["@out"])]


def sc_1(r, mut):
    rr, a, b = pick(r, 3)
    y = r.randint(2, 9)
    op = "or" if mut else "and"
    return [(f"{a} = 0", []), (f"{b} = {y}", []), (f"{rr} = {a} {op} {b}", [rr]), (f"print({rr})", ["@out"])]


def sc_2(r, mut):
    s, rr = pick(r, 2)
    w = r.choice(["yes", "ok", "set", "none"])
    op = "or" if mut else "and"
    return [(f"{s} = ''", []), (f"{rr} = {s} {op} '{w}'", [rr]), (f"print(repr({rr}))", ["@out"])]


def sc_3(r, mut):
    cc, ok = pick(r, 2)
    thr = r.randint(2, 5)
    a, b = r.randint(thr + 1, 9), r.randint(thr + 1, 9)
    op = "or" if mut else "and"
    code = f"def {FN_POOL[1]}(v):\n    {cc}[0] += 1\n    return v > {thr}"
    return [(f"{cc} = [0]", []), (code, []), (f"{ok} = {FN_POOL[1]}({a}) {op} {FN_POOL[1]}({b})", [ok, cc]), (f"print({ok}, {cc}[0])", ["@out"])]


def sc_4(r, mut):  # val: three-way chain
    lg, rr = pick(r, 2)
    x, y, z = ints(r, 3)
    op = "or" if mut else "and"
    f = FN_POOL[2]
    code = f"def {f}(v):\n    {lg}.append(v)\n    return v"
    return [(f"{lg} = []", []), (code, []), (f"{rr} = {f}({x}) {op} {f}({y}) {op} {f}({z})", [rr]), (f"print({rr}, {lg})", ["@out"])]


# ---- 7 iterator consumption: any(it) vs all(it) ----------------------------------------------------------------
def it_0(r, mut):
    it, rr, rest = pick(r, 3)
    xs = [r.randint(1, 5), 0, r.randint(1, 5), r.randint(1, 5)]
    fn = "all" if mut else "any"
    return [(f"{it} = iter({xs})", []), (f"{rr} = {fn}({it})", [rr]), (f"{rest} = list({it})", [rest]), (f"print({rr}, {rest})", ["@out"])]


def it_1(r, mut):
    it, rr, rest = pick(r, 3)
    xs = ints(r, 5, 1, 9)
    thr = min(xs) + 1
    xs = sorted(xs, reverse=True)  # first element satisfies x > thr; a later one does not
    fn = "all" if mut else "any"
    return [(f"{it} = (x > {thr} for x in {xs})", []), (f"{rr} = {fn}({it})", [rr]), (f"{rest} = list({it})", [rest]), (f"print({rr}, {rest})", ["@out"])]


def it_2(r, mut):
    it, rr, rest = pick(r, 3)
    m = r.randint(2, 3)
    xs = [m * r.randint(1, 3) + 1, m * r.randint(1, 3), m * r.randint(1, 3) + 1, r.randint(1, 9)]
    fn = "all" if mut else "any"
    return [(f"{it} = map(lambda v: v % {m}, {xs})", []), (f"{rr} = {fn}({it})", [rr]), (f"{rest} = list({it})", [rest]), (f"print({rr}, {rest})", ["@out"])]


def it_3(r, mut):
    it, rr = pick(r, 2)
    xs = [r.randint(1, 5), r.randint(1, 5), 0, r.randint(1, 5), r.randint(1, 5)]
    fn = "all" if mut else "any"
    return [(f"{it} = iter({xs})", []), (f"{rr} = {fn}({it})", [rr]), (f"print({rr}, next({it}, None))", ["@out"])]


def it_4(r, mut):  # val: filter object
    it, rr, rest = pick(r, 3)
    xs = [0, r.randint(1, 5), 0, r.randint(1, 5), r.randint(1, 5)]
    fn = "all" if mut else "any"
    return [(f"{it} = filter(lambda v: v < 4, {xs})", []), (f"{rr} = {fn}({it})", [rr]), (f"{rest} = list({it})", [rest]), (f"print({rr}, {rest})", ["@out"])]


# ---- 8 closures: late binding vs captured default ----------------------------------------------------------------
def cl_0(r, mut):
    fs, k = pick(r, 2)
    n, c = r.randint(3, 4), r.randint(2, 5)
    lam = f"lambda i=i: i * {c}" if mut else f"lambda: i * {c}"
    return [(f"{fs} = []", []), (f"for i in range({n}):\n    {fs}.append({lam})", ["i"]), (f"print([f() for f in {fs}])", ["@out"])]


def cl_1(r, mut):
    fs = pick(r, 1)[0]
    n, c = r.randint(3, 4), r.randint(1, 5)
    lam = "lambda x, i=i: x + i" if mut else "lambda x: x + i"
    return [(f"{fs} = [{lam} for i in range({n})]", []), (f"print([f({c}) for f in {fs}])", ["@out"])]


def cl_2(r, mut):
    k, g = pick(r, 2)
    c1, c2, v = r.randint(2, 4), r.randint(5, 9), r.randint(2, 6)
    sig = f"x, {k}={k}" if mut else "x"
    return [(f"{k} = {c1}", [k]), (f"def {FN_POOL[3]}({sig}):\n    return x * {k}", []), (f"{k} = {c2}", [k]), (f"print({FN_POOL[3]}({v}))", ["@out"])]


def cl_3(r, mut):
    ops, kk = pick(r, 2)
    names = r.sample("abcd", 3)
    vals = ints(r, 3)
    lam = "lambda y=y: y" if mut else "lambda: y"
    return [(f"{ops} = {{}}", []), (f"for nm, y in zip({names}, {vals}):\n    {ops}[nm] = {lam}", ["y"]), (f"print([{ops}[nm]() for nm in {names}])", ["@out"])]


def cl_4(r, mut):  # val: def inside loop
    hs, off = pick(r, 2)
    n, c = r.randint(3, 4), r.randint(10, 19)
    sig = "i=i" if mut else ""
    return [(f"{hs} = []", []), (f"for i in range({n}):\n    def h({sig}):\n        return i + {c}\n    {hs}.append(h)", ["i"]), (f"print([h() for h in {hs}])", ["@out"])]


# ---- 9 signed arithmetic: // vs % ---------------------------------------------------------------------------------
def sd_0(r, mut):
    a, b, q = pick(r, 3)
    av, bv = -r.randint(7, 30), r.randint(3, 7)
    op = "%" if mut else "//"
    return [(f"{a} = {av}", []), (f"{b} = {bv}", []), (f"{q} = {a} {op} {b}", [q]), (f"print({q})", ["@out"])]


def sd_1(r, mut):
    xs, acc, d = pick(r, 3)
    vals = [r.randint(5, 20) for _ in range(2)] + [-r.randint(5, 20) for _ in range(2)]
    r.shuffle(vals)
    dv = r.randint(3, 6)
    op = "%" if mut else "//"
    return [(f"{xs} = {vals}", []), (f"{acc} = 0", []), (f"for x in {xs}:\n    {acc} += x {op} {dv}", [acc]), (f"print({acc})", ["@out"])]


def sd_2(r, mut):
    a, u, v = pick(r, 3)
    av, bv = -r.randint(9, 40), r.randint(3, 9)
    op = "%" if mut else "//"
    return [(f"{a} = {av}", []), (f"{u} = {a} {op} {bv}", [u]), (f"{v} = {u} * {bv} + {a} % {bv}", [v]), (f"print({u}, {v})", ["@out"])]


def sd_3(r, mut):
    p, q, t = pick(r, 3)
    pv, qv, m = r.randint(2, 6), -r.randint(3, 9), r.randint(4, 8)
    op = "%" if mut else "//"
    return [(f"{p} = {pv}", []), (f"{q} = {qv}", []), (f"{t} = ({p} * {q}) {op} {m}", [t]), (f"print({t})", ["@out"])]


def sd_4(r, mut):  # val: counter stepping down
    pos, n, t = pick(r, 3)
    st, m = r.randint(2, 4), r.randint(3, 5)
    op = "%" if mut else "//"
    return [(f"{pos} = {r.randint(0, 1)}", []), (f"for _ in range(3):\n    {pos} = ({pos} - {st}) {op} {m}", [pos]), (f"print({pos})", ["@out"])]


# ---- 10 bitmask: ^= vs |= -----------------------------------------------------------------------------------------
def bm_0(r, mut):
    m = pick(r, 1)[0]
    A = r.randint(3, 15)
    B = A | r.randint(1, 15)
    B = (B | (A & -A)) if (A & B) == 0 else B
    op = "|=" if mut else "^="
    return [(f"{m} = {A}", []), (f"{m} {op} {B}", [m]), (f"print({m})", ["@out"])]


def bm_1(r, mut):
    m = pick(r, 1)[0]
    bits = [r.randint(0, 3) for _ in range(3)]
    bits[1] = bits[0]
    op = "|=" if mut else "^="
    return [(f"{m} = 0", []), (f"for y in {bits}:\n    {m} {op} 1 << y", [m]), (f"print({m}, bin({m}))", ["@out"])]


def bm_2(r, mut):
    fl, k = pick(r, 2)
    op = "|=" if mut else "^="
    i = r.randint(0, 3)
    code = f"def {FN_POOL[4]}(m, i):\n    m {op} 1 << i\n    return m"
    return [(f"{fl} = {1 << i}", []), (code, []), (f"{fl} = {FN_POOL[4]}({fl}, {i})", [fl]), (f"print({fl})", ["@out"])]


def bm_3(r, mut):
    m, vs = pick(r, 2)
    vals = [r.randint(1, 15) for _ in range(3)]
    vals[1] = vals[0]
    op = "|=" if mut else "^="
    return [(f"{m} = 0", []), (f"for y in {vals}:\n    {m} {op} y", [m]), (f"print({m})", ["@out"])]


def bm_4(r, mut):  # val: toggle then mask
    m = pick(r, 1)[0]
    A = r.randint(8, 15)
    k = r.choice([1, 2, 4])
    A |= k
    op = "|=" if mut else "^="
    return [(f"{m} = {A}", []), (f"{m} {op} {k}", [m]), (f"{m} &= 7", [m]), (f"print({m})", ["@out"])]


FAMILIES = {
    "alias": [alias_0, alias_1, alias_2, alias_3, alias_4],
    "pop_order": [pop_0, pop_1, pop_2, pop_3, pop_4],
    "slice_stop": [slice_0, slice_1, slice_2, slice_3, slice_4],
    "loop_exit": [loop_0, loop_1, loop_2, loop_3, loop_4],
    "dict_state": [dict_0, dict_1, dict_2, dict_3, dict_4],
    "short_circuit": [sc_0, sc_1, sc_2, sc_3, sc_4],
    "iter_consume": [it_0, it_1, it_2, it_3, it_4],
    "closure_bind": [cl_0, cl_1, cl_2, cl_3, cl_4],
    "signed_div": [sd_0, sd_1, sd_2, sd_3, sd_4],
    "bitmask": [bm_0, bm_1, bm_2, bm_3, bm_4],
}
TRAIN_LINEAGES = [0, 1, 2, 3]
VAL_LINEAGES = [4]


def build_steps(family: str, lineage: int, seed: str, mut: bool):
    r = random.Random(seed)
    steps = FAMILIES[family][lineage](r, mut)
    blob = "\n".join(c for c, _ in steps)
    free_used = {n for n in POOL if re.search(rf"\b{re.escape(n)}\b", blob)}
    return decoys(r, steps, free_used)


def steps_code(steps) -> str:
    return "\n".join(c for c, _ in steps) + "\n"


def _compact(v) -> str:
    return repr(v).replace(", ", ",").replace(": ", ":")


def trace_witness(steps) -> "tuple[str, str, int]":
    """Execute steps in-process (caller guarantees the program terminates); -> (witness, stdout, n_transitions)."""
    ns = {"__name__": "__main__"}
    frags, total_out = [], io.StringIO()
    k = 0
    for code, watch in steps:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "<step>", "exec"), ns)
        total_out.write(buf.getvalue())
        if watch:
            parts = []
            for w in watch:
                if w == "@out":
                    parts.append("out=" + "|".join(buf.getvalue().rstrip("\n").split("\n")).replace(", ", ","))
                elif "::" in w:
                    label, expr = w.split("::", 1)
                    parts.append(f"{label}={_compact(eval(expr, ns))}")
                else:
                    parts.append(f"{w}={_compact(eval(w, ns))}")
            frags.append(f"t{k}:" + ",".join(parts))
            k += 1
    return "; ".join(frags), total_out.getvalue(), k


def trace_prompt(code: str) -> str:
    return TRACE_PROMPT_HEAD + code + TRACE_PROMPT_TAIL


def stdout_content(stdout: str) -> str:
    return json.dumps({"stdout": stdout.rstrip("\n").split("\n")})


class Stats(collections.Counter):
    pass


def make_pair_candidate(family, lineage, seed):
    sA = build_steps(family, lineage, seed, False)
    sB = build_steps(family, lineage, seed, True)
    return {"family": family, "lineage": f"{family}/L{lineage}", "seed": seed, "steps": (sA, sB), "code": (steps_code(sA), steps_code(sB))}


def exec_pair(cand):
    res = []
    for code in cand["code"]:
        ok, out = run_deterministic(code)
        res.append((ok, out))
    return res


def finalize_pair(cand, res, rend: Renderer, stats: Stats):
    """execution results -> training record (or None, with the reason counted)."""
    (okA, outA), (okB, outB) = res
    if not (okA and okB):
        stats["rej_exec"] += 1
        return None
    if not outA.strip() or not outB.strip() or outA == outB:
        stats["rej_not_distinct"] += 1
        return None
    members = []
    for steps, code, out in zip(cand["steps"], cand["code"], (outA, outB)):
        try:
            witness, tr_out, n_tr = trace_witness(steps)
        except Exception:  # noqa: BLE001
            stats["rej_trace_error"] += 1
            return None
        if tr_out != out:
            stats["rej_trace_mismatch"] += 1
            return None
        if n_tr > MAX_TRANSITIONS:
            stats["rej_transitions"] += 1
            return None
        wtok = rend.count(witness)
        if wtok > MAX_WITNESS_TOKENS:
            stats["rej_witness_tokens"] += 1
            return None
        prompt_text = trace_prompt(code)
        msgs = [{"role": "user", "content": prompt_text}]
        content = stdout_content(out)
        p, resp, tc = rend.render(msgs, None, witness, content)
        if len(p) + len(resp) > MAX_SEQ:
            stats["rej_too_long"] += 1
            return None
        members.append({"code": code, "witness": witness, "content": content, "stdout": out, "n_transitions": n_tr, "prompt_ids": p,
                        "response_ids": resp, "think_close": tc, "witness_tokens": tc})
    a, b = members[0]["response_ids"], members[1]["response_ids"]
    j = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), None)
    if j is None:
        stats["rej_no_divergence"] += 1
        return None
    return {"kind": "pair", "family": cand["family"], "lineage": cand["lineage"], "seed": cand["seed"], "members": members, "first_div": j}


def build_pairs(split: str, per_family: int, rend: Renderer, fw: Firewall, workers: int, stats: Stats, seen_ast: set, seen_skel_other: set = None):
    lineages = TRAIN_LINEAGES if split == "train" else VAL_LINEAGES
    records = []
    ex = cf.ThreadPoolExecutor(max_workers=workers)
    try:
        for family in FAMILY_ORDER:
            got, i = [], 0
            t0 = time.time()
            while len(got) < per_family:
                need = per_family - len(got)
                batch = []
                while len(batch) < int(need * 1.25) + 6:
                    i += 1
                    if i > per_family * 60:
                        raise RuntimeError(f"{family}/{split}: could not reach {per_family} accepted pairs; stats={dict(stats)}")
                    lin = lineages[i % len(lineages)]
                    cand = make_pair_candidate(family, lin, f"{SEED}:{family}:{split}:{lin}:{i}")
                    if cand["code"][0] == cand["code"][1]:
                        stats["rej_identical"] += 1
                        continue
                    try:
                        hashes = [canonical_ast_hash(c) for c in cand["code"]]
                    except SyntaxError:
                        stats["rej_syntax"] += 1
                        continue
                    if any(h in seen_ast for h in hashes) or hashes[0] == hashes[1]:
                        stats["rej_dup"] += 1
                        continue
                    bad = fw.check_code(cand["code"][0]) + fw.check_code(cand["code"][1]) + fw.check_messages(
                        [{"role": "user", "content": trace_prompt(cand["code"][0])}]) + fw.check_messages(
                        [{"role": "user", "content": trace_prompt(cand["code"][1])}])
                    if bad:
                        stats["rej_firewall"] += 1
                        stats["rej_firewall_" + bad[0].split(":")[0]] += 1
                        continue
                    cand["hashes"] = hashes
                    batch.append(cand)
                for cand, res in zip(batch, ex.map(exec_pair, batch)):
                    if len(got) >= per_family:
                        break
                    rec = finalize_pair(cand, res, rend, stats)
                    if rec is None:
                        continue
                    seen_ast.update(cand["hashes"])
                    rec["split"] = split
                    got.append(rec)
            log(f"pairs {split}/{family}: {len(got)} accepted from {i} candidates ({time.time() - t0:.0f}s)")
            records += got
    finally:
        ex.shutdown(wait=True)
    return records


# ==============================================================================================================
# preservation anchors (fresh, programmatically verified)
# ==============================================================================================================
WORDS = ["amber", "birch", "cedar", "delta", "ember", "fjord", "glade", "heron", "ivory", "jasper", "kelp", "lotus", "maple", "nectar",
         "onyx", "pearl", "quartz", "raven", "sable", "tundra", "umber", "violet", "willow", "xenon", "yarrow", "zinc"]
CITIES = ["Oslo", "Lyon", "Turin", "Porto", "Graz", "Bergen", "Ghent", "Split", "Tartu", "Malmo", "Basel", "Cadiz", "Leeds", "Nantes"]
PEOPLE = ["Ada", "Bram", "Cora", "Dmitri", "Esme", "Finn", "Greta", "Hugo", "Inez", "Jonas", "Kira", "Leif", "Mara", "Nils", "Opal", "Pavel"]

TOOLS = {
    "start_countdown": ({"minutes": {"type": "integer"}, "label": {"type": "string"}}, ["minutes", "label"], "Start a labelled countdown."),
    "convert_unit": ({"value": {"type": "number"}, "from_unit": {"type": "string", "enum": ["km", "mi", "kg", "lb"]},
                      "to_unit": {"type": "string", "enum": ["km", "mi", "kg", "lb"]}}, ["value", "from_unit", "to_unit"], "Convert between units."),
    "find_documents": ({"query": {"type": "string"}, "folder": {"type": "string"}, "limit": {"type": "integer"}}, ["query", "folder", "limit"],
                       "Search documents in a folder."),
    "send_sms": ({"to": {"type": "string"}, "body": {"type": "string"}}, ["to", "body"], "Send a text message."),
    "lookup_isbn": ({"isbn": {"type": "string"}}, ["isbn"], "Look up a book by ISBN."),
    "measure_distance": ({"origin": {"type": "string"}, "destination": {"type": "string"}, "mode": {"type": "string", "enum": ["driving", "walking", "cycling"]}},
                         ["origin", "destination", "mode"], "Measure route distance between two places."),
    "play_track": ({"artist": {"type": "string"}, "title": {"type": "string"}}, ["artist", "title"], "Play a music track."),
    "reserve_court": ({"sport": {"type": "string", "enum": ["tennis", "squash", "padel"]}, "hour": {"type": "integer"}, "players": {"type": "integer"}},
                      ["sport", "hour", "players"], "Reserve a sports court."),
    "log_expense": ({"amount": {"type": "number"}, "category": {"type": "string"}, "note": {"type": "string"}}, ["amount", "category", "note"],
                    "Record an expense."),
    "set_alarm": ({"hour": {"type": "integer"}, "minute": {"type": "integer"}, "tag": {"type": "string"}}, ["hour", "minute", "tag"], "Set an alarm."),
}


def tool_schema(name):
    props, req, desc = TOOLS[name]
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {"type": "object", "properties": props, "required": req}}}


def _tool_case(r, name):
    w = lambda: r.choice(WORDS)  # noqa: E731
    if name == "start_countdown":
        m, lb = r.randint(2, 90), w()
        return r.choice([f"Start a {m} minute countdown labelled \"{lb}\".", f"Please run a countdown of {m} minutes and label it \"{lb}\"."]), {"minutes": m, "label": lb}
    if name == "convert_unit":
        v = r.randint(2, 500)
        fu, tu = r.choice([("km", "mi"), ("mi", "km"), ("kg", "lb"), ("lb", "kg")])
        return f"Convert {v} {fu} to {tu} for me.", {"value": v, "from_unit": fu, "to_unit": tu}
    if name == "find_documents":
        q, fo, n = w(), r.choice(["reports", "drafts", "invoices", "notes"]), r.randint(2, 12)
        return f"Find up to {n} documents about \"{q}\" in the {fo} folder.", {"query": q, "folder": fo, "limit": n}
    if name == "send_sms":
        ph = "+" + "".join(str(r.randint(0, 9)) for _ in range(11))
        body = f"{w()} {r.choice(['at', 'by', 'before'])} {r.randint(1, 12)}"
        return f"Text {ph} the message \"{body}\".", {"to": ph, "body": body}
    if name == "lookup_isbn":
        isbn = "978" + "".join(str(r.randint(0, 9)) for _ in range(10))
        return f"Who wrote the book with ISBN {isbn}?", {"isbn": isbn}
    if name == "measure_distance":
        o, d = r.sample(CITIES, 2)
        md = r.choice(["driving", "walking", "cycling"])
        return f"How far is it from {o} to {d} by {md}?", {"origin": o, "destination": d, "mode": md}
    if name == "play_track":
        ar, ti = r.choice(PEOPLE), f"{r.choice(WORDS).title()} {r.choice(WORDS).title()}"
        return f"Play \"{ti}\" by {ar}.", {"artist": ar, "title": ti}
    if name == "reserve_court":
        sp, h, n = r.choice(["tennis", "squash", "padel"]), r.randint(7, 21), r.randint(2, 4)
        return f"Reserve a {sp} court at {h} o'clock for {n} players.", {"sport": sp, "hour": h, "players": n}
    if name == "log_expense":
        amt, cat, note = r.randint(3, 400), r.choice(["food", "travel", "books", "fuel"]), w()
        return f"Log an expense of {amt} in {cat} with the note \"{note}\".", {"amount": amt, "category": cat, "note": note}
    h, mi, tg = r.randint(5, 11), r.choice([0, 15, 30, 45]), w()
    return f"Set an alarm for {h}:{mi:02d} tagged \"{tg}\".", {"hour": h, "minute": mi, "tag": tg}


def _no_tool_case(r):
    k = r.randint(0, 3)
    if k == 0:
        a, b = r.randint(12, 99), r.randint(3, 19)
        return f"Multiply {a} by {b} and give the product only.", str(a * b), f"no tool needed: {a}*{b}={a * b}"
    if k == 1:
        a, b = r.randint(100, 999), r.randint(100, 999)
        return f"Which is larger, {a} or {b}? Answer with the number only.", str(max(a, b)), f"no tool needed: max={max(a, b)}"
    if k == 2:
        w = r.choice(WORDS)
        return f"Spell the word \"{w}\" backwards.", w[::-1], f"no tool needed: reverse {w}"
    n = r.randint(100, 999)
    return f"Is {n} even or odd? Answer with one word.", "even" if n % 2 == 0 else "odd", f"no tool needed: {n}%2={n % 2}"


def verify_tool_args(name, args, prompt) -> bool:
    props, req, _ = TOOLS[name]
    if set(args) != set(req):
        return False
    for k, v in args.items():
        t = props[k]["type"]
        if t == "integer" and not isinstance(v, int):
            return False
        if t == "number" and not isinstance(v, (int, float)):
            return False
        if t == "string" and not isinstance(v, str):
            return False
        if "enum" in props[k] and v not in props[k]["enum"]:
            return False
        if str(v) not in prompt:
            return False
    return True


def gen_tool_anchor(r, rend=None):
    names = list(TOOLS)
    if r.random() < 0.72:
        name = r.choice(names)
        prompt, args = _tool_case(r, name)
        if not verify_tool_args(name, args, prompt):
            raise ValueError("tool anchor failed verification")
        avail = [name] + r.sample([n for n in names if n != name], r.randint(0, 1))
        r.shuffle(avail)
        call = {"id": "call_0", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        reasoning = f"need tool: {name}({','.join(f'{k}={v}' for k, v in args.items())})"
        return {"messages": [{"role": "system", "content": TOOL_SYSTEM}, {"role": "user", "content": prompt}], "tools": [tool_schema(n) for n in avail],
                "reasoning": reasoning[:160], "content": "", "tool_calls": [call], "expected": {"name": name, "arguments": args}}
    prompt, ans, reasoning = _no_tool_case(r)
    avail = r.sample(names, r.randint(1, 2))
    return {"messages": [{"role": "system", "content": TOOL_SYSTEM}, {"role": "user", "content": prompt}], "tools": [tool_schema(n) for n in avail],
            "reasoning": reasoning, "content": ans, "tool_calls": None, "expected": {"answer": ans}}


def verify_no_tool(prompt, ans) -> bool:
    m = re.match(r"Multiply (\d+) by (\d+) and give", prompt)
    if m:
        return int(m.group(1)) * int(m.group(2)) == int(ans)
    m = re.match(r"Which is larger, (\d+) or (\d+)\?", prompt)
    if m:
        return max(int(m.group(1)), int(m.group(2))) == int(ans)
    m = re.match(r"Spell the word \"(\w+)\" backwards", prompt)
    if m:
        return m.group(1)[::-1] == ans
    m = re.match(r"Is (\d+) even or odd", prompt)
    if m:
        return ("even" if int(m.group(1)) % 2 == 0 else "odd") == ans
    return False


def gen_json_anchor(r):
    kind = r.randint(0, 2)
    if kind == 0:  # extraction from a sentence
        who, city, item, qty, price = r.choice(PEOPLE), r.choice(CITIES), r.choice(WORDS), r.randint(2, 40), r.randint(3, 99)
        text = f"Order note: {who} from {city} ordered {qty} units of {item} at {price} each."
        prompt = f"{text}\n\n{JSON_RULE} with keys \"customer\", \"city\", \"item\", \"quantity\" (int) and \"unit_price\" (int)."
        exp = {"customer": who, "city": city, "item": item, "quantity": qty, "unit_price": price}
        m = re.match(r"Order note: (\w+) from (\w+) ordered (\d+) units of (\w+) at (\d+) each\.", text)
        chk = {"customer": m.group(1), "city": m.group(2), "item": m.group(4), "quantity": int(m.group(3)), "unit_price": int(m.group(5))}
        reasoning = "fields: customer,city,item,quantity,unit_price"
    elif kind == 1:  # CSV -> JSON array
        n = r.randint(2, 4)
        rows = [(r.choice(PEOPLE), r.randint(18, 70), r.choice(CITIES)) for _ in range(n)]
        csv_text = "name,age,city\n" + "\n".join(f"{a},{b},{c}" for a, b, c in rows)
        prompt = f"Convert this CSV to JSON.\n\n{csv_text}\n\n{JSON_RULE} of the form {{\"rows\": [{{\"name\": str, \"age\": int, \"city\": str}}, ...]}} in input order."
        exp = {"rows": [{"name": a, "age": b, "city": c} for a, b, c in rows]}
        import csv as _csv
        parsed = list(_csv.DictReader(io.StringIO(csv_text)))
        chk = {"rows": [{"name": p["name"], "age": int(p["age"]), "city": p["city"]} for p in parsed]}
        reasoning = f"csv {n} rows -> list of objects, age int"
    else:  # aggregation
        n = r.randint(3, 5)
        items = [(r.choice(WORDS), r.randint(1, 30)) for _ in range(n)]
        lines = "\n".join(f"{a}: {b}" for a, b in items)
        prompt = f"Stock counts:\n{lines}\n\n{JSON_RULE} of the form {{\"total\": int, \"max_item\": str}} (max_item = the item with the largest count; counts are unique enough that ties go to the first listed)."
        tot = sum(b for _, b in items)
        best = max(items, key=lambda it: it[1])  # first max wins in python's max
        exp = {"total": tot, "max_item": best[0]}
        pr = [(m.group(1), int(m.group(2))) for m in re.finditer(r"^(\w+): (\d+)$", lines, re.M)]
        top = pr[0]
        for it in pr[1:]:
            if it[1] > top[1]:
                top = it
        chk = {"total": sum(b for _, b in pr), "max_item": top[0]}
        reasoning = f"sum={tot}; max={best[0]}"
    if chk != exp:
        raise ValueError("json anchor failed independent verification")
    return {"messages": [{"role": "user", "content": prompt}], "tools": None, "reasoning": reasoning, "content": json.dumps(exp), "tool_calls": None, "expected": exp}


def gen_reasoning_anchor(r):
    kind = r.randint(0, 3)
    if kind == 0:  # unique ranking from pairwise constraints (brute-force verified)
        items = r.sample(PEOPLE, 4)
        truth = items[:]
        r.shuffle(truth)  # truth[0] tallest
        for _ in range(60):
            pairs = [(x, y) for x in items for y in items if x != y and truth.index(x) < truth.index(y)]
            cons = r.sample(pairs, r.randint(3, 5))
            sols = [p for p in itertools.permutations(items) if all(p.index(x) < p.index(y) for x, y in cons)]
            if len(sols) == 1:
                break
        else:
            raise ValueError("no unique ranking")
        lines = "\n".join(f"- {x} is taller than {y}" for x, y in cons)
        prompt = f"Four people: {', '.join(sorted(items))}.\n{lines}\n\n{JSON_RULE} of the form {{\"order\": [names from tallest to shortest]}}."
        exp = {"order": list(sols[0])}
        reasoning = "order: " + ">".join(sols[0])
    elif kind == 1:  # integer unknown (brute force)
        a, b, x = r.randint(2, 9), r.randint(3, 40), r.randint(2, 30)
        total = a * x + b
        sols = [v for v in range(0, 500) if a * v + b == total]
        if sols != [x]:
            raise ValueError("ambiguous")
        item = r.choice(WORDS)
        prompt = f"A shop sells {item} boxes in packs of {a} and also adds {b} loose pieces. The total is {total} pieces. How many full packs were sold?\n\n{JSON_RULE} of the form {{\"packs\": int}}."
        exp = {"packs": x}
        reasoning = f"({total}-{b})/{a}={x}"
    elif kind == 2:  # clock / weekday arithmetic
        days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        s, n = r.randint(0, 6), r.randint(10, 400)
        end = days[(s + n) % 7]
        # independent check by explicit simulation
        cur = s
        for _ in range(n):
            cur = (cur + 1) % 7
        if days[cur] != end:
            raise ValueError("clock mismatch")
        prompt = f"Today is {days[s]}. What weekday is it {n} days from today?\n\n{JSON_RULE} of the form {{\"weekday\": \"Mon\"|\"Tue\"|\"Wed\"|\"Thu\"|\"Fri\"|\"Sat\"|\"Sun\"}}."
        exp = {"weekday": end}
        reasoning = f"{n}%7={n % 7}"
    else:  # 3x3 assignment with unique solution (brute force)
        people = r.sample(PEOPLE, 3)
        cols = r.sample(["red", "green", "blue", "amber", "black"], 3)
        truth = dict(zip(people, r.sample(cols, 3)))
        facts = []
        for _ in range(80):
            facts = []
            for p in people:
                if r.random() < 0.5:
                    facts.append((p, truth[p], True))
                else:
                    other = r.choice([c for c in cols if c != truth[p]])
                    facts.append((p, other, False))
            sols = [dict(zip(people, perm)) for perm in itertools.permutations(cols)
                    if all((perm[people.index(p)] == c) == pos for p, c, pos in facts)]
            if len(sols) == 1:
                break
        else:
            raise ValueError("no unique assignment")
        lines = "\n".join(f"- {p} {'has' if pos else 'does not have'} {c}" for p, c, pos in facts)
        prompt = f"Three people ({', '.join(people)}) each own a different colour from {', '.join(cols)}.\n{lines}\n\n{JSON_RULE} mapping each person to their colour, e.g. {{\"{people[0]}\": \"...\", ...}}."
        exp = sols[0]
        reasoning = ",".join(f"{p}={c}" for p, c in exp.items())
    return {"messages": [{"role": "user", "content": prompt}], "tools": None, "reasoning": reasoning, "content": json.dumps(exp), "tool_calls": None, "expected": exp}


# ---- code-gen anchors: reference + independent oracle ---------------------------------------------------------
CG_NAMES = ["tally_pairs", "squash_runs", "spin_left", "kth_peak", "brackets_ok", "root_digit", "best_window", "keep_latest", "shift_text",
            "flat_ints", "longest_streak", "running_mod", "is_inside", "top_symbol", "count_gaps", "nth_unique", "fold_pairs"]


def _cg_count_pairs(r, name):
    T = r.randint(6, 14)
    spec = f"Count index pairs i < j with xs[i] + xs[j] == {T}."
    ref = f"def {name}(xs):\n    return sum(1 for i in range(len(xs)) for j in range(i + 1, len(xs)) if xs[i] + xs[j] == {T})"
    oracle = lambda xs: sum(1 for a, b in itertools.combinations(xs, 2) if a + b == T)  # noqa: E731
    gen = lambda g: [g.randint(0, 9) for _ in range(g.randint(0, 8))]  # noqa: E731
    return "xs", spec, ref, oracle, gen, "pairs i<j, sum check"


def _cg_rle(r, name):
    spec = "Run-length encode string s into a list of [char, count] lists (empty string gives [])."
    ref = f"def {name}(s):\n    out = []\n    for ch in s:\n        if out and out[-1][0] == ch:\n            out[-1][1] += 1\n        else:\n            out.append([ch, 1])\n    return out"

    def oracle(s):
        res, i = [], 0
        while i < len(s):
            j = i
            while j < len(s) and s[j] == s[i]:
                j += 1
            res.append([s[i], j - i])
            i = j
        return res
    gen = lambda g: "".join(g.choice("aabbc") for _ in range(g.randint(0, 9)))  # noqa: E731
    return "s", spec, ref, oracle, gen, "scan runs, bump count"


def _cg_rotate(r, name):
    K = r.randint(1, 4)
    spec = f"Return xs rotated left by {K} positions (wrapping around; an empty list stays empty). Do not mutate xs."
    ref = f"def {name}(xs):\n    if not xs:\n        return []\n    k = {K} % len(xs)\n    return xs[k:] + xs[:k]"
    oracle = lambda xs: [xs[(i + K) % len(xs)] for i in range(len(xs))] if xs else []  # noqa: E731
    gen = lambda g: [g.randint(0, 9) for _ in range(g.randint(0, 7))]  # noqa: E731
    return "xs", spec, ref, oracle, gen, f"slice at {K} % n"


def _cg_kth(r, name):
    K = r.randint(2, 3)
    spec = f"Return the {K}-th largest DISTINCT value in xs, or None if there are fewer than {K} distinct values."
    ref = f"def {name}(xs):\n    d = sorted(set(xs), reverse=True)\n    return d[{K - 1}] if len(d) >= {K} else None"

    def oracle(xs):
        vals = []
        for v in sorted(xs, reverse=True):
            if v not in vals:
                vals.append(v)
        return vals[K - 1] if len(vals) >= K else None
    gen = lambda g: [g.randint(0, 6) for _ in range(g.randint(0, 8))]  # noqa: E731
    return "xs", spec, ref, oracle, gen, "distinct, sort desc, index"


def _cg_brackets(r, name):
    both = r.random() < 0.5
    alpha = "()[]" if both else "()"
    spec = ("Return True if string s of brackets " + ("'()[]'" if both else "'()'") + " is balanced and properly nested, else False.")
    ref = (f"def {name}(s):\n    pairs = {{')': '(', ']': '['}}\n    st = []\n    for ch in s:\n        if ch in '([':\n            st.append(ch)\n"
           f"        elif not st or st.pop() != pairs[ch]:\n            return False\n    return not st")

    def oracle(s):
        prev = None
        while prev != s:
            prev = s
            s = s.replace("()", "").replace("[]", "")
        return s == ""
    gen = lambda g: "".join(g.choice(alpha) for _ in range(g.randint(0, 8)))  # noqa: E731
    return "s", spec, ref, oracle, gen, "stack of openers"


def _cg_root(r, name):
    spec = "Repeatedly replace non-negative integer n by the sum of its decimal digits until it has one digit; return that digit."
    ref = f"def {name}(n):\n    while n >= 10:\n        n = sum(int(c) for c in str(n))\n    return n"
    oracle = lambda n: 0 if n == 0 else 1 + (n - 1) % 9  # noqa: E731
    gen = lambda g: g.randint(0, 99999)  # noqa: E731
    return "n", spec, ref, oracle, gen, "digit sum loop"


def _cg_window(r, name):
    W = r.randint(2, 3)
    spec = f"Return the maximum sum over any {W} consecutive items of xs, or None if len(xs) < {W}."
    ref = f"def {name}(xs):\n    if len(xs) < {W}:\n        return None\n    return max(sum(xs[i:i + {W}]) for i in range(len(xs) - {W - 1}))"

    def oracle(xs):
        best = None
        for i in range(len(xs) - W + 1):
            s = 0
            for k in range(W):
                s += xs[i + k]
            best = s if best is None or s > best else best
        return best
    gen = lambda g: [g.randint(-5, 9) for _ in range(g.randint(0, 7))]  # noqa: E731
    return "xs", spec, ref, oracle, gen, f"window {W} sums, max"


def _cg_keep_latest(r, name):
    spec = "Remove duplicates from xs keeping only the LAST occurrence of each value, preserving the order of those last occurrences."
    ref = f"def {name}(xs):\n    seen, out = set(), []\n    for v in reversed(xs):\n        if v not in seen:\n            seen.add(v)\n            out.append(v)\n    return out[::-1]"
    oracle = lambda xs: [v for i, v in enumerate(xs) if v not in xs[i + 1:]]  # noqa: E731
    gen = lambda g: [g.randint(0, 5) for _ in range(g.randint(0, 9))]  # noqa: E731
    return "xs", spec, ref, oracle, gen, "scan from right, set"


def _cg_caesar(r, name):
    K = r.randint(1, 12)
    spec = f"Shift every ASCII letter of s forward by {K} positions in the alphabet (wrapping z->a, preserving case); leave other characters unchanged."
    ref = (f"def {name}(s):\n    out = []\n    for ch in s:\n        if 'a' <= ch <= 'z':\n            out.append(chr((ord(ch) - 97 + {K}) % 26 + 97))\n"
           f"        elif 'A' <= ch <= 'Z':\n            out.append(chr((ord(ch) - 65 + {K}) % 26 + 65))\n        else:\n            out.append(ch)\n    return ''.join(out)")
    lo, up = "abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    oracle = lambda s: "".join(lo[(lo.index(c) + K) % 26] if c in lo else up[(up.index(c) + K) % 26] if c in up else c for c in s)  # noqa: E731
    gen = lambda g: "".join(g.choice("abxyzAZ k-") for _ in range(g.randint(0, 8)))  # noqa: E731
    return "s", spec, ref, oracle, gen, f"mod 26 shift {K}"


def _cg_flat(r, name):
    spec = "Flatten an arbitrarily nested list of ints into one flat list of ints, left to right."
    ref = f"def {name}(x):\n    out = []\n    for v in x:\n        if isinstance(v, list):\n            out.extend({name}(v))\n        else:\n            out.append(v)\n    return out"

    def oracle(x):
        res, stack = [], [iter(x)]
        while stack:
            for v in stack[-1]:
                if isinstance(v, list):
                    stack.append(iter(v))
                    break
                res.append(v)
            else:
                stack.pop()
        return res

    def gen(g, d=0):
        return [g.randint(0, 9) if (d >= 2 or g.random() < 0.6) else gen(g, d + 1) for _ in range(g.randint(0, 4))]
    return "x", spec, ref, oracle, gen, "recurse on lists"


def _cg_streak(r, name):
    spec = "Return the length of the longest run of equal consecutive items in xs (0 for an empty list)."
    ref = f"def {name}(xs):\n    best = cur = 0\n    for i, v in enumerate(xs):\n        cur = cur + 1 if i and xs[i - 1] == v else 1\n        best = max(best, cur)\n    return best"

    def oracle(xs):
        best = 0
        for i in range(len(xs)):
            j = i
            while j < len(xs) and xs[j] == xs[i]:
                j += 1
            best = max(best, j - i)
        return best
    gen = lambda g: [g.randint(0, 2) for _ in range(g.randint(0, 9))]  # noqa: E731
    return "xs", spec, ref, oracle, gen, "track current run"


def _cg_prefix_mod(r, name):
    M = r.randint(3, 9)
    spec = f"Return the list of prefix sums of xs, each taken modulo {M}."
    ref = f"def {name}(xs):\n    out, t = [], 0\n    for v in xs:\n        t += v\n        out.append(t % {M})\n    return out"
    oracle = lambda xs: [sum(xs[:i + 1]) % M for i in range(len(xs))]  # noqa: E731
    gen = lambda g: [g.randint(-5, 9) for _ in range(g.randint(0, 7))]  # noqa: E731
    return "xs", spec, ref, oracle, gen, f"running total mod {M}"


def _cg_subseq(r, name):
    spec = "Return True if string a is a subsequence of string b (characters in order, not necessarily adjacent)."
    ref = f"def {name}(a, b):\n    it = iter(b)\n    return all(ch in it for ch in a)"

    def oracle(a, b):
        i = 0
        for ch in b:
            if i < len(a) and a[i] == ch:
                i += 1
        return i == len(a)
    gen = lambda g: ("".join(g.choice("abc") for _ in range(g.randint(0, 3))), "".join(g.choice("abc") for _ in range(g.randint(0, 7))))  # noqa: E731
    return "a, b", spec, ref, oracle, gen, "advance through b"


def _cg_top_symbol(r, name):
    spec = "Return the most frequent character of s; ties go to the smallest character; return None for an empty string."
    ref = f"def {name}(s):\n    if not s:\n        return None\n    return min(set(s), key=lambda c: (-s.count(c), c))"

    def oracle(s):
        if not s:
            return None
        best, bc = None, -1
        for c in sorted(set(s)):
            if s.count(c) > bc:
                best, bc = c, s.count(c)
        return best
    gen = lambda g: "".join(g.choice("abcd") for _ in range(g.randint(0, 9)))  # noqa: E731
    return "s", spec, ref, oracle, gen, "count, tie -> smallest"


CG_TEMPLATES = [_cg_count_pairs, _cg_rle, _cg_rotate, _cg_kth, _cg_brackets, _cg_root, _cg_window, _cg_keep_latest, _cg_caesar, _cg_flat,
                _cg_streak, _cg_prefix_mod, _cg_subseq, _cg_top_symbol]


def gen_code_anchor(r):
    name = r.choice(CG_NAMES) + r.choice(["", "_v", "_x", "2"])
    tpl = r.choice(CG_TEMPLATES)
    args, spec, ref, oracle, gen, plan = tpl(r, name)
    nargs = len([a for a in args.split(",") if a.strip()])
    tests = []
    g = random.Random(r.randint(0, 10 ** 9))
    for _ in range(40):
        inp = gen(g)
        a = list(inp) if (nargs > 1 and isinstance(inp, tuple)) else [inp]
        try:
            exp = oracle(*a)
        except Exception:  # noqa: BLE001
            continue
        tests.append((a, exp))
        if len(tests) >= 8:
            break
    harness = ref + "\n\nimport json\n_t = json.loads(%r)\nfor a, e in _t:\n    assert %s(*a) == e, (a, e)\nprint('PASS')\n" % (
        json.dumps([[a, e] for a, e in tests]), name)
    ok, out = run_isolated(harness, timeout=3.0)
    if not (ok and out.strip() == "PASS"):
        raise ValueError("code anchor reference failed independent tests")
    ex_in = tests[0][0]
    prompt = (f"Write a Python 3 function with exactly this signature:\n\n    def {name}({args}):\n\n{spec}\n\n"
              f"Example: {name}({', '.join(json.dumps(x) for x in ex_in)}) == {json.dumps(tests[0][1])}\n\n"
              "Use only the standard library. Do not read input and do not print anything. Reply with only the complete code in a single ```python code block.")
    return {"messages": [{"role": "user", "content": prompt}], "tools": None, "reasoning": f"plan: {plan}", "content": f"```python\n{ref}\n```",
            "tool_calls": None, "expected": {"function": name, "n_tests": len(tests)}, "code": ref, "spec_name": name}


ANCHOR_GENS = {"tool_decision": gen_tool_anchor, "json_extract": gen_json_anchor, "structured_reasoning": gen_reasoning_anchor, "code_gen": gen_code_anchor}


def build_anchors(split: str, counts: dict, rend: Renderer, fw: Firewall, stats: Stats, seen_prompts: set):
    out = []
    for atype in ANCHOR_TYPES:
        got, i = [], 0
        t0 = time.time()
        while len(got) < counts[atype]:
            i += 1
            if i > counts[atype] * 40:
                raise RuntimeError(f"anchor {atype}/{split}: could not reach {counts[atype]} (stats={dict(stats)})")
            r = random.Random(f"{SEED}:anchor:{atype}:{split}:{i}")
            try:
                a = ANCHOR_GENS[atype](r)
                if atype == "tool_decision" and a["tool_calls"] is None:
                    if not verify_no_tool(a["messages"][-1]["content"], a["content"]):
                        raise ValueError("no-tool verification failed")
            except ValueError:
                stats["rej_anchor_verify"] += 1
                continue
            key = prompt_fingerprint("\n".join(m["content"] for m in a["messages"]))
            if key in seen_prompts:
                stats["rej_anchor_dup"] += 1
                continue
            bad = fw.check_messages(a["messages"])
            if a.get("code"):
                bad += fw.check_code(a["code"])
            if bad:
                stats["rej_firewall"] += 1
                stats["rej_firewall_" + bad[0].split(":")[0]] += 1
                continue
            p, resp, tc = rend.render(a["messages"], a["tools"], a["reasoning"], a["content"], a["tool_calls"])
            if len(p) + len(resp) > MAX_SEQ:
                stats["rej_too_long"] += 1
                continue
            if tc > MAX_WITNESS_TOKENS:
                stats["rej_witness_tokens"] += 1
                continue
            seen_prompts.add(key)
            got.append({"kind": "anchor", "split": split, "anchor_type": atype, "messages": a["messages"], "reasoning": a["reasoning"], "content": a["content"],
                        "tool_calls": a["tool_calls"], "expected": a["expected"], "prompt_ids": p, "response_ids": resp, "think_close": tc,
                        **({"code": a["code"]} if a.get("code") else {})})
        log(f"anchors {split}/{atype}: {len(got)} accepted from {i} candidates ({time.time() - t0:.0f}s)")
        out += got
    return out


# ==============================================================================================================
# audit + CLI
# ==============================================================================================================
def audit_records(records: list, fw: Firewall) -> dict:
    """Re-check every record against the firewall; returns {'collisions': n, ...}. Used by the generator AND the tests."""
    coll = 0
    for rec in records:
        if rec["kind"] == "pair":
            for m in rec["members"]:
                coll += len(fw.check_code(m["code"])) + len(fw.check_messages([{"role": "user", "content": trace_prompt(m["code"])}]))
        else:
            coll += len(fw.check_messages(rec["messages"]))
            if rec.get("code"):
                coll += len(fw.check_code(rec["code"]))
    return {"collisions": coll, "n_records": len(records)}


def write_jsonl(path: Path, records: list) -> str:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(tmp, path)
    return sha256_file(path)


def generate(out_dir: Path, pairs_per_family: int, val_pairs_per_family: int, train_anchors: dict, val_anchors: dict, model_dir, workers: int,
             allow_missing_holdout: bool) -> dict:
    t0 = time.time()
    fw, fw_meta = build_firewall(allow_missing_holdout)
    log(f"firewall ready: {fw.summary()}")
    rend = load_renderer(model_dir)
    stats = Stats()
    seen_ast: set = set()
    train_pairs = build_pairs("train", pairs_per_family, rend, fw, workers, stats, seen_ast)
    val_pairs = build_pairs("val", val_pairs_per_family, rend, fw, workers, stats, seen_ast)
    seen_prompts: set = set()
    train_anchors_r = build_anchors("train", train_anchors, rend, fw, stats, seen_prompts)
    val_anchors_r = build_anchors("val", val_anchors, rend, fw, stats, seen_prompts)
    train, val = train_pairs + train_anchors_r, val_pairs + val_anchors_r
    a_tr, a_va = audit_records(train, fw), audit_records(val, fw)
    if a_tr["collisions"] or a_va["collisions"]:
        raise FirewallError(f"final audit found collisions: train={a_tr} val={a_va}")
    tr_lin = {r["lineage"] for r in train_pairs}
    va_lin = {r["lineage"] for r in val_pairs}
    if tr_lin & va_lin:
        raise FirewallError(f"validation lineages overlap training: {sorted(tr_lin & va_lin)}")
    ids_tr = {h for r in train_pairs for h in (canonical_ast_hash(m["code"]) for m in r["members"])}
    ids_va = {h for r in val_pairs for h in (canonical_ast_hash(m["code"]) for m in r["members"])}
    if ids_tr & ids_va:
        raise FirewallError("train/val canonical-AST overlap")
    out_dir.mkdir(parents=True, exist_ok=True)
    sha_tr = write_jsonl(out_dir / "train.jsonl", train)
    sha_va = write_jsonl(out_dir / "val.jsonl", val)
    lens = [len(m["prompt_ids"]) + len(m["response_ids"]) for r in train_pairs for m in r["members"]]
    manifest = {
        "seed": SEED, "created_unix": int(time.time()), "wall_s": round(time.time() - t0, 1), "files": {"train.jsonl": sha_tr, "val.jsonl": sha_va},
        "counts": {"train_pairs": len(train_pairs), "val_pairs": len(val_pairs), "train_anchors": len(train_anchors_r), "val_anchors": len(val_anchors_r),
                   "train_per_family": dict(collections.Counter(r["family"] for r in train_pairs)),
                   "val_per_family": dict(collections.Counter(r["family"] for r in val_pairs)),
                   "anchors_train": dict(collections.Counter(r["anchor_type"] for r in train_anchors_r)),
                   "anchors_val": dict(collections.Counter(r["anchor_type"] for r in val_anchors_r))},
        "lineages": {"train": sorted(tr_lin), "val": sorted(va_lin)},
        "limits": {"max_seq": MAX_SEQ, "max_witness_tokens": MAX_WITNESS_TOKENS, "max_transitions": MAX_TRANSITIONS},
        "max_seq_seen": max(lens), "mean_seq_pairs": sum(lens) / len(lens),
        "max_witness_tokens_seen": max(m["witness_tokens"] for r in train_pairs + val_pairs for m in r["members"]),
        "firewall": {**fw.summary(), **fw_meta, "audit_train": a_tr, "audit_val": a_va, "collisions": 0},
        "reject_stats": dict(stats), "tokenizer": {"repo": PINNED_REPO, "rev": PINNED_REV, "reasoning_effort": REASONING_EFFORT},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    log(f"DONE in {manifest['wall_s']}s: {manifest['counts']}")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / "counterfactual_lora" / "dataset")
    ap.add_argument("--pairs-per-family", type=int, default=400)
    ap.add_argument("--val-pairs-per-family", type=int, default=40)
    ap.add_argument("--anchor-scale", type=float, default=1.0, help="scale all anchor counts (1.0 => 2000 train + 200 val)")
    ap.add_argument("--model-dir", type=Path, default=None, help="dir with tiktoken.model/tokenizer_config.json/encoding_qwen4.py (auto-fetched, pinned rev)")
    ap.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 4)))
    ap.add_argument("--allow-missing-holdout", action="store_true",
                    help="proceed WITHOUT qwen4_holdout_v1.json (firewall only vs release+fast); recorded in the manifest")
    args = ap.parse_args()
    sc = lambda d: {k: max(1, int(round(v * args.anchor_scale))) for k, v in d.items()}  # noqa: E731
    generate(args.out_dir, args.pairs_per_family, args.val_pairs_per_family, sc(TRAIN_ANCHORS), sc(VAL_ANCHORS), args.model_dir, args.workers,
             args.allow_missing_holdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
