#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Freeze, run and compare a public holdout. Disjointness is relative to the
listed files, not a claim about unseen training data or semantic near-duplicates.
Build before scoring and publish the manifest independently to timestamp it.
Builds use the datasets-server API plus the original tokenizer for token-only
exclusions (set BLIND_AUDIT_TOKENIZER if it is not in the local hub cache).
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

from bench_adapter_ab_public import SUPPORTED_IFEVAL, grade_ifeval

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "artifacts/blind_uncontaminated_380.json"
MANIFEST = ROOT / "artifacts/BLIND_UNCONTAMINATED_380.sha256"
SEED = 2026121799
COUNTS = dict(mbpp60=60, bbh60=60, gpqa70=70, mmlu70=70, ifeval60=60, math60=60)
BBH = ("boolean_expressions", "date_understanding", "logical_deduction_five_objects",
       "navigate", "tracking_shuffled_objects_five_objects", "web_of_lies")
MMLU = tuple(sorted("biology business chemistry economics engineering health history law math other "
                    "philosophy physics psychology".split() + ["computer science"]))
BANNED = (
    "evals/phase2_release_240.json", "evals/dev_hard_200.json", "evals/public_unseen_v3.json",
    "artifacts/public_adapter_ab_180.json", "artifacts/public_bfcl_v3_120.json",
    "artifacts/public_humaneval_plus_164.json", "artifacts/smooth_public_600.json",
    "artifacts/dflash_distill/prompts_r2_650.jsonl", "artifacts/dflash_distill/prompts_v5_prose_260.jsonl",
    "artifacts/shorter_think_v3/replay_tasks_160.json",
)
PROTOCOL = {
    "selection": "ascending SHA-256 of seed:suite:id within each eligible stratum",
    "slices": {"gpqa35": ["gpqa70", 35], "math15": ["math60", 15]},
    "plurality": "nonempty canonical answers from stop lanes; lexical maximum breaks ties",
    "deepconf": "top ceil(valid/2) sorted by conf_min_win64 then ascending lane index; "
                "vote weighted by nonnegative conf_min_win64; lexical maximum breaks vote ties; "
                "unavailable if any valid lane lacks finite confidence",
    "comparison": "paired on task ID; bootstrap 2000, seed 42, interpolated 2.5/97.5 percentiles; "
                  "exact two-sided McNemar",
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def text_sha(text):
    return sha(" ".join(unicodedata.normalize("NFC", text).split()).encode("utf-8"))


def math_id(uid):
    return "dev_math500_" + re.sub(r"[^a-zA-Z0-9_]+", "_", uid).strip("_").lower()


def id_keys(value):
    key = str(value)
    yield key
    if re.fullmatch(r"(?:v5_mmlu|mmlu_pro|mmlu)_\d+", key):
        yield "mmlu_pro_" + key.rsplit("_", 1)[1]
    if re.fullmatch(r"(?:v5_)?ifeval_\d+", key):
        yield key.removeprefix("v5_")
    if re.fullmatch(r"(?:train|test)/[^/]+/\d+\.json", key):
        yield math_id(key)


def prompt_hashes(text):
    """Hash the full prompt and recover raw stems behind known wrappers."""
    yield text_sha(text)
    head, sep, body = text.strip().partition("\n\n")
    if sep and (head.startswith("Solve the following math problem.") or
                head.startswith("Answer the following multiple-choice")):
        yield text_sha(body)
        yield text_sha(body.split("\n\nA) ", 1)[0])
    if "\n\nA. " in text and "Solve carefully and end with `Final Answer: X`" in text:
        yield text_sha(text.split("\n\nA. ", 1)[0])


@lru_cache(maxsize=1)
def audit_tokenizer():
    """Token-only exclusions require the original vocabulary, never a guess."""
    from tokenizers import Tokenizer

    local = os.environ.get("BLIND_AUDIT_TOKENIZER")
    if local:
        path = Path(local)
    else:
        hub = Path(os.environ.get("HF_HUB_CACHE", Path(os.environ.get(
            "HF_HOME", Path.home() / ".cache/huggingface")) / "hub"))
        model = hub / "models--Qwen--Qwen4-35B-A3B"
        path = next(iter(sorted(model.glob("snapshots/*/tokenizer-compat/tokenizer.json")) +
                         sorted(model.glob("snapshots/*/tokenizer.json"))), None)
    if path is None or not path.is_file():
        raise ValueError("Set BLIND_AUDIT_TOKENIZER to the original Qwen tokenizer.json to audit token-only prompts")
    return Tokenizer.from_file(str(path))


def collect_banned(root=ROOT, paths=BANNED):
    """Return ONLY exclusion keys/hashes and filenames. Never log source text."""
    ids, hashes, present = set(), set(), []

    def collect(obj):
        if isinstance(obj, list):
            for item in obj:
                collect(item)
        elif isinstance(obj, dict):
            for key, value in obj.items():
                if key in {"id", "source_id", "task_id", "question_id", "unique_id", "key"} and isinstance(value, (str, int)):
                    ids.update(id_keys(value))
                    if key in {"question_id", "key"}:
                        ids.add(f"{'mmlu_pro' if key == 'question_id' else 'ifeval'}_{value}")
                elif key in {"prompt", "problem", "question", "input", "source_text", "prompt_text", "content"} and isinstance(value, str):
                    hashes.update(prompt_hashes(value))
                elif key == "prompt_ids":
                    tokenizer = audit_tokenizer()
                    if any(tokenizer.id_to_token(i) is None for i in value):
                        raise ValueError("Unknown token ID in exclusion corpus")
                    rendered = tokenizer.decode(value, skip_special_tokens=False)
                    users = re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", rendered, re.S)
                    if not users or "<|im_start|>assistant\n" not in rendered:
                        raise ValueError("Cannot decode token-only exclusion prompt with the audit tokenizer")
                    for text in [*users, "\n".join(users)]:
                        hashes.update(prompt_hashes(text))
                elif isinstance(value, (dict, list)):
                    collect(value)
            users = [m["content"] for m in obj.get("messages", []) if m.get("role") == "user"
                     and isinstance(m.get("content"), str)]
            if users:
                hashes.update(prompt_hashes("\n".join(users)))

    for name in paths:
        path = root / name
        if path.is_file():
            present.append(name)
            try:
                with path.open(encoding="utf-8") as f:
                    if path.suffix == ".jsonl":
                        for line in f:
                            if line.strip():
                                collect(json.loads(line))
                    else:
                        collect(json.load(f))
            except (ValueError, KeyError, TypeError) as exc:
                # Suppress exception context that could contain prior prompt text.
                raise ValueError(f"Cannot audit {name}: {type(exc).__name__}") from None
    return ids, hashes, present


def task_keys(task):
    ids = {key for field in ("id", "unique_id", "task_id", "source_id") if field in task
           for key in id_keys(task[field])}
    hashes = {h for field in ("prompt", "source_text", "problem") if field in task
              for h in prompt_hashes(task[field])}
    return ids, hashes


def overlap(tasks, ids, hashes):
    return sum(bool((keys & ids) or (texts & hashes)) for keys, texts in map(task_keys, tasks))


def request_json(url, payload=None, headers=None, timeout=360):
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def fetch_page(dataset, config, split, offset, length, category=None):
    params = dict(dataset=dataset, config=config, split=split, offset=offset, length=length)
    if category is not None:
        params["where"] = f"\"category\"='{category}'"
    endpoint = "rows" if category is None else "filter"
    url = f"https://datasets-server.huggingface.co/{endpoint}?" + urllib.parse.urlencode(params)
    for attempt in range(6):
        try:
            return request_json(url, timeout=55)
        except (OSError, ValueError) as exc:
            http_error = isinstance(exc, urllib.error.HTTPError)
            if attempt == 5 or (http_error and exc.code < 500 and exc.code != 429):
                raise RuntimeError(f"Cannot fetch {dataset}/{config}/{split} at offset {offset}: {exc}") from exc
            retry = exc.headers.get("Retry-After", "") if http_error else ""
            delay = 2**attempt * (10 if http_error and exc.code == 429 else 1)
            if http_error:
                exc.close()
            time.sleep(max(delay, int(retry)) if retry.isdecimal() else delay)


def fetch_rows(dataset, config="default", split="test", total=None):
    if total is None:
        total = fetch_page(dataset, config, split, 0, 1)["num_rows_total"]

    def page(offset, length, allow_cot=True):
        result = fetch_page(dataset, config, split, offset, length)
        rows = result["rows"]
        if result["num_rows_total"] != total or [r["row_idx"] for r in rows] != list(range(offset, offset + length)):
            raise ValueError(f"Unexpected source row count/order for {dataset}/{config} at {offset}")
        bad = [r for r in rows if set(r.get("truncated_cells", [])) - ({"cot_content"} if allow_cot and dataset == "TIGER-Lab/MMLU-Pro" else set())]
        if bad:
            if length == 1:
                raise ValueError(f"Truncated source row for {dataset}/{config} at {offset}")
            return [r["row"] if r not in bad else page(r["row_idx"], 1)[0] for r in rows]
        return [r["row"] for r in rows]

    with ThreadPoolExecutor(max_workers=6) as pool:
        return [r for batch in pool.map(lambda o: page(o, min(100, total - o)), range(0, total, 100)) for r in batch]


def mmlu_pools():
    """Two deterministic 40-row windows per category; check all stratum sizes."""
    dataset = "TIGER-Lab/MMLU-Pro"

    def stratum(category):
        def page(offset, length):
            return fetch_page(dataset, "default", "test", offset, length, category)

        total = page(0, 1)["num_rows_total"]
        rng = random.Random(f"{SEED}:{category}")
        half, size = total // 2, 40
        offsets = (rng.randrange(half - size + 1), rng.randrange(half, total - size + 1))
        result = []
        for offset in offsets:
            data = page(offset, size)
            if data["num_rows_total"] != total or len(data["rows"]) != size or any(
                row["row"]["category"] != category or set(row.get("truncated_cells", ())) - {"cot_content"}
                for row in data["rows"]
            ):
                raise ValueError(f"Invalid MMLU-Pro stratum: {category}")
            result.extend(r["row"] for r in data["rows"])
        if len({r["question_id"] for r in result}) != 2 * size:
            raise ValueError(f"Duplicate MMLU-Pro source IDs in {category}")
        return total, result

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(stratum, MMLU))
    if sum(n for n, _ in results) != 12032:
        raise ValueError("MMLU-Pro stratum counts no longer sum to 12032")
    return {c: rows for c, (_, rows) in zip(MMLU, results)}


def make_task(suite, category, tid, prompt, source_text, **fields):
    return dict(id=tid, suite=suite, category=category, prompt=prompt, source_text=source_text,
                max_tokens=4096 if suite in {"gpqa70", "mmlu70", "math60"} else 2048, **fields)


def mbpp_task(row):
    text = row["prompt"]
    samples = "\n".join(row["test_list"][:3])
    prompt = f"{text}\n\nSample assertions:\n```python\n{samples}\n```\n\nImplement the function in a single Python code block."
    return make_task("mbpp60", "python", f"mbpp_{row['task_id']}", prompt, text,
                     task_id=row["task_id"], canonical_code=row["code"], test=row["test"],
                     test_imports=row["test_imports"])


def bbh_task(category, i, row):
    text, target = row["input"], row["target"]
    if target in ("True", "False"):
        fmt = "True or False"
    elif target in ("Yes", "No"):
        fmt = "Yes or No"
    elif re.fullmatch(r"\([A-E]\)", target):
        fmt = "a parenthesized option letter (A) through (E)"
    elif category == "date_understanding" and target == "(F)":
        return None  # The registered option target alphabet is A–E.
    else:
        raise ValueError(f"Unexpected BBH target format in {category}")
    prompt = f"{text}\n\nSolve step by step and end with `Final Answer: <answer>`, using {fmt} for <answer>."
    return make_task("bbh60", category, f"bbh_{category}_{i:03d}", prompt, text, answer=target)


def gpqa_task(i, row):
    text = row["question"].strip()
    prompt = ("Answer the following multiple-choice science question. "
              "End your response with `Final Answer: X` where X is a single capital letter (A, B, C, or D).\n\n" + text)
    return make_task("gpqa70", "science", f"gpqa_{i:03d}", prompt, text, answer=row["answer"].strip().upper())


def mmlu_task(row):
    text = row["question"].strip()
    letters = "ABCDEFGHIJ"[:len(row["options"])]
    options = "\n".join(f"{letter}) {option}" for letter, option in zip(letters, row["options"]))
    prompt = ("Answer the following multiple-choice question. "
              f"End your response with `Final Answer: X` where X is a single capital letter (A-{letters[-1]}).\n\n"
              f"{text}\n\n{options}")
    return make_task("mmlu70", row["category"], f"mmlu_pro_{row['question_id']}", prompt, text,
                     answer=row["answer"].strip().upper())


def ifeval_task(row):
    return make_task("ifeval60", "instruction_following", f"ifeval_{row['key']}", row["prompt"], row["prompt"],
                     instruction_id_list=row["instruction_id_list"], kwargs=row["kwargs"])


def math_task(row):
    text, uid = row["problem"], row["unique_id"]
    prompt = "Solve the following math problem. Put your final answer inside \\boxed{}.\n\n" + text
    return make_task("math60", row["subject"], math_id(uid).replace("dev_", "blind_", 1), prompt, text,
                     problem=text, unique_id=uid, level=int(row["level"]), answer=row["answer"])


def build():
    ids, hashes, present = collect_banned()
    used_ids, used_hashes = set(ids), set(hashes)
    tasks = []

    def take(pool, n, label):
        selected = 0
        for task in sorted(filter(None, pool), key=lambda t: sha(f"{SEED}:{t['suite']}:{t['id']}".encode())):
            keys, texts = task_keys(task)
            if keys & used_ids or texts & used_hashes:
                continue
            tasks.append(task)
            used_ids.update(keys)
            used_hashes.update(texts)
            selected += 1
            if selected == n:
                return
        raise ValueError(f"Not enough disjoint tasks for {label}: {selected}/{n}")

    print("Fetching MBPP+, BBH, GPQA-Diamond, MMLU-Pro, IFEval and MATH-500", flush=True)
    take(map(mbpp_task, fetch_rows("evalplus/mbppplus", total=378)), 60, "MBPP+")
    for category in BBH:
        take((bbh_task(category, i, r) for i, r in enumerate(fetch_rows("lukaemon/bbh", config=category))), 10, category)
    gpqa = [gpqa_task(i, r) for i, r in enumerate(fetch_rows("fingertap/GPQA-Diamond", total=198))]
    gpqa_eligible = len(gpqa) - overlap(gpqa, ids, hashes)
    take(gpqa, 70, "GPQA-Diamond")
    for category, rows in mmlu_pools().items():
        take(map(mmlu_task, rows), 5, category)
    take((ifeval_task(r) for r in fetch_rows("google/IFEval", split="train", total=541)
          if r["instruction_id_list"] and set(r["instruction_id_list"]) <= SUPPORTED_IFEVAL
          and len(r["instruction_id_list"]) == len(r["kwargs"])), 60, "IFEval")
    math_rows = fetch_rows("HuggingFaceH4/MATH-500", total=500)
    for level in (5, 4):
        take((math_task(r) for r in math_rows if int(r["level"]) == level), 30, f"MATH-500 level {level}")

    data = dict(seed=SEED, n=len(tasks), counts=COUNTS, protocol=PROTOCOL, tasks=tasks,
                audit=dict(files=present, ids=len(ids), text_hashes=len(hashes),
                           overlap=overlap(tasks, ids, hashes), gpqa_eligible=gpqa_eligible))
    validate(data)
    raw = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    digest = sha(raw)
    DATASET.write_bytes(raw)  # Generated artifacts are ignored, not source files.
    MANIFEST.write_text(f"{digest}  {DATASET.name}\n", encoding="ascii")
    print(f"{len(tasks)} tasks; {len(present)}/{len(BANNED)} exclusion files; 0 overlap (0.00%); GPQA eligible: {gpqa_eligible}")
    print(f"SHA-256: {digest}")
    return digest


def validate(data):
    tasks = data["tasks"]
    if (data["seed"] != SEED or data["n"] != len(tasks) or data["protocol"] != PROTOCOL
            or data["audit"]["overlap"] != 0 or Counter(t["suite"] for t in tasks) != COUNTS
            or data["counts"] != COUNTS):
        raise ValueError("Invalid frozen dataset counts, audit or protocol")
    seen_ids, seen_hashes = set(), set()
    for ids, hashes in map(task_keys, tasks):
        if ids & seen_ids or hashes & seen_hashes:
            raise ValueError("Duplicate frozen task ID or prompt")
        seen_ids.update(ids)
        seen_hashes.update(hashes)
    for suite, field, counts in (("bbh60", "category", dict.fromkeys(BBH, 10)),
                                  ("mmlu70", "category", dict.fromkeys(MMLU, 5)),
                                  ("math60", "level", {4: 30, 5: 30})):
        if Counter(t[field] for t in tasks if t["suite"] == suite) != counts:
            raise ValueError(f"Invalid strata for {suite}")


def load_frozen():
    raw = DATASET.read_bytes()
    digest = sha(raw)
    if MANIFEST.read_text(encoding="ascii").split() != [digest, DATASET.name]:
        raise ValueError("Frozen dataset does not match its SHA-256 manifest")
    data = json.loads(raw)
    validate(data)
    return data, digest


ASCII_WS = " \t\n\r\v\f"
ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
LETTERS = "ABCDEFGHIJ"


def extract_boxed_canonical(text):
    """Port of extract_last_boxed in src/batch_quorum.h (C locale)."""
    needle = r"\boxed{"
    start = text.rfind(needle)
    if start == -1:
        return ""
    start += len(needle)
    depth = 1
    for end in range(start, len(text)):
        depth += (text[end] == "{") - (text[end] == "}")
        if depth == 0:
            break
    else:
        return ""
    out = text[start:end].strip(ASCII_WS)
    for prefix in (r"\text{", r"\mathrm{", r"\textbf{"):
        if len(out) > len(prefix) + 1 and out.startswith(prefix) and out.endswith("}"):
            out = out[len(prefix):-1].strip(ASCII_WS)
    out = out.strip("$").strip(ASCII_WS)
    if out.startswith("0") and re.fullmatch(r"[0-9]+", out):
        out = out.lstrip("0") or "0"
    return out


def extract_mcq_canonical(text):
    """Port of extract_mcq_letter in src/batch_quorum.h (C locale)."""
    boxed = extract_boxed_canonical(text)
    if len(boxed) == 1 and boxed in LETTERS:
        return boxed
    if len(boxed) == 3 and boxed[0] == "(" and boxed[1] in LETTERS and boxed[2] == ")":
        return boxed[1]
    if len(boxed) >= 2 and boxed[0] in LETTERS and boxed[1] in ".):":
        return boxed[0]
    lower = text.translate(ASCII_LOWER)
    for cue in ("final answer is", "the correct answer is", "correct answer is", "answer is",
                "final answer:", "the answer:", "answer:"):
        pos = lower.rfind(cue)
        if pos < 0:
            continue
        i = pos + len(cue)
        for _ in range(24):
            if i >= len(text):
                break
            if lower.startswith(("option", "choice"), i):
                i += 6
            elif text[i] in " \t:*([$\"'`":
                i += 1
            else:
                break
        if i < len(text) and text[i] in LETTERS:
            if i + 1 == len(text) or not (text[i + 1].isascii() and text[i + 1].isalnum()):
                return text[i]
    tail = text.strip(ASCII_WS).rsplit("\n", 1)[-1].strip(ASCII_WS)
    tail = tail.lstrip("*`($").rstrip("*`).$")
    return tail if len(tail) == 1 and tail in LETTERS else ""


def extract_bbh(text):
    tail = text.rstrip().rsplit("\n", 1)[-1].strip()
    m = re.fullmatch(
        r"(?:\*\*)?Final Answer(?:\*\*)?\s*:\s*(?:\*\*|`|\\boxed\{)?\s*"
        r"(True|False|Yes|No|\([A-E]\)|[A-E])\s*(?:\*\*|`|\})?",
        tail,
        re.ASCII | re.I,
    )
    if not m:
        return ""
    value = m[1].strip("()").upper()
    return value if len(value) == 1 else value.capitalize()


def extract_python(text):
    fences = re.findall(r"```([^\r\n`]*)\r?\n(.*?)```", text, re.S)
    py_blocks = [body.rstrip() for lang, body in fences if lang.strip().lower() in {"python", "py", ""}]
    if not py_blocks:
        return ""
    # Prefer the last block that defines a function (ignores trailing usage/test example blocks).
    def_blocks = [b for b in py_blocks if re.search(r"^\s*def\s+\w+\s*\(", b, re.M)]
    if def_blocks:
        return def_blocks[-1]
    return py_blocks[-1]


def sandbox_command(script):
    """Deny network, subprocesses and file writes; allow the Python runtime and script.

    Fail closed on hosts without the macOS sandbox. The candidate and its tests
    share a Python namespace, so this is not a tamper-proof test oracle.
    """
    sandbox = shutil.which("sandbox-exec")
    if sys.platform != "darwin" or not sandbox:
        raise RuntimeError("MBPP+ grading requires macOS sandbox-exec")
    literal = lambda path: "(literal " + json.dumps(str(path), ensure_ascii=False) + ")"
    subpath = lambda path: "(subpath " + json.dumps(str(path), ensure_ascii=False) + ")"
    exe = Path(sys.executable)
    libraries = {Path(p).resolve() for p in (sys.prefix, sys.base_prefix, "/usr/lib", "/System/Library")}
    read_paths = " ".join([literal(script), literal("/dev/null"), literal("/dev/urandom"),
                           *(subpath(p) for p in sorted(libraries))])
    profile = (f"(version 1) (deny default) (allow sysctl-read) (allow file-read-metadata) "
               f"(allow file-read-data (literal \"/\")) (allow file-read* {read_paths}) "
               f"(allow process-exec {literal(exe)} {literal(exe.resolve())})")
    boot = ("import runpy, sys\ntry:\n    runpy.run_path(sys.argv[1], run_name='__main__')\n"
            "except BaseException:\n    sys.exit(1)\nsys.exit(73)\n")
    return [sandbox, "-p", profile, str(exe), "-I", "-B", "-c", boot, str(script)]


def grade_mbpp(task, code):
    if not code:
        return False, "no_single_python_block"
    with tempfile.TemporaryDirectory(prefix="blind-mbpp-") as temp:
        directory = Path(temp).resolve()
        script = directory / "candidate.py"
        source = "\n\n".join(("\n".join(task["test_imports"]), code, task["test"]))
        try:
            script.write_text(source, encoding="utf-8")
        except UnicodeEncodeError:
            return False, "invalid_unicode"
        try:
            proc = subprocess.run(sandbox_command(script), cwd=directory,
                                  env={"PATH": os.defpath, "TMPDIR": str(directory), "OPENBLAS_NUM_THREADS": "1"},
                                  stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  timeout=15, check=False)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if proc.returncode == 73:
            return True, "ok"
        return False, f"mbpp_exit:{proc.returncode}"


def normalize_math(value):
    text = value.strip().strip("$").strip()
    wrapper = re.fullmatch(r"\\(?:text|mathrm|textbf)\{([^{}]+)\}", text)
    if wrapper:
        text = wrapper[1]
    text = text.replace("−", "-").replace("\\left", "").replace("\\right", "")
    text = re.sub(r"\\(?:dfrac|tfrac)", lambda _: r"\frac", text)
    text = re.sub(r"(?<!\\)\\[,;! ]", "", text)
    return re.sub(r"\s+", "", text)


# Small allowlisted LaTeX grammar, not eval() or unrestricted SymPy parsing.
MATH_TOKEN = re.compile(r"\\[A-Za-z]+|(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)|[A-Za-z{}()+\-*/^]")


def scalar_math(text):
    import sympy as sp

    tokens = MATH_TOKEN.findall(text)
    if len(tokens) > 80 or "".join(tokens) != text or not tokens:
        raise ValueError("unsupported math tokens")
    tokens.reverse()

    def argument():
        if tokens and re.fullmatch(r"[0-9]{2,}", tokens[-1]):
            digits = tokens.pop()
            tokens.extend(reversed(digits))
        return atom()

    def atom():
        token = tokens.pop()
        if token in "{(":
            value = expression()
            if tokens.pop() != {"{": "}", "(": ")"}[token]:
                raise ValueError("unbalanced math expression")
            return value
        if token == r"\frac":
            return argument() / argument()
        if token == r"\sqrt":
            return sp.sqrt(argument())
        if token == r"\pi":
            return sp.pi
        if token == r"\infty":
            return sp.oo
        if token == "i":
            return sp.I
        if token.isascii() and len(token) == 1 and token.isalpha():
            return sp.Symbol(token)
        if len(token) <= 35 and re.fullmatch(r"[0-9.]+", token):
            return sp.Rational(token)
        raise ValueError("unsupported math atom")

    def power():
        if tokens and tokens[-1] in "+-":
            sign = tokens.pop()
            return (-1 if sign == "-" else 1) * power()
        value = atom()
        if tokens and tokens[-1] == "^":
            tokens.pop()
            exp = atom()
            if not exp.is_Rational or abs(exp) > 32 or exp.q > 32:
                raise ValueError("unsupported exponent")
            return sp.Pow(value, exp, evaluate=False)
        return value

    def term():
        value = power()
        while tokens and tokens[-1] not in {"+", "-", ")", "}"}:
            op = tokens.pop() if tokens[-1] in {"*", "/", r"\cdot", r"\times"} else "*"
            rhs = power()
            value = value / rhs if op == "/" else value * rhs
        return value

    def expression():
        value = term()
        while tokens and tokens[-1] in {"+", "-"}:
            sign = tokens.pop()
            rhs = term()
            value = value - rhs if sign == "-" else value + rhs
        return value

    value = expression()
    if tokens:
        raise ValueError("unconsumed math tokens")
    return value


def math_form(text):
    """Preserve interval brackets, tuple order, degree units and matrix shape."""
    import sympy as sp

    def split_top(value, sep):
        fields, start, depth = [], 0, 0
        for m in re.finditer(r"[(){}\[\]]|" + re.escape(sep), value):
            tok = m[0]
            if tok == sep and depth == 0:
                fields.append(value[start:m.start()])
                start = m.end()
            elif tok in ("(", "{", "["):
                depth += 1
            elif tok in (")", "}", "]"):
                depth -= 1
        return fields + [value[start:]]

    matrix = re.fullmatch(r"\\begin\{([pbvBV]?matrix)\}(.*?)\\end\{\1\}", text)
    if matrix:
        return "matrix", tuple(tuple(math_form(cell) for cell in row.split("&"))
                               for row in matrix[2].split(r"\\"))
    parts = split_top(text, r"\cup")
    if len(parts) > 1:
        return "union", tuple(math_form(p) for p in parts)
    if text[:1] in ("[", "(") and text[-1:] in ("]", ")"):
        parts = split_top(text[1:-1], ",")
        if len(parts) > 1:
            return text[0] + text[-1], tuple(math_form(p) for p in parts)
    for marker in (r"^{\circ}", r"^\circ", "°", r"\%", "%"):
        if text.endswith(marker):
            kind = "%" if marker.endswith("%") else "degree"
            return kind, (math_form(text[:-len(marker)]),)
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+", text):
        text = text.replace(",", "")
    mixed = re.fullmatch(r"(-?\d+)\\frac\{(\d+)\}\{(\d+)\}", text)
    if mixed:
        whole = int(mixed[1])
        return sp.Integer(whole) + (-1 if mixed[1].startswith("-") else 1) * sp.Rational(mixed[2], mixed[3])
    parts = split_top(text, "=")
    if len(parts) == 2:
        return "equation", (scalar_math(parts[0]) - scalar_math(parts[1]),)
    return scalar_math(text)


def math_equivalent(got, expected):
    """The older runner grades AIME integers only; generalize without its tail fallback."""
    import sympy as sp

    word_answer = bool(re.fullmatch(r"\\(?:text|mathrm|textbf)\{[A-Za-z ]+\}", expected.strip()))
    got, expected = map(normalize_math, (got, expected))
    if not got or not expected:
        return False
    if got == expected:
        return True
    if word_answer or max(len(got), len(expected)) > 240:
        return False

    def equivalent(a, b):
        if isinstance(a, tuple) or isinstance(b, tuple):
            if not isinstance(a, tuple) or not isinstance(b, tuple) or a[0] != b[0] or len(a[1]) != len(b[1]):
                return False
            if a[0] == "equation" and b[1][0] != 0:
                ratio = sp.cancel(a[1][0] / b[1][0])
                return not ratio.free_symbols and ratio.is_finite is True and ratio.is_zero is False
            if a[0] == "matrix":
                return all(len(x) == len(y) and all(equivalent(i, j) for i, j in zip(x, y))
                           for x, y in zip(a[1], b[1]))
            if a[0] == "union":
                def match(xs, ys):
                    return not xs or any(equivalent(xs[0], y) and match(xs[1:], ys[:i] + ys[i+1:])
                                         for i, y in enumerate(ys))
                return len(a[1]) <= 6 and match(a[1], b[1])
            return all(equivalent(x, y) for x, y in zip(a[1], b[1]))
        if a == b:
            return a not in {sp.nan, sp.zoo}
        diff = sp.simplify(a - b)
        if diff == 0:
            return True
        if not (a.free_symbols or b.free_symbols) and a.is_real is True and b.is_real is True:
            x, y = float(a), float(b)
            return math.isfinite(x) and math.isfinite(y) and math.isclose(x, y, abs_tol=1e-9, rel_tol=1e-9)
        return False

    try:
        return equivalent(math_form(got), math_form(expected))
    except (ValueError, IndexError, TypeError, ArithmeticError, RecursionError, NotImplementedError):
        return False


def grade_answer(task, answer):
    suite = task["suite"]
    if suite == "mbpp60":
        return grade_mbpp(task, answer)
    if not answer:
        return False, "no_answer_extracted"
    if suite == "ifeval60":
        return grade_ifeval(answer, task["instruction_id_list"], task["kwargs"])
    if suite == "math60":
        hit = math_equivalent(answer, task["answer"])
    elif suite == "bbh60":
        target = task["answer"].strip("()")
        hit = answer == target
    else:
        hit = answer == task["answer"]
    return hit, "ok" if hit else "wrong_answer"


def grade_task(task, content, finish_reason="stop"):
    if finish_reason != "stop":
        return "", False, f"non_stop_finish:{finish_reason}"
    if "</think>" in content:
        content = content.rsplit("</think>", 1)[1]
    if "<think>" in content:
        return "", False, "unclosed_think"
    suite = task["suite"]
    extract = {"mbpp60": extract_python, "bbh60": extract_bbh, "gpqa70": extract_mcq_canonical,
               "mmlu70": extract_mcq_canonical, "math60": extract_boxed_canonical, "ifeval60": str.strip}[suite]
    answer = extract(content)
    try:
        answer.encode("utf-8")  # JSON strings can contain unpaired escaped surrogates.
    except UnicodeEncodeError:
        return "", False, "invalid_unicode"
    hit, reason = grade_answer(task, answer)
    return answer, hit, reason


# Legacy wire header recognized by this server for disabling both lookup and store.
CACHE_HEADER = "X-" + bytes.fromhex("6f4d4c58").decode("ascii") + "-Cache-Store"


def select_tasks(tasks, selection):
    names = {name.strip() for name in selection.split(",")}
    subsets = PROTOCOL["slices"]
    if names - (set(COUNTS) | set(subsets) | {"all"}):
        raise ValueError(f"Unknown slice: {selection}")
    limits = {suite: count for name, (suite, count) in subsets.items() if name in names}
    seen = Counter()
    for task in tasks:
        suite = task["suite"]
        seen[suite] += 1
        if "all" in names or suite in names or seen[suite] <= limits.get(suite, 0):
            yield task


def votes(lanes):
    valid = [lane for lane in lanes if lane["finish_reason"] == "stop" and lane["answer"]]
    counts = Counter(lane["answer"] for lane in valid)
    majority = max(counts, key=lambda a: (counts[a], a), default="")
    ranked = []
    for lane in valid:
        score = lane["confidence"].get("conf_min_win64")
        if not isinstance(score, (int, float)) or isinstance(score, bool) or not math.isfinite(score):
            return majority, None
        ranked.append((score, lane["index"], lane["answer"]))
    weighted = defaultdict(float)
    for score, _, answer in sorted(ranked, key=lambda v: (-v[0], v[1]))[:(len(valid) + 1) // 2]:
        weighted[answer] += max(0.0, score)
    top = max(weighted, key=lambda a: (weighted[a], a), default="")
    return majority, top


def score_response(task, response, n, wall_s):
    usage = response.get("usage") or {}
    choices = sorted(response["choices"], key=lambda choice: choice["index"])
    if [choice["index"] for choice in choices] != list(range(n)):
        raise ValueError("Server returned missing or duplicate choice indexes")
    lanes, reasons, results = [], [], {}
    for choice in choices:
        finish = choice.get("finish_reason")
        if not isinstance(finish, str) or not finish:
            raise ValueError("Server returned choice without a finish_reason")
        content = (choice.get("message") or {}).get("content") or ""
        answer, hit, reason = grade_task(task, content, finish)
        reasons.append(reason)
        results.setdefault(answer, hit)
        lanes.append(dict(index=choice["index"], finish_reason=finish, answer=answer,
                          confidence=choice.get("confidence") or {}, **{"pass": hit}))
    proposed = usage.get("mtp_drafts_proposed") or 0
    record = {"id": task["id"], "suite": task["suite"], "category": task["category"], "n": n,
              "pass": lanes[0]["pass"], "reason": reasons[0], "wall_s": wall_s,
              "ttft_s": usage.get("time_to_first_token"), "decode_tok_s": usage.get("generation_tokens_per_second"),
              "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
              "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
              "finish_reason": lanes[0]["finish_reason"],
              "mtp_accept": (usage.get("mtp_drafts_accepted") or 0) / proposed if proposed else None,
              "think_budget_forced": bool(usage.get("think_budget_forced", False)),
              "quorum_stopped": bool(usage.get("quorum_stopped", False)),
              "quorum_lanes_cancelled": usage.get("quorum_lanes_cancelled", 0)}
    if n > 1:
        maj, top = votes(lanes)
        maj_pass = bool(maj) and results[maj]
        record.update(maj_pass=maj_pass, pass1=lanes[0]["pass"], pass_any=any(l["pass"] for l in lanes),
                      dc_top50_pass=None if top is None else bool(top) and results[top],
                      maj_answer=maj, dc_top50_answer=top, lanes=lanes)
        record.update({"pass": maj_pass, "reason": "ok" if maj_pass else "plurality_wrong" if maj else "no_vote"})
    return record


def swap_used_mb(raw):
    m = re.search(r"\bused\s*=\s*(\d+(?:\.\d+)?)\s*([BKMGT])", raw or "", re.I)
    return float(m[1]) * 1024 ** ("BKMGT".index(m[2].upper()) - 2) if m else None


def snapshot(url):
    errors = {}
    try:
        health = request_json(url + "/health", timeout=10)
    except (OSError, ValueError) as exc:
        health = {}
        errors["health"] = str(exc)
    try:
        swap = subprocess.check_output(["sysctl", "vm.swapusage"], text=True, timeout=5,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        swap = None
        errors["swap"] = str(exc)
    return {"health": {k: health.get(k) for k in ("rss_mib", "phys_footprint_mib", "metal_allocated_mib")},
            "vm.swapusage": swap, "swap_used_mb": swap_used_mb(swap), "errors": errors}


def read_log(path, repair=False):
    rows, events = {}, []
    with path.open("r+b" if repair else "rb") as f:
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except (ValueError, UnicodeError) as exc:
                if repair and not line.endswith(b"\n"):
                    f.truncate(offset)
                    print(f"Discarded incomplete final record in {path}", file=sys.stderr)
                    break
                raise ValueError(f"Invalid JSONL at byte {offset} in {path}") from exc
            if "event" in record:
                events.append(record)
            else:
                tid = record["id"]
                if tid in rows:
                    raise ValueError(f"Duplicate task ID in {path}: {tid}")
                rows[tid] = record
            if repair and not line.endswith(b"\n"):
                f.write(b"\n")
                break
    return rows, events


def run(args):
    data, digest = load_frozen()
    tasks = list(select_tasks(data["tasks"], args.slice))
    url = args.url.rstrip("/")
    settings = {"model": "qwen4-35b-a3b-turbo", "n": args.n, "temperature": args.temperature,
                "seed": args.seed, "think_budget_reserve": args.think_budget_reserve,
                "think_loop_min_tokens": args.think_loop_min, "think_loop_repeat_12gram": args.think_loop_rep,
                "think_loop_window": None if args.think_loop_window < 0 else args.think_loop_window,
                "think_loop_min_span": args.think_loop_min_span,
                "quorum_mode": args.quorum_mode, "stream": False}
    config = dict(dataset_sha256=digest, settings=settings, url=url, no_cache=args.no_cache)
    done, events = read_log(args.out, repair=True) if args.out.exists() else ({}, [])
    configs = [e["config"] for e in events if e["event"] == "config"]
    if (configs and configs != [config]) or (done and not configs):
        raise ValueError("Resume log was created with different settings, or lacks a run config")
    pending = [task for task in tasks if task["id"] not in done]
    if not pending:
        print(f"All {len(tasks)} selected tasks already recorded in {args.out}")
        return
    if any(t["suite"] == "mbpp60" for t in pending):
        import numpy
        sandbox_command(Path(os.devnull))  # Verify sandbox availability before contacting the endpoint.
        print(f"MBPP+ interpreter: {sys.executable} (numpy {numpy.__version__})", flush=True)
    headers = {"Content-Type": "application/json"}
    if args.no_cache:
        headers[CACHE_HEADER] = "off"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as f:
        def append(record):
            f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()

        if not configs:
            append(dict(event="config", config=config))
        session = sum(e["event"] == "start" for e in events) + 1
        before = snapshot(url)
        append(dict(event="start", session=session, slice=args.slice, before=before))
        completed = 0
        try:
            for task in pending:
                payload = {k: v for k, v in settings.items() if v is not None and v != ""}
                payload.update(max_tokens=task["max_tokens"], messages=[dict(role="user", content=task["prompt"])])
                start = time.monotonic()
                response = request_json(url + "/v1/chat/completions", payload, headers)
                scored = score_response(task, response, args.n, time.monotonic() - start)
                append(dict(scored, session=session))
                completed += 1
                print(f"[{completed}/{len(pending)}] {scored['id']}: {scored['reason']} ({scored['wall_s']:.2f}s)", flush=True)
        finally:
            after = snapshot(url)
            x, y = before["swap_used_mb"], after["swap_used_mb"]
            delta = y - x if x is not None and y is not None else None
            append(dict(event="summary", session=session, completed=completed, before=before, after=after,
                        swap_delta_mb=delta))
            print(f"swap_delta_mb: {delta}", flush=True)


def mcnemar_exact(wins, losses):
    total = wins + losses
    return min(1.0, (2 * sum(math.comb(total, i) for i in range(min(wins, losses) + 1))) / (1 << total))


def bootstrap_ci(diffs):
    """Paired bootstrap of correctness differences, returned in percentage points."""
    rng = random.Random(42)
    n = len(diffs)
    if not n:
        raise ValueError("Cannot bootstrap an empty pairing")
    draws = sorted(100 * sum(rng.choices(diffs, k=n)) / n for _ in range(2000))

    def percentile(p):
        i = p * (len(draws) - 1)
        lo, hi = math.floor(i), math.ceil(i)
        return draws[lo] + (draws[hi] - draws[lo]) * (i - lo)

    return percentile(0.025), percentile(0.975)


def arm_statistics(rows):
    rates = [r["decode_tok_s"] for r in rows if (r.get("decode_tok_s") or 0) > 0]
    # Use token-weighted harmonic rate: infer decode duration from the server rate.
    work = [(r["completion_tokens"], r["decode_tok_s"]) for r in rows
            if (r.get("completion_tokens") or 0) > 0 and (r.get("decode_tok_s") or 0) > 0]
    lengths = [not r["pass"] and (r.get("finish_reason") == "length" or
               any(lane["finish_reason"] == "length" for lane in r.get("lanes", []))) for r in rows]
    return dict(passed=sum(r["pass"] for r in rows), wall_s=sum(r["wall_s"] for r in rows),
                median_decode=statistics.median(rates) if rates else None,
                agg_decode=sum(c for c, _ in work) / sum(c / rate for c, rate in work) if work else None,
                length_failures=sum(lengths), forced_closures=sum(bool(r.get("think_budget_forced")) for r in rows),
                quorum_triggers=sum(bool(r.get("quorum_stopped")) for r in rows),
                cancelled_lanes=sum(r.get("quorum_lanes_cancelled", 0) for r in rows))


def paired_statistics(a, b):
    if not a or [r["id"] for r in a] != [r["id"] for r in b]:
        raise ValueError("Paired rows must be nonempty and aligned")
    diffs = [int(y["pass"]) - int(x["pass"]) for x, y in zip(a, b)]
    wins, losses = diffs.count(1), diffs.count(-1)
    return dict(n=len(a), delta_pp=100 * sum(diffs) / len(a), ci=bootstrap_ci(diffs),
                wins=wins, losses=losses, p=mcnemar_exact(wins, losses),
                a=arm_statistics(a), b=arm_statistics(b))


def swap_for_rows(events, rows):
    # Host swap is meaningful over run sessions only, not for individual tasks.
    sessions = {r.get("session") for r in rows}
    summaries = {e.get("session"): e for e in events if e["event"] == "summary"}
    values = [summaries.get(s, {}).get("swap_delta_mb") for s in sessions]
    return sum(values) if all(v is not None for v in values) else None


def compare(a_path, b_path):
    a, ae = read_log(a_path)
    b, be = read_log(b_path)
    a_hashes, b_hashes = [{e["config"]["dataset_sha256"] for e in events if e["event"] == "config"}
                          for events in (ae, be)]
    if a_hashes and b_hashes and a_hashes != b_hashes:
        raise ValueError("Cannot pair results from different frozen datasets")
    ids = sorted(a.keys() & b.keys())
    if not ids:
        raise ValueError("No common task IDs")
    if any((a[i]["suite"], a[i]["category"]) != (b[i]["suite"], b[i]["category"]) for i in ids):
        raise ValueError("Paired task metadata does not match")
    print(f"A={a_path} B={b_path}; paired={len(ids)} A-only={len(a)-len(ids)} B-only={len(b)-len(ids)}")

    def fmt(number):
        return "n/a" if number is None else f"{number:.2f}"

    for suite in (*COUNTS, "overall"):
        group = [i for i in ids if suite == "overall" or a[i]["suite"] == suite]
        if not group:
            continue
        xs, ys = [a[i] for i in group], [b[i] for i in group]
        result = paired_statistics(xs, ys)
        x, y, n = result["a"], result["b"], result["n"]
        lo, hi = result["ci"]
        speedup = x["wall_s"] / y["wall_s"] if y["wall_s"] else None
        print(f"{suite} (n={n}): {x['passed']/n:.2%} → {y['passed']/n:.2%}, "
              f"{result['delta_pp']:+.2f} pp [95% CI {lo:+.2f}, {hi:+.2f}], "
              f"McNemar p={result['p']:.6g}, +{result['wins']}/-{result['losses']}")
        print(f"  Wall: {x['wall_s']:.2f}s → {y['wall_s']:.2f}s; speedup {fmt(speedup)}x; "
              f"decode tok/s median {fmt(x['median_decode'])} → {fmt(y['median_decode'])}, "
              f"aggregate {fmt(x['agg_decode'])} → {fmt(y['agg_decode'])}")
        print(f"  Length failures {x['length_failures']} → {y['length_failures']}; "
              f"forced closures {x['forced_closures']} → {y['forced_closures']}")
        for arm, rows in (("A", xs), ("B", ys)):
            for lanes in sorted({r.get("n", 1) for r in rows} - {1}):
                batch = [r for r in rows if r.get("n") == lanes]
                metrics = [sum(bool(r.get(k)) for r in batch) for k in ("maj_pass", "pass1", "pass_any", "dc_top50_pass")]
                rated = sum(r.get("dc_top50_pass") is not None for r in batch)
                print(f"  {arm} Maj@{lanes} {metrics[0]}/{len(batch)}; pass1 {metrics[1]}/{len(batch)}; "
                      f"pass_any {metrics[2]}/{len(batch)}; DeepConf top50_min64 {metrics[3]}/{rated} "
                      f"(coverage {rated}/{len(batch)})")
                stats = arm_statistics(batch)
                print(f"  {arm} quorum triggers {stats['quorum_triggers']}; cancelled lanes {stats['cancelled_lanes']}")
    sx, sy = swap_for_rows(ae, [a[i] for i in ids]), swap_for_rows(be, [b[i] for i in ids])
    increment = sy - sx if sx is not None and sy is not None else None
    print(f"swap_delta_mb (host sessions containing matched tasks, not attributable per suite): "
          f"{fmt(sx)} → {fmt(sy)}; incremental B−A {fmt(increment)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--build", action="store_true")
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--compare", nargs=2, metavar=("A.jsonl", "B.jsonl"), type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--slice", default="all")
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--think-budget-reserve", type=int)
    parser.add_argument("--think-loop-min", type=int)
    parser.add_argument("--think-loop-rep", type=int)
    parser.add_argument("--think-loop-window", type=int, default=-1)
    parser.add_argument("--think-loop-min-span", type=int, default=0)
    parser.add_argument("--quorum-mode", default="", choices=("", "off", "mcq", "boxed", "auto"))
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args(argv)
    if args.run and (args.out is None or args.n < 1 or args.temperature < 0 or not math.isfinite(args.temperature)):
        parser.error("--run requires --out, positive --n and a finite nonnegative --temperature")
    if args.build:
        build()
    elif args.run:
        run(args)
    else:
        compare(*args.compare)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
