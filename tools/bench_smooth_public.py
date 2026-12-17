#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build, run, and compare the frozen smooth public benchmark (stdlib only).

Accuracy is paired on task ID and grades choice index 0, even for batched/quorum
requests. Controls are throughput-only and run one greedy, non-thinking lane.
Code graders execute model-generated Python: run against trusted endpoints or
isolate the benchmark process from sensitive files and the network externally.
"""

import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
import tokenize
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "artifacts/smooth_public_600.json"
MANIFEST = ROOT / "artifacts/SMOOTH_PUBLIC_600.sha256"
SEED = 20261217
COUNTS = {"gpqa120": 120, "mmlu180": 180, "ifeval60": 60, "bfcl120": 120,
          "crux60": 60, "dev_val60": 60}
DEV_COUNTS = {"humaneval_plus": 15, "livecodebench": 15, "aime": 10, "math500": 20}
MMLU_CATEGORIES = set(("biology business chemistry economics engineering health history "
                       "law math other philosophy physics psychology").split()) | {"computer science"}
GPQA_PREFIX = (
    "Answer the following multiple-choice science question. "
    "End your response with `Final Answer: X` where X is a single capital letter (A, B, C, or D).\n\n"
)


def fetch_page(dataset, offset, length, *, category=None):
    params = {"dataset": dataset, "config": "default", "split": "test", "offset": offset, "length": length}
    endpoint = "rows"
    if category is not None:
        params["where"] = f"\"category\"='{category}'"
        endpoint = "filter"
    query = urllib.parse.urlencode(params, safe="/", quote_via=urllib.parse.quote)
    url = f"https://datasets-server.huggingface.co/{endpoint}?{query}"
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return json.load(response)
        except (OSError, ValueError) as exc:
            http_error = isinstance(exc, urllib.error.HTTPError)
            if attempt == 5 or (http_error and exc.code < 500 and exc.code != 429):
                raise RuntimeError(f"cannot fetch {dataset} rows at offset {offset}: {exc}") from exc
            retry_after = exc.headers.get("Retry-After", "") if http_error else ""
            delay = 2**attempt if not (http_error and exc.code == 429) else 15 * 2**attempt
            time.sleep(max(delay, int(retry_after)) if retry_after.isdecimal() else delay)


def fetch_rows(dataset, total):
    offsets = range(0, total, 100)

    def page(offset):
        length = min(100, total - offset)
        data = fetch_page(dataset, offset, length)
        rows = data["rows"]
        if (data["num_rows_total"] != total
                or [r["row_idx"] for r in rows] != list(range(offset, offset + length))
                or any(r.get("truncated_cells") for r in rows)):
            raise ValueError(f"unexpected row count, order or truncation in {dataset} at {offset}")
        return [r["row"] for r in rows]

    # Bounded parallel pagination; map yields pages in row-index order.
    with ThreadPoolExecutor(max_workers=6) as pool:
        return [row for rows in pool.map(page, offsets) for row in rows]


def fetch_mmlu_rows():
    """Fetch one seeded contiguous window per half-stratum, using filtered pagination."""
    def stratum(category):
        dataset = "TIGER-Lab/MMLU-Pro"
        total = fetch_page(dataset, 0, 1, category=category)["num_rows_total"]
        rng = random.Random(f"{SEED}:{category}")
        size = 40
        offsets = (rng.randrange(0, total // 2 - size + 1),
                   rng.randrange(total // 2, total - size + 1))
        rows = []
        for offset in offsets:
            data = fetch_page(dataset, offset, size, category=category)
            if (data["num_rows_total"] != total or len(data["rows"]) != size
                    or any(r["row"]["category"] != category
                           or set(r.get("truncated_cells", ())) - {"cot_content"} for r in data["rows"])):
                raise ValueError(f"invalid MMLU-Pro page in {category} at {offset}")
            rows.extend(r["row"] for r in data["rows"])
        if len({r["question_id"] for r in rows}) != len(rows):
            raise ValueError(f"duplicate MMLU-Pro source IDs in {category}")
        return rows

    with ThreadPoolExecutor(max_workers=4) as pool:
        return [r for group in pool.map(stratum, sorted(MMLU_CATEGORIES)) for r in group]


def read_tasks(path):
    return json.loads(path.read_text(encoding="utf-8"))["tasks"]


def gpqa_task(idx, row):
    return {"id": f"gpqa_{idx:03d}", "suite": "gpqa_diamond", "category": "science",
            "prompt": GPQA_PREFIX + row["question"].strip(), "answer": row["answer"].strip().upper(),
            "max_tokens": 4096, "reasoning_effort": "low"}


def mmlu_task(row):
    letters = "ABCDEFGHIJ"
    options = "\n".join(f"{letters[j]}) {opt}" for j, opt in enumerate(row["options"]))
    last = letters[len(row["options"]) - 1]
    prompt = ("Answer the following multiple-choice question. "
              f"End your response with `Final Answer: X` where X is a single capital letter (A-{last}).\n\n"
              f"{row['question'].strip()}\n\n{options}")
    return {"id": f"mmlu_pro_{row['question_id']}", "suite": "mmlu_pro", "category": row["category"],
            "prompt": prompt, "answer": row["answer"].strip().upper(),
            "max_tokens": 2048, "reasoning_effort": "low"}


def mmlu_extra(retained, rows, rng, n=120):
    counts = Counter(t["category"] for t in retained)
    used_ids = {t["id"] for t in retained}
    used_prompts = {t["prompt"] for t in retained}
    strata = defaultdict(list)
    for row in rows:
        task = mmlu_task(row)
        strata[task["category"]].append(task)
    if set(strata) != MMLU_CATEGORIES:
        raise ValueError(f"unexpected MMLU-Pro categories: {sorted(strata)}")
    for c in sorted(strata):
        rng.shuffle(strata[c])
    result = []
    while len(result) < n:
        c = min(strata, key=lambda cat: (counts[cat], cat))
        while strata[c]:
            task = strata[c].pop()
            if task["id"] not in used_ids and task["prompt"] not in used_prompts:
                used_ids.add(task["id"])
                used_prompts.add(task["prompt"])
                counts[c] += 1
                result.append(task)
                break
        else:
            raise ValueError(f"not enough disjoint MMLU-Pro rows in {c}")
    return result


def crux_task(row):
    code, inp = row["code"], row["input"]
    prompt = ("Predict the value returned when the Python function below is called with the given input. "
              "Do not write a program. Put the exact Python output literal inside [ANSWER]...[/ANSWER].\n\n"
              f"```python\n{code}\n```\n\nInput: {inp}")
    return {"id": f"crux_{row['id']}", "suite": "cruxeval_o", "category": "output_prediction",
            "prompt": prompt, "code": code, "input": inp, "output": row["output"],
            "max_tokens": 2048, "reasoning_effort": "low"}


def make_controls():
    topics = ("a riverside tool library", "a neighborhood seed exchange",
              "a community bicycle workshop", "a public board game collection")
    code_topics = ("library loans", "garden plots", "trail maintenance", "classroom supplies")
    prose = (
        "Write a practical handbook for volunteers setting up {topic}. Use plain language and full paragraphs. "
        "Start with a scene that shows a typical busy morning, then cover intake, scheduling, training, "
        "record keeping, maintenance, accessibility, and what to do when supplies run low. "
        "Give each section a concrete example and explain how a new volunteer could handle it without help. "
        "Use the notes above if provided; otherwise invent plausible details. Keep the examples distinct, "
        "avoid tables and bullet points, and do not write an outline or a summary. "
        "Follow the same structure throughout, with enough detail that the handbook can stand on its own. "
        "Write at least 1600 words of handbook text. Begin directly with the first paragraph."
    )
    code = (
        "Write a complete Python module for tracking {topic}. Use only the standard library. "
        "Include typed data classes for records and locations, input validation with helpful errors, "
        "creation and update methods, a search API with filtering and ordering, JSON import and export, "
        "a command line interface, and a suite of unit tests. Use the records above if provided; otherwise "
        "invent examples. Give each public function a docstring and demonstrate edge cases in the tests. "
        "Keep the implementation readable and consistent, with clear identifiers and useful error messages at public boundaries. "
        "Write at least 180 lines of real implementation and tests. Do not elide sections with placeholders. "
        "Return code only, starting with the imports and continuing through the entire module."
    )
    controls = []
    for kind, choices, template in (("prose", topics, prose), ("code", code_topics, code)):
        for size in ("short", "long"):
            for i, topic in enumerate(choices):
                context = ""
                if size == "long":
                    labels = ("north", "east", "south", "west", "central")
                    if kind == "prose":
                        records = [
                            f"Log {j + 1}: The {labels[(i+j)%5]} team opened the hall early, counted "
                            f"{(j*7+i)%53 + 1} items, helped two visitors, and left a note for the evening volunteers."
                            for j in range(115)
                        ]
                        context = f"Background notes for {topic}:\n" + "\n".join(records) + "\n\n"
                    else:
                        records = [
                            f'{{"item": "{labels[(i+j)%5]} bin {j+1}", "count": {(j*7+i)%53 + 1}, '
                            f'"status": "{("ready", "pending", "closed")[(i+j)%3]}", "location": "room {j%7 + 1}"}}'
                            for j in range(122)
                        ]
                        context = f"Example records for {topic}, one JSON object per line:\n" + "\n".join(records) + "\n\n"
                controls.append({"id": f"control_{kind}_{size}_{i+1}", "category": f"{kind}_{size}",
                                 "prompt": context + template.format(topic=topic),
                                 "max_tokens": 512, "temperature": 0.0})
    return controls


def assemble_dataset(adapter, bfcl, dev, gpqa_rows, mmlu_rows, crux_rows):
    rng = random.Random(SEED)
    gpqa = [t for t in adapter if t["suite"] == "gpqa_diamond"]
    mmlu = [t for t in adapter if t["suite"] == "mmlu_pro"]
    ifeval = [t for t in adapter if t["suite"] == "ifeval"]
    if (len(gpqa), len(mmlu), len(ifeval)) != (60, 60, 60):
        raise ValueError("expected 60 GPQA, 60 MMLU-Pro and 60 IFEval adapter tasks")
    gpqa_all = [gpqa_task(i, r) for i, r in enumerate(gpqa_rows)]
    by_id = {t["id"]: t for t in gpqa_all}
    if any(by_id.get(t["id"]) != t for t in gpqa):
        raise ValueError("GPQA source rows no longer match frozen adapter rows")
    # Deduplicate the full candidate pool as well as excluding the retained tasks.
    seen = {t["prompt"] for t in gpqa}
    eligible = []
    for task in gpqa_all:
        if task["prompt"] not in seen:
            eligible.append(task)
            seen.add(task["prompt"])
    groups = {
        "gpqa120": gpqa + sorted(rng.sample(eligible, 60), key=lambda t: t["id"]),
        "mmlu180": mmlu + mmlu_extra(mmlu, mmlu_rows, rng),
        "ifeval60": ifeval,
        "bfcl120": bfcl,
        "crux60": [crux_task(crux_rows[i]) for i in sorted(rng.sample(range(len(crux_rows)), 60))],
        "dev_val60": [t for t in dev if t["split"] == "val"],
    }
    dataset = {"seed": SEED, "n": sum(COUNTS.values()),
               "tasks": [task for group in groups.values() for task in group],
               "suites": {suite: [t["id"] for t in group] for suite, group in groups.items()},
               "controls": make_controls()}
    validate_dataset(dataset)
    return dataset


def validate_dataset(dataset):
    tasks, suites, controls = (dataset[k] for k in ("tasks", "suites", "controls"))
    ids = [t["id"] for t in tasks + controls]
    if (dataset["seed"] != SEED or dataset["n"] != len(tasks) or len(tasks) != sum(COUNTS.values())
            or len(controls) != 16 or len(ids) != len(set(ids))):
        raise ValueError("invalid dataset size, seed or duplicate IDs")
    if ({s: len(group) for s, group in suites.items()} != COUNTS
            or [tid for s in COUNTS for tid in suites[s]] != [t["id"] for t in tasks]):
        raise ValueError("suite membership does not partition tasks in canonical order")
    index = {t["id"]: t for t in tasks}
    for s in ("gpqa120", "mmlu180", "crux60"):
        prompts = [index[tid]["prompt"] for tid in suites[s]]
        if len(set(prompts)) != len(prompts):
            raise ValueError(f"duplicate prompts in {s}")
    strata = Counter(index[tid]["category"] for tid in suites["mmlu180"])
    if set(strata) != MMLU_CATEGORIES or max(strata.values()) - min(strata.values()) > 1:
        raise ValueError("MMLU-Pro categories are not balanced")
    dev = [index[tid] for tid in suites["dev_val60"]]
    if any(t["split"] != "val" for t in dev) or Counter(t["category"] for t in dev) != DEV_COUNTS:
        raise ValueError("invalid dev validation split")
    if (Counter(t["category"] for t in controls) != {f"{k}_{s}": 4 for k in ("code", "prose")
                                                     for s in ("short", "long")}
            or any(t["max_tokens"] != 512 or t["temperature"] != 0.0 for t in controls)
            or len({t["prompt"] for t in controls}) != 16):
        raise ValueError("invalid decode controls")


def build():
    adapter = read_tasks(ROOT / "artifacts/public_adapter_ab_180.json")
    bfcl = read_tasks(ROOT / "artifacts/public_bfcl_v3_120.json")
    dev = read_tasks(ROOT / "evals/dev_hard_200.json")
    print("Fetching fingertap/GPQA-Diamond (198 rows)", flush=True)
    gpqa = fetch_rows("fingertap/GPQA-Diamond", 198)
    print("Fetching TIGER-Lab/MMLU-Pro (14 strata)", flush=True)
    mmlu = fetch_mmlu_rows()
    print("Fetching cruxeval-org/cruxeval (800 rows)", flush=True)
    crux = fetch_rows("cruxeval-org/cruxeval", 800)
    dataset = assemble_dataset(adapter, bfcl, dev, gpqa, mmlu, crux)
    raw = (json.dumps(dataset, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    DATASET.write_bytes(raw)
    MANIFEST.write_text(f"{digest}  {DATASET.name}\n", encoding="ascii")
    print(f"Wrote {dataset['n']} tasks + {len(dataset['controls'])} controls to {DATASET}\nSHA-256: {digest}")


# Adapter benchmark graders.
def strip_think(text: str) -> str:
    text = text or ""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.strip()


def grade_mcq(visible: str, expected: str) -> tuple[bool, str]:
    # Prefer explicit "Final Answer: X" or "\boxed{X}" or "Answer: X"
    for pat in [
        r"(?i)final\s+answer\s*[:\-]\s*\**\(?\s*([A-J])\s*\)?\**",
        r"\\boxed\{\s*([A-J])\s*\}",
        r"(?i)(?:the\s+)?(?:correct\s+)?answer\s+is\s*[:\-]?\s*\**\(?\s*([A-J])\s*\)?\**",
        r"(?m)^\s*\**([A-J])\**[\)\.\s]*$",
    ]:
        ms = re.findall(pat, visible)
        if ms:
            got = ms[-1].upper()
            return (got == expected), (f"ok:{got}" if got == expected else f"wrong:{got}!={expected}")
    # Fallback: last standalone capital letter A-J near end
    tail = visible[-120:]
    ms = re.findall(r"\b([A-J])\b", tail)
    if ms:
        got = ms[-1].upper()
        return (got == expected), (f"ok_tail:{got}" if got == expected else f"wrong_tail:{got}!={expected}")
    return False, "no_choice_extracted"


def _check_relation(val: int, target: int, rel: str) -> bool:
    rel = (rel or "at least").lower()
    if "at least" in rel:
        return val >= target
    if "less than" in rel:
        return val < target
    if "at most" in rel:
        return val <= target
    return val == target


def _check_ifeval_one(visible: str, iid: str, kw: dict) -> bool:
    kw = kw or {}
    if iid == "punctuation:no_comma":
        return "," not in visible
    if iid == "length_constraints:number_words":
        words = re.findall(r"\b\w+\b", visible)
        return _check_relation(len(words), int(kw.get("num_words", 0)), kw.get("relation", "at least"))
    if iid == "length_constraints:number_paragraphs":
        paras = [p.strip() for p in re.split(r"\n\s*\n", visible.strip()) if p.strip()]
        return len(paras) == int(kw.get("num_paragraphs", 0))
    if iid == "length_constraints:number_sentences":
        sents = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", visible.strip()) if s.strip()]
        return _check_relation(len(sents), int(kw.get("num_sentences", 0)), kw.get("relation", "at least"))
    if iid == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*(?:\*|-|•)\s+\S", visible)
        return len(bullets) == int(kw.get("num_bullets", 0))
    if iid == "detectable_format:number_highlighted_sections":
        hls = re.findall(r"\*[^*\n]+\*", visible)
        return len(hls) >= int(kw.get("num_highlights", 0))
    if iid == "detectable_format:title":
        return bool(re.search(r"<<[^>\n]+>>", visible))
    if iid == "detectable_format:json_format":
        cand = visible.strip()
        fenced = re.findall(r"```(?:json)?\s*\n(.*?)```", cand, re.S | re.I)
        if fenced:
            cand = fenced[-1].strip()
        try:
            json.loads(cand)
            return True
        except Exception:
            return False
    if iid == "keywords:existence":
        low = visible.lower()
        return all(str(w).lower() in low for w in (kw.get("keywords") or []))
    if iid == "keywords:forbidden_words":
        low = visible.lower()
        return all(str(w).lower() not in low for w in (kw.get("forbidden_words") or []))
    if iid == "keywords:frequency":
        w = str(kw.get("keyword", "")).lower()
        cnt = len(re.findall(rf"\b{re.escape(w)}\b", visible.lower())) if w else 0
        return _check_relation(cnt, int(kw.get("frequency", 0)), kw.get("relation", "at least"))
    if iid == "keywords:letter_frequency":
        ch = str(kw.get("letter", "")).lower()
        cnt = visible.lower().count(ch) if ch else 0
        return _check_relation(cnt, int(kw.get("let_frequency", 0)), kw.get("let_relation", "at least"))
    if iid == "change_case:english_capital":
        letters = [c for c in visible if c.isalpha()]
        return bool(letters) and all(c.isupper() for c in letters)
    if iid == "change_case:english_lowercase":
        letters = [c for c in visible if c.isalpha()]
        return bool(letters) and all(c.islower() for c in letters)
    if iid == "change_case:capital_word_frequency":
        caps = [w for w in re.findall(r"\b[A-Za-z]{2,}\b", visible) if w.isupper()]
        return _check_relation(len(caps), int(kw.get("capital_frequency", 0)), kw.get("capital_relation", "at least"))
    if iid == "startend:end_checker":
        ep = str(kw.get("end_phrase", "")).strip()
        return visible.rstrip().rstrip('"').rstrip("'").endswith(ep)
    if iid == "startend:quotation":
        s = visible.strip()
        return len(s) >= 2 and s[0] == '"' and s[-1] == '"'
    if iid == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker", "P.S.")).strip()
        return marker.lower() in visible.lower()
    if iid == "detectable_content:number_placeholders":
        phs = re.findall(r"\[[^\]\n]+\]", visible)
        return len(phs) >= int(kw.get("num_placeholders", 0))
    return False


def grade_ifeval(visible: str, iids: list[str], kwargs_list: list[dict]) -> tuple[bool, str]:
    failed = []
    for iid, kw in zip(iids, kwargs_list):
        if not _check_ifeval_one(visible, iid, kw):
            failed.append(iid)
    return (len(failed) == 0), ("ok" if not failed else "failed:" + ",".join(failed))


# BFCL benchmark grader.
def _val_matches(got, allowed_list) -> bool:
    for exp in allowed_list:
        if got == exp:
            return True
        if isinstance(got, (int, float)) and not isinstance(got, bool) and isinstance(exp, (int, float)) and not isinstance(exp, bool):
            if math.isclose(float(got), float(exp), rel_tol=1e-4, abs_tol=1e-4):
                return True
        if isinstance(got, str) and isinstance(exp, str) and got.strip().lower() == exp.strip().lower():
            return True
        if isinstance(got, (list, tuple)) and isinstance(exp, (list, tuple)) and len(got) == len(exp):
            if all(_val_matches(g, [e]) for g, e in zip(got, exp)):
                return True
    return False


def _match_one_call(pred_name: str, pred_args: dict, gt_item: dict) -> bool:
    if len(gt_item) != 1:
        return False
    gt_name, gt_params = next(iter(gt_item.items()))
    if pred_name != gt_name:
        return False
    if not isinstance(pred_args, dict):
        return False
    # Check no unexpected extra keys
    for k in pred_args:
        if k not in gt_params:
            return False
    # Check every expected key
    for k, allowed in gt_params.items():
        if k not in pred_args or pred_args[k] is None:
            if "" in allowed or None in allowed:
                continue
            return False
        if not _val_matches(pred_args[k], allowed):
            return False
    return True


def grade_bfcl(task: dict, msg: dict, finish_reason: str) -> tuple[bool, str]:
    tcs = msg.get("tool_calls") or []
    if not tcs:
        return False, f"no_tool_calls:{finish_reason}"
    parsed = []
    for tc in tcs:
        fn = tc.get("function") or {}
        name = fn.get("name", "")
        raw_a = fn.get("arguments", "{}")
        try:
            args = json.loads(raw_a) if isinstance(raw_a, str) else raw_a
        except Exception:
            return False, "bad_json_args"
        parsed.append((name, args))
    gt_list = task["ground_truth"]
    if len(parsed) != len(gt_list):
        return False, f"count_mismatch:{len(parsed)}!={len(gt_list)}"
    # Greedy bipartite matching (small n <= 4)
    used = [False] * len(gt_list)
    for pn, pa in parsed:
        hit = False
        for j, gt in enumerate(gt_list):
            if not used[j] and _match_one_call(pn, pa, gt):
                used[j] = True
                hit = True
                break
        if not hit:
            return False, f"mismatch:{pn}"
    return True, "ok"


# Hard validation graders (MATH-500 uses the integer AIME grading schema).
def strip_dev_think(text: str):
    text = text or ""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    if "<think>" in text:
        return text, "unclosed_think_block"
    return text, None


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def grade_humaneval_plus(task: dict, visible: str, finish_reason: str):
    if finish_reason != "stop":
        return False, f"non_stop_finish:{finish_reason}"
    ev = task["eval"]
    code = extract_python_code(visible)
    if not code:
        return False, "empty_code"
    if f"def {ev['entry_point']}" not in code:
        candidate_src = ev["prompt"] + "\n" + code
    else:
        candidate_src = code

    runner = f"""
import json, math, sys
from typing import *

cand_src = {json.dumps(candidate_src, ensure_ascii=False)}
canon_src = {json.dumps(ev['prompt'] + chr(10) + ev['canonical_solution'], ensure_ascii=False)}
test_src = {json.dumps(ev['test'], ensure_ascii=False)}
entry = {json.dumps(ev['entry_point'])}
inputs = json.loads({json.dumps(json.dumps(ev['inputs']))})
atol = {repr(float(ev.get('atol') or 0.0))}

c_ns = {{}}
exec(compile(cand_src, "<cand>", "exec"), c_ns)
cand_fn = c_ns[entry]

t_ns = dict(c_ns)
exec(compile(test_src, "<test>", "exec"), t_ns)
t_ns["check"](cand_fn)

r_ns = {{}}
exec(compile(canon_src, "<canon>", "exec"), r_ns)
canon_fn = r_ns[entry]

def eq(a, b):
    if atol > 0 and isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= atol
    if atol > 0 and isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        return all(eq(x, y) for x, y in zip(a, b))
    return a == b

for idx, inp in enumerate(inputs):
    got = cand_fn(*inp)
    exp = canon_fn(*inp)
    if not eq(got, exp):
        raise AssertionError(f"plus_input mismatch at {{idx}}: got={{got!r}} exp={{exp!r}}")
print("OK")
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(runner)
        tf_path = tf.name
    try:
        res = subprocess.run([sys.executable, tf_path], capture_output=True, text=True, timeout=15.0)
        if res.returncode == 0 and res.stdout.strip().endswith("OK"):
            return True, "ok"
        err = (res.stderr or res.stdout or "exec_failed").strip().splitlines()
        return False, f"exec_fail:{err[-1][:140] if err else 'rc=' + str(res.returncode)}"
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as exc:
        return False, f"runner_error:{exc}"[:140]
    finally:
        try:
            os.unlink(tf_path)
        except OSError:
            pass


def _norm_stdout(s: str) -> str:
    lines = [ln.rstrip() for ln in (s or "").replace("\r\n", "\n").strip().splitlines()]
    return "\n".join(lines)


def grade_livecodebench(task: dict, visible: str, finish_reason: str):
    if finish_reason != "stop":
        return False, f"non_stop_finish:{finish_reason}"
    ev = task["eval"]
    code = extract_python_code(visible)
    if not code:
        return False, "empty_code"
    tests = ev["tests"]
    if ev.get("starter_code"):
        func_name = ev.get("func_name")
        if not func_name:
            return False, "missing_func_name"
        runner = f"""
import json, math, collections, heapq, bisect, itertools, functools
from typing import *

sol_src = {json.dumps(code)}
ns = {{
    "List": List, "Optional": Optional, "Dict": Dict, "Tuple": Tuple, "Set": Set, "Any": Any,
    "collections": collections, "math": math, "heapq": heapq, "bisect": bisect,
    "itertools": itertools, "functools": functools, "defaultdict": collections.defaultdict,
    "Counter": collections.Counter, "deque": collections.deque,
}}
exec(compile(sol_src, "<lcb_sol>", "exec"), ns)
sol = ns["Solution"]()
fn = getattr(sol, {json.dumps(func_name)})
tests = json.loads({json.dumps(json.dumps(tests))})
for idx, tc in enumerate(tests):
    args = [json.loads(line) for line in tc["input"].splitlines() if line.strip() != ""]
    exp = json.loads(tc["output"])
    got = fn(*args)
    if got != exp:
        raise AssertionError(f"test {{idx}} mismatch: got={{got!r}} exp={{exp!r}}")
print("OK")
"""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(runner)
            tf_path = tf.name
        try:
            res = subprocess.run([sys.executable, tf_path], capture_output=True, text=True, timeout=20.0)
            if res.returncode == 0 and res.stdout.strip().endswith("OK"):
                return True, "ok"
            err = (res.stderr or res.stdout or "lcb_fail").strip().splitlines()
            return False, f"lcb_func_fail:{err[-1][:140] if err else res.returncode}"
        except subprocess.TimeoutExpired:
            return False, "timeout"
        finally:
            try:
                os.unlink(tf_path)
            except OSError:
                pass
    else:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(code)
            tf_path = tf.name
        try:
            for idx, tc in enumerate(tests):
                res = subprocess.run(
                    [sys.executable, tf_path],
                    input=tc["input"],
                    capture_output=True,
                    text=True,
                    timeout=3.0,
                )
                if res.returncode != 0:
                    err = (res.stderr or "").strip().splitlines()
                    return False, f"runtime_err@{idx}:{err[-1][:100] if err else res.returncode}"
                if _norm_stdout(res.stdout) != _norm_stdout(tc["output"]):
                    return False, f"wrong_answer@{idx}"
            return True, "ok"
        except subprocess.TimeoutExpired:
            return False, "timeout"
        finally:
            try:
                os.unlink(tf_path)
            except OSError:
                pass


def _extract_last_boxed(text: str):
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def grade_aime(task: dict, visible: str, finish_reason: str):
    if finish_reason != "stop":
        return False, f"non_stop_finish:{finish_reason}"
    expected = int(task["eval"]["answer"])
    cand = _extract_last_boxed(visible)
    if cand is None:
        nums = re.findall(r"(?<![A-Za-z0-9_])-?\d+(?![A-Za-z0-9_])", visible)
        cand = nums[-1] if nums else ""
    cleaned = re.sub(r"\\text\{([^}]*)\}", r"\1", cand or "")
    cleaned = cleaned.replace(",", "").replace("$", "").strip()
    m = re.search(r"-?\d+", cleaned)
    if not m:
        return False, f"no_integer_boxed:{cand[:40]!r}"
    try:
        val = int(m.group(0))
    except ValueError:
        return False, "int_parse_err"
    return (val == expected), ("ok" if val == expected else f"wrong:{val}!={expected}")


def grade_dev(task: dict, content: str, finish_reason: str = "stop"):
    visible, err = strip_dev_think(content)
    if err:
        return False, err
    kind = task["eval"]["type"]
    if kind == "humaneval_plus":
        return grade_humaneval_plus(task, visible, finish_reason)
    if kind == "livecodebench":
        return grade_livecodebench(task, visible, finish_reason)
    if kind == "aime":
        return grade_aime(task, visible, finish_reason)
    return False, f"unknown_eval_type:{kind}"


def _crux_literal_matches(got, expected):
    if type(got) is not type(expected):
        return False
    if isinstance(expected, float):
        return math.isclose(got, expected, rel_tol=0.0, abs_tol=1e-6)
    if isinstance(expected, (list, tuple)):
        return len(got) == len(expected) and all(map(_crux_literal_matches, got, expected))
    if isinstance(expected, dict):
        return got.keys() == expected.keys() and all(
            _crux_literal_matches(got[k], expected[k]) for k in expected
        )
    return got == expected


def _boxed_python_literal(text):
    start = text.rfind(r"\boxed{")
    if start < 0:
        return None
    # Tokenize from the opening brace so braces in quoted Python strings do
    # not close the LaTeX box, and braces in dict/set literals nest correctly.
    raw = text[start + len(r"\boxed"):]
    depth = 0
    try:
        for token in tokenize.generate_tokens(io.StringIO(raw).readline):
            if token.type == tokenize.OP and token.string == "{":
                depth += 1
            elif token.type == tokenize.OP and token.string == "}":
                depth -= 1
                if depth == 0:
                    line, col = token.start
                    line_start = sum(len(s) + 1 for s in raw.split("\n")[:line - 1])
                    return raw[1:line_start + col]
    except (tokenize.TokenError, SyntaxError):
        pass
    return None


def grade_crux(task, visible):
    # Prefer the last explicit answer. Otherwise use the most recent complete
    # fence or box, or accept a bare literal without commentary.
    tags = re.findall(r"\[ANSWER\](.*?)\[/ANSWER\]", visible, re.S | re.I)
    if tags:
        candidate = tags[-1]
    else:
        fences = list(re.finditer(r"```[^\n`]*\n(.*?)```", visible, re.S))
        boxed = _boxed_python_literal(visible)
        if boxed is not None and (not fences or visible.rfind(r"\boxed{") >= fences[-1].end()):
            candidate = boxed
        else:
            candidate = fences[-1][1] if fences else visible
    def normalize(s):
        return s.replace("\r\n", "\n").replace("\r", "\n").strip()

    got, expected = normalize(candidate), normalize(task["output"])
    try:
        passed = _crux_literal_matches(ast.literal_eval(got), ast.literal_eval(expected))
    except (SyntaxError, ValueError, TypeError, RecursionError, OverflowError):
        passed = got == expected
    return passed, "ok" if passed else "wrong_output"


def grade(suite, task, message, finish):
    content = message.get("content") or ""
    visible = strip_think(content)
    if suite in ("gpqa120", "mmlu180"):
        return grade_mcq(visible, task["answer"])
    if suite == "ifeval60":
        if finish != "stop":
            return False, f"non_stop:{finish}"
        return grade_ifeval(visible, task["instruction_id_list"], task["kwargs"])
    if suite == "bfcl120":
        return grade_bfcl(task, message, finish)
    if suite == "crux60":
        return grade_crux(task, visible)
    if suite == "dev_val60":
        return grade_dev(task, content, finish)
    raise ValueError(f"unknown graded suite: {suite}")


def select_tasks(dataset, selection):
    names = {name.strip() for name in selection.split(",")}
    valid = set(COUNTS) | {"all", "gpqa60", "controls16"}
    if names - valid:
        raise ValueError(f"unknown slice: {', '.join(sorted(names - valid))}")
    if "all" in names:
        names |= set(COUNTS) | {"controls16"}
    index = {t["id"]: t for t in dataset["tasks"]}
    for suite in COUNTS:
        ids = dataset["suites"][suite]
        if suite in names:
            yield from ((suite, index[tid]) for tid in ids)
        elif suite == "gpqa120" and "gpqa60" in names:
            yield from ((suite, index[tid]) for tid in ids[:60])
    if "controls16" in names:
        yield from (("controls16", t) for t in dataset["controls"])


def request_json(url, payload=None, headers=None, timeout=360):
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def snapshot(url):
    errors = {}
    try:
        health = request_json(url + "/health", timeout=10)
    except (OSError, ValueError) as exc:
        health = {}
        errors["health"] = str(exc)
    try:
        swap = subprocess.check_output(["sysctl", "vm.swapusage"], text=True, timeout=5).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        swap = None
        errors["swap"] = str(exc)
    return {"health": {k: health.get(k) for k in ("rss_mib", "phys_footprint_mib", "metal_allocated_mib")},
            "vm.swapusage": swap, "swap_used_mib": swap_used_mib(swap), "errors": errors}


def swap_used_mib(swap):
    match = re.search(r"\bused\s*=\s*(\d+(?:\.\d+)?)\s*([BKMGT])", swap or "", re.I)
    if not match:
        return None
    return float(match[1]) * 1024 ** ("BKMGT".index(match[2].upper()) - 2)


def make_payload(suite, task, model, args):
    messages = task.get("messages") or [{"role": "user", "content": task["prompt"]}]
    if suite == "controls16":
        return {"model": model, "messages": messages, "max_tokens": 512, "temperature": 0.0,
                "n": 1, "stream": False, "enable_thinking": False}
    payload = {"model": model, "messages": messages, "stream": False,
               "max_tokens": args.max_tokens_override or task.get("max_tokens", 1024 if suite == "bfcl120" else 2048),
               "temperature": args.temperature, "n": args.n,
               "reasoning_effort": task.get("reasoning_effort", "low")}
    if suite == "bfcl120":
        payload["tools"] = task["tools"]
    limits = {
        "think_budget_reserve": args.think_budget_reserve,
        "think_loop_min_tokens": args.think_loop_min,
        "think_loop_repeat_12gram": args.think_loop_rep,
        "think_loop_min_span": args.think_loop_min_span,
        "quorum_min_agree": args.quorum_min_agree,
    }
    payload.update({key: value for key, value in limits.items() if value > 0})
    if args.think_loop_window >= 0:
        payload["think_loop_window"] = args.think_loop_window
    if args.quorum_mode:
        payload["quorum_mode"] = args.quorum_mode
    return payload


def run_case(url, suite, task, payload, headers):
    start = time.perf_counter()
    try:
        response = request_json(url + "/v1/chat/completions", payload, headers)
        choices = response["choices"]
        choice = next((c for c in choices if c.get("index") == 0), choices[0])
        usage = response.get("usage") or {}
        message, finish = choice["message"], choice.get("finish_reason") or "unknown"
        if not isinstance(message, dict) or not isinstance(usage, dict):
            raise ValueError("malformed message or usage")
        error = None
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        usage, message, finish, error = {}, {}, "error", f"request_error:{exc}"
    wall = time.perf_counter() - start  # Exclude grading (including subprocess execution).
    completion = int(usage.get("completion_tokens") or 0)
    if error is not None:
        passed, reason = None, error
    elif suite == "controls16":
        passed, reason = None, "full_decode" if completion == 512 else f"expected_512_tokens:got_{completion}"
    else:
        passed, reason = grade(suite, task, message, finish)
    proposed = usage.get("mtp_drafts_proposed") or 0
    details = usage.get("completion_tokens_details") or {}
    return {"event": "case", "id": task["id"], "suite": suite, "category": task["category"],
            "pass": passed, "reason": reason, "wall_s": wall, "ttft_s": usage.get("time_to_first_token"),
            "decode_tok_s": usage.get("generation_tokens_per_second"),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0), "completion_tokens": completion,
            "reasoning_tokens": int(details.get("reasoning_tokens") or 0), "finish_reason": finish,
            "mtp_accept": (usage.get("mtp_drafts_accepted") or 0) / proposed if proposed else None,
            "think_budget_forced": bool(usage.get("think_budget_forced")),
            "quorum_stopped": bool(usage.get("quorum_stopped")),
            "quorum_lanes_cancelled": int(usage.get("quorum_lanes_cancelled") or 0)}


def read_events(path, repair=False):
    # A kill can interrupt only the final append. Do not mask corruption in
    # a newline-terminated record or rewrite earlier records.
    events = []
    with path.open("r+b" if repair else "rb") as file:
        while line := file.readline():
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except (ValueError, UnicodeError):
                if not repair or line.endswith(b"\n"):
                    raise ValueError(f"malformed JSONL in {path} after {len(events)} events") from None
                file.truncate(file.tell() - len(line))
                break
            if not isinstance(event, dict):
                raise ValueError(f"non-object JSONL event in {path}")
            events.append(event)
            if repair and not line.endswith(b"\n"):
                file.write(b"\n")
    return events


def latest_cases(events):
    return {r["id"]: r for r in events if r.get("event") == "case" and r.get("finish_reason") != "error"}


def write_event(file, event):
    file.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
    file.flush()


def run(args):
    raw = DATASET.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if MANIFEST.read_text(encoding="ascii").split() != [digest, DATASET.name]:
        raise ValueError(f"SHA-256 mismatch: {DATASET}")
    dataset = json.loads(raw)
    validate_dataset(dataset)
    selected = list(select_tasks(dataset, args.slice))
    url = args.url.rstrip("/")
    headers = {"Content-Type": "application/json"}
    if args.no_cache:
        headers["X-oMLX-Cache-Store"] = "off"
    model_list = request_json(url + "/v1/models", timeout=15)
    model = model_list["data"][0]["id"]
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    events = read_events(out, repair=True) if out.exists() else []
    cases = latest_cases(events)
    # Slices may be extended on resume, but do not pool different settings.
    settings = {k: v for k, v in vars(args).items() if k not in {"slice", "out", "run", "build", "compare"}}
    signature = {"dataset_sha256": digest, "model": model, "settings": settings}
    first = events[0] if events else None
    if first is not None and (first.get("event") != "start" or first.get("signature") != signature):
        raise ValueError(f"cannot resume {out}: dataset/model/settings differ or start event is missing")
    pending = [(suite, t) for suite, t in selected if t["id"] not in cases]
    if not pending and events[-1].get("event") == "summary":
        print(f"Already complete for {args.slice}: {out}")
        return 0
    before = first["before"] if first else snapshot(url)
    failed = False
    with out.open("a", encoding="utf-8") as file:
        if not first:
            write_event(file, {"event": "start", "signature": signature, "before": before})
        try:
            for i, (suite, task) in enumerate(pending, 1):
                row = run_case(url, suite, task, make_payload(suite, task, model, args), headers)
                write_event(file, row)
                print(f"[{i}/{len(pending)}] {suite}/{row['id']} {row['reason']} ({row['wall_s']:.2f}s)", flush=True)
                if row["finish_reason"] == "error":
                    failed = True
                    break  # Retry this request on the next invocation; do not score outages.
                cases[row["id"]] = row
        finally:
            after = snapshot(url)
            summary = {"event": "summary", "n": len(cases), "requested": len(selected),
                       "remaining": sum(t["id"] not in cases for _, t in selected),
                       "scored": sum(isinstance(r["pass"], bool) for r in cases.values()),
                       "passed": sum(r["pass"] is True for r in cases.values()),
                       "before": before, "after": after}
            write_event(file, summary)
    return int(failed)


def mcnemar_exact(a, b):
    if len(a) != len(b):
        raise ValueError("McNemar requires equal-length paired scores")
    losses = sum(x and not y for x, y in zip(a, b))
    gains = sum(y and not x for x, y in zip(a, b))
    discordant = losses + gains
    return min(1.0, 2 * sum(math.comb(discordant, i) for i in range(min(losses, gains) + 1)) / 2**discordant)


def paired_bootstrap_ci(a, b, samples=2000, seed=42):
    if len(a) != len(b) or not a or samples <= 0:
        raise ValueError("bootstrap requires nonempty, equal-length paired scores and samples > 0")
    differences = [int(y) - int(x) for x, y in zip(a, b)]
    rng = random.Random(seed)
    n = len(differences)
    # Canonicalize pair order so the seeded Monte Carlo interval is invariant
    # to JSONL row order. The resampling unit is the paired task, not the run.
    differences.sort()
    estimates = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(samples))

    def percentile(p):
        pos = (samples - 1) * p
        i = int(pos)
        return estimates[i] + (estimates[min(i + 1, samples - 1)] - estimates[i]) * (pos - i)

    return percentile(0.025), percentile(0.975)


def performance(rows):
    rates = [r["decode_tok_s"] for r in rows if (r.get("decode_tok_s") or 0) > 0]
    # Estimate decode seconds from the server's reported per-case throughput;
    # use a token-weighted harmonic mean rather than averaging rates.
    weighted = [(r["completion_tokens"], r["decode_tok_s"]) for r in rows
                if (r.get("completion_tokens") or 0) > 0 and (r.get("decode_tok_s") or 0) > 0]
    return {"wall": sum(r["wall_s"] for r in rows),
            "length": sum(r["finish_reason"] == "length" for r in rows),
            "forced": sum(bool(r.get("think_budget_forced")) for r in rows),
            "median": statistics.median(rates) if rates else None,
            "aggregate": sum(t for t, _ in weighted) / sum(t / rate for t, rate in weighted) if weighted else None}


def swap_delta(events):
    summary = next((r for r in reversed(events) if r.get("event") == "summary"), {})
    before, after = (summary.get(k, {}).get("swap_used_mib") for k in ("before", "after"))
    return after - before if before is not None and after is not None else None


def compare(a_path, b_path):
    ae, be = read_events(a_path), read_events(b_path)
    ca, cb = latest_cases(ae), latest_cases(be)
    da, db = (next((r.get("signature", {}).get("dataset_sha256") for r in events
                    if r.get("event") == "start"), None) for events in (ae, be))
    if da and db and da != db:
        raise ValueError("cannot pair results from different frozen datasets")
    common = sorted(ca.keys() & cb.keys())
    if not common:
        raise ValueError("no completed task IDs in common")
    if any((ca[i]["suite"], ca[i]["category"]) != (cb[i]["suite"], cb[i]["category"]) for i in common):
        raise ValueError("suite or category mismatch for paired IDs")
    print(f"A={a_path}  B={b_path}; paired={len(common)}, A-only={len(ca)-len(common)}, B-only={len(cb)-len(common)}")
    print("Deltas are B - A; wall speedup is A/B. Overall excludes decode controls.")
    print("| Suite | Paired | Acc A/B (%) | Δ (pp) [95% CI] | McNemar p | Wall A/B (s) | Speedup | Length A/B | Forced A/B | Median tok/s A/B | Aggregate tok/s A/B |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    def fmt(x, digits=2):
        return "—" if x is None else f"{x:.{digits}f}"

    control_counts = None
    for suite in (*COUNTS, "controls16", "overall"):
        ids = [i for i in common if ca[i]["suite"] == suite
               or (suite == "overall" and ca[i]["suite"] != "controls16")]
        if not ids:
            continue
        ar, br = [ca[i] for i in ids], [cb[i] for i in ids]
        ap, bp = performance(ar), performance(br)
        acc = delta = p = "—"
        if suite != "controls16":
            scores_a, scores_b = ([r["pass"] for r in rows] for rows in (ar, br))
            if any(not isinstance(score, bool) for score in scores_a + scores_b):
                raise ValueError(f"missing boolean score in {suite}")
            lo, hi = paired_bootstrap_ci(scores_a, scores_b)
            mean_a, mean_b = statistics.mean(scores_a), statistics.mean(scores_b)
            acc = f"{100*mean_a:.2f}/{100*mean_b:.2f}"
            delta = f"{100*(mean_b-mean_a):+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
            p = f"{mcnemar_exact(scores_a, scores_b):.4g}"
        speed = f"{ap['wall']/bp['wall']:.3f}×" if bp["wall"] > 0 else "—"
        print(f"| {suite} | {len(ids)} | {acc} | {delta} | {p} | {ap['wall']:.2f}/{bp['wall']:.2f} | {speed} | "
              f"{ap['length']}/{bp['length']} | {ap['forced']}/{bp['forced']} | "
              f"{fmt(ap['median'])}/{fmt(bp['median'])} | {fmt(ap['aggregate'])}/{fmt(bp['aggregate'])} |")
        if suite == "controls16":
            control_counts = [sum(r["completion_tokens"] == 512 for r in rows) for rows in (ar, br)]
    if control_counts is not None:
        print(f"Controls reaching 512 tokens (A/B): {control_counts[0]}/{control_counts[1]}; "
              "`length` is expected for those controls.")
    print(f"Run-wide swap used delta (MiB): A={fmt(swap_delta(ae))}, B={fmt(swap_delta(be))} "
          "(first snapshot to latest summary, including any resume gap).")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true", help="freeze public tasks and write SHA-256 manifest")
    mode.add_argument("--run", action="store_true", help="run (or resume) an OpenAI-compatible benchmark")
    mode.add_argument("--compare", nargs=2, type=Path, metavar=("A.jsonl", "B.jsonl"))
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/smooth_public_run.jsonl")
    parser.add_argument("--slice", default="all", help="comma-separated; all includes controls16")
    for option in ("think-budget-reserve", "think-loop-min", "think-loop-rep", "think-loop-min-span",
                   "max-tokens-override", "quorum-min-agree"):
        parser.add_argument(f"--{option}", type=int, default=0)
    parser.add_argument("--think-loop-window", type=int, default=-1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--quorum-mode", default="", choices=("", "off", "auto", "mcq", "boxed"))
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args(argv)
    if (args.n < 1 or args.think_loop_window < -1 or not math.isfinite(args.temperature) or args.temperature < 0
            or min(args.think_budget_reserve, args.think_loop_min, args.think_loop_rep, args.think_loop_min_span,
                   args.max_tokens_override, args.quorum_min_agree) < 0):
        parser.error("invalid negative limit/temperature, nonfinite temperature, or n < 1")
    try:
        if args.build:
            build()
        elif args.run:
            return run(args)
        else:
            compare(*args.compare)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
