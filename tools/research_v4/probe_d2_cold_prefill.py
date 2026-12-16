#!/usr/bin/env python3
"""Query-conditioned cold-prefill compression benchmark (Dir 2)."""
from __future__ import annotations

import argparse
import ast
import json
import math
import re
import statistics
import sys
import time
import urllib.request
import uuid
from collections import Counter
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/v4_probe_d2_cold_prefill.json"
BASE = "http://127.0.0.1:8000/v1/chat/completions"
MODEL = "qwen4-35b-a3b-turbo"
MODES = ("full", "bm25_q4", "bm25_q8", "bm25_dep_q4")
INSTRUCTION = "Use the supplied context. Answer with ONLY the exact final value, no explanation."
CHUNK_COUNT = 25

FILL = (
    "The deployment review records ordinary operational details: workers drain requests before schema changes, metrics are sampled at one-minute intervals, and rollback remains available until the canary has completed.",
    "A maintenance note describes queue balancing, retry budgets, certificate rotation, and the separation between durable control-plane state and transient data-plane events.",
    "The service log reports stable throughput during a rolling restart; operators compare median and tail latency, inspect trace identifiers, and avoid changing two variables in one experiment.",
    "A design discussion covers immutable snapshots, bounded background compaction, cache invalidation, idempotent handlers, and careful validation of configuration before deployment.",
    "The incident retrospective recommends explicit ownership, reproducible builds, staged rollout, and dashboards that distinguish a missing heartbeat from delayed telemetry.",
    "The compiler report notes that deterministic serialization helps reproducibility, while compatibility tests cover old clients, malformed payloads, and partial network failure.",
    "Storage operators reconciled replica sizes before the weekly audit. They deferred the compaction window to avoid overlapping it with the scheduled export to long-term storage.",
)


def note(case_no, slot):
    return "\n".join(
        f"Review {case_no:02d}/{slot:02d}/{j}: {FILL[(case_no + slot + j) % len(FILL)]} "
        f"Shard {(slot * 3 + j) % 17:02d}: {12 + slot + j} samples, {j % 3} delayed, 0 dropped."
        for j in range(5)
    )


def make_case(case_id, category, case_no, query, gold, entries, evidence, *, code=False):
    chunks = []
    for slot in range(CHUNK_COUNT):
        background = note(case_no, slot)
        if code:
            background = "\n".join(f"# {line}" for line in background.splitlines())
        label, record = entries.get(slot, (f"operational-note-{slot:02d}", ""))
        chunks.append(f"\n--- {label} ---\n{record}\n{background}\n")
    return dict(id=case_id, category=category, body="".join(chunks), query=query, gold=gold,
                evidence=tuple(evidence))


def build_cases():
    cases = []
    for i, slot in enumerate((3, 11, 18, 23)):
        key = f"VANTA-{i + 1}"
        gold = f"release-{2027 + i}-Q{i + 2}-K{731 + i}"
        entries = {
            slot: ("signed-release-manifest", f"Verified manifest: subsystem {key} exact production release tag is {gold}."),
            (slot + 9) % CHUNK_COUNT: ("staging-manifest", f"The staging release tag for subsystem {key} is "
                                       f"release-{2026 + i}-Q{i + 1}-K{631 + i}; staging only."),
            (slot + 17) % CHUNK_COUNT: ("rejected-rollout", f"Subsystem {key} proposed production release tag "
                                        f"release-{2027 + i}-Q{i + 2}-K{531 + i} was rejected."),
        }
        query = f"What is the exact production release tag for subsystem {key}?"
        cases.append(make_case(f"needle-{i + 1}", "single_needle", i, query, gold, entries, (slot,)))

    for i, (crosswalk, appendix) in enumerate(((4, 20), (8, 24), (18, 2), (22, 6))):
        entity, code, archived = f"ORCHID-{i + 1}", f"BLUEFIN-{41 + i}", f"BLUEFIN-{91 + i}"
        gold = f"vault-key-{8200 + i}-M"
        entries = {
            crosswalk: ("registry-crosswalk", f"Under the current assignment, customer {entity} uses internal "
                        f"codename {code}. Its archived assignment used {archived}, which is inactive."),
            appendix: ("recovery-ledger", f"Recovery ledger row: {code} | {gold}"),
            (appendix + 3) % CHUNK_COUNT: ("legacy-ledger", f"Recovery ledger row: {archived} | vault-key-{7200 + i}-N"),
        }
        # Lexical distractors compete with the crosswalk without naming either of its destinations.
        for j, slot in enumerate(s for s in range(CHUNK_COUNT) if s not in entries):
            entries[slot] = (f"tenant-note-{slot:02d}", f"Customer IRIS-{10 + j}: the current assignment "
                             f"uses exact unlock value vault-key-{6000 + j}-P.")
        query = f"What exact unlock value should customer {entity} use under its current assignment?"
        cases.append(make_case(f"multihop-{i + 1}", "multi_hop", i + 4, query, gold, entries,
                               (crosswalk, appendix)))

    for i, (entry, helper, policy) in enumerate(((2, 13, 22), (8, 20, 3), (17, 3, 11), (22, 9, 17))):
        name = f"compute_{('amber', 'birch', 'coral', 'delta')[i]}"
        relay, klass = f"apply_ledger_{i}", f"LedgerPolicy{i + 1}"
        const, arg = 17 + i * 3, 5 + i
        gold = str(arg * const + 11)
        # Each definition is in a separate importable module: entry -> relay -> policy.
        entries = {
            entry: (f"module_{entry:02d}", f"from module_{helper:02d} import {relay}\n\n"
                    f"def {name}(value={arg}):\n    return {relay}(value)\n"),
            helper: (f"module_{helper:02d}", f"from module_{policy:02d} import {klass}\n\n"
                     f"def {relay}(amount):\n    return {klass}().normalize(amount)\n"),
            policy: (f"module_{policy:02d}", f"class {klass}:\n    OFFSET = {const}\n\n"
                     "    def normalize(self, n):\n        return n * self.OFFSET + 11\n"),
        }
        for slot in range(CHUNK_COUNT):
            if slot not in entries:
                entries[slot] = (f"module_{slot:02d}", f"def compute_sample_{slot}(value={slot % 7 + 1}):\n"
                                 '    """Return an exact integer with a default argument for this module."""\n'
                                 f"    return value * {slot + 2} + 9\n")
        query = f"What exact integer does {name}() return with its default argument?"
        cases.append(make_case(f"code-dependency-{i + 1}", "code_dependency", i + 8, query,
                               gold, entries, (entry, helper, policy), code=True))
    return cases


# Recognize only complete chunk headers at line boundaries; never splice into a chunk.
HEADER = re.compile(r"(?=\n--- [\w-]+ ---\n)")
WORD = re.compile(r"[A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)*")
STRUCTURED = re.compile(r"[A-Z]{2,}(?:-[A-Z0-9]+)*|[A-Za-z]*[a-z][A-Z]\w*|\w+_\w+")
PY_DEFINITION = re.compile(
    r"^[ \t]*(?:(?:async\s+)?def\s+(\w+)|class\s+(\w+)|([A-Z][A-Z0-9_]*)(?:[ \t]*:[^=\n]+)?[ \t]*=)", re.M,
)
PY_CALL = re.compile(r"\b([A-Za-z_]\w*)\s*\(")


def split_chunks(text):
    return [part for part in HEADER.split(text) if part.strip()]


def terms(text):
    return WORD.findall(text.lower())


class BM25:
    def __init__(self, chunks):
        self.docs = [Counter(terms(chunk)) for chunk in chunks]
        lengths = [sum(doc.values()) for doc in self.docs]
        avg = statistics.mean(lengths) or 1
        self.norms = [1.2 * (0.25 + 0.75 * length / avg) for length in lengths]
        self.df = Counter(term for doc in self.docs for term in doc)
        self.idf = {term: math.log1p((len(chunks) - df + 0.5) / (df + 0.5))
                    for term, df in self.df.items()}

    def scores(self, weighted_terms):
        query = [(term, weight * self.idf[term] * 2.2)
                 for term, weight in weighted_terms.items() if term in self.idf]
        return [sum(weight * doc[term] / (doc[term] + norm) for term, weight in query if term in doc)
                for doc, norm in zip(self.docs, self.norms)]


def python_symbols(chunk):
    """Index Python symbols without relying on fixture labels or gold metadata."""
    source = chunk.split("\n", 2)[2] if HEADER.match(chunk) else chunk
    matches = PY_DEFINITION.findall(source)
    if not matches:
        return set(), set()
    try:
        tree = ast.parse(source)
    except SyntaxError:  # Mixed prose/snippets or incomplete Python.
        definitions = {name for groups in matches for name in groups if name}
        return definitions, set(PY_CALL.findall(source))

    definitions, references = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            definitions.add(node.name)
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store) and node.id.isupper():
                definitions.add(node.id)
            elif isinstance(node.ctx, ast.Load):
                references.add(node.id)
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            references.add(node.attr)
    return definitions, references


def dependency_selection(chunks, index, query, scores, ranked, budget):
    symbols = [python_symbols(chunk) for chunk in chunks]
    all_definitions = set().union(*(defs for defs, _ in symbols))
    entities = [{token.lower() for token in WORD.findall(chunk) if STRUCTURED.fullmatch(token)}
                for chunk in chunks]
    query_symbols = set(WORD.findall(query))
    query_terms = set(terms(query))
    # Prefer query-named definitions, but leave room for both expansion hops.
    seed_count = max(1, budget // 3)
    seeds = sorted(ranked, key=lambda i: (len(symbols[i][0] & query_symbols), scores[i]), reverse=True)
    frontier = seeds[:seed_count]
    selected = set(frontier)
    expansion = Counter()
    dependencies = set()
    for hop in range(2):
        for i in frontier:
            defs, refs = symbols[i]
            dependencies.update((refs - defs) & all_definitions)
            expansion |= Counter({t: 1 for t in index.docs[i] if len(t) >= 4 and 2 <= index.df[t] <= 3})
            expansion |= Counter({t: 3 for t in entities[i] if index.df[t] > 1})
        expansion |= Counter({name.lower(): 6 for name in dependencies})

        # First resolve exact Python definitions; then use expanded BM25 to find references
        # and entity links. Original-query relevance breaks ties but cannot swamp the links.
        hop_scores = index.scores({t: w for t, w in expansion.items() if t not in query_terms})
        candidates = sorted(
            (i for i in ranked if i not in selected and (hop_scores[i] or symbols[i][0] & dependencies)),
            key=lambda i: (len(symbols[i][0] & dependencies), hop_scores[i], scores[i]), reverse=True,
        )
        slots = budget - len(selected)
        if hop == 0:
            slots //= 2  # A first-hop distractor must not crowd out second-hop evidence.
        frontier = candidates[:slots]
        selected.update(frontier)

    for i in ranked:
        if len(selected) == budget:
            break
        selected.add(i)
    return selected


def compress(case, mode):
    start = time.perf_counter_ns()
    if mode == "full":
        return case["body"], 0.0, None  # Identity baseline has no compression stage.
    if mode not in MODES:
        raise ValueError(f"unknown compression mode: {mode}")
    chunks = split_chunks(case["body"])
    query = case["query"]
    index = BM25(chunks)
    scores = index.scores(Counter(terms(query)))
    ranked = sorted(range(len(chunks)), key=lambda i: (-scores[i], i))
    budget = max(1, len(chunks) // (8 if mode == "bm25_q8" else 4))
    if mode == "bm25_dep_q4":
        selected = dependency_selection(chunks, index, query, scores, ranked, budget)
    else:
        selected = ranked[:budget]  # Pure BM25: original query only, including for ties.
    chosen = sorted(selected)
    text = "".join(chunks[i] for i in chosen)
    return text, (time.perf_counter_ns() - start) / 1e6, chosen


def retained(case, chosen):
    return chosen is None or set(case["evidence"]).issubset(chosen)


THINK = re.compile(r"<think\s*>.*?</think\s*>", re.I | re.S)


def normalize_answer(text):
    return " ".join(THINK.sub("", text).split()).casefold()


def selftest():
    cases = build_cases()
    assert len(cases) == 12
    counts = Counter()
    for case in cases:
        chunks = split_chunks(case["body"])
        chars = len(case["body"]) + len(case["query"])
        assert 24000 <= chars <= 42000, (case["id"], chars)
        assert len(chunks) == CHUNK_COUNT and "".join(chunks) == case["body"], case["id"]
        # Verify the generated entry actually executes across the 3 separate modules.
        if case["category"] == "code_dependency":
            name = next(token for token in WORD.findall(case["query"]) if token.startswith("compute_"))
            modules = {i: ModuleType(f"module_{i:02d}") for i in case["evidence"]}
            assert all(module.__name__ not in sys.modules for module in modules.values())
            try:
                for i, module in reversed(list(modules.items())):
                    sys.modules[module.__name__] = module
                    exec(chunks[i].split("\n", 2)[2], vars(module))
                entry_module = modules[case["evidence"][0]]
                assert str(getattr(entry_module, name)()) == case["gold"]
            finally:
                for module in modules.values():
                    sys.modules.pop(module.__name__, None)
        for mode in MODES:
            text, ms, chosen = compress(case, mode)
            assert ms < 25, (case["id"], mode, ms)
            if chosen is not None:
                assert len(chosen) == CHUNK_COUNT // (8 if mode == "bm25_q8" else 4)
                assert text == "".join(chunks[i] for i in sorted(set(chosen)))
            keep = retained(case, chosen)
            counts[mode] += keep
            assert mode != "bm25_dep_q4" or keep, (case["id"], mode, chosen, case["evidence"])
            print(f"{case['id']} {mode}: chars={chars} retained={keep} compression_ms={ms:.2f}")
    assert normalize_answer(" <think>decoy\nvalue</THINK>\n Exact   Tag  ") == "exact tag"
    print("Retention: " + ", ".join(f"{mode}={counts[mode]}/{len(cases)}" for mode in MODES))
    print("SELFTEST PASS")
    return 0


def read_stream(response, begin, timeout):
    first, usage, finish = None, {}, None
    answer = []
    for line in response:
        arrived = time.perf_counter_ns()
        if (arrived - begin) / 1e9 > timeout:
            raise TimeoutError(f"stream exceeded {timeout}s")
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        row = json.loads(data)
        if "error" in row:
            raise RuntimeError(f"server SSE error: {row['error']}")
        usage = row.get("usage") or usage
        for choice in row.get("choices") or []:
            if choice.get("index", 0) != 0:
                continue
            finish = choice.get("finish_reason") or finish
            delta = choice.get("delta") or {}
            content = delta.get("content")
            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            if first is None and (content or reasoning):
                first = (arrived - begin) / 1e6
            if content:
                answer.append(content)
    else:
        raise RuntimeError("incomplete SSE stream (missing [DONE])")
    if first is None:
        raise RuntimeError("SSE stream produced no content or reasoning token; TTFT is undefined")
    return "".join(answer), first, usage, finish


def request(case, mode, base_url, opener):
    context, comp_ms, chosen = compress(case, mode)
    nonce = f"[RUN_ID={uuid.uuid4()}]"
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": f"{nonce}\n{INSTRUCTION}"},
            {"role": "user", "content": f"CONTEXT:\n{context}\nQUESTION: {case['query']}"},
        ],
        "stream": True,
        "temperature": 0.0,
        "max_tokens": 128,
        # server.mm consumes the top-level flag; also send the standard template option.
        "enable_thinking": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream_options": {"include_usage": True},
    }
    # A nonce defeats reuse of the long context; the native bypass also prevents reuse
    # of template/nonce-prefix tokens and disables both cache restore and cache save.
    req = urllib.request.Request(base_url, data=json.dumps(payload).encode("utf-8"), method="POST",
                                 headers={"Content-Type": "application/json", "X-oMLX-Cache-Store": "off"})
    timeout = 300
    begin = time.perf_counter_ns()
    with opener.open(req, timeout=timeout) as response:
        answer, server_ms, usage, finish = read_stream(response, begin, timeout)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    source = usage.get("prefix_cache_source")
    if cached != 0 or source not in (None, "none"):
        raise RuntimeError(f"cold prefill not verified: cached_tokens={cached!r}, cache_source={source!r}")
    if any(usage.get(key) is None for key in ("prompt_tokens", "completion_tokens")):
        raise RuntimeError("SSE stream did not report prompt/completion token counts")
    normalized = normalize_answer(answer)
    return {"run_id": nonce, "answer": answer, "normalized_answer": normalized,
            "correct": normalized == normalize_answer(case["gold"]), "retained": retained(case, chosen),
            "selected_chunks": chosen, "compression_ms": comp_ms, "server_ttft_ms": server_ms,
            "total_cold_ttft_ms": comp_ms + server_ms, "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"], "cached_tokens": cached,
            "prefix_cache_source": source, "finish_reason": finish}


def metrics(rows, mode, full_ms):
    values = [row["modes"][mode] for row in rows]
    count = len(values)
    correct = sum(value["correct"] for value in values)
    median_ms = statistics.median(value["total_cold_ttft_ms"] for value in values)
    regressions = [row["id"] for row in rows if row["modes"]["full"]["correct"] and not row["modes"][mode]["correct"]]
    return {"accuracy": correct / count, "correct": correct, "count": count,
            "median_total_cold_ttft_ms": median_ms, "speedup_vs_full": full_ms / median_ms,
            "regressions_vs_full": len(regressions), "regression_ids": regressions}


def summarize(rows):
    categories = sorted({row["category"] for row in rows})
    groups = {cat: [row for row in rows if row["category"] == cat] for cat in categories}
    full_ms = statistics.median(row["modes"]["full"]["total_cold_ttft_ms"] for row in rows)
    category_full_ms = {cat: statistics.median(row["modes"]["full"]["total_cold_ttft_ms"] for row in group)
                        for cat, group in groups.items()}
    summary = {}
    for mode in MODES:
        summary[mode] = metrics(rows, mode, full_ms)
        summary[mode]["categories"] = {cat: metrics(group, mode, category_full_ms[cat]) for cat, group in groups.items()}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--base-url", default=BASE, help="chat completions endpoint URL")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if args.selftest:
        return selftest()

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    rows = []
    for i, case in enumerate(build_cases()):
        # Rotate mode order so each mode occupies every request slot within each category.
        offset = i % len(MODES)
        order = MODES[offset:] + MODES[:offset]
        row = {"id": case["id"], "category": case["category"], "gold": case["gold"],
               "required_chunks": case["evidence"], "request_order": order, "modes": {}}
        for mode in order:
            print(f"Running {case['id']} {mode}", flush=True)
            row["modes"][mode] = request(case, mode, args.base_url, opener)
        rows.append(row)

    summary = summarize(rows)
    speedups = {mode: summary[mode]["speedup_vs_full"] for mode in MODES[1:]}
    verdicts = {mode: "GO" if speedups[mode] >= 3.0 and summary[mode]["regressions_vs_full"] == 0 else "KILL"
                for mode in MODES[1:]}
    go = "GO" in verdicts.values()
    verdict = "GO" if go else "KILL"
    result = {"model": MODEL, "base_url": args.base_url, "prompts": rows, "summary": summary,
              "speedup_vs_full": speedups, "go": go, "verdict": verdict, "verdicts": verdicts}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "verdict": verdict, "verdicts": verdicts,
                      "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
