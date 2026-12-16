#!/usr/bin/env python3
"""Offline evidence selftest and opt-in cold-prefill benchmark on 24 repository queries."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import statistics
import time
import urllib.request
import uuid
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

if __package__:
    from .dep_compressor import (NORMALIZER_VERSION, Chunk, Document, compress, normalize_answer,
                                 render_chunks, split_documents)
    from .real_repo_cases import CASES, PACKS, Case
else:
    from dep_compressor import (NORMALIZER_VERSION, Chunk, Document, compress, normalize_answer,
                                render_chunks, split_documents)
    from real_repo_cases import CASES, PACKS, Case

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "results/v4_trackc_real_repo_cold_prefill.json"
DEFAULT_URL = "http://127.0.0.1:8000"
DEFAULT_MODEL = "qwen4-35b-a3b-turbo"
LENGTHS = {"16k": (60_000, 64_000, 68_000), "32k": (120_000, 128_000, 136_000)}
MODES = ("full", "bm25_q4", "dep_q4")
INSTRUCTION = "Use the supplied repository context. Return only the exact short answer, without explanation."
SOURCE_VALUE = re.compile(r"(?<!\w)([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)(?:[uUlLfF]+)?(?!\w)|\b[A-Za-z_]\w*\b")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


@dataclass(frozen=True)
class Input:
    documents: tuple[Document, ...]
    query: str


@dataclass(frozen=True)
class Prepared:
    prompt: Input
    full: str
    chunks: tuple[Chunk, ...]
    required: frozenset[tuple[str, int]]
    labels: tuple[dict, ...]


def source_tree(root=ROOT) -> dict[str, str]:
    extensions = {".py", ".h", ".cpp", ".mm", ".metal", ".sh", ".md"}
    paths = (p for folder in ("src", "shaders", "tools", "evals") for p in (root / folder).rglob("*")
             if p.suffix in extensions and p.is_file()
             and "prefill_compress" not in p.relative_to(root).parts)
    return {p.relative_to(root).as_posix(): p.read_text(encoding="utf-8") for p in sorted(paths)}


def build_input(pack: str, query: str, case_id: str, length: str, sources: dict[str, str]) -> Input:
    """Use only corpus packs and unmodified source text, never answer/evidence annotations."""
    low, target, high = LENGTHS[length]
    rng = random.Random(f"track-c-v1:{case_id}:{length}")
    documents = [Document(s.path, "".join(sources[s.path].splitlines(keepends=True)[s.first - 1:s.last]), s.first)
                 for s in PACKS[pack]]
    pack_paths = {d.path for d in documents}
    pool = sorted(p for p in sources if p not in pack_paths)
    rng.shuffle(pool)
    def size(doc: Document) -> int:
        return len(render_chunks(split_documents((doc,))))

    chars = sum(map(size, documents))
    require(chars < target, f"{case_id}: corpus pack exceeds {length} budget")
    leftover = []
    for path in pool:
        doc = Document(path, sources[path])
        doc_size = size(doc)
        if doc_size and chars + doc_size <= target:
            documents.append(doc)
            chars += doc_size
        elif doc_size:
            leftover.append(path)
        if chars >= target - 128:
            break
    if chars < target - 128:
        # Fill the residual with a line-aligned excerpt from one unused real file.
        for path in leftover:
            lines = sources[path].splitlines(keepends=True)
            start = rng.randrange(max(1, len(lines) // 2))
            end = start
            raw_len = 0
            while end < len(lines) and raw_len + len(lines[end]) <= target - chars:
                raw_len += len(lines[end])
                end += 1
            while end > start:
                doc = Document(path, "".join(lines[start:end]), start + 1)
                doc_size = size(doc)
                if chars + doc_size <= target:
                    if chars + doc_size >= low:
                        documents.append(doc)
                        chars += doc_size
                    break
                end -= 1
            if chars >= low:
                break
    rng.shuffle(documents)
    require(low <= chars <= high, f"{case_id}/{length}: context chars={chars}")
    return Input(tuple(documents), query)


def label_evidence(case: Case, chunks: tuple[Chunk, ...], sources: dict[str, str]):
    """Map independently labeled literal source lines to the resulting chunks."""
    terminal = case.evidence[-1].anchor
    candidates = [m[1] or m[0] for m in SOURCE_VALUE.finditer(terminal)]
    gold = normalize_answer(case.gold)
    whole_literal = re.fullmatch(r"[A-Za-z_][\w.-]*", case.gold) and re.search(
        rf"(?<![\w.-]){re.escape(case.gold)}(?![\w.-])", terminal)
    require(gold in map(normalize_answer, candidates) or bool(whole_literal),
            f"{case.id}: gold is not in the independently labeled terminal source anchor")
    labels, required = [], set()
    for evidence in case.evidence:
        text = sources[evidence.path]
        start = text.find(evidence.anchor)
        require(start >= 0 and text.find(evidence.anchor, start + 1) == -1,
                f"{case.id}: missing or ambiguous source anchor: {evidence}")
        first = text.count("\n", 0, start) + 1
        last = first + evidence.anchor.rstrip("\n").count("\n")
        overlaps = [c for c in chunks if c.path == evidence.path and c.start_line <= last and c.end_line >= first]
        require(evidence.anchor in "".join(c.text for c in overlaps), f"{case.id}: evidence absent from context: {evidence}")
        ids = [(c.path, c.index) for c in overlaps]
        required.update(ids)
        labels.append({**asdict(evidence), "lines": [first, last], "chunks": ids})
    require(len(required) >= 2, f"{case.id}: not a cross-chunk question")
    return frozenset(required), tuple(labels)


def prepare(case: Case, length: str, sources: dict[str, str]) -> Prepared:
    prompt = build_input(case.pack, case.query, case.id, length, sources)
    chunks = split_documents(prompt.documents)
    full = render_chunks(chunks)
    low, _, high = LENGTHS[length]
    require(low <= len(full) <= high, f"{case.id}/{length}: rendered chars={len(full)}")
    required, labels = label_evidence(case, chunks, sources)
    return Prepared(prompt, full, chunks, required, labels)


def select(prompt: Input, mode: str):
    """Deliberately no Case or Prepared argument. Time splitting, indexing, selection and rendering."""
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    if mode not in {"bm25_q4", "dep_q4", "dep_q8"}:
        raise ValueError(f"unknown compression mode: {mode}")
    chunks = compress(prompt.documents, prompt.query, mode="bm25" if mode == "bm25_q4" else "dep_closure",
                      target_ratio=0.125 if mode == "dep_q8" else 0.25)
    text = render_chunks(chunks)
    return text, chunks, (time.perf_counter_ns() - start) / 1e6, (time.process_time_ns() - cpu) / 1e6


def retained(required, chunks):
    return required.issubset((c.path, c.index) for c in chunks)


def selftest(sources):
    require(Counter(c.id.split("-")[0] for c in CASES) == {"py": 12, "cpp": 12}
            and len({c.id for c in CASES}) == 24, "invalid case inventory")
    require(normalize_answer("**96**") == "96" and normalize_answer("`kMaxSeq`") == "kMaxSeq", "normalizer drift")
    for length in LENGTHS:
        counts = Counter()
        times = []
        for case in CASES:
            item = prepare(case, length, sources)
            require(not re.search(rf"(?<!\w){re.escape(case.gold)}(?!\w)", case.query),
                    f"{case.id}: literal gold leaked into query")
            for mode in MODES[1:]:
                text, selected, _, cpu_ms = select(item.prompt, mode)
                require(text and len(selected) == max(1, len(item.chunks) // 4), f"{case.id}: bad compression budget")
                chosen = set(selected)
                require(tuple(c for c in item.chunks if c in chosen) == selected, f"{case.id}: invalid selection/order")
                keep = retained(item.required, selected)
                counts[mode] += keep
                if mode == "dep_q4":
                    times.append(cpu_ms)
                    require(cpu_ms < 50.0, f"{case.id}/{length}: compression CPU time {cpu_ms:.2f} ms >= 50 ms")
                    if not keep:
                        missing = item.required - {(c.path, c.index) for c in selected}
                        print(f"{case.id}/{length} dep_q4 miss: {[e for e in item.labels if missing.intersection(e['chunks'])]}")
        print(f"{length}: evidence retained full={len(CASES)}/{len(CASES)}, "
              + ", ".join(f"{m}={counts[m]}/{len(CASES)}" for m in MODES[1:])
              + f"; dep_q4 CPU median={statistics.median(times):.2f} ms, max={max(times):.2f} ms")
        require(counts["dep_q4"] / len(CASES) >= 0.95, f"{length}: dep_q4 evidence retention below 95%")
    print("SELFTEST PASS")
    return 0


def _events(lines):
    """Yield SSE data payloads, including multi-line events and final EOF data."""
    data = []
    for line in lines:
        field = line.rstrip(b"\r\n")
        if not field:
            if data:
                yield b"\n".join(data)
                data.clear()
        elif field.startswith(b"data:"):
            data.append(field[5:].removeprefix(b" "))
    if data:
        yield b"\n".join(data)


def read_stream(response, begin, timeout):
    first, usage, finish = None, None, None
    answer = []
    def timed_lines():
        for line in response:
            if (time.perf_counter_ns() - begin) / 1e9 > timeout:
                raise TimeoutError(f"stream exceeded {timeout}s")
            yield line

    for data in _events(timed_lines()):
        arrived = time.perf_counter_ns()
        if data.strip() == b"[DONE]":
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
            if first is None and (content or delta.get("reasoning_content") or delta.get("reasoning")):
                first = arrived
            if content:
                answer.append(content)
    else:
        raise RuntimeError("incomplete SSE stream (missing [DONE])")
    require(first is not None, "no output token received; TTFT is undefined")
    require(usage is not None, "missing usage; cold prefill not verified")
    details = usage.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens")
    require(type(cached) is int and cached == 0 and usage.get("prefix_cache_source") in (None, "none"),
            f"cold prefill not verified: cached_tokens={cached!r}, source={usage.get('prefix_cache_source')!r}")
    for key in ("prompt_tokens", "completion_tokens"):
        require(type(usage.get(key)) is int and usage[key] > 0, f"missing or invalid usage.{key}")
    return "".join(answer), first, usage, finish


def request(item, case, mode, endpoint, model, opener, timeout):
    pipeline_start = time.perf_counter_ns()
    if mode == "full":
        context, chosen, comp_ms, cpu_ms = item.full, item.chunks, 0.0, 0.0
    else:
        context, chosen, comp_ms, cpu_ms = select(item.prompt, mode)
    nonce = uuid.uuid4().hex
    payload = {
        "model": model, "messages": [
            {"role": "system", "content": f"[RUN_ID={nonce}]\n{INSTRUCTION}"},
            {"role": "user", "content": f"CONTEXT:\n{context}\nQUESTION: {item.prompt.query}"},
        ], "stream": True, "temperature": 0.0, "max_tokens": 128,
        "enable_thinking": False, "chat_template_kwargs": {"enable_thinking": False},
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(endpoint, data=json.dumps(payload, ensure_ascii=False).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "X-oMLX-Cache-Store": "off"})
    begin = time.perf_counter_ns()
    with opener.open(req, timeout=timeout) as response:
        answer, first, usage, finish = read_stream(response, begin, timeout)
    wire_ms = (first - begin) / 1e6
    native = usage.get("time_to_first_token")
    native_valid = type(native) in (int, float) and math.isfinite(native) and native > 0
    normalized = normalize_answer(answer)
    return {"nonce": nonce, "answer": answer, "normalized_answer": normalized,
            "correct": normalized == normalize_answer(case.gold),
            "evidence_retained": retained(item.required, chosen),
            "selected_chunks": [(c.path, c.index) for c in chosen] if mode != "full" else None,
            "context_chars": len(context), "compression_ms": comp_ms, "compression_cpu_ms": cpu_ms,
            "server_ttft_ms": native * 1000 if native_valid else wire_ms,
            "server_ttft_source": "usage.time_to_first_token" if native_valid else "client_sse_fallback",
            "request_to_first_token_ms": wire_ms, "total_cold_ttft_ms": (first - pipeline_start) / 1e6,
            "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
            "cached_tokens": usage["prompt_tokens_details"]["cached_tokens"],
            "prefix_cache_source": usage.get("prefix_cache_source"), "finish_reason": finish}


def summarize(rows, modes):
    fields = ("compression_ms", "server_ttft_ms", "total_cold_ttft_ms", "prompt_tokens")
    full_ms = statistics.median(row["modes"]["full"]["total_cold_ttft_ms"] for row in rows)
    report = {}
    for mode in modes:
        values = [row["modes"][mode] for row in rows]
        regressions = [row["id"] for row in rows if row["modes"]["full"]["correct"] and not row["modes"][mode]["correct"]]
        metrics = {f"median_{key}": statistics.median(v[key] for v in values) for key in fields}
        evidence_pct = 100 * sum(v["evidence_retained"] for v in values) / len(values)
        speedup = full_ms / metrics["median_total_cold_ttft_ms"]
        correct = sum(v["correct"] for v in values)
        report[mode] = {**metrics, "count": len(values), "correct": correct, "accuracy": correct / len(values),
                        "evidence_retention_pct": evidence_pct, "regressions_vs_full": len(regressions),
                        "regression_ids": regressions, "speedup_vs_full": speedup,
                        "verdict": None if mode == "full" else
                        "GO" if evidence_pct >= 95 and not regressions and speedup >= 3 else "KILL"}
    return report


def live(args, sources):
    # Validate all requested fixtures before contacting a server. Never retry or drop failures.
    fixtures = {length: [prepare(c, length, sources) for c in CASES] for length in args.lengths}
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    endpoint = args.base_url.rstrip("/")
    if not endpoint.endswith("/v1/chat/completions"):
        endpoint += "/v1/chat/completions"
    rows_by_length, summaries = {}, {}
    for length, items in fixtures.items():
        modes = (*MODES, "dep_q8") if length == "32k" and args.dep_q8 else MODES
        rows = []
        for i, (case, item) in enumerate(zip(CASES, items)):
            offset = i % len(modes)
            order = modes[offset:] + modes[:offset]
            row = {"id": case.id, "category": case.id.split("-")[0], "query": case.query,
                   "gold": case.gold, "evidence": item.labels, "request_order": order,
                   "context_sha256": hashlib.sha256(item.full.encode()).hexdigest(), "modes": {}}
            for mode in order:
                print(f"Running {length}/{case.id}/{mode}", flush=True)
                row["modes"][mode] = request(item, case, mode, endpoint, args.model, opener, args.timeout)
            rows.append(row)
        rows_by_length[length] = rows
        summaries[length] = summarize(rows, modes)
    verdicts = {mode: "GO" if all(summaries.get(length, {}).get(mode, {}).get("verdict") == "GO"
                                  for length in LENGTHS) else "KILL" for mode in MODES[1:]}
    result = {"endpoint": endpoint, "model": args.model, "normalizer_version": NORMALIZER_VERSION,
              "verdict": verdicts["dep_q4"], "verdicts": verdicts, "summary": summaries, "rows": rows_by_length}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("verdict", "verdicts", "summary")}, indent=2))
    print(f"Wrote {args.out}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    run = parser.add_mutually_exclusive_group(required=True)
    run.add_argument("--selftest", action="store_true", help="validate both lengths without any HTTP calls")
    run.add_argument("--live", action="store_true")
    parser.add_argument("--base-url", default=DEFAULT_URL)
    parser.add_argument("--lengths", default="16k,32k")
    parser.add_argument("--dep-q8", action="store_true", help="include an exploratory 32K eighth-budget run")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args(argv)
    args.lengths = tuple(part.strip().lower() for part in args.lengths.split(","))
    if set(args.lengths) - LENGTHS.keys() or len(set(args.lengths)) != len(args.lengths):
        parser.error("--lengths must list 16k and/or 32k once each")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    sources = source_tree()
    return selftest(sources) if args.selftest else live(args, sources)


if __name__ == "__main__":
    raise SystemExit(main())
