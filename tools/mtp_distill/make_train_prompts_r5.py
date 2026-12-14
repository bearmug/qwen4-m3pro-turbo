#!/usr/bin/env python3
"""R5 corpus: 200 fresh, deterministic, hard prompts (160 train + 40 val, max_new=128) tokenized through the REAL Qwen4
low-effort chat encoder (tools/qwen4_chat_helper.py, reasoning_effort="low" -- identical to R1-R3).

Categories (train/val): coding 40/10, multi-step reasoning 32/8, strict JSON 28/7, tool calling 28/7, technical analysis 32/8.
The jsonl file lists the 160 train rows first and the 40 val rows LAST, so `dump_mtp_traces` emits traces in the same order and the
R5 trainer holds out the LAST 40 traces (`--val-count 40`).

Schema per line (superset of what dump_mtp_traces.mm reads): {"id", "prompt_ids", "max_new": 128, "category", "split",
"starts_in_think", "messages", "tools"}.

Contamination audit (hard fail, zero tolerance): exact / containment / 6-word-shingle overlap against
  evals/phase2_release_240.json, evals/phase2_fast_50.json and qwen4_holdout_v1.json
  ($QWEN4_HOLDOUT_PATH, else <cold-selector-sprint>/qwen4_holdout_v1.json).

  python make_train_prompts_r5.py --seed 5 --out artifacts/prompts_mtp_train_r5.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_train_prompts as P  # noqa: E402

REPO = HERE.parent.parent
HELPER = P.HELPER
MAX_NEW = 128
N_TRAIN, N_VAL = 160, 40
VAL_PER_CAT = {"coding": 10, "reasoning": 8, "json": 7, "tool_call": 7, "analysis": 8}
N_PER_CAT = {"coding": 50, "reasoning": 40, "json": 35, "tool_call": 35, "analysis": 40}
EVAL_FILES = ("evals/phase2_release_240.json", "evals/phase2_fast_50.json")
DEFAULT_HOLDOUT = P.DEFAULT_HOLDOUT
KNOWN_MODEL_DIR = P.DEFAULT_MODEL_DIR
MAX_PROMPT_TOK = 1500


# --------------------------------------------------------------------------------------------------------------
# coding (50): 25 hard problem specs x 2 (language, deliverable) draws; val holds out 5 whole specs
# --------------------------------------------------------------------------------------------------------------
CODE_TASKS = [
    "an interval tree supporting insert, delete and stabbing queries in O(log n) with augmented max-endpoints",
    "a lock-free single-producer single-consumer ring buffer with explicit memory-ordering arguments",
    "a streaming JSON tokenizer that resumes correctly when a chunk boundary falls inside a string escape or a surrogate pair",
    "a copy-on-write persistent vector with structural sharing and O(log32 n) updates",
    "a hierarchical timing wheel that fires one million timers with amortized O(1) insert and cancel",
    "a diff algorithm (Myers O(ND)) that outputs a minimal edit script and a unified-diff renderer",
    "a bounded priority work scheduler with per-tenant fairness (deficit round robin) and starvation tests",
    "an LRU-K cache with ghost entries that resists one-shot scan pollution",
    "a topological sorter that reports every cycle it finds with the exact edge path, not just a boolean",
    "a regex-subset matcher (literals, '.', '*', '+', '?', alternation) compiled to a Thompson NFA with lazy DFA caching",
    "a two-phase-commit coordinator simulator with injectable crashes and a recovery log",
    "a rolling-hash (Rabin-Karp) multi-pattern searcher that stays correct under hash collisions",
    "a consistent-hash ring with virtual nodes, weighted capacity and minimal key movement on rebalance",
    "a UTF-8 decoder that rejects overlong encodings, surrogates and truncated tails, and reports byte offsets",
    "a sparse matrix in CSR form with multiplication, transpose and an in-place row-normalize operation",
    "a cron-expression parser and next-fire-time calculator that handles DST gaps and overlaps",
    "a token-bucket plus sliding-window-log hybrid rate limiter with monotonic-clock injection for testing",
    "a B+tree page layout serializer with checksums, slotted pages and split/merge on underflow",
    "a MapReduce-style external merge sort that sorts 50 GB with 512 MB of RAM and verifies stability",
    "a dependency resolver (PubGrub-style) that explains conflicts in human-readable terms",
    "a Bloom filter with counting deletes, a false-positive-rate estimator and serialization versioning",
    "a Raft log-replication follower that handles conflicting entries, term changes and snapshot installs",
    "a skip list with deterministic seeded levels, range iterators and concurrent-readers safety notes",
    "a PNG-style scanline filter encoder/decoder (Sub, Up, Average, Paeth) with property-based round-trip tests",
    "an arbitrary-precision decimal type with correct banker's rounding, comparison and string parsing",
]
LANGS = ["Python 3.12", "Rust", "Go", "TypeScript", "C++20", "Java 21", "Kotlin", "Swift", "Zig", "C#"]
DELIVERABLES = [
    "Provide the full implementation, state the time and space complexity of each public operation, and list the invariants you maintain.",
    "Give the implementation plus four adversarial tests (name, input, expected output) that target the trickiest boundary behaviour.",
    "First list the three subtle bugs a naive version would have, then provide a corrected implementation with comments on each fix.",
]


def gen_coding(rng: random.Random, n: int) -> list[dict]:
    """Exactly 2 prompts (distinct languages + deliverables) per problem spec; `group` = spec index (val splits by spec)."""
    out = []
    for gi, t in enumerate(CODE_TASKS):
        for l in rng.sample(LANGS, 2):
            out.append({"category": "coding", "group": gi, "text": f"Implement {t} in {l}. {rng.choice(DELIVERABLES)}", "tools": None})
    assert len(out) == n, (len(out), n)
    return out


# --------------------------------------------------------------------------------------------------------------
# multi-step reasoning (40): parameterised problem generators (fresh numbers every seed)
# --------------------------------------------------------------------------------------------------------------
def r_pipes(rng):
    a, b, c = rng.sample(range(3, 19), 3)
    h = rng.choice([1, 2, 3])
    return (f"A tank is filled by pipe A in {a} hours and by pipe B in {b} hours, while drain C empties a full tank in {c} hours. "
            f"All three are opened together on an empty tank, but after {h} hour(s) pipe B is closed. How long in total until the tank is full? "
            "Work in exact fractions, show every step, and verify the answer by substitution.")


def r_loan(rng):
    p, r, n = rng.choice([12000, 18500, 24000, 36500]), rng.choice([3.6, 4.8, 6.0, 7.2]), rng.choice([24, 36, 48, 60])
    k = rng.choice([6, 9, 12])
    return (f"A loan of {p} at {r}% nominal annual interest, compounded monthly, is repaid in {n} equal monthly payments. "
            f"Derive the payment formula, compute the payment, then compute the remaining balance after payment {k} and how much of payment {k+1} is interest. "
            "Keep intermediate values to 6 significant digits.")


def r_perm(rng):
    n, k = rng.choice([7, 8, 9]), rng.choice([2, 3])
    return (f"{n} people (including Ana and Bo) sit in a row of {n} chairs. In how many arrangements do Ana and Bo sit at least {k} seats apart "
            f"AND neither of them occupies an end chair? Count by complementary counting and then cross-check with a direct case analysis on Ana's position.")


def r_crt(rng):
    ms = rng.choice([(5, 7, 9), (4, 9, 11), (7, 8, 11), (5, 8, 13)])
    rs = [rng.randrange(1, m) for m in ms]
    return (f"Find the smallest positive integer x with x ≡ {rs[0]} (mod {ms[0]}), x ≡ {rs[1]} (mod {ms[1]}) and x ≡ {rs[2]} (mod {ms[2]}). "
            "Use the Chinese Remainder Theorem constructively (compute each modular inverse explicitly), then also give the general solution set.")


def r_bayes(rng):
    prev, sens, spec = rng.choice([0.5, 1, 2, 4]), rng.choice([90, 95, 98]), rng.choice([90, 95, 99])
    return (f"A screening test has sensitivity {sens}% and specificity {spec}%, and the condition's prevalence is {prev}%. "
            "A patient tests positive twice with independent repeat tests. Compute the posterior probability of the condition after one and after two positives with Bayes' rule, "
            "and explain which assumption (independence given status) could break this in practice.")


def r_cpm(rng):
    d = {t: rng.randint(2, 9) for t in "ABCDEFG"}
    return (f"A project has tasks with durations (days) {', '.join(f'{k}={v}' for k, v in d.items())} and dependencies A→C, B→C, C→E, B→D, D→F, E→G, F→G. "
            "Compute earliest start/finish, latest start/finish, slack for every task, and the critical path. Then say which single task, if shortened by one day, shortens the project.")


def r_knights(rng):
    names = rng.sample(["Ada", "Ben", "Cy", "Dee", "Eli", "Fay", "Gus", "Hal"], 4)
    return (f"On an island every person is either a knight (always truthful) or a knave (always lies). {names[0]} says: '{names[1]} is a knave.' "
            f"{names[1]} says: 'Exactly one of {names[2]} and {names[3]} is a knight.' {names[2]} says: '{names[0]} and I are of the same type.' "
            f"{names[3]} says: 'I am a knave or {names[0]} is a knight.' Determine every person's type, enumerating cases systematically and checking each statement.")


def r_dice(rng):
    s, cap = rng.choice([5, 6, 7]), rng.choice([2, 3, 4])
    return (f"You roll a fair six-sided die repeatedly and add the results; you stop as soon as the running total is at least {s + 4}, "
            f"or immediately if you roll a 1 (then you get nothing). You may also cap yourself at {cap} rolls (payout = final total only if you stopped by reaching the target). "
            "Set up the recursion for the probability of reaching the target, compute it, and give the expected number of rolls.")


REASON_GENS = [r_pipes, r_loan, r_perm, r_crt, r_bayes, r_cpm, r_knights, r_dice]


def gen_reasoning(rng: random.Random, n: int) -> list[dict]:
    out, seen = [], set()
    i = 0
    while len(out) < n:
        g = REASON_GENS[i % len(REASON_GENS)]
        i += 1
        t = g(rng)
        if t in seen:
            continue
        seen.add(t)
        out.append({"category": "reasoning", "text": t, "tools": None})
    return out


# --------------------------------------------------------------------------------------------------------------
# strict JSON (35)
# --------------------------------------------------------------------------------------------------------------
FIRST = ["Mira", "Tomas", "Ilse", "Kofi", "Anya", "Raul", "Noor", "Jun", "Petra", "Oskar", "Lena", "Dmitri", "Yara", "Felix"]
LAST = ["Okafor", "Lindqvist", "Marchetti", "Haddad", "Novak", "Takeda", "Brandt", "Costa", "Ivanova", "Reyes"]
CITIES = ["Porto", "Tartu", "Leeds", "Osaka", "Quito", "Brno", "Lyon", "Perth", "Accra", "Split"]
ITEMS = ["USB-C hub", "standing desk mat", "mechanical keyboard", "noise-cancelling headset", "27-inch monitor", "cable organiser", "webcam", "laptop stand"]
SVC = ["auth-gateway", "ledger-sync", "search-indexer", "media-transcoder", "notify-worker", "billing-api"]


def j_invoice(rng):
    rows = [(rng.choice(ITEMS), rng.randint(1, 6), round(rng.uniform(7, 240), 2)) for _ in range(rng.randint(3, 5))]
    txt = "; ".join(f"{q} x {it} @ {p:.2f} EUR" for it, q, p in rows)
    return (f"Invoice INV-{rng.randint(1000, 9999)} for {rng.choice(FIRST)} {rng.choice(LAST)} ({rng.choice(CITIES)}), issued {rng.randint(2023, 2025)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}: {txt}. VAT {rng.choice([19, 21, 23])}% applies to all lines.\n\n"
            "Return ONLY a JSON object with keys invoice_id (string), customer (object: name, city), issued (ISO date), lines (array of {sku_text, qty:int, unit_price:number, line_total:number}), "
            "subtotal, vat_amount, total. Compute every number exactly to 2 decimals; no commentary.")


def j_logs(rng):
    lines = []
    for _ in range(rng.randint(4, 6)):
        lines.append(f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d} {rng.choice(['INFO', 'WARN', 'ERROR'])} {rng.choice(SVC)} req={rng.randint(10**5, 10**6)} latency_ms={rng.randint(3, 4000)} status={rng.choice([200, 200, 429, 500, 503])}")
    return ("Parse these log lines:\n" + "\n".join(lines) + "\n\nEmit a single JSON array (no prose) of objects {time, level, service, request_id:int, latency_ms:int, status:int, slow:bool} "
            "where slow is true iff latency_ms > 1000, followed by NOTHING else. Preserve input order.")


def j_resume(rng):
    nm = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    return (f"{nm} — {rng.randint(3, 15)} years as a backend engineer; led a team of {rng.randint(3, 9)} at {rng.choice(['Nimbus', 'Quarry', 'Halcyon', 'Bluefen'])}; stack: {', '.join(rng.sample(['Go', 'Rust', 'Postgres', 'Kafka', 'Redis', 'gRPC', 'Terraform', 'Python'], 4))}; "
            f"MSc {rng.choice(['Computer Science', 'Applied Mathematics'])} {rng.randint(2005, 2018)}; open to relocation: {rng.choice(['yes', 'no'])}.\n\n"
            "Convert this into JSON conforming to {name:string, years_experience:int, leadership:{team_size:int, employer:string}, skills:string[] (lowercase, sorted), education:{degree:string, field:string, year:int}, relocation:boolean}. "
            "Output the JSON only. If a field is missing, use null instead of guessing.")


def j_errors(rng):
    codes = rng.sample([400, 401, 403, 404, 409, 422, 429, 500, 502, 503], 5)
    return (f"Design an error taxonomy for an HTTP API that returns these statuses: {codes}. Output ONLY JSON: an object with 'version':1 and 'errors' as an array; each element has "
            "'status', 'code' (SCREAMING_SNAKE_CASE, unique), 'retryable' (bool), 'client_action' (enum: fix_request | reauthenticate | backoff_retry | contact_support) and 'example_body' (an object matching RFC 9457 problem details). "
            "Make 'retryable' consistent with 'client_action'.")


def j_calendar(rng):
    ev = [f"{rng.choice(['Mon', 'Tue', 'Wed', 'Thu', 'Fri'])} {rng.randint(8, 17)}:{rng.choice(['00', '15', '30', '45'])} for {rng.choice([30, 45, 60, 90])} min — {rng.choice(['design sync', 'incident review', 'hiring panel', 'roadmap check', '1:1 with ' + rng.choice(FIRST)])}" for _ in range(4)]
    return ("Here is a week of meeting requests: " + " | ".join(ev) + ".\n\nProduce JSON ONLY: {\"events\":[{\"title\",\"weekday\",\"start\":\"HH:MM\",\"end\":\"HH:MM\",\"duration_min\":int}], \"conflicts\":[[title_a,title_b]]} "
            "listing every pair of overlapping events in 'conflicts'. Compute end times carefully.")


def j_config(rng):
    return (f"This config is invalid for the schema {{port:int 1-65535, workers:int>=1, tls:{{enabled:bool, cert:string required if enabled}}, upstreams:string[] non-empty}}:\n"
            f"{{\"port\": \"{rng.randint(1000, 9000)}\", \"workers\": {rng.choice([0, -2])}, \"tls\": {{\"enabled\": \"{rng.choice(['yes', 'true'])}\"}}, \"upstreams\": []}}\n\n"
            "Return JSON ONLY with keys 'violations' (array of {path, rule, found}) and 'fixed' (a corrected config that validates; use placeholder 'REPLACE_ME' for values you cannot know).")


def j_catalog(rng):
    items = [f"{rng.choice(ITEMS)} {rng.choice(['(black)', '- silver', 'white', 'GREY'])} {rng.randint(15, 300)}.{rng.randint(0, 99):02d}$" for _ in range(4)]
    return ("Normalise these raw catalogue strings: " + " || ".join(items) + ".\n\nEmit ONLY a JSON array of {name (title case, no colour), colour (lowercase), price_usd (number), price_cents (int)} and make price_cents exactly price_usd*100. "
            "Do not wrap in markdown fences.")


JSON_GENS = [j_invoice, j_logs, j_resume, j_errors, j_calendar, j_config, j_catalog]


def gen_json(rng: random.Random, n: int) -> list[dict]:
    out, seen, i = [], set(), 0
    while len(out) < n:
        t = JSON_GENS[i % len(JSON_GENS)](rng)
        i += 1
        if t not in seen:
            seen.add(t)
            out.append({"category": "json", "text": t, "tools": None})
    return out


# --------------------------------------------------------------------------------------------------------------
# tool calling (35): 7 tool sets x 5 drawn requests
# --------------------------------------------------------------------------------------------------------------
def _fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {"type": "object", "properties": props, "required": req}}}


T_DB = [_fn("sql_query", "Run a read-only SQL query against the analytics warehouse", {"query": {"type": "string"}, "limit": {"type": "integer"}}, ["query"]),
        _fn("describe_table", "Return the column names and types of a table", {"table": {"type": "string"}}, ["table"])]
T_GIT = [_fn("git_log", "List commits touching a path", {"path": {"type": "string"}, "since": {"type": "string"}, "max_count": {"type": "integer"}}, ["path"]),
         _fn("git_blame", "Show who last changed each line of a file", {"file": {"type": "string"}, "start": {"type": "integer"}, "end": {"type": "integer"}}, ["file"]),
         _fn("git_diff", "Unified diff between two refs", {"base": {"type": "string"}, "head": {"type": "string"}}, ["base", "head"])]
T_HTTP = [_fn("http_request", "Perform an HTTP request and return status, headers and body", {"method": {"type": "string", "enum": ["GET", "POST", "PUT", "DELETE"]}, "url": {"type": "string"}, "json_body": {"type": "object"}}, ["method", "url"])]
T_K8S = [_fn("kubectl_get", "Get Kubernetes resources", {"kind": {"type": "string"}, "namespace": {"type": "string"}, "selector": {"type": "string"}}, ["kind"]),
         _fn("kubectl_logs", "Fetch container logs", {"pod": {"type": "string"}, "namespace": {"type": "string"}, "tail": {"type": "integer"}}, ["pod"])]
T_FS = [_fn("grep_files", "Search file contents with a regex", {"pattern": {"type": "string"}, "directory": {"type": "string"}, "glob": {"type": "string"}}, ["pattern"]),
        _fn("read_lines", "Read a line range from a file", {"path": {"type": "string"}, "start": {"type": "integer"}, "end": {"type": "integer"}}, ["path", "start", "end"])]
T_MAIL = [_fn("search_inbox", "Search emails", {"from": {"type": "string"}, "subject_contains": {"type": "string"}, "after": {"type": "string"}}, []),
          _fn("create_calendar_event", "Create a calendar entry", {"title": {"type": "string"}, "start": {"type": "string"}, "duration_min": {"type": "integer"}, "attendees": {"type": "array", "items": {"type": "string"}}}, ["title", "start"])]
T_CALC = [_fn("convert_units", "Convert a quantity between units", {"value": {"type": "number"}, "from_unit": {"type": "string"}, "to_unit": {"type": "string"}}, ["value", "from_unit", "to_unit"]),
          _fn("eval_expression", "Evaluate an arithmetic expression exactly", {"expression": {"type": "string"}}, ["expression"])]

TABLES = ["orders", "sessions", "refund_events", "page_views", "shipments"]
PATHS = ["src/scheduler/queue.rs", "pkg/ledger/apply.go", "lib/parser/tokens.ts", "services/api/handlers.py", "core/alloc/arena.cpp"]
NS = ["payments", "search", "ingest", "edge", "ml-serving"]


def t_db(rng):
    t, t2 = rng.sample(TABLES, 2)
    return rng.choice([
        f"Check how the {t} table is laid out, then find the 7 days with the most rows in the last 30 days and compare with {t2}; use the tools and explain which calls depend on each other.",
        f"I suspect duplicate rows in {t}. Inspect its columns and write the exact query to find duplicated ids with their counts, run it limited to {rng.choice([20, 50])} rows.",
    ]), T_DB


def t_git(rng):
    p = rng.choice(PATHS)
    return rng.choice([
        f"Who introduced the last three changes to {p} and what did they change between {rng.choice(['v1.4', 'v2.0', 'release-7'])} and main? Call whatever tools are needed, in a sensible order.",
        f"Line {rng.randint(40, 120)} in {p} looks wrong. Find who last touched lines {rng.randint(30, 60)}-{rng.randint(61, 140)} and show recent history since {rng.choice(['2024-06-01', '3 weeks ago'])}.",
    ]), T_GIT


def t_http(rng):
    svc = rng.choice(SVC)
    return rng.choice([
        f"Call GET https://{svc}.internal.example/health, and if it reports degraded, POST {{\"drain\": true, \"reason\": \"maintenance\"}} to https://{svc}.internal.example/admin/drain. Tell me exactly which requests you'd issue.",
        f"Create a webhook with a POST to https://hooks.example/{svc} with body containing events ['created','deleted'] and secret rotation every {rng.choice([30, 90])} days, then verify it with a GET.",
    ]), T_HTTP


def t_k8s(rng):
    ns, pod = rng.choice(NS), f"{rng.choice(SVC)}-{rng.choice(['7d9f', '5c4b', 'b81a'])}"
    return rng.choice([
        f"Pods labelled app={rng.choice(SVC)} in namespace {ns} keep restarting. List them, then pull the last {rng.choice([50, 200])} log lines from {pod} and say what you'd look for.",
        f"Find every Deployment in {ns} that is not fully available and, for the worst one, fetch the logs of its newest pod {pod}.",
    ]), T_K8S


def t_fs(rng):
    p = rng.choice(PATHS)
    return rng.choice([
        f"Find every use of the function `{rng.choice(['flush_pending', 'acquire_slot', 'decode_frame', 'release_all'])}` under {p.split('/')[0]}/ in {rng.choice(['*.rs', '*.go', '*.ts', '*.py'])} files, then read the 30 lines around the first hit.",
        f"Search the repository for TODO(security) comments, then open {p} lines {rng.randint(1, 20)} to {rng.randint(40, 80)} and summarise risks.",
    ]), T_FS


def t_mail(rng):
    f1, f2 = rng.sample(FIRST, 2)
    return rng.choice([
        f"Find the latest email from {f1} mentioning '{rng.choice(['budget', 'rollout', 'postmortem'])}' and schedule a {rng.choice([25, 50])} minute follow-up on {rng.choice(['2026-02-03', '2026-03-17'])} at {rng.randint(9, 16)}:{rng.choice(['00', '30'])} with {f1} and {f2}.",
        f"Look in my inbox for anything after {rng.choice(['2026-01-10', '2026-01-24'])} with 'invoice' in the subject, then book a 15 minute review titled 'Invoice triage'.",
    ]), T_MAIL


def t_calc(rng):
    v = rng.choice([12.5, 72, 340, 5.25, 1013.25])
    return rng.choice([
        f"Convert {v} {rng.choice(['miles', 'psi', 'ounces'])} to {rng.choice(['kilometres', 'kilopascals', 'grams'])} and then compute exactly ({rng.randint(3, 19)} * 0.{rng.randint(11, 97)} + {rng.randint(2, 9)}) / {rng.randint(2, 9)} using the tools; do not do arithmetic in your head.",
        f"Is {rng.randint(40, 90)} km/h more than {rng.randint(20, 55)} m/s? Convert, compare, and show the calls in order.",
    ]), T_CALC


TOOL_GENS = [t_db, t_git, t_http, t_k8s, t_fs, t_mail, t_calc]


def gen_tools(rng: random.Random, n: int) -> list[dict]:
    out, seen, i = [], set(), 0
    while len(out) < n:
        t, tools = TOOL_GENS[i % len(TOOL_GENS)](rng)
        i += 1
        if t not in seen:
            seen.add(t)
            out.append({"category": "tool_call", "text": t, "tools": tools})
    return out


# --------------------------------------------------------------------------------------------------------------
# technical analysis (40)
# --------------------------------------------------------------------------------------------------------------
def a_latency(rng):
    p50, p99, n = rng.randint(12, 60), rng.randint(300, 900), rng.choice([8, 12, 20])
    return (f"A service fans out each request to {n} backends in parallel and waits for all. Each backend has p50 = {p50} ms and p99 = {p99} ms, independent. "
            "Estimate the probability the whole request exceeds the backend p99, explain how the tail amplifies with fan-out, and compare mitigations (hedged requests after p95, partial results) with quantified trade-offs.")


def a_cache(rng):
    ws, mem, hr = rng.choice([48, 96, 200]), rng.choice([16, 32, 64]), rng.choice([0.82, 0.9, 0.95])
    return (f"A read-heavy service has a {ws} GB working set with Zipf-skewed access, a {mem} GB cache and a measured hit ratio of {hr}. A cache miss costs {rng.choice([4, 8, 15])} ms and a hit costs 0.3 ms. "
            "Compute the average latency, then reason about the marginal value of doubling the cache under a Zipf(1.0) model, flagging every assumption and where it likely fails.")


def a_gc(rng):
    heap, rate, pause = rng.choice([8, 16, 32]), rng.choice([300, 600, 1200]), rng.choice([80, 140, 220])
    return (f"A JVM service with a {heap} GB heap allocates {rate} MB/s, has ~{rng.choice([10, 20, 30])}% live data after each young collection, and shows p99.9 latency spikes matching {pause} ms GC pauses every few seconds. "
            "Work out the likely young-collection frequency, explain what drives pause duration, and propose a ranked list of three changes with the metric you'd watch to verify each.")


def a_sql(rng):
    rows = rng.choice([2, 8, 40]) * 10**6
    return (f"A query `SELECT customer_id, SUM(amount) FROM payments WHERE created_at >= now() - interval '7 days' AND status = 'settled' GROUP BY customer_id ORDER BY 2 DESC LIMIT 50` "
            f"on a {rows:,}-row table takes {rng.choice([3, 11, 27])} s. EXPLAIN shows a sequential scan and a HashAggregate spilling to disk. Diagnose it, propose the index (with column order and any partial/INCLUDE clause) and estimate the improvement, noting what could make the planner ignore the index.")


def a_net(rng):
    bw, rtt, win = rng.choice([100, 1000, 10000]), rng.choice([20, 80, 180]), rng.choice([64, 256, 1024])
    return (f"A bulk transfer runs over a {bw} Mbit/s link with {rtt} ms RTT and a TCP receive window of {win} KiB. Compute the bandwidth-delay product, the window-limited throughput, "
            "and the minimum window needed to saturate the link; then discuss how loss (Mathis formula) at 0.1% would change the answer.")


def a_flaky(rng):
    fails, runs = rng.choice([3, 5, 9]), rng.choice([200, 500])
    return (f"A test failed {fails} out of {runs} CI runs. It starts two threads that increment a shared counter via a non-atomic read-modify-write helper and then asserts the final value after joining with a {rng.choice([5, 50])} ms sleep rather than a barrier. "
            "Explain every plausible cause, estimate how often the race should fire given the timing, and give a deterministic repro strategy plus the right fix.")


def a_float(rng):
    n = rng.choice([10**6, 10**7, 10**8])
    return (f"A pipeline sums {n:,} float32 values of magnitude ~{rng.choice(['1e-3', '1.0', '1e3'])} sequentially, then compares against a float64 reference and sees a relative error of {rng.choice(['3e-4', '2e-3', '1e-2'])}. "
            "Estimate the expected error growth of naive vs pairwise vs Kahan summation as a function of n and the unit roundoff, and say which result is consistent with the observation.")


def a_queue(rng):
    lam, mu, c = rng.choice([80, 140, 350]), rng.choice([50, 100, 200]), rng.choice([2, 3, 4])
    return (f"Requests arrive at {lam}/s (Poisson) to a pool of {c} identical workers, each serving at {mu}/s with exponential service times (M/M/{c}). "
            "Compute utilisation, decide whether the system is stable, and if so estimate the probability of waiting (Erlang C) and the mean queueing delay; if not, state the smallest worker count that makes it stable with <50% wait probability.")


ANALYSIS_GENS = [a_latency, a_cache, a_gc, a_sql, a_net, a_flaky, a_float, a_queue]


def gen_analysis(rng: random.Random, n: int) -> list[dict]:
    out, seen, i = [], set(), 0
    while len(out) < n:
        t = ANALYSIS_GENS[i % len(ANALYSIS_GENS)](rng)
        i += 1
        if t not in seen:
            seen.add(t)
            out.append({"category": "analysis", "text": t, "tools": None})
    return out


# --------------------------------------------------------------------------------------------------------------
# assembly / audit / tokenization
# --------------------------------------------------------------------------------------------------------------
def build_prompts(seed: int) -> list[dict]:
    """Deterministic: 200 prompts; train rows first (160) then val rows (40). Val is stratified per category."""
    rng = random.Random(seed)
    gens = {"coding": gen_coding, "reasoning": gen_reasoning, "json": gen_json, "tool_call": gen_tools, "analysis": gen_analysis}
    train, val = [], []
    for cat, g in gens.items():
        items = g(rng, N_PER_CAT[cat])
        assert len(items) == N_PER_CAT[cat], (cat, len(items))
        if cat == "coding":  # hold out whole problem specs (5 specs x 2 languages) so val never shares a spec with train
            groups = sorted({it["group"] for it in items})
            rng.shuffle(groups)
            vg = set(groups[: VAL_PER_CAT[cat] // 2])
            v = {i for i, it in enumerate(items) if it["group"] in vg}
        else:
            idx = list(range(len(items)))
            rng.shuffle(idx)
            v = set(idx[: VAL_PER_CAT[cat]])
        assert len(v) == VAL_PER_CAT[cat]
        for i, it in enumerate(items):
            (val if i in v else train).append(it)
    rng.shuffle(train)
    rng.shuffle(val)
    assert len(train) == N_TRAIN and len(val) == N_VAL
    out = []
    for split, rows in (("train", train), ("val", val)):
        for i, it in enumerate(rows):
            out.append({"id": f"r5_{split}_{i:03d}", "category": it["category"], "split": split,
                        "messages": [{"role": "user", "content": it["text"]}], "tools": it["tools"]})
    return out


def prompt_audit_text(p: dict) -> str:
    """User text plus the tool-schema JSON (so tool descriptions are audited too)."""
    s = p["messages"][0]["content"]
    if p["tools"]:
        s += " " + json.dumps(p["tools"])
    return s


def resolve_holdout(arg: Path | None) -> Path:
    cands = [arg] if arg else []
    if os.environ.get("QWEN4_HOLDOUT_PATH"):
        cands.append(Path(os.environ["QWEN4_HOLDOUT_PATH"]))
    cands.append(DEFAULT_HOLDOUT)
    for c in cands:
        if c and c.is_file():
            return c
    raise SystemExit(f"qwen4_holdout_v1.json not found (tried {[str(c) for c in cands]}); set QWEN4_HOLDOUT_PATH")


def audit_sources(holdout: Path) -> list[Path]:
    srcs = [REPO / f for f in EVAL_FILES] + [holdout]
    for s in srcs:
        if not s.is_file():
            raise SystemExit(f"contamination reference missing: {s}")
    return srcs


def contamination_collisions(prompts: list[dict], sources: list[Path]) -> dict[str, list[str]]:
    """Per-source list of colliding prompt ids (exact / containment / 6-word shingle)."""
    out = {}
    shim = [{"id": p["id"], "messages": [{"content": prompt_audit_text(p)}]} for p in prompts]
    for s in sources:
        strings = P.collect_strings(json.loads(s.read_text()), [])
        out[s.name] = P.check_no_overlap(shim, strings)
    return out


def resolve_model_dir(arg: Path | None) -> Path:
    cands = [arg] if arg else []
    if os.environ.get("QWEN4_MODEL_DIR"):
        cands.append(Path(os.environ["QWEN4_MODEL_DIR"]))
    cands += [P.DEFAULT_MODEL_DIR, KNOWN_MODEL_DIR]
    for c in cands:
        if c and (c / "tiktoken.model").is_file():
            return c
    raise SystemExit(f"Qwen4 model dir with tiktoken.model not found (tried {[str(c) for c in cands]}); use --model-dir")


def tokenize(prompts: list[dict], model_dir: Path, python: str) -> None:
    proc = subprocess.Popen([python, str(HELPER), "--model", str(model_dir)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        ready = json.loads(proc.stdout.readline())
        if not ready.get("ready"):
            raise SystemExit(f"tokenizer helper failed: {ready}")
        for p in prompts:
            req = {"op": "encode_chat", "messages": p["messages"], "reasoning_effort": "low"}
            if p["tools"]:
                req["tools"] = p["tools"]
            proc.stdin.write(json.dumps(req) + "\n")
            proc.stdin.flush()
            resp = json.loads(proc.stdout.readline())
            if not resp.get("ok"):
                raise SystemExit(f"tokenize failed for {p['id']}: {resp.get('error')}")
            if not 8 <= len(resp["ids"]) <= MAX_PROMPT_TOK:
                raise SystemExit(f"{p['id']}: prompt length {len(resp['ids'])} outside [8, {MAX_PROMPT_TOK}]")
            p["prompt_ids"], p["max_new"], p["starts_in_think"] = resp["ids"], MAX_NEW, resp["starts_in_think"]
    finally:
        proc.stdin.close()
        proc.wait(timeout=10)


def main() -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out", type=Path, default=REPO / "artifacts/prompts_mtp_train_r5.jsonl")
    ap.add_argument("--holdout", type=Path, default=None, help="qwen4_holdout_v1.json (default $QWEN4_HOLDOUT_PATH or $QWEN4_HOLDOUT_DIR/qwen4_holdout_v1.json)")
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--python", default=sys.executable, help="interpreter with tiktoken (e.g. /tmp/cfl_venv/bin/python3)")
    args = ap.parse_args()

    prompts = build_prompts(args.seed)
    texts = [prompt_audit_text(p) for p in prompts]
    if len(set(texts)) != len(texts):
        raise SystemExit("duplicate prompts inside the R5 set")
    sources = audit_sources(resolve_holdout(args.holdout))
    coll = contamination_collisions(prompts, sources)
    n_coll = sum(len(v) for v in coll.values())
    if n_coll:
        raise SystemExit(f"CONTAMINATION (refusing to write): {coll}")
    tokenize(prompts, resolve_model_dir(args.model_dir), args.python)
    if len({tuple(p["prompt_ids"]) for p in prompts}) != len(prompts):
        raise SystemExit("duplicate tokenized prompts")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for p in prompts:
            f.write(json.dumps({"id": p["id"], "prompt_ids": p["prompt_ids"], "max_new": p["max_new"], "category": p["category"],
                                "split": p["split"], "starts_in_think": p["starts_in_think"], "messages": p["messages"],
                                "tools": p["tools"]}, ensure_ascii=False) + "\n")
    os.replace(tmp, args.out)
    L = sorted(len(p["prompt_ids"]) for p in prompts)
    sha = hashlib.sha256(args.out.read_bytes()).hexdigest()[:16]
    print(f"[prompts_r5] wrote {len(prompts)} prompts ({N_TRAIN} train + {N_VAL} val, max_new={MAX_NEW}) -> {args.out} sha256={sha}")
    print(f"[prompts_r5] prompt_len min={L[0]} median={L[len(L) // 2]} max={L[-1]}; categories="
          + json.dumps({c: sum(p['category'] == c for p in prompts) for c in N_PER_CAT}))
    print(f"[prompts_r5] contamination_collisions={n_coll} across {len(sources)} sources: {[s.name for s in sources]}; {time.time() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
