#!/usr/bin/env python3
"""Sealed Phase 2 eval suite: deterministic generator, graders and reference self-test.

Writes evals/phase2_release_240.json (48 tasks x 5 categories),
evals/phase2_fast_50.json (10 per category, subset of release by id) and
evals/MANIFEST.sha256.  Pure Python, no network, fully seeded.

Categories: code_exec, code_trace, structured_reasoning, tool_calling, longctx_extract.

Public grading API (used by run_phase2_eval.py):
    grade_task(task, content, tool_calls=None, finish_reason="stop") -> (passed, reason)
"""
import os
import argparse
import contextlib
import copy
import hashlib
import io
import json
import random
import re
import subprocess
import sys
import tempfile
import textwrap
from itertools import permutations
from pathlib import Path

SEED = 20261210
HERE = Path(__file__).resolve().parent
HOLDOUT_PATH = Path(os.environ.get("QWEN4_HOLDOUT_PATH", "./holdout_v1/qwen4_holdout_v1.json"))
CATEGORIES = ["code_exec", "code_trace", "structured_reasoning", "tool_calling", "longctx_extract"]
PER_CAT_RELEASE = 48
PER_CAT_FAST = 10
RELEASE_NAME = "phase2_release_240.json"
FAST_NAME = "phase2_fast_50.json"
MANIFEST_NAME = "MANIFEST.sha256"
CODE_TIMEOUT_S = 3.0

JSON_RULE = "Reply with only a JSON object (no prose, no markdown code fences)"


# ---------------------------------------------------------------------------
# Graders
# ---------------------------------------------------------------------------

def _unique_pairs(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"duplicate key: {k}")
        obj[k] = v
    return obj


def _json_equal(actual, expected):
    """Strict typed equality: bool != int, key-exact dicts, ordered lists."""
    if expected is None:
        return actual is None
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual == expected
    if isinstance(expected, int):
        return isinstance(actual, int) and not isinstance(actual, bool) and actual == expected
    if isinstance(expected, float):
        return isinstance(actual, (int, float)) and not isinstance(actual, bool) and float(actual) == expected
    if isinstance(expected, str):
        return isinstance(actual, str) and actual == expected
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return False
        return all(_json_equal(a, e) for a, e in zip(actual, expected))
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual.keys()) != set(expected.keys()):
            return False
        return all(_json_equal(actual[k], expected[k]) for k in expected)
    return actual == expected


def _first_mismatch(actual, expected):
    """Describe the first top-level difference between two dicts."""
    if not isinstance(actual, dict):
        return "not_a_json_object"
    if set(actual) != set(expected):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        return f"keys:missing={missing},extra={extra}"
    for k in expected:
        if not _json_equal(actual[k], expected[k]):
            if type(actual[k]) is not type(expected[k]) and not (
                isinstance(actual[k], (int, float)) and isinstance(expected[k], (int, float))
                and not isinstance(actual[k], bool) and not isinstance(expected[k], bool)
            ):
                return f"type_mismatch:{k}"
            return f"value_mismatch:{k}"
    return "mismatch"


def strip_think(text):
    """Return (visible_text, error). Content after the last </think> is the answer."""
    text = text or ""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    if "<think>" in text:
        return text, "unclosed_think_block"
    return text, None


def _extract_first_json_object(text):
    m = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.S | re.I)
    candidate = m.group(1).strip() if m else text.strip()
    fmt = "fenced_json" if m else "prose_around_json"
    idx = candidate.find("{")
    if idx < 0:
        return None, fmt, "no_json_object_found"
    try:
        obj, _ = json.JSONDecoder(object_pairs_hook=_unique_pairs).raw_decode(candidate, idx)
    except ValueError as exc:
        if "duplicate key" in str(exc):
            return None, fmt, "duplicate_key"
        return None, fmt, "json_decode_error"
    if not isinstance(obj, dict):
        return None, fmt, "not_a_json_object"
    return obj, fmt, None


def grade_json(content, expected, finish_reason="stop"):
    if finish_reason != "stop":
        return False, f"non_stop_finish:{finish_reason}"
    text, err = strip_think(content)
    if err:
        return False, err
    text = text.strip()
    if not text:
        return False, "empty_response"
    obj = None
    try:
        obj = json.loads(text, object_pairs_hook=_unique_pairs)
        fmt = "strict"
    except ValueError as exc:
        if "duplicate key" in str(exc):
            return False, "duplicate_key"
        obj, fmt, err = _extract_first_json_object(text)
        if err:
            return False, err
    if not isinstance(obj, dict):
        return False, "not_a_json_object"
    if _json_equal(obj, expected):
        return True, "ok" if fmt == "strict" else f"ok:{fmt}"
    return False, _first_mismatch(obj, expected)


def extract_code(text):
    text, err = strip_think(text)
    if err:
        return None, err
    blocks = re.findall(r"```(?:python|py|python3)[ \t]*\r?\n(.*?)```", text, re.S | re.I)
    if blocks:
        return blocks[-1], None
    m = re.search(r"^def .*", text, re.S | re.M)
    if m:
        return m.group(0), None
    return None, "no_code"


_HARNESS = r'''
import sys, json, copy
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (4, 4))
except Exception:
    pass
payload = json.load(open(sys.argv[1]))
real = sys.stdout
sys.stdout = open("/dev/null", "w")
sys.stderr = sys.stdout
def out(obj):
    real.write("@@RESULT@@" + json.dumps(obj) + "\n")
    real.flush()
ns = {"__name__": "solution"}
try:
    exec(compile(open(payload["solution"]).read(), "solution.py", "exec"), ns)
except BaseException as e:
    out({"status": "exec_error", "detail": repr(e)[:200]})
    sys.exit(0)
fn = ns.get(payload["fn"])
if not callable(fn):
    out({"status": "missing_function"})
    sys.exit(0)
for i, (args, exp) in enumerate(payload["tests"]):
    try:
        got = json.loads(json.dumps(fn(*copy.deepcopy(args))))
    except BaseException as e:
        out({"status": "runtime_error", "case": i, "detail": repr(e)[:200]})
        sys.exit(0)
    if json.dumps(got, sort_keys=True) != json.dumps(exp, sort_keys=True):
        out({"status": "wrong_answer", "case": i})
        sys.exit(0)
out({"status": "ok"})
'''


def run_code_tests(code, fn, tests, timeout=CODE_TIMEOUT_S):
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        (tdp / "solution.py").write_text(code, encoding="utf-8")
        (tdp / "payload.json").write_text(
            json.dumps({"solution": str(tdp / "solution.py"), "fn": fn, "tests": tests}), encoding="utf-8")
        (tdp / "harness.py").write_text(_HARNESS, encoding="utf-8")
        try:
            r = subprocess.run(
                [sys.executable, "-I", str(tdp / "harness.py"), str(tdp / "payload.json")],
                capture_output=True, text=True, timeout=timeout, cwd=td,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
    res = None
    for line in r.stdout.splitlines():
        if line.startswith("@@RESULT@@"):
            res = json.loads(line[len("@@RESULT@@"):])
    if res is None:
        return False, f"crash:rc={r.returncode}"
    st = res["status"]
    if st == "ok":
        return True, "ok"
    if st in ("wrong_answer", "runtime_error"):
        return False, f"{st}:case{res.get('case')}"
    return False, st


def grade_code_exec(content, grader, finish_reason="stop"):
    if finish_reason != "stop":
        return False, f"non_stop_finish:{finish_reason}"
    code, err = extract_code(content)
    if err:
        return False, err
    return run_code_tests(code, grader["function"], grader["tests"], grader.get("timeout_s", CODE_TIMEOUT_S))


def _norm_tool_calls(tool_calls):
    out = []
    for tc in tool_calls or []:
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        out.append({"name": fn.get("name"), "arguments": fn.get("arguments")})
    return out


def grade_tool_calling(content, tool_calls, grader, expected, finish_reason="stop"):
    calls = _norm_tool_calls(tool_calls)
    if grader["type"] == "no_tool":
        if calls:
            return False, f"unexpected_tool_call:{calls[0]['name']}"
        if finish_reason != "stop":
            return False, f"non_stop_finish:{finish_reason}"
        text, err = strip_think(content)
        if err:
            return False, err
        for pat in grader["answer_regex"]:
            if re.search(pat, text, re.I):
                return True, "ok"
        return False, "answer_missing"
    # tool call expected
    if finish_reason not in ("tool_calls", "stop"):
        return False, f"non_stop_finish:{finish_reason}"
    if not calls:
        return False, "no_tool_call"
    if len(calls) != 1:
        return False, f"multiple_tool_calls:{len(calls)}"
    call = calls[0]
    if call["name"] != expected["name"]:
        return False, f"wrong_tool:{call['name']}"
    args = call["arguments"]
    if isinstance(args, str):
        try:
            args = json.loads(args, object_pairs_hook=_unique_pairs)
        except ValueError:
            return False, "bad_arguments_json"
    if not isinstance(args, dict):
        return False, "arguments_not_object"
    if _json_equal(args, expected["arguments"]):
        return True, "ok"
    return False, "args:" + _first_mismatch(args, expected["arguments"])


def grade_task(task, content, tool_calls=None, finish_reason="stop"):
    """Grade a response. Returns (passed, reason)."""
    g = task["grader"]
    kind = g["type"]
    if kind == "json_exact":
        return grade_json(content, task["expected"], finish_reason)
    if kind == "code_exec":
        return grade_code_exec(content, g, finish_reason)
    if kind in ("tool_call", "no_tool"):
        return grade_tool_calling(content, tool_calls, g, task["expected"], finish_reason)
    raise ValueError(f"unknown grader type {kind}")


def reference_response(task):
    """(content, tool_calls, finish_reason) a perfect model would produce."""
    ref = task["reference"]
    calls = ref.get("tool_calls")
    return ref.get("content", ""), calls, ("tool_calls" if calls else "stop")


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _rng(*parts):
    return random.Random(":".join(str(p) for p in (SEED,) + parts))


def _src(s, **kw):
    head = ""
    if s.lstrip("\n").startswith("def _parse(line):"):
        # shared (unindented) log-parsing helpers prepended to an indented template body
        cut = s.index("    return None\n") + len("    return None\n")
        head, s = s[:cut].lstrip("\n"), s[cut:]
    s = head + textwrap.dedent(s).lstrip("\n")
    for k, v in kw.items():
        s = s.replace(f"__{k}__", str(v))
    return s


def _est(text):
    return int(len(text) / 3.5)


def _record(cat, idx, stratum, messages, expected, grader, reference, tools=None):
    t = {
        "id": f"p2_{cat}_{idx:03d}",
        "category": cat,
        "stratum": stratum,
        "messages": messages,
        "expected": expected,
        "grader": grader,
        "reference": reference,
        "est_tokens": _est("\n".join(m["content"] for m in messages)),
    }
    if tools:
        t["tools"] = tools
    return t


def _json_task(cat, idx, stratum, prompt, expected):
    return _record(cat, idx, stratum, [{"role": "user", "content": prompt}], expected,
                   {"type": "json_exact"}, {"content": json.dumps(expected, sort_keys=True)})


ADJ = ["amber", "brisk", "calm", "dusty", "eager", "fuzzy", "gentle", "hollow", "icy", "jolly", "keen", "lucid",
       "mellow", "noble", "opal", "plain", "quiet", "rapid", "silver", "tidy", "umber", "vivid", "wild", "young",
       "zesty", "bold", "crisp", "deep", "early", "fair", "grand", "happy", "inner", "jade", "kind", "light",
       "misty", "neat", "outer", "proud"]
NOUN = ["anchor", "beacon", "canyon", "delta", "ember", "falcon", "garden", "harbor", "island", "jungle", "kernel",
        "lantern", "meadow", "nebula", "orchard", "pillar", "quarry", "river", "summit", "tundra", "valley",
        "willow", "yonder", "zephyr", "bridge", "cobalt", "dune", "forest", "glacier", "horizon", "iris", "journey",
        "knoll", "lagoon", "mesa", "north", "oasis", "prairie", "reef", "stream"]
FIRST = ["Ana", "Bo", "Cleo", "Dev", "Eli", "Fay", "Gus", "Hana", "Ivo", "Jun", "Kai", "Lena", "Milo", "Nia",
         "Omar", "Pia", "Quin", "Rhea", "Sven", "Tara", "Uma", "Vik", "Wren", "Xia", "Yuri", "Zane"]
LAST = ["Abel", "Brandt", "Chen", "Duarte", "Ellis", "Faro", "Gomez", "Hale", "Ito", "Jansen", "Khan", "Lund",
        "Mora", "Novak", "Okafor", "Park", "Quill", "Rossi", "Sato", "Tran", "Ueda", "Varga", "Wolf", "Yang"]
WORDS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo", "lima",
         "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey",
         "xray", "yankee", "zulu"]


def _uniq(rng, n, make):
    seen, out = set(), []
    guard = 0
    while len(out) < n:
        guard += 1
        if guard > n * 50 + 1000:
            raise RuntimeError("uniq pool exhausted")
        s = make(rng)
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _calibrate(build, target_tokens):
    """build(scale)->(text, expected); returns (text, expected) near target_tokens."""
    s = 20
    for _ in range(2):
        text, _exp = build(s)
        s = max(5, int(s * target_tokens / max(_est(text), 1)))
    return build(s)


# ---------------------------------------------------------------------------
# Category 1: code_exec
# ---------------------------------------------------------------------------

def _ivs(rng, n_hi=8):
    out = []
    for _ in range(rng.randint(0, n_hi)):
        s = rng.randint(0, 30)
        out.append([s, s + rng.randint(0, 8)])
    return out


def _fam_intervals(v):
    gaps = [0, 1, 2, 4]
    if v < 4:
        g = gaps[v]
        cond = "next.start <= current_end" if g == 0 else f"next.start <= current_end + {g}"
        return dict(
            fn="merge_intervals", sig="def merge_intervals(intervals):",
            spec=("`intervals` is a list of closed integer intervals [start, end] with start <= end, in any order. "
                  f"Merge intervals that overlap or are close enough: two consecutive (sorted by start) intervals merge when {cond}. "
                  "Return the merged intervals as a list of [start, end] lists sorted by start. Empty input returns []. "
                  "Do not mutate the input."),
            ref=_src("""
                def merge_intervals(intervals):
                    out = []
                    for s, e in sorted(intervals):
                        if out and s <= out[-1][1] + __G__:
                            out[-1][1] = max(out[-1][1], e)
                        else:
                            out.append([s, e])
                    return out
            """, G=g),
            gen=lambda rng: [_ivs(rng)], edges=[[[]], [[[5, 5]]], [[[1, 2], [3, 4], [5, 6]]]])
    if v == 4:
        return dict(
            fn="covered_length", sig="def covered_length(intervals):",
            spec=("`intervals` is a list of closed integer intervals [start, end] (start <= end) that may overlap. "
                  "Return the total length of the union of the intervals, where an interval's length is end - start "
                  "(so a single point has length 0 and [1,3] has length 2). Empty input returns 0."),
            ref=_src("""
                def covered_length(intervals):
                    total = 0
                    cur_s = cur_e = None
                    for s, e in sorted(intervals):
                        if cur_e is None or s > cur_e:
                            if cur_e is not None:
                                total += cur_e - cur_s
                            cur_s, cur_e = s, e
                        else:
                            cur_e = max(cur_e, e)
                    if cur_e is not None:
                        total += cur_e - cur_s
                    return total
            """),
            gen=lambda rng: [_ivs(rng)], edges=[[[]], [[[2, 2], [2, 2]]], [[[0, 10], [2, 3]]]])
    return dict(
        fn="max_overlap", sig="def max_overlap(intervals):",
        spec=("`intervals` is a list of closed integer intervals [start, end] (start <= end). Return the maximum "
              "number of intervals that contain a common integer point. Intervals that merely touch at an endpoint "
              "(e.g. [1,3] and [3,5]) DO overlap at that point. Empty input returns 0."),
        ref=_src("""
            def max_overlap(intervals):
                events = []
                for s, e in intervals:
                    events.append((s, 0))
                    events.append((e, 1))
                events.sort()
                cur = best = 0
                for _, kind in events:
                    if kind == 0:
                        cur += 1
                        best = max(best, cur)
                    else:
                        cur -= 1
                return best
        """),
        gen=lambda rng: [_ivs(rng, 9)], edges=[[[]], [[[1, 3], [3, 5]]], [[[1, 2], [3, 4]]]])


def _g_edges(rng, n, m, weighted=False, dag=False, loops=False):
    edges = []
    for _ in range(m):
        u, w = rng.randrange(n), rng.randrange(n)
        if u == w and not loops:
            continue
        if dag:
            if u == w:
                continue
            if u > w:
                u, w = w, u
        edges.append([u, w] + ([rng.randint(1, 9)] if weighted else []))
    return edges


def _fam_graph(v):
    if v in (0, 1):
        und = v == 1
        word = "undirected" if und else "directed (u -> v)"

        def gen(rng):
            n = rng.randint(3, 8)
            return [n, _g_edges(rng, n, rng.randint(n - 1, 2 * n), weighted=True), rng.randrange(n), rng.randrange(n)]
        return dict(
            fn="shortest_path", sig="def shortest_path(n, edges, src, dst):",
            spec=(f"Nodes are 0..n-1. `edges` is a list of [u, v, w] describing {word} edges with positive integer weight w "
                  "(parallel edges are possible). Return the minimum total weight of a path from src to dst, or -1 if "
                  "dst is unreachable. If src == dst the answer is 0."),
            ref=_src("""
                import heapq
                def shortest_path(n, edges, src, dst):
                    adj = [[] for _ in range(n)]
                    for u, v, w in edges:
                        adj[u].append((v, w))
                        __UND__
                    dist = [None] * n
                    dist[src] = 0
                    pq = [(0, src)]
                    while pq:
                        d, u = heapq.heappop(pq)
                        if d > dist[u]:
                            continue
                        for v, w in adj[u]:
                            nd = d + w
                            if dist[v] is None or nd < dist[v]:
                                dist[v] = nd
                                heapq.heappush(pq, (nd, v))
                    return -1 if dist[dst] is None else dist[dst]
            """, UND="adj[v].append((u, w))" if und else "pass"),
            gen=gen, edges=[[3, [], 0, 0], [3, [], 0, 2], [2, [[0, 1, 5], [0, 1, 2]], 0, 1]])
    if v == 2:
        def gen(rng):
            n = rng.randint(3, 8)
            return [n, _g_edges(rng, n, rng.randint(n - 2, 2 * n), loops=True) if rng.random() < 0.3
                    else _g_edges(rng, n, rng.randint(n - 2, 2 * n), dag=True)]
        return dict(
            fn="topo_order", sig="def topo_order(n, edges):",
            spec=("Nodes are 0..n-1; each edge [u, v] means u must come before v. Return the lexicographically smallest "
                  "topological order (as a list of node numbers) -- at each step choose the smallest available node. "
                  "If the graph contains a cycle (a self-loop counts as a cycle) return []. n >= 1."),
            ref=_src("""
                import heapq
                def topo_order(n, edges):
                    adj = [[] for _ in range(n)]
                    indeg = [0] * n
                    for u, v in edges:
                        adj[u].append(v)
                        indeg[v] += 1
                    h = [i for i in range(n) if indeg[i] == 0]
                    heapq.heapify(h)
                    out = []
                    while h:
                        u = heapq.heappop(h)
                        out.append(u)
                        for v in adj[u]:
                            indeg[v] -= 1
                            if indeg[v] == 0:
                                heapq.heappush(h, v)
                    return out if len(out) == n else []
            """),
            gen=gen, edges=[[1, []], [2, [[0, 0]]], [3, [[2, 1], [1, 0]]], [3, [[0, 1], [1, 2], [2, 0]]]])
    if v == 3:
        def gen(rng):
            n = rng.randint(3, 9)
            return [n, _g_edges(rng, n, rng.randint(n, 3 * n), dag=True), rng.randrange(n), rng.randrange(n)]
        return dict(
            fn="count_paths", sig="def count_paths(n, edges, src, dst):",
            spec=("Nodes are 0..n-1 and `edges` is a list of [u, v] directed edges, all with u < v (so the graph is a DAG; "
                  "parallel edges count as distinct). Return the number of distinct paths from src to dst, modulo 1000007. "
                  "A path from a node to itself (src == dst) counts as exactly 1 (the empty path)."),
            ref=_src("""
                def count_paths(n, edges, src, dst):
                    ways = [0] * n
                    ways[src] = 1
                    adj = [[] for _ in range(n)]
                    for u, v in edges:
                        adj[u].append(v)
                    for u in range(n):
                        for v in adj[u]:
                            ways[v] = (ways[v] + ways[u]) % 1000007
                    return ways[dst]
            """),
            gen=gen, edges=[[2, [], 0, 0], [2, [], 0, 1], [3, [[0, 1], [0, 1], [1, 2]], 0, 2]])
    if v == 4:
        def gen(rng):
            n = rng.randint(3, 9)
            blocked = rng.sample(range(n), rng.randint(0, 2))
            return [n, _g_edges(rng, n, rng.randint(n - 1, 2 * n)), rng.randrange(n), rng.randrange(n), sorted(blocked)]
        return dict(
            fn="min_hops", sig="def min_hops(n, edges, src, dst, blocked):",
            spec=("Nodes are 0..n-1; `edges` is a list of undirected [u, v] edges. `blocked` is a list of nodes that "
                  "cannot be visited at all (including as src or dst). Return the minimum number of edges on a path from "
                  "src to dst avoiding blocked nodes, or -1 if impossible (also -1 if src or dst is blocked)."),
            ref=_src("""
                from collections import deque
                def min_hops(n, edges, src, dst, blocked):
                    bl = set(blocked)
                    if src in bl or dst in bl:
                        return -1
                    adj = [[] for _ in range(n)]
                    for u, v in edges:
                        adj[u].append(v)
                        adj[v].append(u)
                    dist = {src: 0}
                    q = deque([src])
                    while q:
                        u = q.popleft()
                        for v in adj[u]:
                            if v not in bl and v not in dist:
                                dist[v] = dist[u] + 1
                                q.append(v)
                    return dist.get(dst, -1)
            """),
            gen=gen, edges=[[3, [[0, 1]], 0, 0, []], [3, [[0, 1], [1, 2]], 0, 2, [1]], [3, [[0, 1], [1, 2]], 0, 2, [0]]])

    def gen(rng):
        n = rng.randint(1, 10)
        return [n, _g_edges(rng, n, rng.randint(0, n)) if n > 1 else []]
    return dict(
        fn="component_sizes", sig="def component_sizes(n, edges):",
        spec=("Nodes are 0..n-1 and `edges` is a list of undirected [u, v] edges (possibly parallel). Return the sizes "
              "of all connected components (isolated nodes count as size 1) as a list sorted in descending order."),
        ref=_src("""
            def component_sizes(n, edges):
                parent = list(range(n))
                def find(x):
                    while parent[x] != x:
                        parent[x] = parent[parent[x]]
                        x = parent[x]
                    return x
                for u, v in edges:
                    parent[find(u)] = find(v)
                counts = {}
                for i in range(n):
                    r = find(i)
                    counts[r] = counts.get(r, 0) + 1
                return sorted(counts.values(), reverse=True)
        """),
        gen=gen, edges=[[1, []], [4, []], [3, [[0, 1], [1, 2]]]])


_EXPR_REF = '''
def __FN__(__SIG__):
    PREC = __PREC__
    RIGHT = __RIGHT__
    toks = []
    i = 0
    while i < len(expr):
        c = expr[i]
        if c.isspace():
            i += 1
        elif c.isdigit():
            j = i
            while j < len(expr) and expr[j].isdigit():
                j += 1
            toks.append(int(expr[i:j]))
            i = j
        elif c.isalpha():
            j = i
            while j < len(expr) and expr[j].isalpha():
                j += 1
            toks.append(("v", expr[i:j]))
            i = j
        elif expr.startswith("//", i):
            toks.append("//")
            i += 2
        else:
            toks.append(c)
            i += 1
    pos = 0
    def apply(op, a, b):
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op == "//":
            return a // b
        if op == "%":
            return a % b
        if b < 0 or b > 6:
            raise ValueError("exponent")
        return a ** b
    def atom():
        nonlocal pos
        t = toks[pos]
        pos += 1
        if t == "(":
            val = parse(0)
            pos += 1
            return val
        if isinstance(t, tuple):
            return env[t[1]]
        return t
    def parse(minp):
        nonlocal pos
        left = atom()
        while pos < len(toks) and not isinstance(toks[pos], tuple) and toks[pos] in PREC and PREC[toks[pos]] >= minp:
            op = toks[pos]
            pos += 1
            right = parse(PREC[op] if op in RIGHT else PREC[op] + 1)
            left = apply(op, left, right)
        return left
    return parse(0)
'''


def _gen_expr(rng, ops, names, depth=2):
    def term(d):
        r = rng.random()
        if d > 0 and r < 0.3:
            return "(" + expr(d - 1) + ")"
        if names and r < 0.55:
            return rng.choice(names)
        return str(rng.randint(0, 12))

    def expr(d):
        parts = [term(d)]
        for _ in range(rng.randint(1, 4)):
            parts += [rng.choice(ops), term(d)]
        return rng.choice([" ", ""]).join(parts)
    return expr(depth)


def _fam_expr(v):
    cfg = [
        ("+-*", {"+": 1, "-": 1, "*": 2}, set(), "Operators: + - * with the usual precedence (* binds tighter than + and -), all left-associative."),
        (["+", "-", "*", "//", "%"], {"+": 1, "-": 1, "*": 2, "//": 2, "%": 2}, set(),
         "Operators: + - * // % with the usual precedence (* // % bind tighter than + -), all left-associative. // and % use Python semantics (floor division / modulo). The tests never divide by zero."),
        (["+", "-", "*", "^"], {"+": 1, "-": 1, "*": 2, "^": 3}, {"^"},
         "Operators: + - * ^ where ^ is exponentiation: it binds tighter than *, and is RIGHT-associative (2^3^2 == 2^9). + - * are left-associative. Tests only use exponents between 0 and 6."),
        (["+", "-", "*"], {"+": 2, "-": 2, "*": 1}, set(),
         "Operators: + - * with UNUSUAL precedence: + and - bind TIGHTER than *. So 2 * 3 + 4 == 2 * (3 + 4) == 14. All operators are left-associative."),
    ]
    if v < 4:
        ops, prec, right, desc = cfg[v]
        ops = list(ops)
        return dict(
            fn="evaluate", sig="def evaluate(expr):",
            spec=("`expr` is an arithmetic expression string containing non-negative integer literals, the binary operators "
                  "below, parentheses and optional spaces. There is no unary minus. " + desc +
                  " Return the integer value."),
            ref=_src(_EXPR_REF, FN="evaluate", SIG="expr", PREC=repr(prec), RIGHT=repr(right)),
            gen=lambda rng: [_gen_expr(rng, ops, [])], edges=[["7"], ["(((4)))"], ["2 + 3"]])
    if v == 4:
        names = ["x", "y", "z"]
        return dict(
            fn="evaluate", sig="def evaluate(expr, env):",
            spec=("`expr` is an arithmetic expression string with non-negative integer literals, variable names made of letters "
                  "(looked up in the dict `env`, which maps names to integers), the operators + - * with the usual precedence "
                  "(* binds tighter, left-associative), parentheses and optional spaces. Return the integer value. "
                  "All variables used are present in env."),
            ref=_src(_EXPR_REF, FN="evaluate", SIG="expr, env", PREC=repr({"+": 1, "-": 1, "*": 2}), RIGHT="set()"),
            gen=lambda rng: [_gen_expr(rng, ["+", "-", "*"], names),
                             {"x": rng.randint(-5, 9), "y": rng.randint(0, 9), "z": rng.randint(-3, 12)}],
            edges=[["x", {"x": 4, "y": 0, "z": 0}], ["x * y - z", {"x": 3, "y": 4, "z": 5}]])

    def gen(rng):
        stack, toks = 0, []
        for _ in range(rng.randint(2, 6)):
            toks.append(str(rng.randint(-9, 12)))
            stack += 1
            while stack >= 2 and rng.random() < 0.6:
                toks.append(rng.choice(["+", "-", "*", "/"]))
                stack -= 1
        while stack >= 2:
            toks.append(rng.choice(["+", "-", "*", "/"]))
            stack -= 1
        r = rng.random()
        if r < 0.15 and toks:
            toks.pop()
        elif r < 0.3:
            toks.insert(rng.randrange(len(toks) + 1), str(rng.randint(0, 5)))
        elif r < 0.4:
            toks += ["0", "/"]
        return [toks]
    return dict(
        fn="eval_rpn", sig="def eval_rpn(tokens):",
        spec=("`tokens` is a list of strings forming a reverse-polish expression: integer literals (possibly negative, e.g. \"-3\") "
              "and the operators \"+\", \"-\", \"*\", \"/\". Operators pop b then a and push a OP b. \"/\" is integer division "
              "TRUNCATING TOWARD ZERO (7/-2 == -3). Return the integer result. Return the string \"ERR\" if there is a stack "
              "underflow, a division by zero, or the stack does not end with exactly one value."),
        ref=_src("""
            def eval_rpn(tokens):
                st = []
                for t in tokens:
                    if t in ("+", "-", "*", "/"):
                        if len(st) < 2:
                            return "ERR"
                        b = st.pop()
                        a = st.pop()
                        if t == "+":
                            st.append(a + b)
                        elif t == "-":
                            st.append(a - b)
                        elif t == "*":
                            st.append(a * b)
                        else:
                            if b == 0:
                                return "ERR"
                            q = abs(a) // abs(b)
                            st.append(q if (a < 0) == (b < 0) else -q)
                    else:
                        st.append(int(t))
                return st[0] if len(st) == 1 else "ERR"
        """),
        gen=gen, edges=[[[]], [["5"]], [["7", "-2", "/"]], [["1", "+"]]])


_LOG_PARSE = '''
def _parse(line):
    d = {}
    for part in line.split():
        if "=" in part:
            k, v = part.split("=", 1)
            d[k] = v
    return d

def _latency(d):
    v = d.get("latency", "")
    if v.endswith("ms") and v[:-2].isdigit():
        return int(v[:-2])
    return None
'''

_SVCS = ["auth", "db", "api", "cache", "queue", "billing"]
_MSGS = ["started ok", "slow response", "connection reset", "retry scheduled", "cache miss", "job done", "timeout hit"]


def _log_lines(rng, n_hi=14):
    lines = []
    for _ in range(rng.randint(2, n_hi)):
        r = rng.random()
        if r < 0.1:
            lines.append(rng.choice(["", "garbage line here", "svc=api", "level=ERROR msg=orphan"]))
            continue
        ts = f"2024-05-0{rng.randint(1, 3)}T{rng.randint(0, 2):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}"
        parts = [ts, f"svc={rng.choice(_SVCS[:4])}", f"level={rng.choice(['INFO', 'WARN', 'ERROR', 'ERROR'])}"]
        r2 = rng.random()
        if r2 < 0.7:
            parts.append(f"latency={rng.randint(5, 900)}ms")
        elif r2 < 0.78:
            parts.append("latency=fast")
        parts.append("msg=" + rng.choice(_MSGS).replace(" ", "_"))
        lines.append(" ".join(parts))
    return lines


_LOG_SPEC = ("Each log line looks like `2024-05-01T10:00:03 svc=auth level=ERROR latency=120ms msg=timeout`: "
             "space-separated fields, the first is a timestamp (YYYY-MM-DDTHH:MM:SS), the rest are key=value fields. "
             "A line is VALID only if it has both an `svc=` and a `level=` field; ignore invalid or blank lines. "
             "The `latency=` field is optional; it counts only if it has the form `<digits>ms` (otherwise treat it as absent). ")


def _fam_logs(v):
    g = lambda rng: [_log_lines(rng)]
    if v == 0:
        return dict(fn="error_counts", sig="def error_counts(lines):",
                    spec=_LOG_SPEC + "Return a dict mapping each service to its number of lines with level ERROR (services with zero ERROR lines are omitted).",
                    ref=_src(_LOG_PARSE + """
                        def error_counts(lines):
                            out = {}
                            for line in lines:
                                d = _parse(line)
                                if "svc" in d and "level" in d and d["level"] == "ERROR":
                                    out[d["svc"]] = out.get(d["svc"], 0) + 1
                            return out
                    """), gen=g, edges=[[[]], [["", "junk"]]])
    if v == 1:
        return dict(fn="max_latency", sig="def max_latency(lines):",
                    spec=_LOG_SPEC + "Return a dict mapping each service to the maximum latency (an int, in ms) among its valid lines that have a valid latency; services with no valid latency are omitted.",
                    ref=_src(_LOG_PARSE + """
                        def max_latency(lines):
                            out = {}
                            for line in lines:
                                d = _parse(line)
                                if "svc" in d and "level" in d:
                                    lat = _latency(d)
                                    if lat is not None:
                                        out[d["svc"]] = max(out.get(d["svc"], lat), lat)
                            return out
                    """), gen=g, edges=[[[]]])
    if v == 2:
        return dict(fn="avg_latency", sig="def avg_latency(lines):",
                    spec=_LOG_SPEC + "Return a dict mapping each service to the integer floor of the average latency over its valid lines that have a valid latency (sum // count); services with no valid latency are omitted.",
                    ref=_src(_LOG_PARSE + """
                        def avg_latency(lines):
                            tot, cnt = {}, {}
                            for line in lines:
                                d = _parse(line)
                                if "svc" in d and "level" in d:
                                    lat = _latency(d)
                                    if lat is not None:
                                        tot[d["svc"]] = tot.get(d["svc"], 0) + lat
                                        cnt[d["svc"]] = cnt.get(d["svc"], 0) + 1
                            return {s: tot[s] // cnt[s] for s in tot}
                    """), gen=g, edges=[[[]]])
    if v == 3:
        return dict(fn="top_error_services", sig="def top_error_services(lines):",
                    spec=_LOG_SPEC + "Return the (up to) 2 services with the most ERROR lines as a list of [service, count] pairs, ordered by count descending and then service name ascending. Services with zero errors are never included.",
                    ref=_src(_LOG_PARSE + """
                        def top_error_services(lines):
                            c = {}
                            for line in lines:
                                d = _parse(line)
                                if "svc" in d and "level" in d and d["level"] == "ERROR":
                                    c[d["svc"]] = c.get(d["svc"], 0) + 1
                            items = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))
                            return [[s, n] for s, n in items[:2]]
                    """), gen=g, edges=[[[]]])
    if v == 4:
        return dict(fn="per_minute", sig="def per_minute(lines, level):",
                    spec=_LOG_SPEC + "Given a level string, return a dict mapping 'HH:MM' (taken from the timestamp, ignoring the date and seconds) to the number of valid lines having exactly that level.",
                    ref=_src(_LOG_PARSE + """
                        def per_minute(lines, level):
                            out = {}
                            for line in lines:
                                d = _parse(line)
                                if "svc" in d and "level" in d and d["level"] == level:
                                    key = line.split()[0][11:16]
                                    out[key] = out.get(key, 0) + 1
                            return out
                    """), gen=lambda rng: [_log_lines(rng), rng.choice(["ERROR", "WARN", "INFO"])],
                    edges=[[[], "ERROR"]])

    def gen(rng):
        users = ["ann", "bob", "cy", "dee"]
        lines = []
        for _ in range(rng.randint(2, 12)):
            if rng.random() < 0.1:
                lines.append(rng.choice(["", "noise", "user=ann"]))
            else:
                lines.append(f"2024-05-01T10:{rng.randint(0, 59):02d}:00 user={rng.choice(users)} action={rng.choice(['login', 'logout', 'view'])}")
        return [lines]
    return dict(fn="logged_in", sig="def logged_in(lines):",
                spec=("Each line looks like `2024-05-01T10:00:00 user=ann action=login`. Process lines in the given order. "
                      "A line is valid only if it has both `user=` and `action=` fields (space-separated key=value); ignore other lines. "
                      "action=login adds the user to the logged-in set (no effect if already in it); action=logout removes them (no effect if not in it); "
                      "other actions are ignored. Return the sorted list of users logged in at the end."),
                ref=_src(_LOG_PARSE + """
                    def logged_in(lines):
                        on = set()
                        for line in lines:
                            d = _parse(line)
                            if "user" in d and "action" in d:
                                if d["action"] == "login":
                                    on.add(d["user"])
                                elif d["action"] == "logout":
                                    on.discard(d["user"])
                        return sorted(on)
                """), gen=gen, edges=[[[]], [["x user=a action=logout"]]])


def _balanced(rng, n):
    s, stack = [], []
    pairs = {"(": ")", "[": "]", "{": "}"}
    for _ in range(n):
        if stack and rng.random() < 0.5:
            s.append(pairs[stack.pop()])
        else:
            o = rng.choice("([{")
            stack.append(o)
            s.append(o)
    while stack:
        s.append(pairs[stack.pop()])
    return "".join(s)


def _csv_serialize(fields, rng):
    out = []
    for f in fields:
        if "," in f or '"' in f or rng.random() < 0.2:
            out.append('"' + f.replace('"', '""') + '"')
        else:
            out.append(f)
    return ",".join(out)


def _fam_state(v):
    if v == 0:
        def gen(rng):
            segs = []
            for _ in range(rng.randint(0, 6)):
                k = rng.choice(["a", "b", "name", "n", "flag", "x"])
                val = rng.choice(["true", "false", "True", str(rng.randint(-20, 99)), rng.choice(WORDS), " " + rng.choice(WORDS) + " ", "007", "3.5"])
                segs.append(rng.choice(["", " "]) + k + "=" + val if rng.random() > 0.12 else rng.choice(["", "junk", " "]))
            return [";".join(segs)]
        return dict(fn="parse_kv", sig="def parse_kv(s):",
                    spec=("`s` is a string of `key=value` segments separated by semicolons. Strip whitespace around keys and values. "
                          "Skip segments that are empty or contain no '='. Split each segment on the FIRST '='. Value conversion: exactly "
                          "'true' / 'false' (lowercase) become booleans; a value matching an optional '-' followed by digits only becomes an int "
                          "(so '007' -> 7, '-5' -> -5, '3.5' stays the string '3.5'); anything else stays a string. Later duplicate keys override earlier ones. Return a dict."),
                    ref=_src("""
                        import re
                        def parse_kv(s):
                            out = {}
                            for seg in s.split(";"):
                                if "=" not in seg:
                                    continue
                                k, v = seg.split("=", 1)
                                k, v = k.strip(), v.strip()
                                if v == "true":
                                    val = True
                                elif v == "false":
                                    val = False
                                elif re.fullmatch(r"-?\\d+", v):
                                    val = int(v)
                                else:
                                    val = v
                                out[k] = val
                            return out
                    """), gen=gen, edges=[[""], [";;"], ["a=1;a=false"]])
    if v == 1:
        return dict(fn="final_state", sig="def final_state(events):",
                    spec=("A door controller starts in state 'CLOSED'. Process the events (strings) in order with these transitions: "
                          "CLOSED+open -> OPEN; OPEN+close -> CLOSED; CLOSED+lock -> LOCKED; LOCKED+unlock -> CLOSED; LOCKED+open -> ALARM; "
                          "ALARM+reset -> CLOSED. Any event that has no transition from the current state is ignored. Return the final state string."),
                    ref=_src("""
                        def final_state(events):
                            T = {("CLOSED", "open"): "OPEN", ("OPEN", "close"): "CLOSED", ("CLOSED", "lock"): "LOCKED",
                                 ("LOCKED", "unlock"): "CLOSED", ("LOCKED", "open"): "ALARM", ("ALARM", "reset"): "CLOSED"}
                            st = "CLOSED"
                            for e in events:
                                st = T.get((st, e), st)
                            return st
                    """),
                    gen=lambda rng: [[rng.choice(["open", "close", "lock", "unlock", "reset", "kick"]) for _ in range(rng.randint(0, 10))]],
                    edges=[[[]], [["lock", "open", "reset"]], [["lock", "open", "close", "unlock"]]])
    if v == 2:
        def gen(rng):
            s = list(_balanced(rng, rng.randint(0, 5)))
            for _ in range(rng.randint(0, 2)):
                s.insert(rng.randint(0, len(s)), rng.choice("abc ") if rng.random() < 0.5 else rng.choice(")]}([{"))
            if s and rng.random() < 0.4:
                s.pop(rng.randrange(len(s)))
            return ["".join(s)]
        return dict(fn="first_unbalanced", sig="def first_unbalanced(s):",
                    spec=("Check bracket balance for (), [] and {}; all other characters are ignored. Scan left to right with a stack. "
                          "Return the 0-based index of the first closing bracket that has no matching opener on top of the stack (either the "
                          "stack is empty or the top is a different bracket type). If the scan finishes with unclosed openers still on the "
                          "stack, return len(s). If everything is balanced return -1."),
                    ref=_src("""
                        def first_unbalanced(s):
                            pairs = {")": "(", "]": "[", "}": "{"}
                            st = []
                            for i, c in enumerate(s):
                                if c in "([{":
                                    st.append(c)
                                elif c in pairs:
                                    if not st or st[-1] != pairs[c]:
                                        return i
                                    st.pop()
                            return len(s) if st else -1
                    """), gen=gen, edges=[[""], ["abc"], ["("], [")"], ["([)]"], ["{[()]}"]])
    if v == 3:
        pool = ["", "a", "hello world", "x,y", 'say "hi"', "  pad ", "1", "q,r,s", '""', "end"]

        def gen(rng):
            return [_csv_serialize([rng.choice(pool) for _ in range(rng.randint(1, 5))], rng)]
        return dict(fn="parse_csv_line", sig="def parse_csv_line(line):",
                    spec=("Parse one CSV line into a list of string fields. Fields are separated by commas. A field may be wrapped in double quotes, "
                          "in which case commas inside are literal and a doubled quote (\"\") inside means one literal quote. Unquoted fields are kept "
                          "verbatim (no whitespace stripping). An empty line returns ['']. Quote characters only have special meaning as described "
                          "(a quote begins quoting wherever it appears outside quotes)."),
                    ref=_src("""
                        def parse_csv_line(line):
                            fields, cur, i, inq = [], [], 0, False
                            while i < len(line):
                                c = line[i]
                                if inq:
                                    if c == '"':
                                        if i + 1 < len(line) and line[i + 1] == '"':
                                            cur.append('"')
                                            i += 1
                                        else:
                                            inq = False
                                    else:
                                        cur.append(c)
                                else:
                                    if c == '"':
                                        inq = True
                                    elif c == ",":
                                        fields.append("".join(cur))
                                        cur = []
                                    else:
                                        cur.append(c)
                                i += 1
                            fields.append("".join(cur))
                            return fields
                    """), gen=gen, edges=[[""], [","], ['""'], ['"a,b",c']])
    if v == 4:
        return dict(fn="lock_state", sig="def lock_state(events):",
                    spec=("A keypad lock starts with state 'IDLE' and a wrong-attempt counter of 0. Process events in order: 'wrong' -> counter += 1, and if "
                          "the counter has reached 3 the state becomes 'LOCKED'; 'right' -> if the state is not 'LOCKED', set counter = 0 and state = 'OPEN' "
                          "(if LOCKED it does nothing); 'close' -> if the state is 'OPEN' it becomes 'IDLE'; 'admin' -> state = 'IDLE' and counter = 0 "
                          "(works even when LOCKED). Other events are ignored. Return [state, counter] as a list. Note the counter keeps increasing past 3 "
                          "while LOCKED."),
                    ref=_src("""
                        def lock_state(events):
                            st, c = "IDLE", 0
                            for e in events:
                                if e == "wrong":
                                    c += 1
                                    if c >= 3:
                                        st = "LOCKED"
                                elif e == "right":
                                    if st != "LOCKED":
                                        c = 0
                                        st = "OPEN"
                                elif e == "close":
                                    if st == "OPEN":
                                        st = "IDLE"
                                elif e == "admin":
                                    st, c = "IDLE", 0
                            return [st, c]
                    """),
                    gen=lambda rng: [[rng.choice(["wrong", "wrong", "right", "close", "admin", "noop"]) for _ in range(rng.randint(0, 12))]],
                    edges=[[[]], [["wrong", "wrong", "wrong", "wrong", "right"]], [["wrong", "wrong", "right", "wrong"]]])

    def gen(rng):
        out = []
        for _ in range(rng.randint(0, 7)):
            s = f"{rng.randint(0, 3)}.{rng.randint(0, 12)}.{rng.randint(0, 12)}"
            if rng.random() < 0.3:
                s += f"-rc{rng.randint(1, 3)}"
            out.append(s)
        return [out]
    return dict(fn="sort_versions", sig="def sort_versions(versions):",
                spec=("Each version is 'MAJOR.MINOR.PATCH' (non-negative integers, compared numerically, so 1.10.0 > 1.9.0), optionally followed by "
                      "'-rcN' (N an integer). A release candidate sorts BEFORE the plain release of the same triple, and rc candidates of the same "
                      "triple are ordered by N numerically. Return the versions sorted ascending as a new list; equal versions keep their original order."),
                ref=_src("""
                    def sort_versions(versions):
                        def key(v):
                            base, _, rc = v.partition("-rc")
                            nums = tuple(int(p) for p in base.split("."))
                            return (nums, 1, 0) if not rc and "-rc" not in v else (nums, 0, int(rc))
                        return sorted(versions, key=key)
                """), gen=gen, edges=[[[]], [["1.0.0-rc2", "1.0.0", "1.0.0-rc10"]]])


def _fam_dp(v):
    if v == 0:
        def gen(rng):
            n = rng.randint(0, 6)
            return [[rng.randint(1, 9) for _ in range(n)], [rng.randint(1, 20) for _ in range(n)], rng.randint(0, 20)]
        return dict(fn="knapsack", sig="def knapsack(weights, values, capacity):",
                    spec="0/1 knapsack: each item i has weights[i] and values[i] (positive ints) and can be taken at most once. Return the maximum total value with total weight <= capacity.",
                    ref=_src("""
                        def knapsack(weights, values, capacity):
                            dp = [0] * (capacity + 1)
                            for w, val in zip(weights, values):
                                for c in range(capacity, w - 1, -1):
                                    dp[c] = max(dp[c], dp[c - w] + val)
                            return dp[capacity]
                    """), gen=gen, edges=[[[], [], 5], [[3], [4], 2], [[2, 2], [3, 3], 0]])
    if v == 1:
        return dict(fn="min_coins", sig="def min_coins(coins, amount):",
                    spec="Given distinct positive coin denominations (unlimited supply of each), return the minimum number of coins that sum exactly to `amount`, or -1 if impossible. amount == 0 needs 0 coins.",
                    ref=_src("""
                        def min_coins(coins, amount):
                            INF = float("inf")
                            dp = [0] + [INF] * amount
                            for a in range(1, amount + 1):
                                for c in coins:
                                    if c <= a and dp[a - c] + 1 < dp[a]:
                                        dp[a] = dp[a - c] + 1
                            return -1 if dp[amount] == INF else dp[amount]
                    """),
                    gen=lambda rng: [rng.sample(range(1, 13), rng.randint(1, 4)), rng.randint(0, 40)],
                    edges=[[[2], 3], [[5], 0], [[1, 3, 4], 6]])
    if v == 2:
        return dict(fn="lcs_length", sig="def lcs_length(a, b):",
                    spec="Return the length of the longest common SUBSEQUENCE (not substring) of strings a and b.",
                    ref=_src("""
                        def lcs_length(a, b):
                            prev = [0] * (len(b) + 1)
                            for ca in a:
                                cur = [0]
                                for j, cb in enumerate(b, 1):
                                    cur.append(prev[j - 1] + 1 if ca == cb else max(prev[j], cur[j - 1]))
                                prev = cur
                            return prev[-1]
                    """),
                    gen=lambda rng: ["".join(rng.choice("abcd") for _ in range(rng.randint(0, 9))),
                                     "".join(rng.choice("abcd") for _ in range(rng.randint(0, 9)))],
                    edges=[["", ""], ["abc", ""], ["abcbdab", "bdcaba"]])
    if v == 3:
        return dict(fn="edit_cost", sig="def edit_cost(a, b):",
                    spec=("Minimum cost to transform string a into string b using single-character operations on a: insert a character costs 1, "
                          "delete a character costs 2, substitute a character costs 2. Return the minimum total cost."),
                    ref=_src("""
                        def edit_cost(a, b):
                            m, n = len(a), len(b)
                            dp = [[0] * (n + 1) for _ in range(m + 1)]
                            for i in range(1, m + 1):
                                dp[i][0] = 2 * i
                            for j in range(1, n + 1):
                                dp[0][j] = j
                            for i in range(1, m + 1):
                                for j in range(1, n + 1):
                                    sub = dp[i - 1][j - 1] + (0 if a[i - 1] == b[j - 1] else 2)
                                    dp[i][j] = min(sub, dp[i - 1][j] + 2, dp[i][j - 1] + 1)
                            return dp[m][n]
                    """),
                    gen=lambda rng: ["".join(rng.choice("abc") for _ in range(rng.randint(0, 7))),
                                     "".join(rng.choice("abc") for _ in range(rng.randint(0, 7)))],
                    edges=[["", ""], ["", "abc"], ["abc", ""], ["a", "b"]])
    if v == 4:
        return dict(fn="lis_length", sig="def lis_length(nums):",
                    spec="Return the length of the longest STRICTLY increasing subsequence of the list of integers `nums` (0 for an empty list).",
                    ref=_src("""
                        def lis_length(nums):
                            dp = []
                            for x in nums:
                                best = 0
                                for i in range(len(dp)):
                                    if dp[i][0] < x:
                                        best = max(best, dp[i][1])
                                dp.append((x, best + 1))
                            return max((l for _, l in dp), default=0)
                    """),
                    gen=lambda rng: [[rng.randint(-5, 9) for _ in range(rng.randint(0, 10))]],
                    edges=[[[]], [[3, 3, 3]], [[5, 4, 3, 2]]])
    return dict(fn="count_ways", sig="def count_ways(coins, amount):",
                spec="Given distinct positive coin denominations (unlimited supply), return the number of distinct COMBINATIONS (order does not matter) of coins that sum exactly to `amount`. amount == 0 has exactly 1 way (the empty combination).",
                ref=_src("""
                    def count_ways(coins, amount):
                        dp = [1] + [0] * amount
                        for c in coins:
                            for a in range(c, amount + 1):
                                dp[a] += dp[a - c]
                        return dp[amount]
                """),
                gen=lambda rng: [rng.sample(range(1, 11), rng.randint(1, 4)), rng.randint(0, 30)],
                edges=[[[2], 3], [[3], 0], [[1, 2, 5], 5]])


def _bytes(rng, lo=0, hi=10):
    return [rng.randint(0, 255) for _ in range(rng.randint(lo, hi))]


_FRAME_REF = '''
def build_frame(payload):
    cs = len(payload)
    for b in payload:
        cs ^= b
    return bytes([0xAA, len(payload)] + list(payload) + [cs]).hex().upper()
'''


def _fam_bits(v):
    if v == 0:
        return dict(fn="build_frame", sig="def build_frame(payload):",
                    spec=("`payload` is a list of ints 0..255 (at most 200 bytes). Build a frame: byte 0 is the header 0xAA, byte 1 is the payload length, "
                          "then the payload bytes, then a checksum byte equal to the XOR of the length byte and all payload bytes. Return the whole frame "
                          "as an UPPERCASE hex string with no separators (e.g. 'AA02010203...')."),
                    ref=_src(_FRAME_REF), gen=lambda rng: [_bytes(rng)], edges=[[[]], [[255]], [[0, 0]]])
    if v == 1:
        def gen(rng):
            ns = {}
            exec(_FRAME_REF, ns)
            h = ns["build_frame"](_bytes(rng, 0, 6))
            r = rng.random()
            if r < 0.15:
                h = h[:-2] + format((int(h[-2:], 16) + 1) % 256, "02X")
            elif r < 0.3:
                h = "AB" + h[2:]
            elif r < 0.4:
                h = h[:-2]
            elif r < 0.5:
                h = h + "0"
            elif r < 0.55:
                h = h[:2] + format((int(h[2:4], 16) + 1) % 256, "02X") + h[4:]
            elif r < 0.65:
                h = h.lower()
            return [h]
        return dict(fn="parse_frame", sig="def parse_frame(hexstr):",
                    spec=("`hexstr` is a hex string (upper or lower case, no separators) encoding a frame: header byte 0xAA, a length byte L, L payload bytes, "
                          "then one checksum byte equal to the XOR of the length byte and all payload bytes. Return the payload as a list of ints, or None if "
                          "the string is not valid hex, has an odd number of digits, has the wrong header, the wrong total size for the stated length, or a bad checksum."),
                    ref=_src("""
                        def parse_frame(hexstr):
                            try:
                                if len(hexstr) % 2:
                                    return None
                                data = bytes.fromhex(hexstr)
                            except ValueError:
                                return None
                            if len(data) < 3 or data[0] != 0xAA or len(data) != data[1] + 3:
                                return None
                            cs = data[1]
                            for b in data[2:-1]:
                                cs ^= b
                            if cs != data[-1]:
                                return None
                            return list(data[2:-1])
                    """), gen=gen, edges=[[""], ["AA00"], ["AA0000"], ["zz"]])
    if v == 2:
        return dict(fn="crc8", sig="def crc8(data):",
                    spec=("Compute CRC-8 of the list of byte values `data` with polynomial 0x07, initial value 0x00, no input/output reflection and no final XOR "
                          "(the plain 'CRC-8' / SMBus variant). Process each byte MSB first. Return an int 0..255. crc8([]) == 0."),
                    ref=_src("""
                        def crc8(data):
                            crc = 0
                            for b in data:
                                crc ^= b
                                for _ in range(8):
                                    crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
                            return crc
                    """), gen=lambda rng: [_bytes(rng, 0, 8)], edges=[[[]], [[0]], [[49, 50, 51, 52, 53, 54, 55, 56, 57]]])
    if v == 3:
        return dict(fn="unpack_word", sig="def unpack_word(word):",
                    spec=("`word` is a 16-bit unsigned int. Bits 15..12 are field a (unsigned 4-bit), bits 11..7 are field b (unsigned 5-bit), and bits 6..0 are "
                          "field c, a SIGNED 7-bit two's-complement value (-64..63). Return [a, b, c]."),
                    ref=_src("""
                        def unpack_word(word):
                            a = (word >> 12) & 0xF
                            b = (word >> 7) & 0x1F
                            c = word & 0x7F
                            if c >= 64:
                                c -= 128
                            return [a, b, c]
                    """), gen=lambda rng: [rng.randint(0, 65535)], edges=[[0], [65535], [0x003F], [0x0040]])
    if v == 4:
        return dict(fn="stuff", sig="def stuff(data):",
                    spec=("Byte-stuff the list of ints `data` (0..255) like HDLC: every 0x7E becomes the two bytes 0x7D, 0x5E and every 0x7D becomes the two "
                          "bytes 0x7D, 0x5D; all other bytes are copied unchanged. Return the new list of ints."),
                    ref=_src("""
                        def stuff(data):
                            out = []
                            for b in data:
                                if b == 0x7E:
                                    out += [0x7D, 0x5E]
                                elif b == 0x7D:
                                    out += [0x7D, 0x5D]
                                else:
                                    out.append(b)
                            return out
                    """),
                    gen=lambda rng: [[rng.choice([0x7E, 0x7D, rng.randint(0, 255)]) for _ in range(rng.randint(0, 9))]],
                    edges=[[[]], [[126, 125]], [[94, 93]]])
    return dict(fn="hexdump", sig="def hexdump(data):",
                spec=("Format the list of ints `data` (0..255) as a hex dump: 8 bytes per line; each line is the offset of its first byte as 4 lowercase hex "
                      "digits, a colon and a space, then the bytes as 2-digit lowercase hex separated by single spaces (e.g. '0008: 0a ff'). Lines are joined with "
                      "'\\n' with no trailing newline. Empty data returns ''."),
                ref=_src("""
                    def hexdump(data):
                        lines = []
                        for off in range(0, len(data), 8):
                            chunk = data[off:off + 8]
                            lines.append("%04x: " % off + " ".join("%02x" % b for b in chunk))
                        return "\\n".join(lines)
                """), gen=lambda rng: [_bytes(rng, 0, 20)], edges=[[[]], [[255]], [list(range(8))], [list(range(9))]])


def _phrase(rng, n_hi=6):
    pool = ["Hello", "world", "The", "of", "and", "a", "to", "foo-bar", "Python3", "it's", "a", "the", "OF", "x", "end", "THE"]
    return [rng.choice(pool) for _ in range(rng.randint(0, n_hi))]


def _fam_text(v):
    if v == 0:
        def gen(rng):
            pool = ["Hello", "World!", "  a  ", "c++", "Zeta_9", "--", "naïve", "x y", "100%"]
            return ["".join(rng.choice(pool) + rng.choice(["", " ", "-", "!!"]) for _ in range(rng.randint(0, 4)))]
        return dict(fn="slugify", sig="def slugify(s):",
                    spec=("Lowercase the string, then replace every maximal run of characters outside [a-z0-9] with a single '-', then strip leading and "
                          "trailing '-'. (Non-ASCII letters therefore count as separators.) Return the slug."),
                    ref=_src("""
                        import re
                        def slugify(s):
                            return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
                    """), gen=gen, edges=[[""], ["---"], ["Already-Slug"]])
    if v == 1:
        return dict(fn="title_case", sig="def title_case(s):",
                    spec=("Split `s` on whitespace and re-join with single spaces. Each word is converted to lowercase and then capitalised (first letter upper) EXCEPT "
                          "the small words a, an, the, of, and, or, in, on, to, which stay lowercase unless they are the first or the last word. Empty/blank input returns ''."),
                    ref=_src("""
                        def title_case(s):
                            small = {"a", "an", "the", "of", "and", "or", "in", "on", "to"}
                            words = s.split()
                            out = []
                            for i, w in enumerate(words):
                                lw = w.lower()
                                if lw in small and 0 < i < len(words) - 1:
                                    out.append(lw)
                                else:
                                    out.append(lw[:1].upper() + lw[1:])
                            return " ".join(out)
                    """), gen=lambda rng: [rng.choice(["  ", " ", "   "]).join(_phrase(rng))],
                    edges=[[""], ["   "], ["the end of the"], ["a"]])
    if v == 2:
        def gen(rng):
            parts = []
            for i in range(rng.randint(1, 4)):
                k = rng.random()
                if k < 0.35:
                    w = "".join(rng.choice("ABCDEFGH") for _ in range(rng.randint(2, 4)))
                elif k < 0.7:
                    w = rng.choice(WORDS).capitalize()
                else:
                    w = rng.choice(WORDS)
                if i == 0 and w.isupper() is False:
                    w = w.lower() if rng.random() < 0.5 else w
                parts.append(w)
            return ["".join(parts)]
        return dict(fn="camel_to_snake", sig="def camel_to_snake(s):",
                    spec=("`s` contains only ASCII letters. Convert camelCase / PascalCase to snake_case: insert '_' between a lowercase letter and a following "
                          "uppercase letter, and also before the last uppercase letter of an acronym when it is followed by a lowercase letter "
                          "(so 'HTTPServerError' -> 'http_server_error', 'parseURL' -> 'parse_url', 'ABC' -> 'abc'). Return the result in lowercase."),
                    ref=_src("""
                        import re
                        def camel_to_snake(s):
                            return re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", s).lower()
                    """), gen=gen, edges=[[""], ["already"], ["HTTPServerError"], ["parseURL"]])
    if v == 3:
        return dict(fn="wrap_text", sig="def wrap_text(text, width):",
                    spec=("Greedy word wrap: split `text` on whitespace into words, then pack words into lines separated by single spaces, starting a new line "
                          "whenever adding the next word would make the line longer than `width` characters. A word longer than width gets its own line "
                          "(never split a word). Return the list of lines; empty text returns []. width >= 1."),
                    ref=_src("""
                        def wrap_text(text, width):
                            lines, cur = [], ""
                            for w in text.split():
                                if not cur:
                                    cur = w
                                elif len(cur) + 1 + len(w) <= width:
                                    cur += " " + w
                                else:
                                    lines.append(cur)
                                    cur = w
                            if cur:
                                lines.append(cur)
                            return lines
                    """),
                    gen=lambda rng: [" ".join(rng.choice(WORDS[:12]) for _ in range(rng.randint(0, 10))), rng.randint(3, 16)],
                    edges=[["", 5], ["supercalifragilistic is long", 5], ["a b c", 1]])
    if v == 4:
        return dict(fn="dedupe_words", sig="def dedupe_words(s):",
                    spec=("Split `s` on whitespace. Drop a word if it equals (case-insensitively) the previously KEPT word; otherwise keep it with its original "
                          "casing. Re-join the kept words with single spaces. Blank input returns ''."),
                    ref=_src("""
                        def dedupe_words(s):
                            out = []
                            for w in s.split():
                                if not out or out[-1].lower() != w.lower():
                                    out.append(w)
                            return " ".join(out)
                    """),
                    gen=lambda rng: [" ".join(rng.choice(["the", "The", "cat", "sat", "on", "on", "mat"]) for _ in range(rng.randint(0, 10)))],
                    edges=[[""], ["a A a"], ["x  x   y"]])

    def gen(rng):
        toks = [f"{rng.randint(0, 40)}{rng.choice('dhms')}" for _ in range(rng.randint(0, 4))]
        if toks and rng.random() < 0.2:
            toks[rng.randrange(len(toks))] = rng.choice(["5x", "h", "3", "1h30m", "-2m"])
        return [rng.choice([" ", "  "]).join(toks)]
    return dict(fn="parse_duration", sig="def parse_duration(s):",
                spec=("`s` is a whitespace-separated list of duration tokens like '2d 3h 15m 40s' (units d=86400s, h=3600s, m=60s, s=1s; each token is digits "
                      "immediately followed by exactly one unit letter). Return the total number of seconds as an int. If ANY token is malformed return -1. "
                      "Blank input returns 0."),
                ref=_src("""
                    import re
                    def parse_duration(s):
                        mult = {"d": 86400, "h": 3600, "m": 60, "s": 1}
                        total = 0
                        for tok in s.split():
                            m = re.fullmatch(r"(\\d+)([dhms])", tok)
                            if not m:
                                return -1
                            total += int(m.group(1)) * mult[m.group(2)]
                        return total
                """), gen=gen, edges=[[""], ["   "], ["1d 1h 1m 1s"], ["1h30m"]])


CE_FAMILIES = [("intervals", _fam_intervals), ("graph", _fam_graph), ("expr", _fam_expr), ("logs", _fam_logs),
               ("state", _fam_state), ("dp", _fam_dp), ("bits", _fam_bits), ("text", _fam_text)]


def _build_cases(rng, spec, n_ex=2, n_hidden=10):
    ns = {}
    exec(compile(spec["ref"], "<ref>", "exec"), ns)
    f = ns[spec["fn"]]
    seen, cases = set(), []

    def add(args):
        try:
            exp = json.loads(json.dumps(f(*copy.deepcopy(args))))
        except Exception:
            return False
        key = json.dumps(args, sort_keys=True)
        if key in seen:
            return False
        seen.add(key)
        cases.append([json.loads(key), exp])
        return True

    tries = 0
    while len(cases) < n_ex and tries < 500:
        tries += 1
        add(spec["gen"](rng))
    n_examples = len(cases)
    for e in spec["edges"]:
        add(e)
    target = n_examples + len(spec["edges"]) + n_hidden
    while len(cases) < target and tries < 3000:
        tries += 1
        add(spec["gen"](rng))
    assert len(cases) >= n_examples + 6, f"too few cases for {spec['fn']}"
    return cases, n_examples


def _ce_prompt(spec, examples):
    lines = []
    for args, exp in examples:
        lines.append(f"    {spec['fn']}({', '.join(repr(a) for a in args)}) == {exp!r}")
    return (f"Write a Python 3 function with exactly this signature:\n\n    {spec['sig']}\n\n{spec['spec']}\n\n"
            "Examples:\n" + "\n".join(lines) + "\n\n"
            "Use only the standard library. Do not read input and do not print anything. Reply with only the complete code "
            "(the function plus any helpers) in a single ```python code block.")


def gen_code_exec():
    tasks = []
    idx = 0
    for fam, fn in CE_FAMILIES:
        for v in range(6):
            rng = _rng("code_exec", fam, v)
            spec = fn(v)
            cases, n_ex = _build_cases(rng, spec)
            prompt = _ce_prompt(spec, cases[:n_ex])
            tasks.append(_record(
                "code_exec", idx, fam, [{"role": "user", "content": prompt}],
                {"function": spec["fn"], "n_tests": len(cases)},
                {"type": "code_exec", "function": spec["fn"], "tests": cases, "timeout_s": CODE_TIMEOUT_S},
                {"content": "```python\n" + spec["ref"] + "```"}))
            idx += 1
    return tasks


# ---------------------------------------------------------------------------
# Category 2: code_trace
# ---------------------------------------------------------------------------

def _t_closures(rng):
    return _src("""
        k = __K__
        fs = []
        for i in range(__N__):
            fs.append(lambda x: x * i + k)
        gs = [(lambda x, i=i: x * i + k) for i in range(__N__)]
        def make():
            c = 0
            def inc(d=__D__):
                nonlocal c
                c += d
                return c
            return inc
        a = make()
        b = make()
        print([f(2) for f in fs])
        print([g(2) for g in gs])
        print(a(), a(), b(), a(__E__))
    """, K=rng.randint(1, 9), N=rng.randint(3, 5), D=rng.randint(1, 4), E=rng.randint(5, 9))


def _t_alias(rng):
    m, n = rng.randint(2, 4), rng.randint(2, 4)
    return _src("""
        grid = [[0] * __N__] * __M__
        grid[__R__][__C__] = 7
        print(grid)
        good = [[0] * __N__ for _ in range(__M__)]
        good[__R__][__C__] = 7
        print(good)
        a = [1, 2, 3]
        b = a
        b += [__X__]
        c = a
        c = c + [__Y__]
        print(a, b, c)
        def f(x, acc=[]):
            acc.append(x)
            return acc
        f(1)
        print(f(__Z__), f(2, []))
    """, M=m, N=n, R=rng.randrange(m), C=rng.randrange(n), X=rng.randint(4, 9), Y=rng.randint(4, 9), Z=rng.randint(4, 9))


def _t_gen(rng):
    return _src("""
        def gen(n):
            i = 0
            while i < n:
                got = yield i * __A__
                if got is not None:
                    i += got
                i += 1
        g = gen(__N__)
        print(next(g))
        print(g.send(__S__))
        print(next(g))
        print(list(g))
        def evens():
            for x in gen(__N__):
                if x % 2 == 0:
                    yield x
        print(sum(evens()))
    """, A=rng.randint(1, 3), N=rng.randint(6, 12), S=rng.randint(1, 3))


def _t_memo(rng):
    return _src("""
        calls = 0
        memo = {}
        def f(n):
            global calls
            calls += 1
            if n < __B__:
                return n + __C__
            if n in memo:
                return memo[n]
            r = f(n - 1) + f(n - __D__)
            memo[n] = r
            return r
        print(f(__N__), calls)
        calls = 0
        print(f(__N__), calls)
        memo.clear()
        calls = 0
        print(f(__M__), calls)
    """, B=rng.randint(2, 3), C=rng.randint(0, 3), D=rng.randint(2, 3), N=rng.randint(7, 12), M=rng.randint(3, 6))


def _t_rec(rng):
    return _src("""
        def h(n, a, b):
            if n == 0:
                return 1 if (a + b) % __M__ == 0 else 0
            return h(n - 1, a + n, b) + h(n - 1, a, b + n * __T__)
        print(h(__N__, 0, 0))
        def rev(s):
            return s if len(s) <= 1 else rev(s[1:]) + s[0]
        print(rev("__W__"))
        def pw(x, e):
            if e == 0:
                return 1
            half = pw(x, e // 2)
            return half * half * (x if e % 2 else 1)
        print(pw(__X__, __E__))
    """, M=rng.randint(2, 7), T=rng.randint(1, 4), N=rng.randint(4, 8), W=rng.choice(WORDS), X=rng.randint(2, 5), E=rng.randint(3, 11))


def _t_bits(rng):
    p, q = rng.randint(3, 20), rng.randint(2, 9)
    return _src("""
        x = __X0__
        out = []
        for _ in range(__N__):
            x = (x * __A__ + __C__) % __M__
            x ^= x >> __S__
            out.append(x & 0xFF)
        print(out)
        print(-__P__ % __Q__, __P__ % -__Q__, -__P__ // __Q__, divmod(-__P__, __Q__))
        print(bin(__U__ & __W__), hex(__U__ | __W__), __U__ ^ __W__, ~__U__, __U__ << 3, -__P__ >> 1)
    """, X0=rng.randint(1, 99), N=rng.randint(3, 6), A=rng.choice([5, 7, 13, 31]), C=rng.randint(1, 20),
        M=rng.choice([97, 101, 256, 1000]), S=rng.randint(1, 4), P=p, Q=q, U=rng.randint(10, 200), W=rng.randint(10, 200))


def _t_offby(rng):
    n = rng.randint(6, 10)
    word = rng.choice(WORDS)
    return _src("""
        s = "__WORD__"
        print(s[__A__:__B__], s[-__C__:], s[::__D__], s[__E__:0:-1])
        xs = list(range(__N__))
        print(xs[__I__:__J__:__K__], xs[-3:-1], len(xs[__N__:]))
        total = 0
        i = 0
        while i <= __N2__:
            total += i
            i += __ST__
        print(total, i)
        print(list(range(__HI__, __LO__, -__ST__)))
    """, WORD=word, A=rng.randint(0, 2), B=rng.randint(3, len(word)), C=rng.randint(1, 3), D=rng.randint(2, 3),
        E=rng.randint(2, len(word) - 1), N=n, I=rng.randint(0, 2), J=rng.randint(n - 3, n), K=rng.randint(1, 3),
        N2=rng.randint(6, 12), ST=rng.randint(2, 4), HI=rng.randint(10, 14), LO=rng.randint(0, 4))


def _t_misc(rng):
    words = [rng.choice(WORDS) for _ in range(rng.randint(4, 6))]
    rows = [(rng.randint(1, 5), rng.randint(1, 3)) for _ in range(rng.randint(4, 5))]
    return _src("""
        def t():
            try:
                return "try"
            finally:
                print("fin")
        print(t())
        def u():
            x = __A__
            try:
                x += 1
                raise ValueError
            except ValueError:
                x *= __B__
                return x
            finally:
                x = 0
        print(u())
        d = {}
        for w in __WORDS__:
            d.setdefault(len(w), []).append(w)
        print(d)
        rows = __ROWS__
        print(sorted(rows, key=lambda r: (r[1], -r[0])))
        class C:
            n = 0
            def __init__(self):
                C.n += 1
                self.id = C.n
        objs = [C() for _ in range(__K__)]
        print([o.id for o in objs], C.n)
    """, A=rng.randint(1, 9), B=rng.randint(2, 5), WORDS=repr(words), ROWS=repr(rows), K=rng.randint(2, 4))


TRACE_FAMILIES = [("closures", _t_closures), ("aliasing", _t_alias), ("generators", _t_gen), ("memoization", _t_memo),
                  ("recursion", _t_rec), ("bitwise_modulo", _t_bits), ("off_by_one", _t_offby), ("misc_semantics", _t_misc)]


def _run_snippet(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(code, "<snippet>", "exec"), {"__name__": "__main__"})
    return buf.getvalue()


def gen_code_trace():
    tasks, seen = [], set()
    idx = 0
    for fam, fn in TRACE_FAMILIES:
        for v in range(6):
            rng = _rng("code_trace", fam, v)
            for _attempt in range(50):
                code = fn(rng)
                if code in seen:
                    continue
                try:
                    out = _run_snippet(code)
                except Exception:
                    continue
                break
            else:
                raise RuntimeError(f"code_trace {fam} {v} failed")
            seen.add(code)
            lines = out.splitlines()
            prompt = ("Here is a Python 3 program:\n\n```python\n" + code + "```\n\n"
                      "What exactly does it print to stdout? " + JSON_RULE + " of the form {\"stdout\": [\"line 1\", \"line 2\", ...]} "
                      "where each element is one printed line, as a string, exactly as printed (no trailing newline characters).")
            tasks.append(_json_task("code_trace", idx, fam, prompt, {"stdout": lines}))
            idx += 1
    return tasks


# ---------------------------------------------------------------------------
# Category 3: structured_reasoning
# ---------------------------------------------------------------------------

def _r_schedule(rng):
    n, W = rng.randint(5, 8), rng.choice([2, 3])
    durs = [rng.randint(1, 6) for _ in range(n)]
    deps = []
    for k in range(n):
        d = [j for j in range(k) if rng.random() < 0.3][:2]
        deps.append(d)
    start, done, running, t = {}, set(), [], 0
    while True:
        for ft, k in running:
            if ft <= t:
                done.add(k)
        running = [(ft, k) for ft, k in running if ft > t]
        if len(done) == n:
            break
        free = W - len(running)
        ready = [k for k in range(n) if k not in start and all(d in done for d in deps[k])]
        for k in ready[:free]:
            start[k] = t
            running.append((t + durs[k], k))
        t = min(ft for ft, _ in running)
    rows = "\n".join(f"T{k + 1} | {durs[k]} | {', '.join('T%d' % (d + 1) for d in deps[k]) or '-'}" for k in range(n))
    prompt = (f"There are {W} identical workers and {n} tasks. Each task takes the listed number of minutes and cannot start until all of its "
              f"prerequisites have finished.\n\nTask | Minutes | Prerequisites\n{rows}\n\n"
              "Rule: simulate from minute 0. Whenever a worker is idle and a task is ready (all its prerequisites finished at or before the current minute), "
              "the ready task with the smallest number starts immediately. A task finishing at minute t frees its worker at minute t and may unblock tasks that "
              "start at minute t. Workers never idle while a ready task exists.\n\n"
              + JSON_RULE + " of the form {\"makespan\": <int>, \"start\": {\"T1\": <int>, ...}} giving every task's start minute and the minute the last task finishes.")
    return prompt, {"makespan": t, "start": {f"T{k + 1}": start[k] for k in range(n)}}


def _r_ledger(rng):
    names = ["A", "B", "C", "D"]
    bal = {a: rng.randint(2, 20) * 10 for a in names}
    fee, waive = rng.choice([2, 3, 5]), rng.choice([60, 80, 100])
    txs, ops = [], []
    for _ in range(rng.randint(7, 10)):
        kind = rng.choice(["deposit", "withdraw", "transfer", "transfer"])
        a = rng.choice(names)
        amt = rng.randint(1, 15) * 10
        if kind == "transfer":
            b = rng.choice([x for x in names if x != a])
            txs.append(f"transfer {a}->{b} {amt}")
            ops.append((kind, a, b, amt))
        else:
            txs.append(f"{kind} {a} {amt}")
            ops.append((kind, a, None, amt))
    start_bal = dict(bal)
    rejected, fees = [], 0
    for i, (kind, a, b, amt) in enumerate(ops, 1):
        if kind == "deposit":
            bal[a] += amt
        elif kind == "withdraw":
            if bal[a] >= amt:
                bal[a] -= amt
            else:
                rejected.append(i)
        else:
            f = 0 if amt >= waive else fee
            if bal[a] >= amt + f:
                bal[a] -= amt + f
                bal[b] += amt
                fees += f
            else:
                rejected.append(i)
    prompt = ("Accounts open with these balances: " + ", ".join(f"{a}: {start_bal[a]}" for a in names) + ".\n\nProcess these transactions in order:\n"
              + "\n".join(f"{i}. {t}" for i, t in enumerate(txs, 1)) + "\n\n"
              f"Rules: a deposit always succeeds. A withdrawal succeeds only if the balance covers the amount. A transfer costs the sender the amount plus a fee of {fee} "
              f"(the fee is waived when the amount is at least {waive}); it succeeds only if the sender's balance covers amount + fee, and the receiver gets exactly the amount. "
              "Rejected transactions change nothing and incur no fee. The fee is collected by the bank (it is not credited to any account).\n\n"
              + JSON_RULE + " of the form {\"balances\": {\"A\": <int>, \"B\": <int>, \"C\": <int>, \"D\": <int>}, \"rejected\": [<1-based transaction numbers, ascending>], \"fees_collected\": <int>}.")
    return prompt, {"balances": bal, "rejected": rejected, "fees_collected": fees}


def _r_puzzle(rng):
    people = rng.sample(FIRST, 5)
    days = ["Mon", "Tue", "Wed", "Thu", "Fri"]
    sol = list(range(5))
    rng.shuffle(sol)  # sol[p] = day index of person p
    clues = []
    for p in range(5):
        clues.append(("on", p, sol[p]))
        for d in range(5):
            if d != sol[p]:
                clues.append(("not", p, d))
        for q in range(5):
            if q != p:
                if sol[p] < sol[q]:
                    clues.append(("before", p, q))
                if abs(sol[p] - sol[q]) == 1 and p < q:
                    clues.append(("adj", p, q))
    rng.shuffle(clues)

    def ok(assign, c):
        k, a, b = c
        if k == "on":
            return assign[a] == b
        if k == "not":
            return assign[a] != b
        if k == "before":
            return assign[a] < assign[b]
        return abs(assign[a] - assign[b]) == 1
    cands = list(permutations(range(5)))
    chosen = []
    for c in clues:
        if len(cands) == 1:
            break
        nxt = [a for a in cands if ok(a, c)]
        if len(nxt) < len(cands) and not (c[0] == "on" and len(chosen) < 1 and False):
            chosen.append(c)
            cands = nxt
    assert len(cands) == 1 and tuple(sol) == cands[0]

    def text(c):
        k, a, b = c
        if k == "on":
            return f"{people[a]} presents on {days[b]}."
        if k == "not":
            return f"{people[a]} does not present on {days[b]}."
        if k == "before":
            return f"{people[a]} presents on an earlier day than {people[b]}."
        return f"{people[a]} and {people[b]} present on consecutive days (in either order)."
    prompt = ("Five people - " + ", ".join(people) + " - each give one talk, on five different days (Mon, Tue, Wed, Thu, Fri), exactly one talk per day. Clues:\n"
              + "\n".join(f"{i}. {text(c)}" for i, c in enumerate(chosen, 1)) + "\n\n"
              + JSON_RULE + " of the form {\"schedule\": {\"Mon\": \"<name>\", \"Tue\": \"<name>\", \"Wed\": \"<name>\", \"Thu\": \"<name>\", \"Fri\": \"<name>\"}}.")
    return prompt, {"schedule": {days[sol[p]]: people[p] for p in range(5)}}


def _r_inventory(rng):
    S, R, Q = rng.randint(8, 20), rng.randint(3, 8), rng.randint(10, 20)
    N = rng.randint(8, 11)
    dem = [rng.randint(0, 9) for _ in range(N)]
    stock, pend, lost, orders = S, None, 0, []
    for day in range(1, N + 1):
        if pend and pend[0] == day:
            stock += pend[1]
            pend = None
        sold = min(stock, dem[day - 1])
        lost += dem[day - 1] - sold
        stock -= sold
        if stock <= R and pend is None:
            pend = (day + 2, Q)
            orders.append(day)
    prompt = (f"A shop starts day 1 with {S} units in stock. Daily demand for days 1 to {N} is: " + ", ".join(map(str, dem)) + ".\n\n"
              "Each day, in this order: (1) if a replenishment order is due to arrive today, add its units to stock first; (2) sell min(stock, demand) units - unmet demand is lost, not backordered; "
              f"(3) if end-of-day stock is at most {R} and there is no order currently outstanding, place an order for {Q} units which arrives at the START of the day two days later "
              "(an order placed on day 3 arrives on day 5). Only one order can be outstanding at a time.\n\n"
              + JSON_RULE + " of the form {\"final_stock\": <int stock at the end of the last day>, \"lost_units\": <int>, \"order_days\": [<days on which orders were placed>]}.")
    return prompt, {"final_stock": stock, "lost_units": lost, "order_days": orders}


def _r_rooms(rng):
    n = rng.randint(7, 10)
    bookings = []
    for i in range(n):
        s = rng.randint(0, 14)
        bookings.append((s, s + rng.randint(1, 4)))
    bookings.sort()
    fmt = lambda m: f"{9 + m // 2:02d}:{30 * (m % 2):02d}"
    rooms_end, assign = [], {}
    for i, (s, e) in enumerate(bookings, 1):
        for r, end in enumerate(rooms_end):
            if end <= s:
                rooms_end[r] = e
                assign[f"B{i}"] = r + 1
                break
        else:
            rooms_end.append(e)
            assign[f"B{i}"] = len(rooms_end)
    rows = "\n".join(f"B{i} | {fmt(s)} | {fmt(e)}" for i, (s, e) in enumerate(bookings, 1))
    prompt = ("Meeting requests are listed in the order they must be processed (sorted by start time).\n\nBooking | Start | End\n" + rows + "\n\n"
              "Rule: process bookings in the listed order. Assign each booking to the lowest-numbered room that is free at its start time (a room is free if its previous booking ends at or before the new start; "
              "back-to-back bookings are fine). If no existing room is free, open the next new room (rooms are numbered 1, 2, 3, ...).\n\n"
              + JSON_RULE + " of the form {\"rooms\": {\"B1\": <room number>, ...}, \"rooms_used\": <int>}.")
    return prompt, {"rooms": assign, "rooms_used": len(rooms_end)}


def _r_pricing(rng):
    skus = rng.sample(["pen", "mug", "lamp", "book", "bag", "cable"], 4)
    price = {s: rng.randint(3, 40) * 100 + rng.choice([0, 49, 99]) for s in skus}
    qty = {s: rng.randint(1, 9) for s in skus}
    promo_sku = skus[0]
    thr, free_thr = rng.choice([5000, 8000, 10000]), rng.choice([12000, 15000, 20000])
    subtotal = sum(price[s] * qty[s] for s in skus)
    d1 = (qty[promo_sku] // 4) * price[promo_sku]
    after1 = subtotal - d1
    d2 = after1 // 10 if after1 >= thr else 0
    after2 = after1 - d2
    ship = 0 if after2 >= free_thr else 599
    rows = "\n".join(f"{s} | {price[s]} | {qty[s]}" for s in skus)
    prompt = ("A cart contains (prices in cents):\n\nItem | Unit price | Quantity\n" + rows + "\n\nApply these steps in order:\n"
              f"1. Subtotal = sum of unit price x quantity.\n2. Promotion A: for every complete group of 4 units of '{promo_sku}', one unit in the group is free (discount = floor(quantity / 4) x unit price).\n"
              f"3. Promotion B: if the amount after Promotion A is at least {thr}, take 10% off that amount, rounded DOWN to a whole cent (discount = floor(amount / 10)).\n"
              f"4. Shipping is 599 cents unless the amount after both promotions is at least {free_thr}, in which case shipping is 0.\n"
              "5. Total = amount after promotions + shipping.\n\n"
              + JSON_RULE + " of the form {\"subtotal_cents\": <int>, \"discount_cents\": <int total of both promotions>, \"shipping_cents\": <int>, \"total_cents\": <int>}.")
    return prompt, {"subtotal_cents": subtotal, "discount_cents": d1 + d2, "shipping_cents": ship, "total_cents": after2 + ship}


def _r_knights(rng):
    names = ["Ann", "Bob", "Cy", "Dee", "Eli"]
    n = 5

    def value(st, truthful):
        k = st[0]
        if k == "liar":
            return not truthful[st[1]]
        if k == "truth":
            return truthful[st[1]]
        if k == "same":
            return truthful[st[1]] == truthful[st[2]]
        if k == "diff":
            return truthful[st[1]] != truthful[st[2]]
        return sum(1 for t in truthful if not t) >= st[1]
    while True:
        truthful = [rng.random() < 0.5 for _ in range(n)]
        stmts = []
        for i in range(n):
            others = [j for j in range(n) if j != i]
            for _try in range(200):
                k = rng.choice(["liar", "truth", "same", "diff", "atleast"])
                if k in ("liar", "truth"):
                    st = (k, rng.choice(others))
                elif k in ("same", "diff"):
                    a, b = rng.sample(others, 2)
                    st = (k, a, b)
                else:
                    st = (k, rng.randint(1, 4))
                if value(st, truthful) == truthful[i]:
                    stmts.append(st)
                    break
            else:
                break
        if len(stmts) < n:
            continue
        sols = []
        for mask in range(32):
            t = [(mask >> i) & 1 == 1 for i in range(n)]
            if all(value(stmts[i], t) == t[i] for i in range(n)):
                sols.append(t)
        if len(sols) == 1:
            break

    def text(i, st):
        k = st[0]
        if k == "liar":
            s = f"{names[st[1]]} is a liar."
        elif k == "truth":
            s = f"{names[st[1]]} is truthful."
        elif k == "same":
            s = f"{names[st[1]]} and {names[st[2]]} are the same type (both truthful or both liars)."
        elif k == "diff":
            s = f"{names[st[1]]} and {names[st[2]]} are different types."
        else:
            s = f"At least {st[1]} of the five of us are liars."
        return f"{names[i]} says: \"{s}\""
    prompt = ("Five people - " + ", ".join(names) + " - are each either truthful (always tells the truth) or a liar (always lies). They say:\n"
              + "\n".join(f"{i + 1}. {text(i, st)}" for i, st in enumerate(stmts)) + "\n\n"
              "Exactly one assignment of truthful/liar to the five people is consistent with these statements. "
              + JSON_RULE + " of the form {\"liars\": [<names of the liars, in the order Ann, Bob, Cy, Dee, Eli>]}.")
    return prompt, {"liars": [names[i] for i in range(n) if not sols[0][i]]}


def _r_roundrobin(rng):
    n, Q = rng.randint(4, 5), rng.choice([2, 3])
    arr = [rng.randint(0, 8) for _ in range(n)]
    burst = [rng.randint(1, 7) for _ in range(n)]
    order = sorted(range(n), key=lambda i: (arr[i], i))
    rem, q, i, t, comp = list(burst), [], 0, 0, {}
    from collections import deque
    q = deque()
    while len(comp) < n:
        while i < n and arr[order[i]] <= t:
            q.append(order[i])
            i += 1
        if not q:
            t = arr[order[i]]
            continue
        p = q.popleft()
        run = min(Q, rem[p])
        t += run
        rem[p] -= run
        while i < n and arr[order[i]] <= t:
            q.append(order[i])
            i += 1
        if rem[p] > 0:
            q.append(p)
        else:
            comp[p] = t
    rows = "\n".join(f"P{k + 1} | {arr[k]} | {burst[k]}" for k in range(n))
    prompt = (f"Round-robin CPU scheduling with time quantum {Q}.\n\nProcess | Arrival | Burst\n{rows}\n\n"
              "Rules: the ready queue is FIFO. A process runs for min(quantum, remaining burst) minutes. Processes that arrive while another is running (or exactly when its slice ends) "
              "join the queue BEFORE the preempted process is put back at the end. If the queue is empty the CPU idles until the next arrival. "
              "Waiting time of a process = completion time - arrival - burst.\n\n"
              + JSON_RULE + " of the form {\"completion\": {\"P1\": <int>, ...}, \"total_wait\": <int sum of waiting times>}.")
    return prompt, {"completion": {f"P{k + 1}": comp[k] for k in range(n)},
                    "total_wait": sum(comp[k] - arr[k] - burst[k] for k in range(n))}


REASON_FAMILIES = [("scheduling", _r_schedule), ("ledger", _r_ledger), ("logic_grid", _r_puzzle), ("inventory", _r_inventory),
                   ("rooms", _r_rooms), ("pricing", _r_pricing), ("knights", _r_knights), ("round_robin", _r_roundrobin)]


def gen_reasoning():
    tasks, seen, idx = [], set(), 0
    for fam, fn in REASON_FAMILIES:
        for v in range(6):
            rng = _rng("structured_reasoning", fam, v)
            while True:
                prompt, expected = fn(rng)
                if prompt not in seen:
                    seen.add(prompt)
                    break
            tasks.append(_json_task("structured_reasoning", idx, fam, prompt, expected))
            idx += 1
    return tasks


# ---------------------------------------------------------------------------
# Category 4: tool_calling
# ---------------------------------------------------------------------------

def _tool(name, desc, props):
    return {"type": "function", "function": {"name": name, "description": desc,
                                              "parameters": {"type": "object", "properties": props, "required": list(props)}}}


S = {"type": "string"}
I = {"type": "integer"}
B = {"type": "boolean"}
N = {"type": "number"}


def _arr(desc=None):
    d = {"type": "array", "items": {"type": "string"}}
    if desc:
        d["description"] = desc
    return d


TOOL_DEFS = {
    "get_weather": _tool("get_weather", "Get the weather forecast for a city.",
                         {"city": S, "units": {"type": "string", "enum": ["celsius", "fahrenheit"]}, "days": {"type": "integer", "description": "Number of forecast days"}}),
    "create_event": _tool("create_event", "Create a calendar event.",
                          {"title": S, "start": {"type": "string", "description": "ISO 8601 start datetime"}, "duration_minutes": I, "all_day": B, "attendees": _arr("Attendee email addresses")}),
    "send_email": _tool("send_email", "Send an email.", {"to": _arr("Recipient email addresses"), "subject": S, "body": S, "urgent": B}),
    "search_files": _tool("search_files", "Search the user's files.",
                          {"query": S, "extensions": _arr("File extensions including the dot"), "max_results": I, "case_sensitive": B}),
    "convert_currency": _tool("convert_currency", "Convert an amount between currencies.", {"amount": N, "from_currency": S, "to_currency": S}),
    "set_thermostat": _tool("set_thermostat", "Set the home thermostat.",
                            {"temperature_c": I, "mode": {"type": "string", "enum": ["heat", "cool", "auto"]}, "hold": B}),
    "create_ticket": _tool("create_ticket", "Create an issue-tracker ticket.", {"title": S, "priority": I, "labels": _arr(), "assignee": S}),
    "book_table": _tool("book_table", "Book a restaurant table.", {"restaurant": S, "party_size": I, "time": {"type": "string", "description": "HH:MM, 24-hour"}, "outdoor": B}),
    "set_timer": _tool("set_timer", "Start a countdown timer.", {"seconds": I, "label": S}),
    "add_to_cart": _tool("add_to_cart", "Add a product to the shopping cart.", {"sku": S, "quantity": I, "gift_wrap": B}),
    "get_stock_price": _tool("get_stock_price", "Get the latest share price for a ticker symbol.", {"ticker": S}),
    "translate_text": _tool("translate_text", "Translate text into another language.", {"text": S, "target_language": S, "formal": B}),
}
TOOL_NAMES = list(TOOL_DEFS)
CITIES = ["Lisbon", "Oslo", "Nairobi", "Osaka", "Quito", "Tallinn", "Perth", "Montreal", "Hanoi", "Cork"]
TITLES = ["Sprint review", "Budget sync", "Design critique", "Vendor call", "Team lunch", "Retro", "Onboarding", "Roadmap planning"]
SUBJECTS = ["Quarterly numbers", "Invoice follow-up", "Meeting notes", "Server maintenance", "Holiday schedule"]
BODIES = ["Please review the attached draft.", "The deadline moved to Friday.", "Thanks for the quick turnaround.", "Let me know if this works."]
QUERIES = ["invoice", "roadmap", "todo", "contract", "benchmark", "readme"]
EXTS = [".py", ".md", ".txt", ".pdf", ".csv", ".json"]
CCY = ["USD", "EUR", "GBP", "JPY", "CAD", "CHF", "AUD", "SEK"]
TICKET_TITLES = ["Login page crashes", "Export times out", "Typo on pricing page", "Memory leak in worker", "Dark mode contrast"]
LABELS = ["bug", "ui", "backend", "urgent", "docs", "perf", "security"]
RESTAURANTS = ["Luna Trattoria", "Sakura House", "Blue Door Bistro", "The Copper Pot", "Casa Verde"]
LANGS = ["French", "German", "Spanish", "Japanese", "Italian", "Portuguese"]
PHRASES = ["Where is the train station?", "Thank you for your help.", "The meeting starts at noon.", "Could we have the bill, please?"]
TICKERS = ["AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "GOOG", "META"]


def _email(rng):
    return f"{rng.choice(FIRST).lower()}@{rng.choice(['acme', 'initech', 'globex'])}.com"


def _tb_get_weather(rng):
    city, units, days = rng.choice(CITIES), rng.choice(["celsius", "fahrenheit"]), rng.randint(1, 10)
    return (f"What's the weather forecast for {city} over the next {days} days? Give me temperatures in {units}.",
            {"city": city, "units": units, "days": days})


def _tb_create_event(rng):
    title, dur = rng.choice(TITLES), rng.choice([15, 30, 45, 60, 90])
    start = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}T{rng.randint(8, 17):02d}:{rng.choice(['00', '15', '30', '45'])}:00"
    allday = rng.random() < 0.3
    att = [_email(rng) for _ in range(rng.randint(1, 3))]
    return (f"Schedule an event titled \"{title}\" starting at {start} and lasting {dur} minutes. It {'is' if allday else 'is not'} an all-day event. "
            f"Invite {', '.join(att)}.",
            {"title": title, "start": start, "duration_minutes": dur, "all_day": allday, "attendees": att})


def _tb_send_email(rng):
    to = [_email(rng) for _ in range(rng.randint(1, 3))]
    subj, body, urgent = rng.choice(SUBJECTS), rng.choice(BODIES), rng.random() < 0.5
    return (f"Send an email to {' and '.join(to)} with the subject \"{subj}\" and the body \"{body}\". Mark it as {'urgent' if urgent else 'not urgent'}.",
            {"to": to, "subject": subj, "body": body, "urgent": urgent})


def _tb_search_files(rng):
    q, exts, n, cs = rng.choice(QUERIES), rng.sample(EXTS, rng.randint(1, 3)), rng.choice([3, 5, 10, 20]), rng.random() < 0.5
    return (f"Search my files for \"{q}\" restricted to files with the extensions {', '.join(exts)} (in that order), returning at most {n} results; "
            f"the search should be {'case-sensitive' if cs else 'case-insensitive'}.",
            {"query": q, "extensions": exts, "max_results": n, "case_sensitive": cs})


def _tb_convert_currency(rng):
    amt = rng.randint(10, 900) + rng.choice([0.25, 0.5, 0.75])
    a, b = rng.sample(CCY, 2)
    return f"How much is {amt} {a} in {b}?", {"amount": amt, "from_currency": a, "to_currency": b}


def _tb_set_thermostat(rng):
    t, mode, hold = rng.randint(16, 27), rng.choice(["heat", "cool", "auto"]), rng.random() < 0.5
    return (f"Set the thermostat to {t} degrees Celsius in {mode} mode, and {'hold that temperature' if hold else 'do not hold the temperature'}.",
            {"temperature_c": t, "mode": mode, "hold": hold})


def _tb_create_ticket(rng):
    title, p, labels, who = rng.choice(TICKET_TITLES), rng.randint(1, 5), rng.sample(LABELS, rng.randint(1, 3)), rng.choice(FIRST).lower()
    return (f"Open a ticket titled \"{title}\" with priority {p} (1 is the highest, 5 the lowest), labels {', '.join(labels)}, assigned to {who}.",
            {"title": title, "priority": p, "labels": labels, "assignee": who})


def _tb_book_table(rng):
    r, n, h, m, o = rng.choice(RESTAURANTS), rng.randint(1, 12), rng.randint(17, 21), rng.choice(["00", "15", "30", "45"]), rng.random() < 0.5
    return (f"Book a table at {r} for {n} people at {h}:{m} (24-hour clock). We would like {'outdoor' if o else 'indoor'} seating.",
            {"restaurant": r, "party_size": n, "time": f"{h}:{m}", "outdoor": o})


def _tb_set_timer(rng):
    s, label = rng.choice([45, 90, 180, 300, 600, 1500]), rng.choice(["pasta", "laundry", "tea", "stretch break", "oven"])
    return f"Set a timer for {s} seconds labelled \"{label}\".", {"seconds": s, "label": label}


def _tb_add_to_cart(rng):
    sku, q, g = f"{rng.choice(['AB', 'XK', 'ZT', 'QM'])}-{rng.randint(100, 999)}", rng.randint(1, 8), rng.random() < 0.5
    return (f"Add {q} units of SKU {sku} to my cart{', gift wrapped' if g else ', without gift wrap'}.", {"sku": sku, "quantity": q, "gift_wrap": g})


def _tb_stock(rng):
    t = rng.choice(TICKERS)
    return f"What's the latest share price for {t}?", {"ticker": t}


def _tb_translate(rng):
    text, lang, formal = rng.choice(PHRASES), rng.choice(LANGS), rng.random() < 0.5
    return (f"Translate \"{text}\" into {lang} using a {'formal' if formal else 'informal'} register.",
            {"text": text, "target_language": lang, "formal": formal})


TOOL_BUILDERS = {
    "get_weather": _tb_get_weather, "create_event": _tb_create_event, "send_email": _tb_send_email, "search_files": _tb_search_files,
    "convert_currency": _tb_convert_currency, "set_thermostat": _tb_set_thermostat, "create_ticket": _tb_create_ticket,
    "book_table": _tb_book_table, "set_timer": _tb_set_timer, "add_to_cart": _tb_add_to_cart, "get_stock_price": _tb_stock,
    "translate_text": _tb_translate,
}
RICH_TOOLS = ["create_event", "send_email", "search_files", "create_ticket", "book_table", "set_thermostat", "add_to_cart", "get_weather"]
TOOL_SYSTEM = "You are a helpful assistant with access to tools. Call a tool only when it is actually needed to fulfil the request; otherwise answer directly."


def _none_cases():
    def mul(rng):
        a, b = rng.randint(12, 30), rng.randint(12, 30)
        return f"What is {a} times {b}?", a * b

    def minutes(rng):
        h = rng.randint(3, 9)
        return f"How many minutes are there in {h} hours?", h * 60

    def capital(rng):
        c, a = rng.choice([("France", "Paris"), ("Japan", "Tokyo"), ("Italy", "Rome"), ("Canada", "Ottawa"), ("Egypt", "Cairo"), ("Kenya", "Nairobi")])
        return f"What is the capital of {c}?", a

    def arith(rng):
        a, b, c = rng.randint(50, 99), rng.randint(10, 40), rng.randint(5, 30)
        return f"What is {a} plus {b} minus {c}?", a + b - c

    def weeks(rng):
        w = rng.randint(3, 15)
        return f"How many days are there in {w} weeks?", w * 7

    def sqrt(rng):
        k = rng.randint(6, 25)
        return f"What is the square root of {k * k}?", k

    def larger(rng):
        a = rng.randint(100, 500)
        b = a + rng.choice([-1, 1]) * rng.randint(3, 40)
        return f"Which number is larger, {a} or {b}? Just give the number.", max(a, b)

    def sides(rng):
        s, k = rng.choice([("pentagon", 5), ("hexagon", 6), ("octagon", 8), ("heptagon", 7)])
        return f"How many sides does a {s} have?", k
    return [mul, minutes, capital, arith, weeks, sqrt, larger, sides]


_NUM_WORDS = {5: "five", 6: "six", 7: "seven", 8: "eight"}


def gen_tool_calling():
    tasks, idx, seen = [], 0, set()

    def finish(stratum, tools_offered, prompt, rng, name=None, args=None, answer=None):
        nonlocal idx
        messages = [{"role": "system", "content": TOOL_SYSTEM}, {"role": "user", "content": prompt}]
        tools = [TOOL_DEFS[n] for n in tools_offered]
        if name is not None:
            expected = {"name": name, "arguments": args}
            call = {"id": "call_0", "type": "function", "function": {"name": name, "arguments": json.dumps(args, sort_keys=True)}}
            t = _record("tool_calling", idx, stratum, messages, expected, {"type": "tool_call"}, {"content": "", "tool_calls": [call]}, tools)
        else:
            regexes = [rf"(?<![\d.,]){re.escape(str(answer))}(?!\d)" if isinstance(answer, int) else rf"\b{re.escape(answer)}\b"]
            if isinstance(answer, int) and answer in _NUM_WORDS:
                regexes.append(rf"\b{_NUM_WORDS[answer]}\b")
            t = _record("tool_calling", idx, stratum, messages, {"answer": str(answer)}, {"type": "no_tool", "answer_regex": regexes},
                        {"content": f"The answer is {answer}."}, tools)
        assert prompt not in seen
        seen.add(prompt)
        tasks.append(t)
        idx += 1

    for i, name in enumerate(TOOL_NAMES):  # single: 12
        rng = _rng("tool_calling", "single", i)
        prompt, args = TOOL_BUILDERS[name](rng)
        finish("single", [name], prompt, rng, name, args)
    for i in range(16):  # multi-param typed: 16
        name = RICH_TOOLS[i % 8]
        rng = _rng("tool_calling", "multi", i)
        prompt, args = TOOL_BUILDERS[name](rng)
        finish("multi_param", [name], prompt, rng, name, args)
    for i, name in enumerate(TOOL_NAMES):  # choose among several: 12
        rng = _rng("tool_calling", "choose", i)
        prompt, args = TOOL_BUILDERS[name](rng)
        offered = [name] + rng.sample([n for n in TOOL_NAMES if n != name], 3)
        rng.shuffle(offered)
        finish("choose", offered, prompt, rng, name, args)
    for i, fn in enumerate(_none_cases()):  # none: 8
        rng = _rng("tool_calling", "none", i)
        prompt, answer = fn(rng)
        offered = rng.sample(TOOL_NAMES, 3)
        finish("no_tool", offered, prompt, rng, answer=answer)
    assert len(tasks) == PER_CAT_RELEASE
    return tasks


# ---------------------------------------------------------------------------
# Category 5: longctx_extract
# ---------------------------------------------------------------------------

LONG_SIZES = [2000, 2500, 3000, 4000, 5000, 6000, 8000, 10000]


def _pname(rng):
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def _l_registry(seed):
    def build(s):
        rng = random.Random(f"{seed}:{s}")
        s = max(s, 6)
        teams = _uniq(rng, max(6, s // 4), lambda r: f"{r.choice(ADJ)}-{r.choice(NOUN)}")
        services = _uniq(rng, s, lambda r: f"svc-{r.choice(NOUN)}-{r.randint(10, 999)}")
        svc = rng.choice(services)
        team = rng.choice(teams)
        decoy = rng.choice([t for t in teams if t != team])
        leads = _uniq(rng, len(teams), _pname)
        lead_of = dict(zip(teams, leads))
        phone_of = {t: f"+1-555-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}" for t in teams}
        reg = [f"{x} | owner: {team if x == svc else rng.choice(teams)} | tier: {rng.randint(1, 3)}" for x in services]
        arc_services = [x for x in rng.sample(services, max(2, s // 2)) if x != svc] + [svc]
        rng.shuffle(arc_services)
        arc = [f"{x} | owner: {decoy if x == svc else rng.choice(teams)} | tier: {rng.randint(1, 3)}" for x in arc_services]
        directory = [f"{t} | lead: {lead_of[t]} | phone: {phone_of[t]}" for t in teams]
        rng.shuffle(directory)
        notes = []
        others = [x for x in services if x != svc]
        for _ in range(max(3, s // 2)):
            notes.append(f"2026-0{rng.randint(1, 9)}-{rng.randint(10, 28)} note: {rng.choice(others)} raised {rng.randint(1, 9)} alerts, escalated to {rng.choice(teams)} on-call.")
        notes.insert(rng.randrange(len(notes)), f"2026-02-{rng.randint(10, 28)} note: {svc} was discussed in standup; no action items recorded.")
        docs = [
            ("Service Registry (CURRENT, authoritative)", reg),
            ("Archived Registry (pre-reorg, SUPERSEDED - do not use)", arc),
            ("Team Directory (CURRENT)", directory),
            ("Operations Notes (informal)", notes),
        ]
        rng.shuffle(docs)
        text = "\n\n".join(f"=== DOCUMENT: {h} ===\n" + "\n".join(rows) for h, rows in docs)
        q = (f"{text}\n\nQuestion: According to the CURRENT service registry, which team owns service '{svc}'? Using the CURRENT team directory, "
             "who leads that team and what is the lead's phone number? "
             + JSON_RULE + " of the form {\"team\": <string>, \"lead\": <string>, \"phone\": <string>}.")
        return q, {"team": team, "lead": lead_of[team], "phone": phone_of[team]}
    return build


def _l_config(seed):
    def build(s):
        rng = random.Random(f"{seed}:{s}")
        s = max(s, 6)
        sections = ["server", "db", "cache", "auth", "queue", "metrics", "tls", "limits", "logging", "ui"]
        keys = _uniq(rng, s + 20, lambda r: f"{r.choice(sections)}.{r.choice(NOUN)}_{r.choice(ADJ)}")
        qk = keys[:3]
        fill = keys[3:]

        def val():
            r = rng.random()
            if r < 0.4:
                return rng.randint(1, 9999)
            if r < 0.6:
                return rng.choice([True, False])
            return rng.choice(["eu-west-2", "us-east-1", "primary", "fallback", "strict", "lenient", "blue", "green"])

        def txt(v):
            return str(v).lower() if isinstance(v, bool) else str(v)
        base_vals = {k: val() for k in qk + fill}
        final = {qk[0]: base_vals[qk[0]]}
        ov_q = val()
        while ov_q == base_vals[qk[1]]:
            ov_q = val()
        final[qk[1]] = ov_q
        cli_q = val()
        while cli_q in (base_vals[qk[2]],):
            cli_q = val()
        ov_q2 = val()
        while ov_q2 == cli_q:
            ov_q2 = val()
        final[qk[2]] = cli_q
        defaults = [f"{k} = {txt(v)}" for k, v in base_vals.items()]
        ov_keys = rng.sample(fill, max(2, s // 4))
        override = [f"{k} = {txt(val())}" for k in ov_keys] + [f"{qk[1]} = {txt(ov_q)}", f"{qk[2]} = {txt(ov_q2)}",
                                                               f"# {qk[0]} = {txt(val())}   (disabled)"]
        cli_keys = rng.sample([k for k in fill if k not in ov_keys], max(2, s // 10))
        cli = [f"--set {k}={txt(val())}" for k in cli_keys] + [f"--set {qk[2]}={txt(cli_q)}"]
        for lst in (defaults, override, cli):
            rng.shuffle(lst)
        text = ("=== FILE: defaults.conf ===\n" + "\n".join(defaults) + "\n\n=== FILE: prod-override.conf ===\n" + "\n".join(override)
                + "\n\n=== FILE: launch command-line flags ===\n" + "\n".join(cli))
        q = (f"{text}\n\nConfiguration rules: lines starting with '#' are comments and are ignored. Precedence from lowest to highest: defaults.conf < prod-override.conf < "
             "command-line flags (a higher layer replaces the value from a lower one). Report the EFFECTIVE values of these keys: "
             + ", ".join(qk) + ". Use natural JSON types (integers as numbers, true/false as booleans, everything else as strings). "
             + JSON_RULE + " whose keys are exactly those three key names.")
        return q, final
    return build


def _l_logs(seed):
    def build(s):
        rng = random.Random(f"{seed}:{s}")
        s = max(s, 8)
        paths = ["/api/export", "/api/report", "/api/users", "/api/login", "/health", "/api/search"]
        rids = _uniq(rng, s + 4, lambda r: f"r-{r.randint(10000, 99999)}")
        users = [f"u-{rng.randint(100, 999)}" for _ in range(30)]
        reqs = []
        for rid in rids[:s]:
            p = rng.choice(paths)
            st = rng.choice([200, 200, 200, 200, 404, 500, 503])
            if p == "/api/export" and st == 503:
                st = 500
            reqs.append([rid, p, st, rng.randint(3, 2500)])
        target = [rids[s], "/api/export", 503, rng.randint(3, 2500)]
        reqs += [target, [rids[s + 1], "/api/export", 500, rng.randint(3, 2500)], [rids[s + 2], "/api/export", 200, rng.randint(3, 2500)],
                 [rids[s + 3], "/api/report", 503, rng.randint(3, 2500)]]
        rng.shuffle(reqs)
        user_of = {r[0]: rng.choice(users) for r in reqs}
        acc, auth = [], []
        for i, (rid, p, st, ms) in enumerate(reqs):
            ts = f"2026-02-03T{9 + i * 8 // max(len(reqs), 1):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}Z"
            acc.append(f"{ts} GET {p} req={rid} status={st} ms={ms}")
            auth.append(f"{ts} auth req={rid} user={user_of[rid]} method=sso")
        rng.shuffle(auth)
        text = "=== ACCESS LOG ===\n" + "\n".join(acc) + "\n\n=== AUTH LOG ===\n" + "\n".join(auth)
        q = (f"{text}\n\nQuestion: exactly one request in the access log returned status 503 on path /api/export. Report its request id, the user it belongs to "
             "(look the request id up in the auth log) and its latency in milliseconds. "
             + JSON_RULE + " of the form {\"request_id\": <string>, \"user\": <string>, \"latency_ms\": <int>}.")
        return q, {"request_id": target[0], "user": user_of[target[0]], "latency_ms": target[3]}
    return build


REGIONS = [("NA1", "North America East", 4), ("NA2", "North America West", 6), ("EU1", "Western Europe", 8), ("EU2", "Nordics", 12),
           ("AP1", "Southeast Asia", 24), ("AP2", "Japan", 10), ("LA1", "Latin America", 16), ("AF1", "Africa", 48),
           ("ME1", "Middle East", 20), ("OC1", "Oceania", 14)]


def _l_tickets(seed):
    def build(s):
        rng = random.Random(f"{seed}:{s}")
        s = max(s, 8)
        cids = _uniq(rng, s, lambda r: f"C-{r.randint(1000, 9999)}")
        names = _uniq(rng, s, _pname)
        cust = {c: (n, rng.choice(REGIONS)) for c, n in zip(cids, names)}
        tids = _uniq(rng, s * 2, lambda r: f"T-{r.randint(10000, 99999)}")
        target = tids[0]
        swapped = target[:-2] + target[-1] + target[-2]
        if swapped == target or swapped in tids:
            swapped = "T-" + str(int(target[2:]) + 1)
            while swapped in tids:
                swapped = "T-" + str(int(swapped[2:]) + 1)
        subjects = ["cannot log in", "invoice mismatch", "slow dashboard", "export failed", "password reset", "api quota", "missing report"]
        rows = [(t, rng.choice(cids), rng.choice(subjects)) for t in tids[1:]] + [(swapped, rng.choice(cids), rng.choice(subjects))]
        tcust = rng.choice(cids)
        rows.append((target, tcust, rng.choice(subjects)))
        rng.shuffle(rows)
        crows = [f"{c} | {cust[c][0]} | {cust[c][1][0]}" for c in cids]
        rng.shuffle(crows)
        text = ("=== TICKETS (ticket | customer | subject) ===\n" + "\n".join(" | ".join(r) for r in rows)
                + "\n\n=== CUSTOMERS (customer | name | region code) ===\n" + "\n".join(crows)
                + "\n\n=== REGIONS (code | region name | support SLA hours) ===\n" + "\n".join(f"{a} | {b} | {c}" for a, b, c in REGIONS))
        name, reg = cust[tcust]
        q = (f"{text}\n\nQuestion: for ticket {target}, report the customer's name, the name of the customer's region, and that region's support SLA in hours. "
             + JSON_RULE + " of the form {\"customer\": <string>, \"region\": <string>, \"sla_hours\": <int>}.")
        return q, {"customer": name, "region": reg[1], "sla_hours": reg[2]}
    return build


def _l_changelog(seed):
    def build(s):
        rng = random.Random(f"{seed}:{s}")
        s = max(s, 8)
        flag = f"--{rng.choice(ADJ)}-{rng.choice(NOUN)}"
        decoy_flag = flag + "-legacy"
        intro = rng.randint(s // 5, s * 2 // 3)
        rl_idx = sorted(rng.sample(range(1, s), 3))
        rl_vals = rng.sample(range(1, 20), 4)
        verbs = ["Fixed a crash when", "Improved speed of", "Reduced memory use of", "Fixed a race in", "Clarified docs for", "Refactored", "Added metrics for"]
        objs = [f"the {rng.choice(NOUN)} {rng.choice(['cache', 'parser', 'scheduler', 'indexer', 'exporter'])}" for _ in range(30)]
        entries, ver = [], []
        minor, patch = 0, 0
        for i in range(s):
            if rng.random() < 0.7:
                minor += 1
                patch = 0
            else:
                patch += 1
            name = f"v1.{minor}.{patch}"
            ver.append(name)
            lines = [f"- {rng.choice(verbs)} {rng.choice(objs)}." for _ in range(rng.randint(2, 4))]
            if i == max(0, intro - 2):
                lines.append(f"- Added `{decoy_flag}` for compatibility with old clients.")
            if i == intro:
                lines.append(f"- Added `{flag}` flag to the CLI.")
            if i == intro + 1:
                lines.append(f"- `{flag}` now also accepts a comma-separated list.")
            if i in rl_idx:
                k = rl_idx.index(i)
                lines.append(f"- Default `retry_limit` changed from {rl_vals[k]} to {rl_vals[k + 1]}.")
            entries.append(f"## {name} ({2023 + i // 12}-{i % 12 + 1:02d}-{rng.randint(1, 28):02d})\n" + "\n".join(lines))
        q = ("\n\n".join(entries) + f"\n\nQuestion: in which version was the `{flag}` flag first ADDED, and what is the default `retry_limit` as of the latest version listed above? "
             + JSON_RULE + " of the form {\"flag_introduced_in\": <version string such as v1.2.0>, \"retry_limit\": <int>}.")
        return q, {"flag_introduced_in": ver[intro], "retry_limit": rl_vals[3]}
    return build


def _l_shipments(seed):
    def build(s):
        rng = random.Random(f"{seed}:{s}")
        s = max(s, 6)
        carriers = [("FDX", "Fleetline Express"), ("UPX", "Upland Parcel"), ("DHZ", "Dahlia Freight"), ("RMN", "Rimon Post"), ("TNT", "Tanto Logistics")]
        oids = _uniq(rng, s, lambda r: f"ORD-{r.randint(100000, 999999)}")
        sids = _uniq(rng, s, lambda r: f"SHP-{r.randint(1000, 9999)}")
        statuses = ["label_created", "picked_up", "in_transit", "out_for_delivery", "delivered", "exception"]
        orders = [f"{o} | sku {rng.choice(['AB', 'XK', 'ZT'])}-{rng.randint(100, 999)} | qty {rng.randint(1, 9)}" for o in oids]
        ships, events = [], []
        tidx = rng.randrange(s)
        target_events = None
        for i, (o, sh) in enumerate(zip(oids, sids)):
            code, _ = rng.choice(carriers)
            ships.append((sh, o, code))
            if i == tidx:
                days = sorted(rng.sample(range(1, 28), 3))
                seq = ["label_created", rng.choice(["picked_up", "in_transit"]), rng.choice(["out_for_delivery", "delivered", "exception"])]
                evs = [(sh, f"2026-03-{d:02d}", st) for d, st in zip(days, seq)]
                target_events = evs
                events += evs
            else:
                for _ in range(rng.randint(1, 3)):
                    events.append((sh, f"2026-03-{rng.randint(1, 28):02d}", rng.choice(statuses)))
        rng.shuffle(events)
        while events and events[-1][0] == ships[tidx][0] and events[-1][1] == target_events[-1][1]:
            rng.shuffle(events)
        rng.shuffle(orders)
        rng.shuffle(ships)
        text = ("=== ORDERS ===\n" + "\n".join(orders) + "\n\n=== SHIPMENTS (shipment | order | carrier code) ===\n" + "\n".join(" | ".join(r) for r in ships)
                + "\n\n=== CARRIERS (code | name) ===\n" + "\n".join(f"{a} | {b}" for a, b in carriers)
                + "\n\n=== TRACKING EVENTS (shipment | date | status; unordered) ===\n" + "\n".join(" | ".join(e) for e in events))
        target_order = oids[tidx]
        carrier_code = next(c for sh, o, c in ships if o == target_order)
        carrier_name = dict(carriers)[carrier_code]
        last = max(target_events, key=lambda e: e[1])
        q = (f"{text}\n\nQuestion: for order {target_order}, find its shipment, the carrier's name, and the MOST RECENT tracking event (by date) for that shipment. "
             + JSON_RULE + " of the form {\"carrier\": <string>, \"status\": <string>, \"status_date\": <YYYY-MM-DD string>}.")
        return q, {"carrier": carrier_name, "status": last[2], "status_date": last[1]}
    return build


LONG_FAMILIES = [("registry_xref", _l_registry), ("config_override", _l_config), ("log_xref", _l_logs),
                 ("ticket_chain", _l_tickets), ("changelog", _l_changelog), ("shipment_chain", _l_shipments)]


def gen_longctx():
    tasks, idx = [], 0
    for fam, builder in LONG_FAMILIES:
        for k, size in enumerate(LONG_SIZES):
            prompt, expected = _calibrate(builder(f"{SEED}:longctx:{fam}:{k}"), size)
            tasks.append(_json_task("longctx_extract", idx, fam, prompt, expected))
            idx += 1
    return tasks


# ---------------------------------------------------------------------------
# Suite assembly
# ---------------------------------------------------------------------------

def select_fast(release):
    keep = set()
    for cat in CATEGORIES:
        pool = [t for t in release if t["category"] == cat]
        if cat == "longctx_extract":
            pool = [t for t in pool if t["est_tokens"] <= 6500]
        groups = {}
        for t in pool:
            groups.setdefault(t["stratum"], []).append(t)
        rng = _rng("fast", cat)
        keys = list(groups)
        for k in keys:
            rng.shuffle(groups[k])
        picked, i = [], 0
        while len(picked) < PER_CAT_FAST:
            progressed = False
            for k in keys:
                if i < len(groups[k]) and len(picked) < PER_CAT_FAST:
                    picked.append(groups[k][i])
                    progressed = True
            if not progressed:
                raise RuntimeError(f"cannot pick {PER_CAT_FAST} fast tasks for {cat}")
            i += 1
        keep |= {t["id"] for t in picked}
    return [t for t in release if t["id"] in keep]


def generate():
    release = (gen_code_exec() + gen_code_trace() + gen_reasoning() + gen_tool_calling() + gen_longctx())
    ids = [t["id"] for t in release]
    assert len(ids) == len(set(ids)) == PER_CAT_RELEASE * len(CATEGORIES)
    prompts = [prompt_hash(t["messages"]) for t in release]
    assert len(set(prompts)) == len(prompts), "duplicate prompts in release"
    for cat in CATEGORIES:
        assert sum(1 for t in release if t["category"] == cat) == PER_CAT_RELEASE, cat
    return release, select_fast(release)


def prompt_hash(messages):
    return hashlib.sha256("\n".join(m["content"] for m in messages).encode("utf-8")).hexdigest()


def dumps_suite(name, tasks):
    obj = {"suite": name, "seed": SEED, "n_tasks": len(tasks), "tasks": tasks}
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def render_outputs():
    """Return {filename: bytes} for the two suites plus the manifest."""
    release, fast = generate()
    rb, fb = dumps_suite("phase2_release_240", release), dumps_suite("phase2_fast_50", fast)
    manifest = f"{sha256_bytes(rb)}  {RELEASE_NAME}\n{sha256_bytes(fb)}  {FAST_NAME}\n".encode("utf-8")
    return {RELEASE_NAME: rb, FAST_NAME: fb, MANIFEST_NAME: manifest}


def write_outputs(out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    outs = render_outputs()
    for name, data in outs.items():
        (out_dir / name).write_bytes(data)
    return outs


def verify_manifest(out_dir):
    """Raise ValueError on missing file / hash mismatch. Returns {filename: sha256}."""
    out_dir = Path(out_dir)
    mpath = out_dir / MANIFEST_NAME
    if not mpath.is_file():
        raise ValueError(f"manifest missing: {mpath}")
    entries = {}
    for line in mpath.read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, _, fname = line.partition("  ")
            entries[fname.strip()] = h.strip()
    for need in (RELEASE_NAME, FAST_NAME):
        if need not in entries:
            raise ValueError(f"manifest has no entry for {need}")
    for fname, h in entries.items():
        p = out_dir / fname
        if not p.is_file():
            raise ValueError(f"suite file missing: {p}")
        actual = sha256_bytes(p.read_bytes())
        if actual != h:
            raise ValueError(f"sha256 mismatch for {fname}: manifest {h} != actual {actual}")
    return entries


def holdout_fingerprints(path=HOLDOUT_PATH):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    ids, hashes = set(), set()

    def add_text(s):
        if isinstance(s, str) and s:
            hashes.add(hashlib.sha256(s.encode("utf-8")).hexdigest())

    def add_messages(msgs):
        if msgs:
            hashes.add(prompt_hash(msgs))
            for m in msgs:
                add_text(m.get("content"))
    for t in data.get("cold_tasks", []):
        ids.add(t["id"])
        add_messages(t.get("messages"))
        add_text(t.get("prompt"))
    for p in data.get("warm_pairs", []):
        ids.add(p["id"])
        add_messages(p.get("messages"))
        add_text(p.get("user_prompt"))
        add_text(p.get("system_prompt"))
    for pref in data.get("warm_prefixes", {}).values():
        add_text(pref.get("system_prompt"))
    return ids, hashes


def check_no_overlap(tasks, holdout_path=HOLDOUT_PATH):
    ids, hashes = holdout_fingerprints(holdout_path)
    for t in tasks:
        if t["id"] in ids:
            raise AssertionError(f"id overlaps holdout: {t['id']}")
        if prompt_hash(t["messages"]) in hashes:
            raise AssertionError(f"prompt overlaps holdout: {t['id']}")
        for m in t["messages"]:
            if hashlib.sha256(m["content"].encode("utf-8")).hexdigest() in hashes:
                raise AssertionError(f"message overlaps holdout: {t['id']}")


def self_test(out_dir, holdout_path=HOLDOUT_PATH):
    out_dir = Path(out_dir)
    outs = write_outputs(out_dir)
    again = render_outputs()
    assert outs == again, "generator is not deterministic (two runs differ)"
    verify_manifest(out_dir)
    release = json.loads(outs[RELEASE_NAME])["tasks"]
    fast = json.loads(outs[FAST_NAME])["tasks"]
    assert len(release) == 240 and len(fast) == 50
    rel_by_id = {t["id"]: t for t in release}
    assert all(t["id"] in rel_by_id and rel_by_id[t["id"]] == t for t in fast), "fast must be a subset of release"
    for cat in CATEGORIES:
        assert sum(1 for t in release if t["category"] == cat) == 48
        assert sum(1 for t in fast if t["category"] == cat) == 10
    if not Path(holdout_path).is_file():
        raise SystemExit(f"holdout file not found for overlap check: {holdout_path}")
    check_no_overlap(release, holdout_path)

    def grade_all(tasks, label):
        fails = []
        for t in tasks:
            content, calls, fr = reference_response(t)
            ok, reason = grade_task(t, content, calls, fr)
            if not ok:
                fails.append((t["id"], reason))
        print(f"{label}: {len(tasks) - len(fails)}/{len(tasks)} reference solutions pass")
        for f in fails[:10]:
            print("  FAIL", f)
        return not fails
    ok = grade_all(release, "release") & grade_all(fast, "fast")
    # negative controls: an empty answer must never pass
    for t in release:
        if grade_task(t, "", None, "stop")[0]:
            print("NEGATIVE CONTROL FAILED", t["id"])
            ok = False
    est = [t["est_tokens"] for t in release if t["category"] == "longctx_extract"]
    fest = [t["est_tokens"] for t in fast if t["category"] == "longctx_extract"]
    print(f"longctx est tokens: release {min(est)}..{max(est)}, fast {min(fest)}..{max(fest)}")
    for name, data in outs.items():
        print(f"{sha256_bytes(data)}  {name}")
    if not ok:
        raise SystemExit(1)
    print("SELF-TEST PASSED")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate the sealed Phase 2 eval suite")
    ap.add_argument("--out-dir", type=Path, default=HERE)
    ap.add_argument("--holdout", type=Path, default=HOLDOUT_PATH)
    ap.add_argument("--self-test", action="store_true", help="generate, validate, and grade reference solutions")
    args = ap.parse_args(argv)
    if args.self_test:
        self_test(args.out_dir, args.holdout)
        return 0
    outs = write_outputs(args.out_dir)
    for name, data in outs.items():
        print(f"wrote {args.out_dir / name} ({len(data)} bytes) sha256={sha256_bytes(data)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
