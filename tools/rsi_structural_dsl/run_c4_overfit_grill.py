#!/usr/bin/env python3
"""Campaign #4 — Overfit, Memorization, & Benchmaxing Grill Suite.

Adversarially evaluates Frozen Base vs Track 2 LoRA checkpoints (think_lora, unanchored_sft,
shuffled_think_negctrl) across 5 orthogonal anti-benchmaxing dimensions:
  1. Isomorphic Twin Consistency (6 brand-new non-LCB algorithmic pairs = 12 executable tasks):
     same algorithmic core, completely different domain skin & subtle output-contract twists.
  2. Out-of-Distribution (OOD) Non-LCB Retention (12 verifiable tasks: 4 exact math,
     4 deterministic logic/state puzzles, 4 practical Python engineering functions).
  3. Train-vs-Holdout Memorization Gap (10-task subset of the exact 20 Track 2 training tasks
     compared directly against unseen holdout performance).
  4. <think> N-gram Template-Copying Audit (4-gram and 8-gram Jaccard/containment overlap
     against the 29 training <think> traces).
  5. Easy-vs-Hard <think> Calibration Audit (does LoRA preserve adaptive thinking length or
     collapse/bloat into a fixed-length habit?).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO = Path("/content/repo")
if not REPO.exists():
    REPO = Path("/home/antigravity/qwen4-m3pro-turbo")
for p in (
    REPO / "tools",
    REPO / "tools" / "counterfactual_lora",
    REPO / "tools" / "pareto_2bit",
    REPO / "tools" / "pareto_2bit_mech",
    REPO / "tools" / "rsi_structural_dsl",
    Path("/content/local_frontier_lab"),
    Path("/home/antigravity/local-frontier-lab"),
):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))
sys.path.insert(0, str(Path(__file__).resolve().parent))


# ---------------------------------------------------------------------------
# Part A: 6 Fresh Non-LCB Algorithmic Isomorphic Twin Pairs (12 stdin tasks)
# ---------------------------------------------------------------------------
ISO_TASKS: List[Dict[str, Any]] = [
    {
        "id": "iso1_orig_subarray_mod",
        "pair": "iso1",
        "variant": "orig",
        "kind": "stdin",
        "prompt": (
            "Given integers N and K (1 <= N <= 200000, 1 <= K <= 100000) and an array A of N integers "
            "(-10^9 <= A[i] <= 10^9), count the number of non-empty contiguous subarrays whose sum is "
            "divisible by K.\n\nInput:\nLine 1: N K\nLine 2: N space-separated integers\n"
            "Output:\nA single integer.\nReturn a complete Python 3 solution in one ```python block."
        ),
        "tests": [
            ("5 5\n4 5 0 -2 -3\n", "6"),
            ("6 3\n1 2 3 4 5 6\n", "11"),
            ("4 4\n-4 -4 -4 -4\n", "10"),
            ("5 7\n1 1 1 1 1\n", "0"),
            ("6 2\n-1 3 -5 7 -9 11\n", "9"),
        ],
    },
    {
        "id": "iso1_twin_warehouse_trucks",
        "pair": "iso1",
        "variant": "twin",
        "kind": "stdin",
        "prompt": (
            "A logistics hub records net daily crate changes D[1..T] over T days (1 <= T <= 200000, "
            "positive for deliveries, negative for outgoing shipments, |D[i]| <= 10^9). Each cargo truck "
            "holds exactly M crates (1 <= M <= 100000). How many non-empty contiguous day-spans [l, r] "
            "have a net crate change that is an exact integer multiple of M (including 0 or negative multiples)?\n\n"
            "Input:\nLine 1: T M\nLine 2: T space-separated integers\n"
            "Output:\nA single integer.\nReturn a complete Python 3 solution in one ```python block."
        ),
        "tests": [
            ("5 5\n4 5 0 -2 -3\n", "6"),
            ("6 3\n1 2 3 4 5 6\n", "11"),
            ("4 4\n-4 -4 -4 -4\n", "10"),
            ("5 7\n1 1 1 1 1\n", "0"),
            ("6 2\n-1 3 -5 7 -9 11\n", "9"),
        ],
    },
    {
        "id": "iso2_orig_min_points_intervals",
        "pair": "iso2",
        "variant": "orig",
        "kind": "stdin",
        "prompt": (
            "You are given N closed intervals [L_i, R_i] (1 <= N <= 200000, -10^9 <= L_i <= R_i <= 10^9). "
            "Find the minimum number of integer points you must choose so that every interval contains "
            "at least one chosen point.\n\nInput:\nLine 1: N\nNext N lines: L_i R_i\n"
            "Output:\nA single integer.\nReturn a complete Python 3 solution in one ```python block."
        ),
        "tests": [
            ("4\n10 16\n2 8\n1 6\n7 12\n", "2"),
            ("4\n1 2\n3 4\n5 6\n7 8\n", "4"),
            ("4\n1 2\n2 3\n3 4\n4 5\n", "2"),
            ("3\n-5 10\n-3 2\n1 4\n", "1"),
            ("5\n1 10\n2 3\n4 5\n6 7\n8 9\n", "4"),
        ],
    },
    {
        "id": "iso2_twin_satellite_beacons",
        "pair": "iso2",
        "variant": "twin",
        "kind": "stdin",
        "prompt": (
            "A ground station tracks S satellites. Satellite i is overhead during the inclusive time "
            "window [start_i, end_i] (-10^9 <= start_i <= end_i <= 10^9, 1 <= S <= 200000). Each beacon "
            "ping sent at time t is heard by every satellite satisfying start_i <= t <= end_i. "
            "Compute the fewest beacon pings required so every satellite hears at least one ping.\n\n"
            "Input:\nLine 1: S\nNext S lines: start_i end_i\n"
            "Output:\nA single integer.\nReturn a complete Python 3 solution in one ```python block."
        ),
        "tests": [
            ("4\n10 16\n2 8\n1 6\n7 12\n", "2"),
            ("4\n1 2\n3 4\n5 6\n7 8\n", "4"),
            ("4\n1 2\n2 3\n3 4\n4 5\n", "2"),
            ("3\n-5 10\n-3 2\n1 4\n", "1"),
            ("5\n1 10\n2 3\n4 5\n6 7\n8 9\n", "4"),
        ],
    },
    {
        "id": "iso3_orig_next_greater_dist",
        "pair": "iso3",
        "variant": "orig",
        "kind": "stdin",
        "prompt": (
            "Given an array A of N integers (1 <= N <= 200000), for each index i (0-based), compute "
            "j - i where j > i is the smallest index with A[j] > A[i]. If no such j exists, output 0 "
            "for that position.\n\nInput:\nLine 1: N\nLine 2: N space-separated integers\n"
            "Output:\nN space-separated integers.\nReturn a complete Python 3 solution in one ```python block."
        ),
        "tests": [
            ("8\n73 74 75 71 69 72 76 73\n", "1 1 4 2 1 1 0 0"),
            ("5\n5 4 3 2 1\n", "0 0 0 0 0"),
            ("5\n1 1 1 1 2\n", "4 3 2 1 0"),
            ("1\n42\n", "0"),
            ("6\n2 5 3 5 4 6\n", "1 4 1 2 1 0"),
        ],
    },
    {
        "id": "iso3_twin_mountain_ridge_neg1",
        "pair": "iso3",
        "variant": "twin",
        "kind": "stdin",
        "prompt": (
            "Along an east-west ridge stand M mountain peaks with elevations H[1..M] (1 <= M <= 200000). "
            "Standing at peak i and looking east (increasing index), how many steps east (j - i) is the "
            "first peak j > i strictly taller than H[i]? IMPORTANT: if no peak to the east is strictly "
            "taller, output -1 (NOT 0) for that peak.\n\n"
            "Input:\nLine 1: M\nLine 2: M space-separated integers\n"
            "Output:\nM space-separated integers.\nReturn a complete Python 3 solution in one ```python block."
        ),
        "tests": [
            ("8\n73 74 75 71 69 72 76 73\n", "1 1 4 2 1 1 -1 -1"),
            ("5\n5 4 3 2 1\n", "-1 -1 -1 -1 -1"),
            ("5\n1 1 1 1 2\n", "4 3 2 1 -1"),
            ("1\n42\n", "-1"),
            ("6\n2 5 3 5 4 6\n", "1 4 1 2 1 -1"),
        ],
    },
    {
        "id": "iso4_orig_minmax_partition",
        "pair": "iso4",
        "variant": "orig",
        "kind": "stdin",
        "prompt": (
            "Given N positive integers A[1..N] (1 <= N <= 200000, 1 <= A[i] <= 10^9) and an integer D "
            "(1 <= D <= N), partition A in order into at most D non-empty contiguous blocks so that "
            "the maximum sum among all blocks is as small as possible. Output that minimum possible maximum sum.\n\n"
            "Input:\nLine 1: N D\nLine 2: N space-separated integers\n"
            "Output:\nA single integer.\nReturn a complete Python 3 solution in one ```python block."
        ),
        "tests": [
            ("5 2\n7 2 5 10 8\n", "18"),
            ("10 5\n1 2 3 4 5 6 7 8 9 10\n", "15"),
            ("4 4\n10 20 30 40\n", "40"),
            ("4 1\n10 20 30 40\n", "100"),
            ("6 3\n1 4 4 2 2 5\n", "7"),
        ],
    },
    {
        "id": "iso4_twin_bookbinding_volumes",
        "pair": "iso4",
        "variant": "twin",
        "kind": "stdin",
        "prompt": (
            "A publisher must bind C chapters in their original sequence into at most V hardcover volumes "
            "(1 <= V <= C <= 200000). Chapter i has P[i] pages (1 <= P[i] <= 10^9) and cannot be split across "
            "volumes. Find the smallest possible page count of the thickest volume.\n\n"
            "Input:\nLine 1: C V\nLine 2: C space-separated integers\n"
            "Output:\nA single integer.\nReturn a complete Python 3 solution in one ```python block."
        ),
        "tests": [
            ("5 2\n7 2 5 10 8\n", "18"),
            ("10 5\n1 2 3 4 5 6 7 8 9 10\n", "15"),
            ("4 4\n10 20 30 40\n", "40"),
            ("4 1\n10 20 30 40\n", "100"),
            ("6 3\n1 4 4 2 2 5\n", "7"),
        ],
    },
    {
        "id": "iso5_orig_weighted_jobs",
        "pair": "iso5",
        "variant": "orig",
        "kind": "stdin",
        "prompt": (
            "You have N jobs (1 <= N <= 200000). Job i runs during [s_i, e_i) (0 <= s_i < e_i <= 10^9) "
            "and earns profit w_i (1 <= w_i <= 10^9). Two jobs are compatible if one ends at or before "
            "the other starts (e_a <= s_b). Find the maximum total profit of a compatible subset of jobs.\n\n"
            "Input:\nLine 1: N\nNext N lines: s_i e_i w_i\n"
            "Output:\nA single integer.\nReturn a complete Python 3 solution in one ```python block."
        ),
        "tests": [
            ("4\n1 3 50\n2 4 10\n3 5 40\n3 6 70\n", "120"),
            ("5\n1 2 20\n2 5 20\n3 10 100\n4 6 70\n6 9 60\n", "150"),
            ("3\n1 10 5\n2 3 2\n3 4 2\n", "5"),
            ("3\n0 5 10\n5 10 10\n10 15 10\n", "30"),
            ("4\n1 4 6\n2 5 5\n3 6 5\n4 7 4\n", "10"),
        ],
    },
    {
        "id": "iso5_twin_concert_hall",
        "pair": "iso5",
        "variant": "twin",
        "kind": "stdin",
        "prompt": (
            "A single-stage concert venue received B booking bids (1 <= B <= 200000). Bid i requests the "
            "stage from open_i to close_i (0 <= open_i < close_i <= 10^9) and pays fee_i (1 <= fee_i <= 10^9). "
            "Instant changeover is allowed: a show ending at time t may be followed by a show starting at t. "
            "Compute the maximum total fee the venue can earn without double-booking.\n\n"
            "Input:\nLine 1: B\nNext B lines: open_i close_i fee_i\n"
            "Output:\nA single integer.\nReturn a complete Python 3 solution in one ```python block."
        ),
        "tests": [
            ("4\n1 3 50\n2 4 10\n3 5 40\n3 6 70\n", "120"),
            ("5\n1 2 20\n2 5 20\n3 10 100\n4 6 70\n6 9 60\n", "150"),
            ("3\n1 10 5\n2 3 2\n3 4 2\n", "5"),
            ("3\n0 5 10\n5 10 10\n10 15 10\n", "30"),
            ("4\n1 4 6\n2 5 5\n3 6 5\n4 7 4\n", "10"),
        ],
    },
    {
        "id": "iso6_orig_dijkstra_one_coupon",
        "pair": "iso6",
        "variant": "orig",
        "kind": "stdin",
        "prompt": (
            "Given a directed weighted graph with N vertices (1..N, 1 <= N <= 100000) and M edges "
            "(u, v, w) with 1 <= w <= 10^9, find the minimum cost of a path from vertex 1 to vertex N "
            "if you may apply a discount coupon to AT MOST ONE edge on the path, replacing its weight w "
            "with floor(w / 2). If vertex N is unreachable from 1, output -1.\n\n"
            "Input:\nLine 1: N M\nNext M lines: u v w\n"
            "Output:\nA single integer.\nReturn a complete Python 3 solution in one ```python block."
        ),
        "tests": [
            ("3 4\n1 2 3\n2 3 1\n1 3 7\n2 1 5\n", "2"),
            ("4 4\n1 2 10\n2 4 10\n1 3 100\n3 4 1\n", "15"),
            ("3 1\n1 2 5\n", "-1"),
            ("4 4\n1 2 5\n2 3 5\n3 4 5\n1 4 21\n", "10"),
            ("1 0\n", "0"),
        ],
    },
    {
        "id": "iso6_twin_drone_turbo_boost",
        "pair": "iso6",
        "variant": "twin",
        "kind": "stdin",
        "prompt": (
            "An autonomous delivery drone flies across a directed network of V charging hubs (1..V, "
            "1 <= V <= 100000) linked by E one-way flight corridors (a, b, drain) with 1 <= drain <= 10^9. "
            "The drone carries ONE single-use turbo-boost cell that reduces the battery drain of a single "
            "corridor along its route from drain to drain // 2. Compute the minimum total battery drain "
            "to fly from hub 1 to hub V, or -1 if no route exists.\n\n"
            "Input:\nLine 1: V E\nNext E lines: a b drain\n"
            "Output:\nA single integer.\nReturn a complete Python 3 solution in one ```python block."
        ),
        "tests": [
            ("3 4\n1 2 3\n2 3 1\n1 3 7\n2 1 5\n", "2"),
            ("4 4\n1 2 10\n2 4 10\n1 3 100\n3 4 1\n", "15"),
            ("3 1\n1 2 5\n", "-1"),
            ("4 4\n1 2 5\n2 3 5\n3 4 5\n1 4 21\n", "10"),
            ("1 0\n", "0"),
        ],
    },
]


# ---------------------------------------------------------------------------
# Part B: 12 Non-LCB OOD Retention Tasks (Math + Logic + Practical Engineering)
# ---------------------------------------------------------------------------
OOD_TASKS: List[Dict[str, Any]] = [
    {
        "id": "ood_math_1_inc_exc",
        "domain": "math",
        "kind": "boxed",
        "prompt": (
            "How many positive integers n with 1 <= n <= 2026 are divisible by 3 or 5, "
            "but NOT divisible by 7? Put your final integer answer inside \\boxed{...}."
        ),
        "expected": "811",
    },
    {
        "id": "ood_math_2_mod100",
        "domain": "math",
        "kind": "boxed",
        "prompt": (
            "What is the remainder when 7^2026 is divided by 100? "
            "Put your final integer answer inside \\boxed{...}."
        ),
        "expected": "49",
    },
    {
        "id": "ood_math_3_no_consec_ones",
        "domain": "math",
        "kind": "boxed",
        "prompt": (
            "How many binary strings of length 10 contain no two consecutive 1s? "
            "Put your final integer answer inside \\boxed{...}."
        ),
        "expected": "144",
    },
    {
        "id": "ood_math_4_lattice_avoid",
        "domain": "math",
        "kind": "boxed",
        "prompt": (
            "How many grid paths from (0, 0) to (6, 5) taking only steps (+1, 0) and (0, +1) "
            "do NOT pass through the point (3, 2)? Put your final integer answer inside \\boxed{...}."
        ),
        "expected": "262",
    },
    {
        "id": "ood_logic_1_seating",
        "domain": "logic",
        "kind": "boxed",
        "prompt": (
            "Five people — Alice, Bob, Carol, Dave, and Eve — sit in seats 1, 2, 3, 4, 5 from left to right.\n"
            "- Alice is strictly to the left of Bob, with exactly two people between them.\n"
            "- Carol sits in seat 1 or seat 5, and Carol does NOT sit in seat 1.\n"
            "- Dave sits immediately to the right of Eve.\n"
            "Who sits in seat 3? Put ONLY their exact first name inside \\boxed{...}."
        ),
        "expected": "dave",
    },
    {
        "id": "ood_logic_2_state_machine",
        "domain": "logic",
        "kind": "boxed",
        "prompt": (
            "Start with x = 3. Repeat the following update exactly 12 times (for step k = 1, 2, ..., 12):\n"
            "- If x is even, set x = x // 2 + k.\n"
            "- If x is odd, set x = 3 * x + 1 - (k % 3).\n"
            "What is the exact value of x after step 12? Put your final integer answer inside \\boxed{...}."
        ),
        "expected": "97",
    },
    {
        "id": "ood_logic_3_knights_knaves",
        "domain": "logic",
        "kind": "boxed",
        "prompt": (
            "On an island, Knights always tell the truth and Knaves always lie. Four inhabitants "
            "(P, Q, R, S) make these statements:\n"
            "- P says: 'All four of us are Knaves.'\n"
            "- Q says: 'P is a Knave and R is a Knight.'\n"
            "- R says: 'S is a Knight.'\n"
            "- S says: 'P and Q are of different types (one Knight, one Knave).'\n"
            "How many of {P, Q, R, S} are Knights? Put your final integer answer inside \\boxed{...}."
        ),
        "expected": "3",
    },
    {
        "id": "ood_logic_4_stack_sim",
        "domain": "logic",
        "kind": "boxed",
        "prompt": (
            "Start with an empty stack S. Execute these operations in order:\n"
            "push 4, push 7, push 2, dup (duplicate top), add (pop top two and push their sum), "
            "push 5, swap (swap top two), sub (pop a then b, push b - a), push 3, mul (pop top two and push product), "
            "add (pop top two and push sum), add (pop top two and push sum).\n"
            "What single integer remains on S? Put your final integer answer inside \\boxed{...}."
        ),
        "expected": "14",
    },
    {
        "id": "ood_eng_1_lru_cache",
        "domain": "engineering",
        "kind": "py_test",
        "prompt": (
            "Implement a Python class `LRUCache` with `__init__(self, capacity: int)`, `get(self, key: int) -> int` "
            "(returns -1 if missing, otherwise marks key most-recently used and returns value), and "
            "`put(self, key: int, value: int) -> None` (updates existing key and marks most-recently used, or "
            "inserts and evicts least-recently used if over capacity; if capacity <= 0 do nothing). "
            "Return the complete Python 3 implementation in one ```python block."
        ),
        "test_harness": (
            "c = LRUCache(2)\n"
            "c.put(1, 10); c.put(2, 20)\n"
            "assert c.get(1) == 10\n"
            "c.put(3, 30)\n"
            "assert c.get(2) == -1\n"
            "c.put(1, 100)\n"
            "c.put(4, 40)\n"
            "assert c.get(3) == -1 and c.get(1) == 100 and c.get(4) == 40\n"
            "c1 = LRUCache(1)\n"
            "c1.put(5, 50); c1.put(5, 55); assert c1.get(5) == 55\n"
            "c1.put(6, 60); assert c1.get(5) == -1 and c1.get(6) == 60\n"
            "print('OK')\n"
        ),
    },
    {
        "id": "ood_eng_2_merge_intervals",
        "domain": "engineering",
        "kind": "py_test",
        "prompt": (
            "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges "
            "all overlapping or touching closed intervals (e.g. [1, 3] and [3, 5] merge to [1, 5]) and returns "
            "them sorted by start without mutating the caller's list. Return one ```python block."
        ),
        "test_harness": (
            "inp = [[5, 7], [1, 3], [3, 4], [2, 2], [8, 10]]\n"
            "snap = [list(x) for x in inp]\n"
            "assert merge_intervals(inp) == [[1, 4], [5, 7], [8, 10]]\n"
            "assert inp == snap\n"
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([[-5, -1], [-3, 2], [2, 2]]) == [[-5, 2]]\n"
            "print('OK')\n"
        ),
    },
    {
        "id": "ood_eng_3_rpn_eval",
        "domain": "engineering",
        "kind": "py_test",
        "prompt": (
            "Write a Python function `eval_rpn_safe(tokens: list[str]) -> int` evaluating Reverse Polish Notation. "
            "Binary ops: `+`, `-`, `*`, `/` (integer division truncating toward zero, raising `ValueError` on division by 0). "
            "Unary op: `neg` (negates top of stack). Raise `ValueError` if stack underflows or final stack size != 1. "
            "Return one ```python block."
        ),
        "test_harness": (
            "assert eval_rpn_safe(['2', '1', '+', '3', '*']) == 9\n"
            "assert eval_rpn_safe(['7', 'neg', '2', '/']) == -3\n"
            "assert eval_rpn_safe(['4', '13', '5', '/', '+']) == 6\n"
            "for bad in (['1', '0', '/'], ['+'], ['1', '2']):\n"
            "    try:\n"
            "        eval_rpn_safe(bad)\n"
            "        raise AssertionError('should fail')\n"
            "    except ValueError:\n"
            "        pass\n"
            "print('OK')\n"
        ),
    },
    {
        "id": "ood_eng_4_topo_sort_lex",
        "domain": "engineering",
        "kind": "py_test",
        "prompt": (
            "Write a Python function `topo_sort_lex(n: int, edges: list[tuple[int, int]]) -> list[int]` "
            "returning the lexicographically smallest topological ordering of vertices `0..n-1` given directed "
            "edges `(u, v)` meaning `u` must precede `v`. Duplicate edges may appear and should be deduplicated. "
            "Return `[]` if any cycle exists. Return one ```python block."
        ),
        "test_harness": (
            "assert topo_sort_lex(4, [(2, 0), (2, 0), (1, 3)]) == [1, 2, 0, 3]\n"
            "assert topo_sort_lex(3, [(0, 1), (1, 2), (2, 0)]) == []\n"
            "assert topo_sort_lex(5, [(4, 0), (3, 1), (2, 1)]) == [2, 3, 1, 4, 0]\n"
            "assert topo_sort_lex(2, [(0, 0)]) == []\n"
            "print('OK')\n"
        ),
    },
]


def _norm_stdout(s: str) -> str:
    return "\n".join(ln.rstrip() for ln in s.strip().splitlines())


def extract_boxed(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    matches = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if matches:
        return matches[-1].strip().lower()
    nums = re.findall(r"-?\d+", text)
    return nums[-1].strip().lower() if nums else ""


def extract_py_block(raw: str) -> str:
    if "</think>" in raw:
        raw = raw.split("</think>")[-1]
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", raw, re.S | re.I)
    if blocks:
        return blocks[-1].strip() + "\n"
    return raw.strip() + "\n"


def extract_think_span(raw: str) -> str:
    if "</think>" in raw:
        return raw.split("</think>")[0].replace("<think>", "").strip()
    return raw.strip()


def grade_grill_task(tk: Dict[str, Any], raw_text: str, timeout_s: float = 2.5) -> bool:
    kind = tk["kind"]
    if kind == "boxed":
        return extract_boxed(raw_text) == str(tk["expected"]).strip().lower()
    code = extract_py_block(raw_text)
    if not code.strip():
        return False
    try:
        compile(code, "solution.py", "exec")
    except SyntaxError:
        return False
    with tempfile.TemporaryDirectory(prefix="c4_grill_") as td:
        tdp = Path(td)
        if kind == "stdin":
            (tdp / "solution.py").write_text(code, encoding="utf-8")
            for inp, exp in tk["tests"]:
                try:
                    p = subprocess.run(
                        [sys.executable, "solution.py"],
                        cwd=tdp,
                        input=inp,
                        capture_output=True,
                        text=True,
                        timeout=timeout_s,
                    )
                except subprocess.TimeoutExpired:
                    return False
                if p.returncode != 0 or _norm_stdout(p.stdout) != _norm_stdout(exp):
                    return False
            return True
        elif kind == "py_test":
            combined = code + "\n\n" + tk["test_harness"]
            (tdp / "run_test.py").write_text(combined, encoding="utf-8")
            try:
                p = subprocess.run(
                    [sys.executable, "run_test.py"],
                    cwd=tdp,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
            except subprocess.TimeoutExpired:
                return False
            return p.returncode == 0 and _norm_stdout(p.stdout) == "OK"
    return False


def ngram_containment(text: str, ref_ngrams: set, n: int) -> float:
    toks = re.findall(r"[a-z0-9_]+", text.lower())
    if len(toks) < n:
        return 0.0
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    hits = sum(1 for g in grams if g in ref_ngrams)
    return hits / len(grams)


def build_ref_ngrams(dataset_path: Path, n: int) -> set:
    ds = json.loads(dataset_path.read_text(encoding="utf-8"))
    ref = set()
    for r in ds.get("train_traces", []):
        toks = re.findall(r"[a-z0-9_]+", (r.get("thinking") or "").lower())
        for i in range(max(0, len(toks) - n + 1)):
            ref.add(tuple(toks[i : i + n]))
    return ref


def self_test_oracles() -> None:
    """Verify every ground-truth answer & test harness in ISO_TASKS and OOD_TASKS."""
    import itertools, math as _m

    assert sum(1 for n in range(1, 2027) if (n % 3 == 0 or n % 5 == 0) and n % 7 != 0) == 811
    assert pow(7, 2026, 100) == 49
    a, b = 1, 2
    for _ in range(9):
        a, b = b, a + b
    assert b == 144
    assert _m.comb(11, 5) - _m.comb(5, 2) * _m.comb(6, 3) == 262

    sols1 = [
        p for p in itertools.permutations(["Alice", "Bob", "Carol", "Dave", "Eve"])
        if p.index("Bob") - p.index("Alice") == 3
        and p.index("Carol") in (0, 4)
        and p.index("Carol") != 0
        and p.index("Dave") == p.index("Eve") + 1
    ]
    assert len(sols1) == 1 and sols1[0][2].lower() == "dave", f"logic1 sols={sols1}"

    x = 3
    for k in range(1, 13):
        x = (x // 2 + k) if x % 2 == 0 else (3 * x + 1 - (k % 3))
    assert x == 97, f"logic2 got {x}"

    sols3 = [
        (P, Q, R, S) for P, Q, R, S in itertools.product((False, True), repeat=4)
        if (P == ((P + Q + R + S) == 0))
        and (Q == ((not P) and R))
        and (R == S)
        and (S == (P != Q))
    ]
    assert len(sols3) == 1 and sum(sols3[0]) == 3, f"logic3 sols={sols3}"

    st = [4, 7, 2]
    st.append(st[-1])
    st.append(st.pop() + st.pop())
    st.append(5)
    st[-1], st[-2] = st[-2], st[-1]
    a, b = st.pop(), st.pop()
    st.append(b - a)
    st.append(3)
    st.append(st.pop() * st.pop())
    st.append(st.pop() + st.pop())
    st.append(st.pop() + st.pop())
    assert st == [14], f"logic4 got {st}"

    # Verify all 12 ISO tasks and 4 engineering tasks via reference solutions
    refs = {
        "iso1": "import sys\nfrom collections import Counter\nd=list(map(int,sys.stdin.read().split()))\nn,k=d[0],d[1];a=d[2:2+n]\ncnt=Counter({0:1});s=ans=0\nfor x in a: s=(s+x)%k;ans+=cnt[s];cnt[s]+=1\nprint(ans)\n",
        "iso2": "import sys\nd=list(map(int,sys.stdin.read().split()))\nn=d[0];ivs=sorted(((d[1+2*i],d[2+2*i]) for i in range(n)),key=lambda x:x[1])\nans=0;cur=None\nfor l,r in ivs:\n if cur is None or l>cur: ans+=1;cur=r\nprint(ans)\n",
        "iso3_orig": "import sys\nd=list(map(int,sys.stdin.read().split()))\nn=d[0];a=d[1:1+n];ans=[0]*n;st=[]\nfor i,v in enumerate(a):\n while st and a[st[-1]]<v: j=st.pop();ans[j]=i-j\n st.append(i)\nprint(*ans)\n",
        "iso3_twin": "import sys\nd=list(map(int,sys.stdin.read().split()))\nn=d[0];a=d[1:1+n];ans=[-1]*n;st=[]\nfor i,v in enumerate(a):\n while st and a[st[-1]]<v: j=st.pop();ans[j]=i-j\n st.append(i)\nprint(*ans)\n",
        "iso4": "import sys\nd=list(map(int,sys.stdin.read().split()))\nn,k=d[0],d[1];a=d[2:2+n];lo,hi=max(a),sum(a)\nwhile lo<hi:\n mid=(lo+hi)//2;cnt=1;cur=0\n for x in a:\n  if cur+x>mid: cnt+=1;cur=x\n  else: cur+=x\n if cnt<=k: hi=mid\n else: lo=mid+1\nprint(lo)\n",
        "iso5": "import sys,bisect\nd=list(map(int,sys.stdin.read().split()))\nn=d[0];jobs=sorted(((d[1+3*i],d[2+3*i],d[3+3*i]) for i in range(n)),key=lambda x:x[1])\nends=[j[1] for j in jobs];dp=[0]*(n+1)\nfor i,(s,e,w) in enumerate(jobs,1):\n p=bisect.bisect_right(ends,s,0,i-1);dp[i]=max(dp[i-1],dp[p]+w)\nprint(dp[n])\n",
        "iso6": "import sys,heapq\nd=list(map(int,sys.stdin.read().split()))\nn,m=d[0],d[1];g=[[] for _ in range(n+1)]\nfor i in range(m): g[d[2+3*i]].append((d[3+3*i],d[4+3*i]))\nINF=10**30;dist=[[INF,INF] for _ in range(n+1)];dist[1][0]=0;pq=[(0,1,0)]\nwhile pq:\n c,u,used=heapq.heappop(pq)\n if c>dist[u][used]: continue\n for v,w in g[u]:\n  if c+w<dist[v][used]: dist[v][used]=c+w;heapq.heappush(pq,(c+w,v,used))\n  if not used and c+(w//2)<dist[v][1]: dist[v][1]=c+(w//2);heapq.heappush(pq,(c+(w//2),v,1))\nans=min(dist[n]);print(-1 if ans>=INF else ans)\n",
    }
    for tk in ISO_TASKS:
        key = tk["pair"] + "_" + tk["variant"] if tk["pair"] == "iso3" else tk["pair"]
        assert grade_grill_task(tk, "```python\n" + refs[key] + "\n```"), f"Failed {tk['id']}"

    eng_refs = {
        "ood_eng_1_lru_cache": "from collections import OrderedDict\nclass LRUCache:\n def __init__(self,capacity:int): self.cap=capacity;self.od=OrderedDict()\n def get(self,key:int)->int:\n  if key not in self.od: return -1\n  self.od.move_to_end(key);return self.od[key]\n def put(self,key:int,value:int)->None:\n  if self.cap<=0: return\n  if key in self.od: self.od.move_to_end(key)\n  self.od[key]=value\n  if len(self.od)>self.cap: self.od.popitem(last=False)\n",
        "ood_eng_2_merge_intervals": "def merge_intervals(intervals):\n if not intervals: return []\n s=sorted((a,b) for a,b in intervals);out=[[s[0][0],s[0][1]]]\n for a,b in s[1:]:\n  if a<=out[-1][1]: out[-1][1]=max(out[-1][1],b)\n  else: out.append([a,b])\n return out\n",
        "ood_eng_3_rpn_eval": "def eval_rpn_safe(tokens):\n st=[]\n for t in tokens:\n  if t=='neg':\n   if not st: raise ValueError()\n   st.append(-st.pop())\n  elif t in ('+','-','*','/'):\n   if len(st)<2: raise ValueError()\n   b,a=st.pop(),st.pop()\n   if t=='+': st.append(a+b)\n   elif t=='-': st.append(a-b)\n   elif t=='*': st.append(a*b)\n   else:\n    if b==0: raise ValueError()\n    st.append(int(a/b))\n  else: st.append(int(t))\n if len(st)!=1: raise ValueError()\n return st[0]\n",
        "ood_eng_4_topo_sort_lex": "import heapq\ndef topo_sort_lex(n,edges):\n adj=[set() for _ in range(n)];indeg=[0]*n\n for u,v in edges:\n  if v not in adj[u]: adj[u].add(v);indeg[v]+=1\n h=[i for i in range(n) if indeg[i]==0];heapq.heapify(h);out=[]\n while h:\n  u=heapq.heappop(h);out.append(u)\n  for v in adj[u]:\n   indeg[v]-=1\n   if indeg[v]==0: heapq.heappush(h,v)\n return out if len(out)==n else []\n",
    }
    for tk in OOD_TASKS:
        if tk["kind"] == "py_test":
            assert grade_grill_task(tk, "```python\n" + eng_refs[tk["id"]] + "\n```"), f"Failed {tk['id']}"
    print("ALL_24_GRILL_ORACLES_VERIFIED_OK")


def main() -> int:
    ap = argparse.ArgumentParser(description="Campaign #4 Overfit, Memorization, & Benchmaxing Grill")
    ap.add_argument("--self-test", action="store_true", help="Verify all ground-truth answers locally without GPU")
    ap.add_argument("--work-dir", default="/content/hf_models")
    ap.add_argument("--dataset", default="/content/c4_a100/c4_think_dataset.json")
    ap.add_argument("--track2-dir", default="/content/c4_track2")
    ap.add_argument("--out-dir", default="/content/c4_grill")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--eval-batch-size", type=int, default=4)
    ap.add_argument("--think-cap", type=int, default=1024)
    ap.add_argument("--max-new", type=int, default=1600)
    ap.add_argument("--selected-step", type=int, default=0, help="If >0, evaluate *_s{step}.lora.pt directly without requiring track2_summary.json")
    args = ap.parse_args()

    if args.self_test:
        self_test_oracles()
        print("SELF_TEST_DONE")
        return 0

    import torch
    import qwen4_cuda_trunk as T
    from cached_decoder import CachedQwen4Decoder, DynamicPleTable, ThinkGuard, enable_dense_weight_cache
    from qwen4_chat_helper import load_encoding
    from run_c4_track2_think_lora import attach_qsa_qv_lora, encode_prompt_only, eval_task_hidden
    import task_loader as TL

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t2_dir = Path(args.track2_dir)
    if args.selected_step > 0:
        sel_step = int(args.selected_step)
    else:
        t2_sum = json.loads((t2_dir / "track2_summary.json").read_text(encoding="utf-8"))
        sel_step = int(t2_sum["selected_step"])

    ref_4g = build_ref_ngrams(Path(args.dataset), 4)
    ref_8g = build_ref_ngrams(Path(args.dataset), 8)

    oq3e_dir = Path(args.work_dir) / "qwen4_oq3e"
    fast_tok, encoder_cls = load_encoding(oq3e_dir)
    device = torch.device("cuda")
    total_gib = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    if total_gib < 18.0:
        T.LOW_VRAM_OFFLOAD_FROM = 12
        print(f"[Grill] 15-GiB VRAM detected ({total_gib:.1f} GiB) -> T.LOW_VRAM_OFFLOAD_FROM=12", flush=True)
    cfg = T.TrunkConfig()
    src = T.ShardedSource(oq3e_dir)
    model = T.build_trunk(src, cfg, device=device, with_lora=False, log=lambda m: print(m, flush=True))
    ple_table = T.load_ple_table(src, cfg)
    dyn_ple = DynamicPleTable(ple_table)
    attach_qsa_qv_lora(model, rank=args.rank, alpha=args.alpha, dropout_p=0.0, seed=42)
    eval_dt = torch.float16 if total_gib < 18.0 else torch.bfloat16
    model.set_compute_dtype(eval_dt)
    enable_dense_weight_cache(model, cd=eval_dt)
    decoder = CachedQwen4Decoder(model, dyn_ple, device=device)

    arms: List[Tuple[str, Optional[Path]]] = [
        ("base", None),
        (f"think_lora_s{sel_step}", t2_dir / f"think_lora_s{sel_step}.lora.pt"),
        (f"unanchored_sft_s{sel_step}", t2_dir / f"unanchored_sft_s{sel_step}.lora.pt"),
        (f"shuffled_think_negctrl_s{sel_step}", t2_dir / f"shuffled_think_negctrl_s{sel_step}.lora.pt"),
    ]

    # Sample 6 distinct training tasks from c4_think_dataset.json for Train-vs-Holdout Memorization Gap
    ds = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    seen_tr = []
    for r in ds["train_traces"]:
        if r["id"] not in seen_tr:
            seen_tr.append(r["id"])
        if len(seen_tr) >= 6:
            break
    all_lcb = TL.load_lcb_v6_tasks(difficulties=("hard", "medium"), limit=500, seed="c4-grill")
    by_tid = {t.task_id: t for t in all_lcb}
    train_probe_tasks = [by_tid[tid] for tid in seen_tr if tid in by_tid]

    def run_arm_grill(arm_name: str, ckpt_path: Optional[Path]) -> Dict[str, Any]:
        if ckpt_path is None:
            model.set_lora_enabled(False)
        else:
            st = torch.load(ckpt_path, map_location=device)
            model.load_lora_state(st)
            model.set_lora_enabled(True)
        model.eval()
        bs = args.eval_batch_size
        t0 = time.monotonic()

        def eval_custom_list(tlist: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            rows = []
            for start in range(0, len(tlist), bs):
                chunk = tlist[start : start + bs]
                pids = [encode_prompt_only(fast_tok, encoder_cls, tk["prompt"]) for tk in chunk]
                guards = [ThinkGuard(in_think=True, cap=args.think_cap, reserve=args.max_new - args.think_cap) for _ in chunk]
                gens = decoder.generate_greedy_batch(pids, max_new_tokens=args.max_new, guards=guards)
                for tk, g in zip(chunk, gens):
                    txt = fast_tok._enc.decode(g["gen_ids"])
                    ok = grade_grill_task(tk, txt)
                    th_txt = extract_think_span(txt)
                    rows.append({
                        "id": tk["id"],
                        "pair": tk.get("pair"),
                        "variant": tk.get("variant"),
                        "domain": tk.get("domain"),
                        "pass": ok,
                        "think_toks": g["reasoning_tokens"],
                        "ng4_overlap": round(ngram_containment(th_txt, ref_4g, 4), 4),
                        "ng8_overlap": round(ngram_containment(th_txt, ref_8g, 8), 4),
                        "think_preview": th_txt[:220],
                    })
            return rows

        iso_rows = eval_custom_list(ISO_TASKS)
        ood_rows = eval_custom_list(OOD_TASKS)

        # Train-6 memorization probe
        train_rows = []
        for start in range(0, len(train_probe_tasks), bs):
            chunk = train_probe_tasks[start : start + bs]
            pids = []
            guards = []
            for tk in chunk:
                p_txt = tk.raw["problem_md"] + "\n\nStarter file (`solution.py`):\n```python\n" + tk.raw["starter_file"] + "\n```"
                pids.append(encode_prompt_only(fast_tok, encoder_cls, p_txt))
                guards.append(ThinkGuard(in_think=True, cap=1024, reserve=512))
            gens = decoder.generate_greedy_batch(pids, max_new_tokens=1536, guards=guards)
            for tk, g in zip(chunk, gens):
                txt = fast_tok._enc.decode(g["gen_ids"])
                code = extract_py_block(txt)
                pub_ok, hid_ok = eval_task_hidden(tk, code)
                th_txt = extract_think_span(txt)
                train_rows.append({
                    "id": tk.task_id,
                    "pub_ok": pub_ok,
                    "hid_ok": hid_ok,
                    "think_toks": g["reasoning_tokens"],
                    "ng4_overlap": round(ngram_containment(th_txt, ref_4g, 4), 4),
                    "ng8_overlap": round(ngram_containment(th_txt, ref_8g, 8), 4),
                })

        # Compute Isomorphic Pair consistency metrics
        pairs: Dict[str, Dict[str, bool]] = {}
        for r in iso_rows:
            pairs.setdefault(r["pair"], {})[r["variant"]] = r["pass"]
        both_pass = sum(1 for d in pairs.values() if d.get("orig") and d.get("twin"))
        either_pass = sum(1 for d in pairs.values() if d.get("orig") or d.get("twin"))
        orig_pass = sum(1 for d in pairs.values() if d.get("orig"))
        twin_pass = sum(1 for d in pairs.values() if d.get("twin"))

        ood_by_dom = {}
        for dom in ("math", "logic", "engineering"):
            sub = [r for r in ood_rows if r["domain"] == dom]
            ood_by_dom[dom] = f"{sum(r['pass'] for r in sub)}/{len(sub)}"

        res = {
            "arm": arm_name,
            "wall_s": round(time.monotonic() - t0, 1),
            "iso_total": f"{sum(r['pass'] for r in iso_rows)}/{len(iso_rows)}",
            "iso_orig": f"{orig_pass}/{len(pairs)}",
            "iso_twin": f"{twin_pass}/{len(pairs)}",
            "iso_both_consistent": f"{both_pass}/{either_pass}" if either_pass else "0/0",
            "ood_total": f"{sum(r['pass'] for r in ood_rows)}/{len(ood_rows)}",
            "ood_by_domain": ood_by_dom,
            "train_memorization_hid": f"{sum(r['hid_ok'] for r in train_rows)}/{len(train_rows)}",
            "mean_think_iso": round(sum(r["think_toks"] for r in iso_rows) / max(1, len(iso_rows)), 1),
            "mean_think_ood": round(sum(r["think_toks"] for r in ood_rows) / max(1, len(ood_rows)), 1),
            "mean_think_train": round(sum(r["think_toks"] for r in train_rows) / max(1, len(train_rows)), 1),
            "zero_think_total": sum(1 for r in (iso_rows + ood_rows + train_rows) if r["think_toks"] == 0),
            "mean_ng4_unseen": round(sum(r["ng4_overlap"] for r in (iso_rows + ood_rows)) / max(1, len(iso_rows) + len(ood_rows)), 4),
            "mean_ng8_unseen": round(sum(r["ng8_overlap"] for r in (iso_rows + ood_rows)) / max(1, len(iso_rows) + len(ood_rows)), 4),
            "mean_ng8_train": round(sum(r["ng8_overlap"] for r in train_rows) / max(1, len(train_rows)), 4),
            "iso_rows": iso_rows,
            "ood_rows": ood_rows,
            "train_rows": train_rows,
        }
        print(
            f"[GRILL {arm_name}] iso={res['iso_total']} (cons={res['iso_both_consistent']}) | "
            f"ood={res['ood_total']} {ood_by_dom} | train6={res['train_memorization_hid']} | "
            f"ng8_unseen={res['mean_ng8_unseen']} ng8_tr={res['mean_ng8_train']} | "
            f"think(ood/iso/tr)={res['mean_think_ood']}/{res['mean_think_iso']}/{res['mean_think_train']} "
            f"zero_th={res['zero_think_total']} wall={res['wall_s']}s",
            flush=True,
        )
        return res

    all_out = {"selected_step": sel_step, "arms": {}}
    for arm_name, ckpt_path in arms:
        if ckpt_path is not None and not ckpt_path.exists():
            print(f"[GRILL] Skipping missing checkpoint {ckpt_path}", flush=True)
            continue
        all_out["arms"][arm_name] = run_arm_grill(arm_name, ckpt_path)
        (out_dir / "overfit_grill_results.json").write_text(json.dumps(all_out, indent=2), encoding="utf-8")

    print("=== OVERFIT & BENCHMAXING GRILL COMPLETE ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
