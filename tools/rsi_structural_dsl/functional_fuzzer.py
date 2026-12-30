#!/usr/bin/env python3
"""Schema-constrained, boundary-directed differential fuzzer for Campaign #5B functional tasks.

Designed directly from the blind dual peer review (gpt-6.3-astra + grok-4.7, 2026-12-29)
of Campaign #5B, where free-form JSON functional probe synthesis yielded 0 agreed probes on
3/6 functional tasks and missed hidden edge cases on FP task 3705 (largestInteger).

Key guarantees:
  1. Parses the exact Python function signature from `starter_file` using `ast` (stdlib only).
  2. Parses public examples to infer value domains (charsets, digit ranges, sign, inner matrix
     dimensions, length divisibility, and cross-argument coupling like `len(nums1)==len(nums2)`,
     `1 <= k <= len(nums)`, `n == len(cost)`, `len(limits) == len(grid)`).
  3. Generates deterministic, schema-valid boundary-directed probes covering:
       - mutated public examples (off-by-one `k`, duplicates, reversed/sorted, all-equal)
       - degenerate & singleton cases (`len=1`, `k=1`, `k=len`, `k=len-1`, `k=0` when observed)
       - interacting boundary extrema (duplicate endpoints, ties, min/max values)
       - seeded small random instances obeying inferred structural invariants
  4. Validates both deterministic and optional LLM-proposed probes strictly against the parsed
     type schema before running them against candidate-blind brute-force oracles.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
import json
import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass
class ParamSchema:
    name: str
    type_str: str  # normalized: int, str, bool, float, list[int], list[str], list[list[int]], list[list[str]], any


@dataclass
class FunctionalSchema:
    fn_name: str
    is_method: bool
    params: List[ParamSchema]
    return_type: str
    public_args: List[List[Any]] = field(default_factory=list)


def _normalize_type_node(node: Optional[ast.AST]) -> str:
    if node is None:
        return "any"
    if isinstance(node, ast.Name):
        t = node.id.lower()
        return {"list": "list[any]", "str": "str", "int": "int", "bool": "bool", "float": "float"}.get(t, "any")
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return _normalize_type_str(node.value)
    if isinstance(node, ast.Subscript):
        base = _normalize_type_node(node.value)
        inner = _normalize_type_node(node.slice)
        if base in ("list[any]", "list", "sequence"):
            return f"list[{inner}]"
        return "any"
    if isinstance(node, ast.Attribute):
        return _normalize_type_node(ast.Name(id=node.attr))
    return "any"


def _normalize_type_str(s: str) -> str:
    s = s.strip().replace(" ", "")
    low = s.lower()
    for pat, norm in (
        ("list[list[int]]", "list[list[int]]"),
        ("list[list[str]]", "list[list[str]]"),
        ("list[int]", "list[int]"),
        ("list[str]", "list[str]"),
        ("list[bool]", "list[bool]"),
        ("int", "int"),
        ("str", "str"),
        ("bool", "bool"),
        ("float", "float"),
    ):
        if low == pat:
            return norm
    return "any"


def _parse_example_arg_lines(inp: str, n_params: int) -> Optional[List[Any]]:
    lines = [ln.strip() for ln in inp.strip().splitlines() if ln.strip()]
    if len(lines) != n_params:
        return None
    parsed: List[Any] = []
    for ln in lines:
        try:
            parsed.append(json.loads(ln))
        except Exception:
            try:
                parsed.append(ast.literal_eval(ln))
            except Exception:
                return None
    return parsed


def extract_functional_schema(
    starter_file: str,
    public_cases: Optional[Sequence[Dict[str, Any]]] = None,
) -> Optional[FunctionalSchema]:
    """Extract typed parameter schema + parsed public example arg lists from starter_file."""
    if not starter_file or not starter_file.strip():
        return None
    # Starter files often end with an empty `def foo(...):` body; append `pass` if needed.
    src = starter_file.rstrip()
    tree = None
    for candidate_src in (src, src + "\n        pass\n", src + "\n    pass\n"):
        try:
            tree = ast.parse(candidate_src)
            break
        except SyntaxError:
            continue
    if tree is None:
        return None

    fn_node: Optional[ast.FunctionDef] = None
    is_method = False
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Solution":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and not item.name.startswith("_"):
                    fn_node = item
                    is_method = True
                    break
        if fn_node is not None:
            break
    if fn_node is None:
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                fn_node = node
                is_method = False
                break
    if fn_node is None:
        return None

    args = fn_node.args.args
    if is_method and args and args[0].arg == "self":
        args = args[1:]
    params = [ParamSchema(name=a.arg, type_str=_normalize_type_node(a.annotation)) for a in args]
    ret_type = _normalize_type_node(fn_node.returns)

    pub_args: List[List[Any]] = []
    if public_cases:
        for pc in public_cases:
            raw_in = str(pc.get("input", ""))
            vals = _parse_example_arg_lines(raw_in, len(params))
            if vals is not None:
                pub_args.append(vals)

    # Infer missing "any" parameter types from public examples
    for idx, p in enumerate(params):
        if p.type_str == "any" and pub_args:
            p.type_str = _infer_value_type(pub_args[0][idx])

    return FunctionalSchema(
        fn_name=fn_node.name,
        is_method=is_method,
        params=params,
        return_type=ret_type,
        public_args=pub_args,
    )


def _infer_value_type(v: Any) -> str:
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int"
    if isinstance(v, float):
        return "float"
    if isinstance(v, str):
        return "str"
    if isinstance(v, list):
        if not v:
            return "list[any]"
        inner = _infer_value_type(v[0])
        return f"list[{inner}]"
    return "any"


def matches_type(val: Any, type_str: str) -> bool:
    """Strict runtime type check (explicitly separates bool from int)."""
    if type_str == "any":
        return True
    if type_str == "bool":
        return isinstance(val, bool)
    if type_str == "int":
        return isinstance(val, int) and not isinstance(val, bool)
    if type_str == "float":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if type_str == "str":
        return isinstance(val, str)
    if type_str.startswith("list[") and type_str.endswith("]"):
        if not isinstance(val, list):
            return False
        inner = type_str[5:-1]
        return all(matches_type(x, inner) for x in val)
    return True


def validate_args_against_schema(args: Any, schema: FunctionalSchema) -> bool:
    """Verify args is a JSON-serializable list matching exact arity & parameter types."""
    if not isinstance(args, list) or len(args) != len(schema.params):
        return False
    for val, p in zip(args, schema.params):
        if not matches_type(val, p.type_str):
            return False
    return True


def _analyze_domains(schema: FunctionalSchema) -> Dict[str, Any]:
    """Infer value domains and cross-argument structural invariants from public examples."""
    pub = schema.public_args
    n_p = len(schema.params)
    info: Dict[str, Any] = {
        "int_bounds": {},
        "str_alphabet": {},
        "list_len_gcd": {},
        "list_min_len": {},
        "mat_cols": {},
        "equal_len_pairs": [],
        "n_eq_len_of": {},      # int param idx -> list param idx where val == len(list)
        "k_bounded_by": {},     # int param idx -> list/str param idx where 0/1 <= k <= len(seq)
        "limits_for_grid": {},  # list[int] idx -> list[list[int]] idx where len(lim)==len(grid)
    }
    if not pub:
        return info

    # Per-param domain stats
    for i, p in enumerate(schema.params):
        vals = [row[i] for row in pub]
        if p.type_str == "int":
            lo, hi = min(vals), max(vals)
            info["int_bounds"][i] = (lo, hi)
        elif p.type_str == "str":
            chars = sorted({ch for s in vals for ch in s})
            if not chars:
                chars = list("abc")
            elif all(ch.isdigit() for ch in chars):
                if "0" in chars:
                    chars = sorted(set(chars) | {"0", "1", "2", "3", "9"})
                else:
                    chars = sorted(set(chars) | {"1", "2", "3"})
            elif set(chars).issubset(set("abcdefghijklmnopqrstuvwxyz")) and len(chars) >= 3:
                chars = sorted(set(chars) | {"a", "b", "c", "z"})
            info["str_alphabet"][i] = chars
            lens = [len(s) for s in vals]
            info["list_min_len"][i] = min(lens)
        elif p.type_str == "list[int]":
            flat = [x for arr in vals for x in arr]
            lo = min(flat) if flat else 0
            hi = max(flat) if flat else 9
            info["int_bounds"][i] = (lo, hi)
            lens = [len(arr) for arr in vals if len(arr) > 0]
            g = 0
            for L in lens:
                g = math.gcd(g, L)
            info["list_len_gcd"][i] = g if (len(lens) >= 2 and g in (2, 3, 4)) else 1
            info["list_min_len"][i] = min(lens) if lens else 1
        elif p.type_str == "list[list[int]]":
            flat = [x for mat in vals for row in mat for x in row]
            lo = min(flat) if flat else 0
            hi = max(flat) if flat else 9
            info["int_bounds"][i] = (lo, hi)
            row_lens = {len(row) for mat in vals for row in mat}
            if len(row_lens) == 1:
                info["mat_cols"][i] = next(iter(row_lens))
            mat_lens = [len(mat) for mat in vals if len(mat) > 0]
            g = 0
            for L in mat_lens:
                g = math.gcd(g, L)
            info["list_len_gcd"][i] = g if (len(mat_lens) >= 2 and g in (2, 3, 4)) else 1
            info["list_min_len"][i] = min(mat_lens) if mat_lens else 1

    # Cross-argument structural coupling
    seq_idxs = [i for i, p in enumerate(schema.params) if p.type_str in ("list[int]", "list[str]", "list[list[int]]", "str")]
    for a_pos, i in enumerate(seq_idxs):
        for j in seq_idxs[a_pos + 1 :]:
            if all(len(row[i]) == len(row[j]) for row in pub):
                info["equal_len_pairs"].append((i, j))
                if schema.params[i].type_str == "list[list[int]]" and schema.params[j].type_str == "list[int]":
                    if all(all(0 <= lv <= len(row[i][r_i]) for r_i, lv in enumerate(row[j])) for row in pub):
                        info["limits_for_grid"][j] = i

    for i, p in enumerate(schema.params):
        if p.type_str != "int":
            continue
        for j in seq_idxs:
            if all(row[i] == len(row[j]) for row in pub):
                info["n_eq_len_of"][i] = j
                break
        if i not in info["n_eq_len_of"]:
            for j in seq_idxs:
                if all(0 <= row[i] <= len(row[j]) for row in pub):
                    info["k_bounded_by"][i] = j
                    break

    return info


def _gen_int_pool(lo: int, hi: int, name: str = "") -> List[int]:
    if "digit" in name.lower() or (0 <= lo and hi <= 9):
        return [0, 1, 2, 3, 5, 9]
    if lo < 0:
        return [lo, -2, -1, 0, 1, 2, hi]
    if lo == 0:
        return [0, 1, 2, 3, max(4, min(hi, 9))]
    return [1, 2, 3, 5, max(7, min(hi, 12))]


def _make_seq_variants(
    p: ParamSchema,
    idx: int,
    dom: Dict[str, Any],
    rng: random.Random,
    target_len: Optional[int] = None,
) -> List[Any]:
    out: List[Any] = []
    if p.type_str == "str":
        alpha = dom["str_alphabet"].get(idx, ["a", "b", "c"])
        c0, c1 = alpha[0], alpha[-1]
        cm = alpha[len(alpha) // 2]
        out.extend([
            c0,
            c1,
            c0 * 2,
            c0 + c1,
            c1 + c0,
            c0 * 3,
            c0 + c1 + c0,
            "".join(alpha[: min(4, len(alpha))]),
            "".join(reversed(alpha[: min(4, len(alpha))])),
            c0 * 2 + c1 + c0 * 2,
            "".join(rng.choice(alpha) for _ in range(target_len or rng.randint(2, 6))),
            "".join(rng.choice(alpha) for _ in range(target_len or rng.randint(3, 7))),
        ])
        if target_len is not None:
            out = [s[:target_len].ljust(target_len, c0) for s in out]
        return out

    if p.type_str == "list[int]":
        lo, hi = dom["int_bounds"].get(idx, (0, 9))
        pool = _gen_int_pool(lo, hi, p.name)
        v_min, v_mid, v_max = pool[0], pool[len(pool) // 2], pool[-1]
        step = dom["list_len_gcd"].get(idx, 1)
        lens = [target_len] if target_len is not None else sorted({max(1, step), max(2, step), max(3, step * 1), max(4, step), step * 2})
        lens = [L for L in lens if L % step == 0 and L <= 8] or [step]
        for L in lens:
            if L == 1:
                out.extend([[v_min], [v_max]])
            elif L == 2:
                out.extend([[v_min, v_min], [v_max, v_max], [v_min, v_max], [v_max, v_min]])
            else:
                out.extend([
                    [v_mid] * L,                                                # all-equal duplicates
                    [v_max] + [v_min] * (L - 2) + [v_max],                      # duplicate endpoints (catches 3705!)
                    [v_max] + [v_mid] * (L - 2) + [v_min],                      # distinct endpoints, dup interior
                    [pool[k % len(pool)] for k in range(L)],                    # ascending / distinct
                    [pool[-(k % len(pool)) - 1] for k in range(L)],             # descending
                    [rng.choice(pool) for _ in range(L)],                       # random small
                ])
        return out

    if p.type_str == "list[list[int]]":
        lo, hi = dom["int_bounds"].get(idx, (0, 9))
        pool = _gen_int_pool(lo, hi, p.name)
        cols = dom["mat_cols"].get(idx, 2)
        step = dom["list_len_gcd"].get(idx, 1)
        rows_list = [target_len] if target_len is not None else sorted({step, step * 2, min(6, step * 3)})
        for nr in rows_list:
            out.append([[pool[0]] * cols for _ in range(nr)])
            out.append([[pool[(r + c) % len(pool)] for c in range(cols)] for r in range(nr)])
            out.append([[rng.choice(pool) for _ in range(cols)] for _ in range(nr)])
        return out

    return out


def generate_boundary_functional_probes(
    starter_file: str,
    public_cases: Optional[Sequence[Dict[str, Any]]] = None,
    max_probes: int = 16,
    seed: int = 20261230,
) -> Tuple[Optional[FunctionalSchema], List[List[Any]]]:
    """Deterministically synthesize schema-valid, boundary-directed functional arg lists."""
    schema = extract_functional_schema(starter_file, public_cases)
    if schema is None or not schema.params:
        return schema, []

    dom = _analyze_domains(schema)
    rng = random.Random(seed)
    probes: List[List[Any]] = []
    seen: set[str] = set()

    def add_probe(cand: List[Any]) -> None:
        if not validate_args_against_schema(cand, schema):
            return
        key = json.dumps(cand, sort_keys=True)
        if key not in seen:
            seen.add(key)
            probes.append(cand)

    # 1. Start from public examples and systematically perturb interacting boundary params (e.g. k=1, k=len, k=len-1)
    for row in schema.public_args:
        for i, seq_idx in dom["k_bounded_by"].items():
            L = len(row[seq_idx])
            k_lo = 0 if dom["int_bounds"].get(i, (1, 1))[0] == 0 else 1
            for k_val in (k_lo, 1, max(1, L - 1), L):
                mut = list(row)
                mut[i] = k_val
                add_probe(mut)
        # Mutate primary list/str in place (all-equal, duplicate endpoints, reversed, singleton)
        for idx, p in enumerate(schema.params):
            if p.type_str == "list[int]" and idx not in dom["limits_for_grid"]:
                arr = row[idx]
                if len(arr) >= 2:
                    mut_eq = list(row)
                    mut_eq[idx] = [arr[0]] * len(arr)
                    add_probe(mut_eq)
                    mut_dup_end = list(row)
                    mut_dup_end[idx] = [max(arr)] + arr[1:-1] + [max(arr)]
                    add_probe(mut_dup_end)
                    mut_rev = list(row)
                    mut_rev[idx] = list(reversed(arr))
                    add_probe(mut_rev)

    # 2. Pure single-argument boundary synthesis
    if len(schema.params) == 1:
        for v in _make_seq_variants(schema.params[0], 0, dom, rng):
            add_probe([v])
    else:
        # Multi-argument coupled synthesis
        primary_seq_idx = next(
            (i for i, p in enumerate(schema.params) if p.type_str in ("list[int]", "list[list[int]]", "str")),
            0,
        )
        primary_variants = _make_seq_variants(schema.params[primary_seq_idx], primary_seq_idx, dom, rng)
        eq_map: Dict[int, int] = {}
        for i, j in dom["equal_len_pairs"]:
            eq_map[j] = i

        for pv in primary_variants:
            base: List[Any] = [None] * len(schema.params)
            base[primary_seq_idx] = pv
            L = len(pv) if isinstance(pv, (list, str)) else 1

            # Fill equal-length companion sequences first
            for i, p in enumerate(schema.params):
                if base[i] is not None:
                    continue
                if i in dom["limits_for_grid"]:
                    g_idx = dom["limits_for_grid"][i]
                    grid = base[g_idx]
                    cols = len(grid[0]) if grid else 1
                    base[i] = [rng.randint(0, cols) for _ in range(len(grid))]
                elif p.type_str in ("list[int]", "str", "list[list[int]]"):
                    t_len = L if (i in eq_map or any(a == i and b == primary_seq_idx for a, b in dom["equal_len_pairs"])) else None
                    vs = _make_seq_variants(p, i, dom, rng, target_len=t_len)
                    base[i] = rng.choice(vs) if vs else ([] if p.type_str.startswith("list") else "a")

            # Fill exact n == len(seq) coupled integers
            for i, seq_idx in dom["n_eq_len_of"].items():
                if base[seq_idx] is not None:
                    base[i] = len(base[seq_idx])

            # Emit interacting k boundaries (k=1, k=L, k=L-1, k=0 if seen)
            k_idxs = [i for i in range(len(schema.params)) if base[i] is None and i in dom["k_bounded_by"]]
            if k_idxs:
                ki = k_idxs[0]
                ref_idx = dom["k_bounded_by"][ki]
                ref_len = len(base[ref_idx]) if isinstance(base[ref_idx], (list, str)) else 1
                k_lo = 0 if dom["int_bounds"].get(ki, (1, 1))[0] == 0 else 1
                k_cands = sorted({k_lo, 1, max(k_lo, ref_len - 1), ref_len})
                for kv in k_cands:
                    cand = list(base)
                    cand[ki] = kv
                    for j, p in enumerate(schema.params):
                        if cand[j] is None:
                            lo, hi = dom["int_bounds"].get(j, (0, 3))
                            cand[j] = rng.randint(lo, max(lo, min(hi, 5)))
                    add_probe(cand)
            else:
                for j, p in enumerate(schema.params):
                    if base[j] is None:
                        if p.type_str == "int":
                            lo, hi = dom["int_bounds"].get(j, (0, 5))
                            # Special case: if limits_for_grid exists, bound k by sum(limits)
                            if dom["limits_for_grid"]:
                                lim_idx = next(iter(dom["limits_for_grid"].keys()))
                                max_k = sum(base[lim_idx]) if isinstance(base[lim_idx], list) else hi
                                base[j] = rng.randint(0, max(0, max_k))
                            else:
                                base[j] = rng.randint(lo, max(lo, min(hi, 6)))
                        elif p.type_str == "bool":
                            base[j] = bool(rng.randint(0, 1))
                        elif p.type_str == "str":
                            base[j] = "a"
                        else:
                            base[j] = []
                add_probe(base)

    # Deduplicate against exact public cases (keep novel boundary probes first)
    pub_keys = {json.dumps(r, sort_keys=True) for r in schema.public_args}
    novel = [p for p in probes if json.dumps(p, sort_keys=True) not in pub_keys]
    ordered = novel if novel else probes
    return schema, ordered[:max_probes]


def filter_and_merge_functional_probes(
    starter_file: str,
    public_cases: Optional[Sequence[Dict[str, Any]]],
    llm_probes: Optional[Sequence[Any]] = None,
    max_probes: int = 16,
    seed: int = 20261230,
) -> List[List[Any]]:
    """Combine deterministic boundary probes with strictly schema-validated LLM probes."""
    schema, det = generate_boundary_functional_probes(starter_file, public_cases, max_probes=max_probes, seed=seed)
    if schema is None:
        return []
    merged: List[List[Any]] = []
    seen: set[str] = set()
    for p in det:
        k = json.dumps(p, sort_keys=True)
        if k not in seen:
            seen.add(k)
            merged.append(p)
    for raw in llm_probes or []:
        cand = raw if isinstance(raw, list) else ([raw] if len(schema.params) == 1 else None)
        if cand is not None and validate_args_against_schema(cand, schema):
            k = json.dumps(cand, sort_keys=True)
            if k not in seen:
                seen.add(k)
                merged.append(cand)
    return merged[:max_probes]
