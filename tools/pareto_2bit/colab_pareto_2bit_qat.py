#!/usr/bin/env python3
"""Colab A100 runner: 2-bit (g64/g128) GPTQ+WLS init + SwiGLU-block LSQ+ QAT for Qwen4-35B-A3B experts.

Streams only the needed BF16 shards of the HF repo (deleting each shard as soon as its layers are done), optionally
evaluates the shipped oQ3e 3b/g64 experts on the same val split, checkpoints pareto_2bit_metrics.json after every layer
and writes out/q2_g{gs}/layer_{l:02d}.safetensors (removed at the end for candidates below --export-min-cos).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quant_2bit_core as qc  # noqa: E402

PROJ_NAMES = ("gate", "up", "down")


def parse_layers(spec: str, n_layers: int) -> List[int]:
    spec = spec.strip()
    if ".." in spec and "," not in spec:
        a, b = spec.split("..")
        return list(range(int(a), int(b) + 1))
    out: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ".." in part or "-" in part:
            a, b = re.split(r"\.\.|-", part)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    out = sorted(set(out))
    bad = [l for l in out if not 0 <= l < n_layers]
    if bad:
        raise ValueError(f"layers {bad} outside 0..{n_layers - 1}")
    return out


# ----------------------------------------------------------------------------------------------------------------
# HF tensor-layout discovery
# ----------------------------------------------------------------------------------------------------------------
def discover_hf_layout(weight_map: Dict[str, str], layer: int) -> dict:
    """Classify how layer `layer`'s routed experts are stored (checked dynamically against the real index keys)."""
    pre = re.compile(rf"(?:^|\.)layers\.{layer}\.mlp\.(.+)$")
    mine = {}
    for k in weight_map:
        if "mtp" in k.split("."):
            continue
        m = pre.search(k)
        if m:
            mine[m.group(1)] = k

    def pick(*cands):
        for c in cands:
            if c in mine:
                return mine[c]
        return None

    fused = pick("experts.gate_up_proj", "experts.gate_up_proj.weight")
    down_f = pick("experts.down_proj", "experts.down_proj.weight")
    if fused and down_f:
        return {"kind": "fused", "names": {"gate_up": fused, "down": down_f}}
    g = pick("experts.gate_proj", "experts.gate_proj.weight")
    u = pick("experts.up_proj", "experts.up_proj.weight")
    if g and u and down_f:
        return {"kind": "stacked", "names": {"gate": g, "up": u, "down": down_f}}
    g = pick("switch_mlp.gate_proj.weight", "switch_mlp.gate_proj")
    u = pick("switch_mlp.up_proj.weight", "switch_mlp.up_proj")
    d = pick("switch_mlp.down_proj.weight", "switch_mlp.down_proj")
    if g and u and d:
        return {"kind": "switch_mlp", "names": {"gate": g, "up": u, "down": d}}
    per = {}
    rx = re.compile(r"^experts\.(\d+)\.(gate|up|down)_proj(?:\.weight)?$")
    for sub, full in mine.items():
        m = rx.match(sub)
        if m:
            per.setdefault(m.group(2), {})[int(m.group(1))] = full
    if len(per) == 3:
        return {"kind": "per_expert", "names": {p: [per[p][i] for i in sorted(per[p])] for p in per}}
    raise KeyError(f"layer {layer}: unrecognised expert tensor layout; mlp keys: {sorted(mine)[:20]}")


def layout_shards(layout: dict, weight_map: Dict[str, str]) -> List[str]:
    names = []
    for v in layout["names"].values():
        names.extend(v if isinstance(v, list) else [v])
    return sorted({weight_map[n] for n in names})


def _orient_in(W: torch.Tensor, hidden: int) -> torch.Tensor:  # -> [E, I, H]
    return W if W.shape[-1] == hidden else W.transpose(1, 2).contiguous()


def load_teacher_layer(layout: dict, shard_paths: Dict[str, str], weight_map: Dict[str, str], hidden: int):
    """-> (Wg [E,I,H], Wu [E,I,H], Wd [E,H,I]) bf16 CPU tensors."""
    from safetensors import safe_open

    cache: Dict[str, object] = {}

    def get(name):
        fn = weight_map[name]
        if fn not in cache:
            cache[fn] = safe_open(shard_paths[fn], framework="pt", device="cpu")
        return cache[fn].get_tensor(name)

    k, n = layout["kind"], layout["names"]
    if k == "fused":
        gu = get(n["gate_up"])
        gu = gu if gu.shape[-1] == hidden else gu.transpose(1, 2)
        I = gu.shape[1] // 2
        Wg, Wu = gu[:, :I].contiguous(), gu[:, I:].contiguous()
        Wd = get(n["down"])
    elif k in ("stacked", "switch_mlp"):
        Wg, Wu, Wd = get(n["gate"]), get(n["up"]), get(n["down"])
    else:
        Wg, Wu, Wd = (torch.stack([get(x) for x in n[p]]) for p in PROJ_NAMES)
    Wg, Wu = _orient_in(Wg, hidden), _orient_in(Wu, hidden)
    Wd = Wd if Wd.shape[1] == hidden else Wd.transpose(1, 2).contiguous()
    return Wg.to(torch.bfloat16), Wu.to(torch.bfloat16), Wd.to(torch.bfloat16)


def discover_oq3e(weight_map: Dict[str, str], layer: int) -> Optional[Dict[str, Dict[str, str]]]:
    rx = re.compile(rf"(?:^|\.)layers\.{layer}\.mlp\.switch_mlp\.(gate|up|down)_proj\.(weight|scales|biases)$")
    out: Dict[str, Dict[str, str]] = {}
    for k in weight_map:
        if "mtp" in k.split("."):
            continue
        m = rx.search(k)
        if m:
            out.setdefault(m.group(1), {})[m.group(2)] = k
    return out if len(out) == 3 and all(len(v) == 3 for v in out.values()) else None


class ShardStore:
    """Downloads shards of one HF repo on demand and deletes them once all requesting layers are done."""

    def __init__(self, repo: str, work: Path, layers_needing: Dict[str, set]):
        self.repo, self.work = repo, work
        self.needed = layers_needing  # shard -> set(layers)
        self.paths: Dict[str, str] = {}

    def fetch(self, shards: List[str]) -> Dict[str, str]:
        from huggingface_hub import hf_hub_download

        for s in shards:
            if s not in self.paths:
                t0 = time.time()
                p = hf_hub_download(self.repo, s, local_dir=str(self.work / self.repo.replace("/", "__")))
                self.paths[s] = p
                print(f"[dl] {self.repo}/{s} {os.path.getsize(p) / 1e9:.2f} GB in {time.time() - t0:.0f}s", flush=True)
        return self.paths

    def done_layer(self, layer: int):
        for s, ls in self.needed.items():
            ls.discard(layer)
            if not ls and s in self.paths:
                try:
                    os.remove(self.paths.pop(s))
                    print(f"[dl] deleted {self.repo}/{s}", flush=True)
                except OSError:
                    pass


def fetch_index(repo: str, work: Path) -> Dict[str, str]:
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(repo, "model.safetensors.index.json", local_dir=str(work / repo.replace("/", "__")))
    return json.loads(Path(p).read_text())["weight_map"]


def save_metrics(path: Path, m: dict):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(m, indent=1))
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--groups", default="64,128")
    ap.add_argument("--qat-steps", type=int, default=150)
    ap.add_argument("--layers", default="0..39")
    ap.add_argument("--eval-oq3e", action="store_true")
    ap.add_argument("--export-min-cos", type=float, default=0.94)
    ap.add_argument("--hf-repo", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--oq3e-repo", default="mlx-community/Qwen4-35B-A3B-oQ3e-mtp")
    ap.add_argument("--work-dir", type=Path, default=Path("/content/hf_tmp"))
    ap.add_argument("--expert-chunk", type=int, default=32)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[init] device={dev} {torch.cuda.get_device_name(0) if dev.type == 'cuda' else ''}", flush=True)
    hdr = qc.read_q4mc_header(args.calib)
    hidden = hdr["hidden"]
    layers = parse_layers(args.layers, hdr["n_layers"])
    gss = [int(g) for g in args.groups.split(",") if g.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out_dir / "pareto_2bit_metrics.json"

    wmap = fetch_index(args.hf_repo, args.work_dir)
    layouts = {l: discover_hf_layout(wmap, l) for l in layers}
    kinds = sorted({v["kind"] for v in layouts.values()})
    first = layouts[layers[0]]
    print(f"[layout] HF kinds={kinds}; layer {layers[0]} tensor names: "
          f"{json.dumps(first['names'], default=str)[:600]}", flush=True)
    need: Dict[str, set] = {}
    for l, lay in layouts.items():
        for s in layout_shards(lay, wmap):
            need.setdefault(s, set()).add(l)
    store = ShardStore(args.hf_repo, args.work_dir, need)

    oq_wmap, oq_store = None, None
    if args.eval_oq3e:
        oq_wmap = fetch_index(args.oq3e_repo, args.work_dir)
        oq_need: Dict[str, set] = {}
        for l in layers:
            t = discover_oq3e(oq_wmap, l)
            if t is None:
                print(f"[warn] oq3e layer {l}: switch_mlp tensors not found; skipping eval", flush=True)
                continue
            for d in t.values():
                for k in d.values():
                    oq_need.setdefault(oq_wmap[k], set()).add(l)
        oq_store = ShardStore(args.oq3e_repo, args.work_dir, oq_need)
        print(f"[layout] oQ3e example: {json.dumps(discover_oq3e(oq_wmap, layers[0]))[:400]}", flush=True)

    metrics = {
        "args": {k: str(v) for k, v in vars(args).items()}, "status": "running", "hf_kinds": kinds,
        "layers": {}, "candidates": {}, "oq3e": {}, "best": None, "early_kill": False,
    }
    for gs in gss:
        (args.out_dir / f"q2_g{gs}").mkdir(parents=True, exist_ok=True)
        metrics["candidates"][f"q2_g{gs}"] = {"group_size": gs, "layers": {}}
    t_all = time.time()

    for l in layers:
        t0 = time.time()
        x, ids, tw = qc.read_q4mc_layer(args.calib, l)
        tr_idx, va_idx = qc.split_tokens(x.shape[0])
        shard_paths = store.fetch(layout_shards(layouts[l], wmap))
        Wg, Wu, Wd = load_teacher_layer(layouts[l], shard_paths, wmap, hidden)
        E = Wg.shape[0]
        train = qc.RoutedData(x, ids, tw, tr_idx, E, args.expert_chunk, dev)
        val = qc.RoutedData(x, ids, tw, va_idx, E, args.expert_chunk, dev)
        hess = train.compute_teacher(Wg, Wu, Wd, hessians=True)
        val.compute_teacher(Wg, Wu, Wd)
        line = f"[L{l:02d}]"

        if oq_store is not None:
            tens = discover_oq3e(oq_wmap, l)
            if tens is not None:
                sh = oq_store.fetch(sorted({oq_wmap[k] for d in tens.values() for k in d.values()}))
                files = {}
                data = {}
                for p in PROJ_NAMES:
                    for kind in ("weight", "scales", "biases"):
                        fn = oq_wmap[tens[p][kind]]
                        files.setdefault(fn, qc.StFile(sh[fn]))
                        data[(p, kind)] = files[fn].get(tens[p][kind])[2]
                Ks = {"gate": Wg.shape[-1], "up": Wu.shape[-1], "down": Wd.shape[-1]}

                def oq_dq(e0, e1, data=data, Ks=Ks):
                    out = []
                    for p in PROJ_NAMES:
                        w, s, b = data[(p, "weight")], data[(p, "scales")], data[(p, "biases")]
                        bits = w.shape[-1] * 32 // Ks[p]
                        gsz = Ks[p] // s.shape[-1]
                        out.append(qc.dequantize_mlx_affine_t(w[e0:e1], s[e0:e1], b[e0:e1], Ks[p], bits, gsz, device=dev))
                    return tuple(out)

                r = val.evaluate(oq_dq)
                metrics["oq3e"][str(l)] = r
                line += f" oq3e cos={r['cos']:.4f}"
                if l == layers[0] and r["cos"] < 0.90:
                    raise RuntimeError(f"L{l:02d} oq3e vs BF16 teacher cos={r['cos']:.4f} < 0.90 — check tensor orientation/split!")
                print(f"[L{l:02d}] oq3e cos={r['cos']:.4f} rel={r['rel']:.4f}", flush=True)
                del files, data
                oq_store.done_layer(l)

        lay_rec = {}
        for gs in gss:
            init = qc.stage1_layer((Wg, Wu, Wd), hess, gs, device=dev, expert_chunk=args.expert_chunk)
            s1 = val.evaluate(qc.dq_from_init(init, gs, device=dev))
            res = qc.qat_swiglu_layer_2bit(init, train, val, gs, steps=args.qat_steps)
            m = res["metrics"]
            tens = qc.layer_tensors_for_file(res["tensors"], gs)
            qc.st_write(args.out_dir / f"q2_g{gs}" / f"layer_{l:02d}.safetensors", tens,
                        metadata={"layer": l, "group_size": gs, "bits": 2})
            rec = {"gptq_cos": s1["cos"], "gptq_rel": s1["rel"], "qat_cos": m["best_cos"], "qat_rel": m["best_rel"],
                   "best_step": m["best_step"], "export_max_abs_diff": m["export_max_abs_diff"]}
            metrics["candidates"][f"q2_g{gs}"]["layers"][str(l)] = rec
            lay_rec[f"g{gs}"] = rec
            line += f" | 2b/g{gs} gptq={s1['cos']:.3f} -> qat={m['best_cos']:.3f}"
            del init, res
            torch.cuda.empty_cache() if dev.type == "cuda" else None
        store.done_layer(l)
        del Wg, Wu, Wd, train, val, hess
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        metrics["layers"][str(l)] = lay_rec
        line += f" | {time.time() - t0:.1f}s"
        print(line, flush=True)
        save_metrics(metrics_path, metrics)

    # aggregate + export gating
    best, best_cos = None, -1.0
    for name, cand in metrics["candidates"].items():
        recs = list(cand["layers"].values())
        if not recs:
            continue
        cand["mean_gptq_cos"] = float(np.mean([r["gptq_cos"] for r in recs]))
        cand["mean_val_cos"] = float(np.mean([r["qat_cos"] for r in recs]))
        cand["mean_val_rel"] = float(np.mean([r["qat_rel"] for r in recs]))
        cand["max_export_abs_diff"] = float(max(r["export_max_abs_diff"] for r in recs))
        cand["exported"] = cand["mean_val_cos"] >= args.export_min_cos
        cand["early_kill"] = not cand["exported"]
        if cand["exported"]:
            if cand["mean_val_cos"] > best_cos:
                best, best_cos = name, cand["mean_val_cos"]
        else:
            shutil.rmtree(args.out_dir / name, ignore_errors=True)
            print(f"[EARLY_KILL] {name} mean_val_cos={cand['mean_val_cos']:.4f} < {args.export_min_cos}; weights deleted", flush=True)
    if metrics["oq3e"]:
        metrics["oq3e_mean_cos"] = float(np.mean([r["cos"] for r in metrics["oq3e"].values()]))
    metrics["best"] = best
    metrics["early_kill"] = best is None
    metrics["status"] = "done"
    metrics["wall_s"] = time.time() - t_all
    save_metrics(metrics_path, metrics)
    print(f"[done] best={best} wall={metrics['wall_s']:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
