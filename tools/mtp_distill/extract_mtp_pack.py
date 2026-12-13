#!/usr/bin/env python3
"""Extract (READ-ONLY on the model dir) everything the MTP distiller needs into one safetensors pack:

  * the 76 `mtp.*` tensors, byte-for-byte (U32 weights / BF16 scales,biases / BF16 vectors)
  * `embed.{weight,scales,biases}`   = language_model.model.embed_tokens (q8/g64, full vocab)
  * `draft_lm.{weight,scales,biases}` = the engine's draft lm_head: rows [0,98304) + [248044,248320) of the q6/g64
    lm_head, requantized to q4/g64 with a bit-exact replica of requant_lm_q6_to_q4 (mtp_verify.metal) -> 98,580 rows.

  python extract_mtp_pack.py --model-dir <qwen4-oq3e-text-mtp> --out mtp_pack.safetensors
"""

from __future__ import annotations

import os
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4_mtp_torch as Q  # noqa: E402

DEFAULT_MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", "./models/qwen4-oq3e-text-mtp"))


def extract(model_dir: Path) -> Q.Pack:
    m = Q.StModel(model_dir)
    mtp_names = sorted(n for n in m.weight_map if n.startswith("mtp."))
    if len(mtp_names) != 76:
        raise SystemExit(f"expected 76 mtp.* tensors, found {len(mtp_names)}")
    tensors = {}
    for n in mtp_names:
        dt, shape, arr = m.get(n)
        tensors[n] = (dt, shape, np.array(arr))  # materialize (copies out of the read-only mmap)

    pre = "language_model.model.embed_tokens"
    for suf, key in ((".weight", "embed.weight"), (".scales", "embed.scales"), (".biases", "embed.biases")):
        dt, shape, arr = m.get(pre + suf)
        tensors[key] = (dt, shape, np.array(arr))

    _, wshape, w = m.get("language_model.lm_head.weight")
    _, _, s = m.get("language_model.lm_head.scales")
    _, _, b = m.get("language_model.lm_head.biases")
    if wshape != (Q.VOCAB, 384):
        raise SystemExit(f"unexpected lm_head shape {wshape} (need q6/g64 [248320,384])")
    src_rows = np.concatenate([np.arange(Q.REMAP_CUT), np.arange(Q.SPECIAL_BASE, Q.VOCAB)])
    assert len(src_rows) == Q.DRAFT_N
    dw = np.empty((Q.DRAFT_N, 256), np.uint32)
    ds = np.empty((Q.DRAFT_N, 32), np.uint16)
    db = np.empty((Q.DRAFT_N, 32), np.uint16)
    t0 = time.time()
    for r0 in range(0, Q.DRAFT_N, 4096):
        rows = src_rows[r0 : r0 + 4096]
        dw[r0 : r0 + len(rows)], ds[r0 : r0 + len(rows)], db[r0 : r0 + len(rows)] = Q.requant_lm_q6_to_q4_np(w, s, b, rows)
    print(f"[extract] draft lm_head requant {Q.DRAFT_N} rows in {time.time() - t0:.1f}s")
    tensors["draft_lm.weight"] = ("U32", dw.shape, dw)
    tensors["draft_lm.scales"] = ("BF16", ds.shape, ds)
    tensors["draft_lm.biases"] = ("BF16", db.shape, db)
    meta = {"remap_cut": Q.REMAP_CUT, "special_base": Q.SPECIAL_BASE, "vocab": Q.VOCAB, "draft_n": Q.DRAFT_N, "format": "mtp_pack_v1"}
    return Q.Pack(tensors, meta)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--out", type=Path, default=Path("mtp_pack.safetensors"))
    args = ap.parse_args()
    pack = extract(args.model_dir)
    pack.save(args.out)
    total = sum(a.nbytes for _, _, a in pack.t.values())
    print(f"[extract] wrote {args.out} ({total / 1e6:.1f} MB, {len(pack.t)} tensors)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
