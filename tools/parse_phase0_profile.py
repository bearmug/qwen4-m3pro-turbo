#!/usr/bin/env python3
"""Parse bench_b4_profile output across M=1..16 into phase0_c_curve.json and print Kill Gate 0A table."""
import argparse
import json
import re
from pathlib import Path


def parse_profile_text(text: str) -> list[dict]:
    blocks = re.split(r"(?=== B4 Component Profile )", text)
    rows = []
    for blk in blocks:
        m_hdr = re.search(r"== B4 Component Profile \(M=(\d+), pos=(\d+), empty_cb=([0-9.]+) ms\)", blk)
        if not m_hdr:
            continue
        M, pos, empty_cb = int(m_hdr.group(1)), int(m_hdr.group(2)), float(m_hdr.group(3))

        def grab(pat, default=0.0):
            mm = re.search(pat, blk)
            return float(mm.group(1)) if mm else default

        def grab_pair(pat):
            mm = re.search(pat, blk)
            return (float(mm.group(1)), float(mm.group(2))) if mm else (0.0, 0.0)

        ver_full, ver_raw = grab_pair(r"M=\d+ verify/pass\s*:\s*([0-9.]+) ms\s*\(raw=([0-9.]+) ms\)")
        if ver_full == 0.0:
            ver_full = grab(r"M=\d+ verify/pass\s*:\s*([0-9.]+) ms")
            ver_raw = ver_full
        m_df = re.search(
            r"DFlash2 draft / ctx\s*:\s*draft_k(\d+)=([0-9.]+) ms\s+draft_k7=([0-9.]+) ms\s+ctx1=([0-9.]+) ms\s+ctx4=([0-9.]+) ms",
            blk,
        )
        df_k = int(m_df.group(1)) if m_df else 7
        df_draft_k = float(m_df.group(2)) if m_df else 0.0
        df_draft7 = float(m_df.group(3)) if m_df else 0.0
        df_ctx1 = float(m_df.group(4)) if m_df else 0.0
        df_ctx4 = float(m_df.group(5)) if m_df else 0.0

        sum_buckets = grab(r"Subsystem Breakdown \(sum=([0-9.]+) ms")
        hc = grab(r"hc all \(81\)\s*:\s*([0-9.]+) ms")
        gdn_in = grab(r"gdn qmm in \(30\)\s*:\s*([0-9.]+) ms")
        gdn_kern = grab(r"gdn kernels \(30\)\s*:\s*([0-9.]+) ms")
        gdn_out = grab(r"gdn out qmm \(30\)\s*:\s*([0-9.]+) ms")
        qsa = grab(r"qsa all \(10\)\s*:\s*([0-9.]+) ms")
        ple_gpu, ple_cpu = grab_pair(r"ple gpu \(1\)\s*:\s*([0-9.]+) ms\s*\(ple_cpu_pread=([0-9.]+) ms\)")
        moe_r = grab(r"moe router\+shgu\+sel\s*:\s*([0-9.]+) ms")
        m_gu = re.search(
            r"moe_gate_up \(40\)\s*:\s*([0-9.]+) ms\s*\(avg_unique=([0-9.]+)/\d+, min=(\d+), max=(\d+), avg_act=([0-9.]+)",
            blk,
        )
        moe_gu = float(m_gu.group(1)) if m_gu else 0.0
        avg_uniq = float(m_gu.group(2)) if m_gu else 0.0
        avg_act = float(m_gu.group(5)) if m_gu else 0.0
        moe_dn = grab(r"moe_down_fused \(40\)\s*:\s*([0-9.]+) ms")
        moe_pf = grab(r"moe_grouped_pf \(40\)\s*:\s*([0-9.]+) ms")
        lm = grab(r"lm_head_m\d+ \+ argmax\s*:\s*([0-9.]+) ms")
        rows.append({
            "M": M, "pos": pos, "empty_cb_ms": empty_cb,
            "ver_full_ms": ver_full, "ver_raw_ms": ver_raw, "sum_buckets_ms": sum_buckets,
            "hc_ms": hc, "gdn_ms": round(gdn_in + gdn_kern + gdn_out, 3),
            "gdn_in_ms": gdn_in, "gdn_kern_ms": gdn_kern, "gdn_out_ms": gdn_out,
            "qsa_ms": qsa, "ple_gpu_ms": ple_gpu, "ple_cpu_ms": ple_cpu,
            "moe_ms": round(moe_pf if moe_pf > 0 and M > 8 else (moe_r + moe_gu + moe_dn), 3),
            "moe_r_ms": moe_r, "moe_gu_ms": moe_gu, "moe_dn_ms": moe_dn, "moe_pf_ms": moe_pf,
            "lm_ms": lm, "avg_unique": avg_uniq, "avg_act": avg_act,
            "df_k": df_k, "df_draft_k_ms": df_draft_k, "df_draft7_ms": df_draft7,
            "df_ctx1_ms": df_ctx1, "df_ctx4_ms": df_ctx4,
        })
    rows.sort(key=lambda r: r["M"])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    rows = parse_profile_text(args.log.read_text(encoding="utf-8"))
    if not rows:
        raise SystemExit(f"no profile blocks parsed from {args.log}")
    print(f"{'M':>3} {'ver_ms':>7} {'sum_ms':>7} {'hc':>6} {'gdn':>6} {'qsa':>6} {'moe':>6} {'ple':>6} {'lm':>6} {'uniq':>6} {'df_k':>7}")
    ver_map, uniq_map, df_map = {}, {}, {}
    for r in rows:
        M = r["M"]
        ver_map[str(M)] = r["ver_full_ms"]
        uniq_map[str(M)] = r["avg_unique"]
        if M >= 2 and M <= 8:
            df_map[str(M - 1)] = r["df_draft_k_ms"]
        print(
            f"{M:3d} {r['ver_full_ms']:7.2f} {r['sum_buckets_ms']:7.2f} {r['hc_ms']:6.2f} {r['gdn_ms']:6.2f} "
            f"{r['qsa_ms']:6.2f} {r['moe_ms']:6.2f} {r['ple_gpu_ms']:6.2f} {r['lm_ms']:6.2f} "
            f"{r['avg_unique']:6.1f} {r['df_draft_k_ms']:7.2f}"
        )
    c6 = ver_map.get("6")
    c8 = ver_map.get("8")
    kg0a = (c6 is not None and c8 is not None and c6 <= 0.85 * c8)
    ratio = (c6 / c8) if (c6 and c8) else None
    print(f"\nKill Gate 0A: C(6)={c6} ms, C(8)={c8} ms, C(6)/C(8)={ratio:.3f} (<=0.85? {kg0a})")
    df7 = float(df_map.get("7") or rows[-1]["df_draft7_ms"])
    out = {
        "rows": rows,
        "ver_ms": ver_map,
        "avg_unique": uniq_map,
        "draft_ms": df7,
        "draft_ms_by_k": df_map,
        "c6_over_c8": ratio,
        "kill_gate_0a": kg0a,
    }
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
