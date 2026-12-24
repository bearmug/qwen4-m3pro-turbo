#!/usr/bin/env python3
"""Persistent warm HTTP GPU evaluator for Campaign #2 (2x2 Factorial Structural Triton RSI).

Eliminates per-round Python/PyTorch/Triton cold-start overhead by keeping GPU tensors,
L2 flush buffer, and Triton JIT cache warm in one process on 127.0.0.1:8001.

Endpoints:
  GET  /health       -> {"status": "ok", "gpu": ..., "act_dtype": ...}
  POST /eval_batch   -> {"items": [{"tag": ..., "program": ...}], "n_pairs": 6}
  POST /autotune60   -> {"n_pairs": 10}
  POST /confirm_v2   -> {"items": [{"tag": ..., "program": ..., "block_n": ..., "num_warps": ...}], "n_pairs": 40}
"""
from __future__ import annotations

import argparse
import http.server
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dsl_gpu_worker as W
import structural_triton_dsl as DSL


def build_sealed_workloads_v2(device):
    """8 FRESH unseen sealed confirmation workloads (disjoint shapes & Zipf seeds from Dec 24 v1)."""
    specs = [
        ("V2_B1_gate_512x2048_z14",  0.10, 256,  512, 2048, 12,  7, 91001, True),
        ("V2_B1_down_2048x512_z14",  0.10, 256, 2048,  512, 12,  7, 91002, True),
        ("V2_B5_gate_512x2048_z14",  0.15, 256,  512, 2048, 40, 22, 91003, True),
        ("V2_B5_down_2048x512_z14",  0.15, 256, 2048,  512, 40, 22, 91004, True),
        ("V2_U1_640x1792_M28",       0.125, 128, 640, 1792, 28, 13, 91005, True),
        ("V2_U2_1792x640_M56",       0.125, 128, 1792, 640, 56, 25, 91006, True),
        ("V2_U3_896x1280_M44",       0.125, 128, 896, 1280, 44, 19, 91007, True),
        ("V2_U4_1280x896_M72",       0.125, 128, 1280, 896, 72, 32, 91008, True),
    ]
    out = []
    for (label, wt, E, N, K, M, U, sd, z) in specs:
        out.append((label, wt, W.make_problem(E, N, K, M, U, sd, device, zipf=z)))
    return out


def build_parity_suite_v2(device):
    specs = [
        (64,  512, 2048, 12,  7, 92001, True),
        (64, 2048,  512, 40, 22, 92002, True),
        (32,  640, 1792, 28, 13, 92003, True),
        (32, 1792,  640, 56, 25, 92004, True),
        (32,  896, 1280, 44, 19, 92005, True),
        (32, 1280,  896, 23, 11, 92006, False),
    ]
    suite = []
    for (E, N, K, M, U, sd, z) in specs:
        prob = W.make_problem(E, N, K, M, U, sd, device, zipf=z)
        y_ref = W.ref_moe_3bit(*prob)
        suite.append(((E, N, K, M), prob, y_ref))
    return suite


class WarmGpuContext:
    def __init__(self) -> None:
        self.device = torch.device("cuda")
        self.gpu_name = torch.cuda.get_device_name(0)
        self.act_dtype = str(W.get_act_dtype())
        self.l2_flush = torch.empty((12 * 1024 * 1024,), dtype=torch.int32, device=self.device)
        self.dev_workloads = None
        self.dev_parity = None
        self.sealed_v2_workloads = None
        self.sealed_v2_parity = None
        self._ensure_dev()
        print(f"[dsl_gpu_daemon] Warm on {self.gpu_name} ({self.act_dtype})", flush=True)

    def _ensure_dev(self) -> None:
        if self.dev_workloads is None:
            self.sealed_v2_workloads = None
            self.sealed_v2_parity = None
            torch.cuda.empty_cache()
            self.dev_workloads = W.build_workloads(self.device, sealed=False)
            self.dev_parity = W.build_parity_suite(self.device, sealed=False)
            for _, _, prob in self.dev_workloads:
                _ = W.run_baseline(*prob)
            torch.cuda.synchronize()

    def _ensure_sealed_v2(self) -> None:
        if self.sealed_v2_workloads is None:
            self.dev_workloads = None
            self.dev_parity = None
            torch.cuda.empty_cache()
            self.sealed_v2_workloads = build_sealed_workloads_v2(self.device)
            self.sealed_v2_parity = build_parity_suite_v2(self.device)
            for _, _, prob in self.sealed_v2_workloads:
                _ = W.run_baseline(*prob)
            torch.cuda.synchronize()

    def handle_eval_batch(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._ensure_dev()
        items = payload["items"]
        n_pairs = int(payload.get("n_pairs", 6))
        launch_grid = [(16, 2), (32, 4), (64, 2), (64, 4)]
        results = []
        for item in items:
            tag = item["tag"]
            prog = item["program"]
            ok_g, err_g = DSL.validate_program(prog)
            if not ok_g:
                results.append({"tag": tag, "ok": False, "error": f"grammar:{err_g}"})
                continue
            best = None
            last_err = ""
            for (bn, nw) in launch_grid:
                try:
                    t = W.time_program_vs_baseline(prog, bn, nw, self.dev_workloads, self.l2_flush, n_pairs=n_pairs)
                    cand = {"block_n": bn, "num_warps": nw, **t}
                    if best is None or cand["geomean_speedup"] > best["geomean_speedup"]:
                        best = cand
                except Exception as e:
                    last_err = f"{type(e).__name__}: {str(e)[:120]}"
            if best is None:
                results.append({"tag": tag, "ok": False, "error": last_err or "all_launch_configs_failed"})
                continue
            try:
                ok_p, a_err, r_err, msg = W.check_parity(prog, best["block_n"], best["num_warps"], self.dev_parity)
                if not ok_p:
                    results.append({"tag": tag, "ok": False, "error": msg, "max_abs_err": a_err, "max_rel_err": r_err})
                else:
                    best["max_abs_err"] = round(a_err, 6)
                    best["max_rel_err"] = round(r_err, 6)
                    results.append({"tag": tag, "ok": True, **best})
            except Exception as e:
                results.append({"tag": tag, "ok": False, "error": f"parity_exc:{type(e).__name__}:{str(e)[:120]}"})
        return {"gpu_name": self.gpu_name, "act_dtype": self.act_dtype, "results": results}

    def handle_autotune60(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._ensure_dev()
        n_pairs = int(payload.get("n_pairs", 10))
        bns = [16, 32, 64, 128]
        nws = [1, 2, 4, 8]
        nss = [1, 2, 3, 4]
        trials = []
        best = None
        for bn in bns:
            for nw in nws:
                for ns in nss:
                    if len(trials) >= 60:
                        break
                    prog = json.loads(json.dumps(DSL.BASELINE_PROGRAM))
                    prog["cfg"]["num_stages"] = ns
                    try:
                        ok_p, a_err, r_err, msg = W.check_parity(prog, bn, nw, self.dev_parity)
                        if not ok_p:
                            trials.append({"block_n": bn, "num_warps": nw, "num_stages": ns, "ok": False, "error": msg})
                            continue
                        t = W.time_program_vs_baseline(prog, bn, nw, self.dev_workloads, self.l2_flush, n_pairs=n_pairs)
                        rec = {"block_n": bn, "num_warps": nw, "num_stages": ns, "ok": True, "program": prog, "max_abs_err": round(a_err, 6), "max_rel_err": round(r_err, 6), **t}
                        trials.append(rec)
                        if best is None or rec["geomean_speedup"] > best["geomean_speedup"]:
                            best = rec
                    except Exception as e:
                        trials.append({"block_n": bn, "num_warps": nw, "num_stages": ns, "ok": False, "error": str(e)[:140]})
        return {"gpu_name": self.gpu_name, "n_trials": len(trials), "best": best, "trials": trials}

    def handle_confirm_v2(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._ensure_sealed_v2()
        items = payload["items"]
        n_pairs = int(payload.get("n_pairs", 40))
        results = []
        for item in items:
            tag = item["tag"]
            prog = item["program"]
            bn = int(item["block_n"])
            nw = int(item["num_warps"])
            try:
                ok_p, a_err, r_err, msg = W.check_parity(prog, bn, nw, self.sealed_v2_parity)
                if not ok_p:
                    results.append({"tag": tag, "ok": False, "error": msg})
                    continue
                t = W.time_program_vs_baseline(prog, bn, nw, self.sealed_v2_workloads, self.l2_flush, n_pairs=n_pairs)
                results.append({"tag": tag, "ok": True, "block_n": bn, "num_warps": nw, "max_abs_err": round(a_err, 6), "max_rel_err": round(r_err, 6), **t})
            except Exception as e:
                results.append({"tag": tag, "ok": False, "error": f"{type(e).__name__}: {str(e)[:140]}"})
        return {"gpu_name": self.gpu_name, "act_dtype": self.act_dtype, "n_pairs": n_pairs, "suite": "sealed_v2", "results": results}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8001)
    args = ap.parse_args()

    ctx = WarmGpuContext()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def _send_json(self, code: int, obj: Dict[str, Any]):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "gpu": ctx.gpu_name, "act_dtype": ctx.act_dtype})
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
                if self.path == "/eval_batch":
                    out = ctx.handle_eval_batch(body)
                elif self.path == "/autotune60":
                    out = ctx.handle_autotune60(body)
                elif self.path == "/confirm_v2":
                    out = ctx.handle_confirm_v2(body)
                else:
                    self._send_json(404, {"error": "not_found"})
                    return
                self._send_json(200, out)
            except Exception as e:
                self._send_json(500, {"error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-500:]})

    srv = http.server.ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[dsl_gpu_daemon] Listening on http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
