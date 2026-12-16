#!/usr/bin/env python3
"""Bounded Qwen4 FP8 evaluation worker for a Colab GPU runtime."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path("/content/v4_audit")
MODEL = "Qwen/Qwen4-35B-A3B-FP8"
VLLM_LOG = ROOT / "vllm.log"


def post_json(url: str, payload: dict, timeout: int = 360) -> dict:
    data = json.dumps(payload).encode("utf-8")
    r = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as f:
        return json.loads(f.read().decode("utf-8"))


def transformers_supports_qwen4() -> bool:
    code = (
        "from transformers import AutoConfig; "
        "c = AutoConfig.from_pretrained('Qwen/Qwen4-35B-A3B-FP8', trust_remote_code=True); "
        "print('TF_OK', getattr(c, 'model_type', ''))"
    )
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    return p.returncode == 0 and "TF_OK" in p.stdout


def vllm_supports_qwen4() -> bool:
    code = (
        "from vllm.model_executor.models import ModelRegistry; "
        "archs = list(ModelRegistry.get_supported_archs()) if hasattr(ModelRegistry, 'get_supported_archs') else list(getattr(ModelRegistry, 'models', {}).keys()); "
        "ok = any(a in ('Qwen4MoeForConditionalGeneration', 'Qwen4ForConditionalGeneration', 'Qwen4MoeForCausalLM') for a in archs); "
        "print('ARCH_OK' if ok else 'ARCH_MISSING', [a for a in archs if 'qwen4' in a.lower()])"
    )
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    print("vllm_supports_qwen4:", p.stdout.strip(), p.stderr.strip()[:200], flush=True)
    return p.returncode == 0 and "ARCH_OK" in p.stdout


def tail_log(path: Path, n: int = 40) -> str:
    if not path.exists():
        return "(no vllm.log)"
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-n:])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "v4_fp8_dev_val60.jsonl")
    ap.add_argument("--suite", type=Path, default=ROOT / "dev_hard_200.json")
    ap.add_argument("--grader", type=Path, default=ROOT / "run_public_unseen_v3.py")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    import torch

    props = torch.cuda.get_device_properties(0)
    try:
        import vllm
        ver = vllm.__version__
    except ImportError:
        ver = "missing"
    print(
        f"GPU: {props.name}; VRAM: {props.total_memory / 2**30:.1f} GiB; "
        f"disk_free: {shutil.disk_usage('/content').free / 2**30:.1f} GiB; "
        f"Python: {sys.version.split()[0]}; CUDA: {torch.version.cuda}; vLLM: {ver}",
        flush=True,
    )

    if not vllm_supports_qwen4():
        print("Installing/upgrading vllm + tiktoken...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "vllm", "tiktoken"])
    if not vllm_supports_qwen4():
        print("Trying vllm nightly wheel for Qwen4 support...", flush=True)
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--pre",
                "-U",
                "vllm",
                "tiktoken",
                "--extra-index-url",
                "https://wheels.vllm.ai/nightly",
            ]
        )
    if not vllm_supports_qwen4():
        raise RuntimeError("vLLM still does not register Qwen4 architecture after upgrade")
    if not transformers_supports_qwen4():
        print("Upgrading transformers for qwen4_moe support...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers"])
    if not transformers_supports_qwen4():
        print("Installing transformers from git main for qwen4_moe support...", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "-U", "git+https://github.com/huggingface/transformers.git"]
        )
    if not transformers_supports_qwen4():
        raise RuntimeError("transformers still does not register qwen4_moe after git upgrade")

    sys.path.insert(0, str(a.grader.parent))
    spec = importlib.util.spec_from_file_location("grader", a.grader)
    g = importlib.util.module_from_spec(spec)
    sys.modules["grader"] = g
    spec.loader.exec_module(g)

    data = json.loads(a.suite.read_text(encoding="utf-8"))
    tasks = [t for t in data["tasks"] if t.get("split") == "val"]
    if len(tasks) != 60:
        raise ValueError(f"expected 60 val tasks, got {len(tasks)}")

    helptext = subprocess.run(["vllm", "serve", "--help=all"], capture_output=True, text=True).stdout
    if not helptext:
        helptext = subprocess.run(["vllm", "serve", "--help"], capture_output=True, text=True).stdout
    vram_gib = props.total_memory / 2**30
    cmd = [
        "vllm",
        "serve",
        MODEL,
        "--language-model-only",
        "--trust-remote-code",
        "--host",
        "127.0.0.1",
        "--port",
        "8010",
        "--max-model-len",
        "16384",
        "--max-num-seqs",
        str(max(4 if vram_gib < 68 else 8, a.workers if vram_gib >= 68 else 4)),
        "--gpu-memory-utilization",
        "0.90",
    ]
    if vram_gib < 68.0 and "--cpu-offload-gb" in helptext:
        offload = max(24, int(round(68.0 - vram_gib)))
        cmd.extend(["--cpu-offload-gb", str(offload)])
        print(f"VRAM={vram_gib:.1f} GiB < 68 GiB: enabling --cpu-offload-gb {offload}", flush=True)
    if "--enable-prefix-caching" in helptext:
        cmd.append("--enable-prefix-caching")
    if "--disable-log-requests" in helptext:
        cmd.append("--disable-log-requests")

    print("Starting vLLM:", " ".join(cmd), flush=True)
    VLLM_LOG.parent.mkdir(parents=True, exist_ok=True)
    log_fh = VLLM_LOG.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.monotonic() + 1200
        last_beat = time.monotonic()
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                log_fh.flush()
                raise RuntimeError(f"vLLM exited rc={proc.returncode}:\n{tail_log(VLLM_LOG)}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:8010/health", timeout=5) as r:
                    if r.status == 200:
                        print("vLLM /health OK!", flush=True)
                        break
            except Exception:
                pass
            if time.monotonic() - last_beat >= 30:
                log_fh.flush()
                print(f"[wait-vllm] {tail_log(VLLM_LOG, 3)}", flush=True)
                last_beat = time.monotonic()
            time.sleep(5)
        else:
            log_fh.flush()
            raise TimeoutError(f"vLLM health timeout:\n{tail_log(VLLM_LOG)}")

        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("w", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "ts": time.time(),
                        "event": "start",
                        "suite": "dev_hard_200",
                        "model": MODEL,
                        "n_tasks": len(tasks),
                    }
                )
                + "\n"
            )
            f.flush()

            def run_one(t: dict):
                payload = {
                    "model": MODEL,
                    "messages": t["messages"],
                    "temperature": 0.0,
                    "max_tokens": t["max_tokens"],
                    "stream": False,
                    "chat_template_kwargs": {"enable_thinking": True},
                }
                start = time.monotonic()
                row = post_json("http://127.0.0.1:8010/v1/chat/completions", payload, timeout=600)
                wall = time.monotonic() - start
                ch = row["choices"][0]
                msg = ch["message"]
                reasoning = msg.get("reasoning_content") or ""
                content = msg.get("content") or ""
                finish = ch.get("finish_reason") or "unknown"
                # Keep raw <think>...</think> intact if present; if server already separated reasoning_content,
                # reconstruct <think>...</think> only when closed, else grade content directly.
                if reasoning and "<think>" not in content:
                    grade_input = f"<think>{reasoning}</think>\n{content}" if content else f"<think>{reasoning}"
                else:
                    grade_input = content
                passed, reason = g.grade_task(t, grade_input, finish)
                usage = row.get("usage") or {}
                comp_toks = int(usage.get("completion_tokens") or 0)
                details = usage.get("completion_tokens_details") or {}
                rt = details.get("reasoning_tokens")
                if rt is None:
                    # Estimate reasoning token count proportionally by char length of think span vs total
                    if reasoning:
                        tot_chars = max(1, len(reasoning) + len(content))
                        rt = int(round(comp_toks * len(reasoning) / tot_chars))
                    elif "</think>" in content:
                        think_part = content.rsplit("</think>", 1)[0]
                        rt = int(round(comp_toks * len(think_part) / max(1, len(content))))
                    elif "<think>" in content:
                        rt = comp_toks
                    else:
                        rt = 0
                visible, _ = g.strip_think(grade_input)
                return (
                    {
                        "ts": time.time(),
                        "event": "case",
                        "id": t["id"],
                        "category": t["category"],
                        "stratum": t["stratum"],
                        "pass": bool(passed),
                        "reason": reason,
                        "finish_reason": finish,
                        "prompt_tokens": usage.get("prompt_tokens"),
                        "completion_tokens": comp_toks,
                        "reasoning_tokens": int(rt),
                        "wall_s": round(wall, 4),
                        "prefill_tok_s": None,
                        "decode_tok_s": round(comp_toks / max(wall, 1e-6), 3) if comp_toks else None,
                        "mtp_drafts_proposed": None,
                        "mtp_drafts_accepted": None,
                        "mtp_accept": None,
                        "response": visible[:4000],
                    },
                    (reasoning[:200], content[:200]),
                )

            outputs = [None] * len(tasks)
            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                fut = {pool.submit(run_one, t): i for i, t in enumerate(tasks)}
                for n, done in enumerate(as_completed(fut), 1):
                    i = fut[done]
                    result, sample = done.result()
                    outputs[i] = result
                    if i == 0:
                        print(f"task 0 sample: reasoning={sample[0]!r} content={sample[1]!r}", flush=True)
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")
                    f.flush()
                    print(
                        f"[{n}/60] {result['id']} {'PASS' if result['pass'] else 'FAIL'} "
                        f"({result['reason']}, comp={result['completion_tokens']}, think={result['reasoning_tokens']}, {result['wall_s']:.1f}s)",
                        flush=True,
                    )
            summ = g.summarize(outputs)
            f.write(json.dumps({"ts": time.time(), "event": "summary", **summ}) + "\n")
            f.flush()
            print("SUMMARY:", json.dumps(summ), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_fh.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
