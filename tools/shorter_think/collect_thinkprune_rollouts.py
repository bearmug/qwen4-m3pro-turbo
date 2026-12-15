#!/usr/bin/env python3
"""WS1 Rollout Collector: correctness-gated ThinkPrune / shortest-reasoning RFT + length-preference pairs.

Fixes & design per pi-astra audit (01M9WNR9Y4WYXHFF0ADWQJN4QE):
  - Uses evals/run_phase2_eval.py:stream_chat so BOTH `reasoning` (<think>) and visible `content` + `tool_calls`
    are preserved intact.
  - Uses tools/shorter_think/collect_compact_traces.py:render_example to render EXACT un-nudged `prompt_ids`
    and complete assistant `response_ids` (including `</think>` and `<|im_end|>`) and asserts token round-trip.
  - Strictly operates on split == "train" of evals/dev_hard_200.json (never touches val or public_unseen_v3.json).
  - Runs 4 rollouts per hard train task:
      0: un-nudged greedy (temp=0.0)
      1: brevity-nudged greedy (temp=0.0; nudge stripped before rendering prompt_ids!)
      2: un-nudged stochastic (temp=0.6, top_p=0.95, seed=1001)
      3: brevity-nudged stochastic (temp=0.6, top_p=0.95, seed=1002; nudge stripped!)
  - Grades EVERY rollout with exact execution/math verifier, ranks passing rollouts by `reasoning_tokens`
    (not raw completion_tokens), rejects lucky guesses (requires reasoning_tokens >= min_think_for_cat,
    closed </think>, and non-empty visible answer), and pairs shortest-reasoning `y_win` with a substantially
    longer verified-correct `y_lose` on the SAME task for SimPO-lite length-preference margin.
  - Also supports `--mode replay` on `tools/shorter_think/make_train_tasks.py` oracle tasks to produce the
    40% general replay anchor (JSON, tool-calling, code, long-context).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "evals"))
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(HERE))

import build_phase2_eval as B  # noqa: E402
import run_phase2_eval as R  # noqa: E402
import run_public_unseen_v3 as EV  # noqa: E402
import collect_compact_traces as C  # noqa: E402
from qwen4_chat_helper import load_encoding  # noqa: E402

HARD_NUDGE = (
    "Solve concisely inside <think>: state the key mathematical or algorithmic steps cleanly without "
    "redundant re-checking or circular verification, close </think> promptly once solved, and output the "
    "exact final answer."
)

MIN_REASONING_BY_CAT = {
    "aime": 20,
    "math500": 10,
    "livecodebench": 10,
    "humaneval_plus": 3,
}


def apply_nudge(messages: list[dict], nudge_text: str) -> list[dict]:
    return [{"role": "system", "content": nudge_text}] + list(messages)


def strip_nudge_any(messages: list[dict], nudge_text: str) -> list[dict]:
    msgs = list(messages)
    if msgs and msgs[0].get("role") == "system" and msgs[0].get("content") in (nudge_text, C.NUDGE):
        msgs = msgs[1:]
    return msgs


def render_verified_turn(
    tok,
    encoder_cls,
    task: dict,
    reasoning: str,
    content: str,
    tool_calls: list | None,
    effort: str,
    nudge_text: str,
) -> tuple[list[int], list[int], int, int]:
    """Render exact un-nudged (prompt_ids, response_ids, reasoning_tokens, visible_tokens) + assert round-trip."""
    enc = encoder_cls(tok)
    base = strip_nudge_any(task["messages"], nudge_text)
    tools = task.get("tools")
    prompt_ids = enc.render_tokens(base, tools, add_generation_prompt=True, reasoning_effort=effort)
    asst: dict = {"role": "assistant", "content": content or "", "reasoning_content": (reasoning or "").strip()}
    if tool_calls:
        asst["tool_calls"] = tool_calls
    full = enc.render_tokens(base + [asst], tools, add_generation_prompt=False, reasoning_effort=effort)
    if full[: len(prompt_ids)] != prompt_ids:
        raise ValueError("prompt/full token prefix mismatch")
    resp = full[len(prompt_ids) :]
    while resp and resp[-1] != C.IM_END_ID:
        resp = resp[:-1]
    if not resp or resp[-1] != C.IM_END_ID:
        raise ValueError("response missing <|im_end|>")
    if prompt_ids[-1] != C.THINK_OPEN_ID:
        raise ValueError(f"prompt_ids does not end with <think> ({C.THINK_OPEN_ID}), got {prompt_ids[-1]}")
    think_close = tok.tokenize_segment("</think>", allow_special=True)[0]
    if think_close not in resp:
        raise ValueError("response missing </think> token")
    rt = resp.index(think_close)
    vt = max(0, len(resp) - rt - 2)
    # Round-trip sanity check on decoded text
    dec = tok._enc.decode(resp) if hasattr(tok, "_enc") else tok.decode(resp)
    if "</think>" not in dec:
        raise ValueError("decoded response round-trip missing </think>")
    return prompt_ids, resp, rt, vt


def run_hard_mode(args, tok, encoder_cls) -> int:
    data = json.loads(args.suite_file.read_text(encoding="utf-8"))
    # Strict firewall: ONLY split == "train"
    tasks = [t for t in data["tasks"] if t.get("split") == "train"]
    if args.limit > 0:
        tasks = tasks[: args.limit]
    if not tasks:
        raise SystemExit("No split=='train' tasks found!")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done_ids = set()
    if args.resume and args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["id"])
    elif args.out.exists():
        raise SystemExit(f"Refusing to overwrite {args.out} without --resume")
    if args.skip_file and args.skip_file.exists():
        for line in args.skip_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(line.strip())

    todo = [t for t in tasks if t["id"] not in done_ids]
    headers = {"X-oMLX-Cache-Store": "off"}
    mode = "a" if (args.resume and args.out.exists()) else "w"

    solved_any = greedy_pass = with_pairs = 0
    sum_greedy_rt = sum_best_rt = 0
    t0 = time.time()

    with args.out.open(mode, encoding="utf-8") as fh:
        for idx, t in enumerate(todo, 1):
            effort = t["reasoning_effort"]
            max_tok = min(t["max_tokens"], args.max_tokens) if args.max_tokens else t["max_tokens"]
            specs = [
                ("greedy", False, 0.0, 1.0, None),
                ("nudge_greedy", True, 0.0, 1.0, None),
                ("nudge_stoch", True, args.temperature, args.top_p, 1002),
                ("stoch_1", False, args.temperature, args.top_p, 1001),
            ][: args.num_rollouts]

            cands = []
            greedy_ok = False
            greedy_rt = None
            greedy_len_fail = False
            nudge_len_fail = False
            for tag, use_nudge, temp, top_p, seed in specs:
                # Skip redundant stochastic rollouts if greedy already solved concisely OR both greedy passes timed out
                if tag in ("stoch_1", "nudge_stoch"):
                    if greedy_ok and greedy_rt is not None and greedy_rt <= 48:
                        continue
                    if greedy_len_fail and nudge_len_fail:
                        continue
                eff_max_tok = min(max_tok, 2048 if use_nudge else 3072)
                msgs = apply_nudge(t["messages"], HARD_NUDGE) if use_nudge else list(t["messages"])
                payload: dict = {
                    "model": args.model_id,
                    "messages": msgs,
                    "max_tokens": eff_max_tok,
                    "temperature": temp,
                    "top_p": top_p,
                    "reasoning_effort": effort,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
                if seed is not None:
                    payload["seed"] = seed

                resp = R.stream_chat(args.url, payload, headers=headers, timeout=EV.REQUEST_TIMEOUT_S)
                if resp["error"]:
                    passed, reason = False, resp["error"]
                else:
                    passed, reason = EV.grade_task(t, resp["content"], resp["finish_reason"] or "unknown")

                if not passed:
                    if resp.get("finish_reason") == "length":
                        if tag == "greedy":
                            greedy_len_fail = True
                        elif tag == "nudge_greedy":
                            nudge_len_fail = True
                    continue

                # Tokenize & validate round-trip including <think>...</think>
                try:
                    p_ids, r_ids, rt, vt = render_verified_turn(
                        tok, encoder_cls, t, resp["reasoning"], resp["content"], resp["tool_calls"], effort, HARD_NUDGE
                    )
                except ValueError as exc:
                    print(f"  [skip bad render] {t['id']} {tag}: {exc}", flush=True)
                    continue

                if tag == "greedy":
                    greedy_ok = True
                    greedy_rt = rt

                # Reject lucky guesses (too-short reasoning on hard math/code or empty visible)
                min_rt = MIN_REASONING_BY_CAT.get(t["category"], 5)
                if rt < min_rt or vt < 2:
                    continue

                cands.append(
                    {
                        "tag": tag,
                        "prompt_ids": p_ids,
                        "response_ids": r_ids,
                        "reasoning_tokens": rt,
                        "visible_tokens": vt,
                        "total_len": len(p_ids) + len(r_ids),
                    }
                )

            if not cands:
                if args.skip_file:
                    with args.skip_file.open("a", encoding="utf-8") as sf:
                        sf.write(t["id"] + "\n")
                print(
                    f"[{idx}/{len(todo)}] {t['id']} ({t['category']}) UNSOLVED [elapsed={time.time()-t0:.0f}s]",
                    flush=True,
                )
                continue

            solved_any += 1
            # Rank strictly by reasoning_tokens (tie-break by total_len)
            cands.sort(key=lambda c: (c["reasoning_tokens"], c["total_len"]))
            best = cands[0]
            longest = cands[-1]
            # Require meaningful reasoning-length gap for SimPO-lite pair (same verified-correct quality!)
            has_pair = (
                len(cands) >= 2
                and longest["reasoning_tokens"] >= max(best["reasoning_tokens"] + 60, int(1.30 * best["reasoning_tokens"]))
                and longest["response_ids"] != best["response_ids"]
            )
            if greedy_ok and greedy_rt is not None:
                greedy_pass += 1
                sum_greedy_rt += greedy_rt
                sum_best_rt += best["reasoning_tokens"]
            if has_pair:
                with_pairs += 1

            rec = {
                "id": t["id"],
                "task_id": t["id"],
                "domain": "hard",
                "category": t["category"],
                "stratum": t["stratum"],
                "effort": effort,
                "source_tag": best["tag"],
                "n_valid_cands": len(cands),
                "prompt_ids": best["prompt_ids"],
                "response_ids": best["response_ids"],
                "reasoning_tokens": best["reasoning_tokens"],
                "visible_tokens": best["visible_tokens"],
                "total_len": best["total_len"],
                "lose_response_ids": longest["response_ids"] if has_pair else None,
                "lose_reasoning_tokens": longest["reasoning_tokens"] if has_pair else None,
                "lose_tag": longest["tag"] if has_pair else None,
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()

            p_str = f" pair(rt {best['reasoning_tokens']} vs {longest['reasoning_tokens']})" if has_pair else ""
            print(
                f"[{idx}/{len(todo)}] {t['id']} ({t['category']}) cands={len(cands)} "
                f"best={best['tag']}(rt={best['reasoning_tokens']},vt={best['visible_tokens']}){p_str} "
                f"[elapsed={time.time()-t0:.0f}s]",
                flush=True,
            )

    cut = (1.0 - sum_best_rt / max(1, sum_greedy_rt)) * 100.0
    print(
        f"\nDONE (hard): {len(todo)} tasks | solved={solved_any} | greedy_pass={greedy_pass} | "
        f"pairs={with_pairs} | oracle_rt_cut={cut:.1f}% ({sum_greedy_rt} -> {sum_best_rt})",
        flush=True,
    )
    return 0


def run_replay_mode(args, tok, encoder_cls) -> int:
    """Collect verified compact general replay traces (JSON, tool_call, code, longctx) from make_train_tasks.py."""
    data = json.loads(args.suite_file.read_text(encoding="utf-8"))
    tasks = data["tasks"]
    if args.limit > 0:
        tasks = tasks[: args.limit]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done_ids = set()
    if args.resume and args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["id"])
    elif args.out.exists():
        raise SystemExit(f"Refusing to overwrite {args.out} without --resume")
    if args.skip_file and args.skip_file.exists():
        for line in args.skip_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(line.strip())

    todo = [t for t in tasks if t["id"] not in done_ids]
    headers = {"X-oMLX-Cache-Store": "off"}
    mode = "a" if (args.resume and args.out.exists()) else "w"
    kept = 0
    t0 = time.time()

    with args.out.open(mode, encoding="utf-8") as fh:
        for idx, t in enumerate(todo, 1):
            # Single clean on-policy greedy rollout (already using shorter_think_lora!) + fallback nudged if fail
            for tag, use_nudge, temp in (("greedy", False, 0.0), ("nudge_greedy", True, 0.0)):
                msgs = apply_nudge(t["messages"], C.NUDGE) if use_nudge else list(t["messages"])
                payload: dict = {
                    "model": args.model_id,
                    "messages": msgs,
                    "max_tokens": 1024,
                    "temperature": temp,
                    "reasoning_effort": "low",
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
                if t.get("tools"):
                    payload["tools"] = t["tools"]
                resp = R.stream_chat(args.url, payload, headers=headers, timeout=180.0)
                if resp["error"]:
                    continue
                ok, _reason = B.grade_task(t, resp["content"], resp["tool_calls"], resp["finish_reason"] or "unknown")
                if not ok:
                    continue
                try:
                    p_ids, r_ids, rt, vt = render_verified_turn(
                        tok, encoder_cls, t, resp["reasoning"], resp["content"], resp["tool_calls"], "low", C.NUDGE
                    )
                except ValueError:
                    continue
                rec = {
                    "id": t["id"],
                    "task_id": t["id"],
                    "domain": "replay",
                    "category": t["category"],
                    "source_tag": tag,
                    "prompt_ids": p_ids,
                    "response_ids": r_ids,
                    "reasoning_tokens": rt,
                    "visible_tokens": vt,
                    "total_len": len(p_ids) + len(r_ids),
                    "lose_response_ids": None,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                kept += 1
                if idx % 10 == 0 or idx == len(todo):
                    print(
                        f"[{idx}/{len(todo)}] replay kept={kept} last={t['id']}({t['category']},rt={rt}) "
                        f"[elapsed={time.time()-t0:.0f}s]",
                        flush=True,
                    )
                break
    print(f"\nDONE (replay): kept={kept}/{len(todo)}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("hard", "replay"), default="hard")
    ap.add_argument("--url", required=True)
    ap.add_argument("--model-id", default="qwen4-35b-a3b-turbo")
    ap.add_argument("--model-dir", type=Path, default=C.DEFAULT_MODEL_DIR)
    ap.add_argument("--suite-file", type=Path, default=REPO / "evals/dev_hard_200.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--num-rollouts", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--skip-file", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    tok, encoder_cls = load_encoding(args.model_dir)
    if args.mode == "hard":
        return run_hard_mode(args, tok, encoder_cls)
    return run_replay_mode(args, tok, encoder_cls)


if __name__ == "__main__":
    raise SystemExit(main())
