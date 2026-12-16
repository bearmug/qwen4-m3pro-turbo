#!/usr/bin/env python3
"""Smoke-test and time non-streaming n=1/4/8 against an already-running Qwen4 server."""

import argparse
import json
import statistics
import time
import urllib.error
import urllib.request


VOCAB_SIZE = 248320
EOS = {248044, 248046}
PROMPT = (
    "Invent a whimsical name for a tiny planet and describe its unusual weather "
    "in a creative story of about 150 words. Start with the name and then the story."
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def request_completion(args, n, seed, max_tokens=None, expected_status=200):
    payload = {
        "messages": [{"role": "user", "content": PROMPT}],
        "n": n,
        "stream": False,
        "enable_thinking": False,
        "temperature": 1.15,
        "top_p": 0.98,
        "top_k": 32,  # Same sampling support for serial and batched requests.
        "seed": seed,
        "max_tokens": args.max_tokens if max_tokens is None else max_tokens,
        "return_token_ids": True,
    }
    if args.model:
        payload["model"] = args.model
    req = urllib.request.Request(
        args.url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "x-omlx-cache-store": "off"},
    )
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as response:
            status, data = response.status, response.read()
    except urllib.error.HTTPError as error:
        status, data = error.code, error.read()
    elapsed = time.perf_counter() - start
    require(status == expected_status, f"n={n}: expected HTTP {expected_status}, got {status}: {data!r}")
    return json.loads(data), elapsed


def valid_ids(ids):
    return isinstance(ids, list) and all(type(t) is int and 0 <= t < VOCAB_SIZE for t in ids)


def check_response(response, n, max_tokens):
    choices, usage = response["choices"], response["usage"]
    require(response["object"] == "chat.completion", "unexpected response object")
    require([choice["index"] for choice in choices] == list(range(n)), f"n={n}: wrong choice indices")
    prompt = response["prompt_token_ids"]
    require(valid_ids(prompt) and prompt, "invalid prompt_token_ids")
    require(usage["prompt_tokens"] == len(prompt), "prompt must be counted once")
    if n > 1:
        require(usage["batched_n"] == n, "wrong batched_n")
        require(usage["generation_tokens_per_second"] > 0, "missing batch throughput")
        ids_by_choice = response["completion_token_ids_per_choice"]
    else:
        require("batched_n" not in usage, "n=1 should use the existing single-stream path")
        ids_by_choice = [response["completion_token_ids"]]
    require(len(ids_by_choice) == n, f"n={n}: wrong number of completion ID lists")

    generated = []
    for choice, ids in zip(choices, ids_by_choice):
        msg = choice["message"]
        finish = choice["finish_reason"]
        require(msg["role"] == "assistant" and isinstance(msg["content"], str), "invalid assistant message")
        require(finish in {"length", "stop"}, f"unexpected finish_reason: {finish}")
        require(valid_ids(ids), "invalid completion token IDs")
        if n == 1 and ids and ids[-1] in EOS:
            ids = ids[:-1]  # The legacy API includes the terminal EOS; batches must not.
            require(finish == "stop", "EOS without stop")
        require(not EOS.intersection(ids), "EOS leaked into completion IDs")
        require(0 < len(ids) <= max_tokens, "bad completion length")
        require(finish != "length" or len(ids) == max_tokens, "premature length finish")
        generated.append(tuple(ids))
    require(len(set(generated)) == n, f"n={n}: expected distinct sampled completions")
    count = sum(map(len, generated))
    require(usage["completion_tokens"] == count, "completion token count mismatch")
    require(usage["total_tokens"] == len(prompt) + count, "total token count mismatch")
    return prompt, count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--min-speedup", type=float, default=1.0, help="fail unless batch speedup exceeds this ratio")
    args = parser.parse_args()
    if args.max_tokens < 1 or args.repeats < 1 or args.timeout <= 0 or args.min_speedup < 0:
        parser.error("max-tokens, repeats and timeout must be positive; min-speedup must be nonnegative")

    request_completion(args, 9, args.seed, expected_status=400)
    over_limit, _ = request_completion(args, 2, args.seed, max_tokens=8192, expected_status=400)
    require("batch max_seq" in json.dumps(over_limit), "missing batch capacity error")
    warm_single, _ = request_completion(args, 1, args.seed)
    prompt, _ = check_response(warm_single, 1, args.max_tokens)
    # Trigger one-time slot allocation outside the steady-state timing; validate the first opt-in too.
    warm_batch, cold_time = request_completion(args, 8, args.seed)
    warm_prompt, _ = check_response(warm_batch, 8, args.max_tokens)
    require(warm_prompt == prompt, "prompt token IDs changed on batch path")
    print(f"First n=8 request (including initialization): {cold_time:.3f}s", flush=True)

    failures = []
    for n in (4, 8):
        serial_times, batch_times = [], []
        for trial in range(args.repeats):
            seed = args.seed + trial * n
            serial_s = serial_tokens = 0
            for lane in range(n):
                single, elapsed = request_completion(args, 1, seed + lane)
                single_prompt, count = check_response(single, 1, args.max_tokens)
                require(single_prompt == prompt, "prompt token IDs changed on serial path")
                serial_s += elapsed
                serial_tokens += count
            batch, batch_s = request_completion(args, n, seed)
            batch_prompt, batch_tokens = check_response(batch, n, args.max_tokens)
            require(batch_prompt == prompt, "prompt token IDs changed on batch path")
            serial_times.append(serial_s)
            batch_times.append(batch_s)
            print(f"n={n} trial={trial + 1}: serial={serial_s:.3f}s ({serial_tokens} tokens), "
                  f"batch={batch_s:.3f}s ({batch_tokens} tokens)", flush=True)
        speedup = statistics.median(serial_times) / statistics.median(batch_times)
        print(f"n={n}: {speedup:.2f}x wall-clock speedup vs serial n=1", flush=True)
        if speedup <= args.min_speedup:
            failures.append(f"n={n}: {speedup:.2f}x <= {args.min_speedup:.2f}x")
    require(not failures, "; ".join(failures))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise SystemExit(f"Batch smoke check failed: {exc}") from exc
