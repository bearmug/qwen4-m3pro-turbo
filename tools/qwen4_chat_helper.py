#!/usr/bin/env python3
"""Persistent stdio Qwen4 chat encoder using tiktoken + encoding_qwen4 (no transformers startup overhead)."""

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import tiktoken
from tiktoken.load import load_tiktoken_bpe

NUM_RESERVED_SPECIAL_TOKENS = 276
PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


class _FastTok:
    def __init__(self, enc: tiktoken.Encoding):
        self._enc = enc

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if allow_special:
            return self._enc.encode(text, allowed_special="all")
        return self._enc.encode(text, disallowed_special=())


def load_encoding(model_dir: Path):
    vocab_file = model_dir / "tiktoken.model"
    cfg_file = model_dir / "tokenizer_config.json"
    enc_py = model_dir / "encoding_qwen4.py"
    if not vocab_file.is_file():
        raise FileNotFoundError(f"missing {vocab_file}")
    if not cfg_file.is_file():
        raise FileNotFoundError(f"missing {cfg_file}")
    if not enc_py.is_file():
        raise FileNotFoundError(f"missing {enc_py}")

    with open(cfg_file, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    known_specials: dict[int, str] = {}
    for tok_id_str, info in (cfg.get("added_tokens_decoder") or {}).items():
        content = info["content"] if isinstance(info, dict) else str(info)
        known_specials[int(tok_id_str)] = content

    mergeable_ranks = load_tiktoken_bpe(str(vocab_file))
    first_special = len(mergeable_ranks)
    final_vocab_size = first_special + NUM_RESERVED_SPECIAL_TOKENS
    special_tokens = {
        known_specials.get(tid, f"<|reserved_token_{tid}|>"): tid
        for tid in range(first_special, final_vocab_size)
    }
    enc = tiktoken.Encoding(
        name=vocab_file.name,
        pat_str=PAT_STR,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_tokens,
    )
    if enc.n_vocab != 248320:
        raise ValueError(f"unexpected vocab size {enc.n_vocab} != 248320")

    spec = importlib.util.spec_from_file_location("encoding_qwen4", str(enc_py))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load module spec from {enc_py}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4"] = mod
    spec.loader.exec_module(mod)
    return _FastTok(enc), mod.Qwen4ChatEncoder


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()

    try:
        fast_tok, encoder_cls = load_encoding(Path(args.model))
    except Exception as exc:
        sys.stdout.write(json.dumps({"ready": False, "error": str(exc)}) + "\n")
        sys.stdout.flush()
        return 1

    sys.stdout.write(json.dumps({"ready": True}) + "\n")
    sys.stdout.flush()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            op = req.get("op", "encode_chat")
            if op != "encode_chat":
                raise ValueError(f"unsupported op: {op}")
            messages = req.get("messages")
            if not isinstance(messages, list):
                raise ValueError("messages must be a list")
            reasoning_effort = req.get("reasoning_effort", None)
            enable_thinking = req.get("enable_thinking", None)
            tools = req.get("tools", None)
            _alias = {"none": "off", "minimal": "low", "medium": "low", "max": "xhigh"}
            if isinstance(reasoning_effort, str):
                reasoning_effort = _alias.get(reasoning_effort, reasoning_effort)
            if enable_thinking is False:
                reasoning_effort = "off"
            elif enable_thinking is True and reasoning_effort == "off":
                enable_thinking = None

            segments = encoder_cls(fast_tok).encode(
                list(messages),
                tools=tools,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
            )
            ids: list[int] = []
            prefix_boundary_len = 0
            seen_non_sys = False
            for seg in segments:
                if seg.text:
                    ids.extend(fast_tok.tokenize_segment(seg.text, allow_special=seg.allow_special))
                if not seen_non_sys:
                    if seg.tag.startswith(("sys/", "tools/")):
                        prefix_boundary_len = len(ids)
                    else:
                        seen_non_sys = True

            starts_in_think = bool(len(ids) >= 1 and ids[-1] == 248068)
            resp = {
                "ok": True,
                "ids": ids,
                "prefix_boundary_len": prefix_boundary_len,
                "starts_in_think": starts_in_think,
            }
        except Exception as exc:
            resp = {"ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
