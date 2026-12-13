import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_greedy_holdout as rg  # noqa: E402


def sse(*events):
    lines = []
    for e in events:
        lines.append(b"data: " + json.dumps(e).encode() + b"\n")
        lines.append(b"\n")
    lines.append(b"data: [DONE]\n")
    return lines


def chunk(content=None, reasoning=None, finish=None):
    delta = {}
    if content is not None:
        delta["content"] = content
    if reasoning is not None:
        delta["reasoning_content"] = reasoning
    return {"choices": [{"delta": delta, "finish_reason": finish}]}


def usage(cached=0):
    return {
        "choices": [],
        "usage": {
            "prompt_tokens": 100, "completion_tokens": 20,
            "prompt_tokens_details": {"cached_tokens": cached},
            "completion_tokens_details": {"reasoning_tokens": 5},
            "prompt_tokens_per_second": 500.0, "generation_tokens_per_second": 50.0,
        },
    }


TASK = {"id": "t1", "expected": {"answer": 42}}


class PayloadTests(unittest.TestCase):
    def test_greedy_has_no_sampling_keys(self):
        b = rg.build_payload("m", [{"role": "user", "content": "x"}], 64, 0.0, "low")
        self.assertEqual(b["temperature"], 0.0)
        for k in ("top_p", "top_k", "seed", "min_p"):
            self.assertNotIn(k, b)
        self.assertTrue(b["stream"])
        self.assertEqual(b["stream_options"], {"include_usage": True})
        self.assertEqual(b["max_tokens"], 64)
        self.assertEqual(b["reasoning_effort"], "low")

    def test_sampling_has_keys(self):
        b = rg.build_payload("m", [], 64, 1.0, "high")
        self.assertEqual(b["temperature"], 1.0)
        self.assertEqual((b["top_p"], b["top_k"], b["min_p"], b["seed"]), (0.95, 20, 0.0, 318))

    def test_negative_temperature_is_greedy(self):
        b = rg.build_payload("m", [], 1, -1.0, "low")
        self.assertEqual(b["temperature"], 0.0)
        self.assertNotIn("seed", b)


class ParseTests(unittest.TestCase):
    def test_pass_with_reasoning(self):
        lines = sse(chunk(reasoning="thinking"), chunk(content='{"answer": 42}'),
                    chunk(finish="stop"), usage())
        r = rg.parse_stream(lines, TASK)
        self.assertTrue(r["behavior"])
        self.assertTrue(r["transport"])
        self.assertEqual(r["stop_type"], "eos")
        self.assertEqual(r["reasoning_text"], "thinking")
        self.assertEqual(r["visible_text"], '{"answer": 42}')
        self.assertEqual(r["n_prompt"], 100)
        self.assertEqual(r["cache_n"], 0)
        self.assertEqual(r["reasoning_tokens"], 5)
        self.assertEqual(r["decode_tok_s"], 50.0)

    def test_wrong_answer(self):
        r = rg.parse_stream(sse(chunk(content='{"answer": 1}'), chunk(finish="stop"), usage()), TASK)
        self.assertFalse(r["behavior"])
        self.assertIsNotNone(r["error_reason"])

    def test_length_stop_fails(self):
        r = rg.parse_stream(sse(chunk(content='{"answer"'), chunk(finish="length"), usage()), TASK)
        self.assertFalse(r["behavior"])
        self.assertEqual(r["stop_type"], "limit")
        self.assertTrue(r["error_reason"].startswith("non_eos_stop"))

    def test_inline_think_fallback(self):
        r = rg.parse_stream(
            sse(chunk(content="<think>hm</think>"), chunk(content='{"answer": 42}'),
                chunk(finish="stop"), usage()), TASK)
        self.assertTrue(r["behavior"])
        self.assertEqual(r["reasoning_text"], "hm")

    def test_warm_cached(self):
        r = rg.parse_stream(sse(chunk(content="{}"), chunk(finish="stop"), usage(cached=64)), None)
        self.assertEqual(r["cache_n"], 64)
        self.assertIsNone(r["behavior"])

    def test_server_error(self):
        with self.assertRaises(ValueError):
            rg.parse_stream(sse({"error": "boom"}), TASK)


def write_jsonl(path, cases):
    rows = [{"event": "start"}]
    for phase, tid, beh, tr, reason, text in cases:
        rows.append({"event": "case", "phase": phase, "id": tid, "behavior": beh,
                     "transport": tr, "reason": reason, "visible_text": text})
    rows.append({"event": "summary"})
    Path(path).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


class CompareTests(unittest.TestCase):
    def test_compare(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a.jsonl", Path(d) / "b.jsonl"
            write_jsonl(a, [("cold", "c1", True, True, None, "X"),
                            ("cold", "c2", True, True, None, "same"),
                            ("warm", "w1", True, False, "extra_keys", "W")])
            write_jsonl(b, [("cold", "c1", False, False, "json_decode_error", "Y"),
                            ("cold", "c2", True, True, None, "same"),
                            ("warm", "w1", True, False, "extra_keys", "W")])
            lines = []
            stats = rg.compare_files(a, b, out=lines.append)
            text = "\n".join(lines)
            self.assertEqual(stats, {"disagreements": 1, "identical": 2, "compared": 3})
            self.assertIn("cold: A behavior 2/2", text)
            self.assertIn("B behavior 1/2", text)
            self.assertIn("[cold] c1", text)
            self.assertIn("json_decode_error", text)
            self.assertIn("[cold] c2: IDENTICAL", text)
            self.assertIn("[cold] c1: DIFFERENT", text)

    def test_missing_task_is_disagreement(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a.jsonl", Path(d) / "b.jsonl"
            write_jsonl(a, [("cold", "c1", True, True, None, "X")])
            write_jsonl(b, [])
            stats = rg.compare_files(a, b, out=lambda s: None)
            self.assertEqual(stats["disagreements"], 1)

    def test_main_compare(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a.jsonl", Path(d) / "b.jsonl"
            write_jsonl(a, [("cold", "c1", True, True, None, "X")])
            write_jsonl(b, [("cold", "c1", True, True, None, "X")])
            self.assertEqual(rg.main(["--compare", str(a), str(b)]), 0)


class CliTests(unittest.TestCase):
    def test_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out.jsonl"
            out.write_text("existing")
            with self.assertRaises(SystemExit) as cm:
                rg.main(["--backend", "omlx", "--out", str(out)])
            self.assertIn("refusing to overwrite", str(cm.exception))
            self.assertEqual(out.read_text(), "existing")

    def test_requires_backend_and_out(self):
        with self.assertRaises(SystemExit):
            rg.main([])

    def test_omlx_command(self):
        cmd = rg.omlx_command(Path("/tmp/x"), 1234)
        self.assertEqual(cmd[:2], ["/opt/homebrew/bin/omlx", "serve"])
        self.assertIn("--headless", cmd)
        self.assertEqual(cmd[cmd.index("--port") + 1], "1234")

    def test_summarize(self):
        rows = [{"phase": "cold", "behavior": True, "transport": True, "prefill_tok_s": 1.0, "decode_tok_s": 10.0},
                {"phase": "cold", "behavior": False, "transport": False, "prefill_tok_s": 3.0, "decode_tok_s": None}]
        s = rg.summarize_cases(rows)
        self.assertEqual(s["cold"]["behavior"], 1)
        self.assertEqual(s["cold"]["median_prefill_tok_s"], 2.0)
        self.assertEqual(s["cold"]["median_decode_tok_s"], 10.0)


if __name__ == "__main__":
    unittest.main()
