"""Offline unit tests: python3 -m unittest discover -s tools/prefill_compress."""
import io
import json
import time
import unittest
from types import SimpleNamespace

if __package__:
    from . import bench_real_repo_16k_32k as bench
    from .dep_compressor import Document, compress, normalize_answer, render_chunks, split_documents
else:
    import bench_real_repo_16k_32k as bench
    from dep_compressor import Document, compress, normalize_answer, render_chunks, split_documents


def paths(chunks):
    return [chunk.path for chunk in chunks]


class CompressorTest(unittest.TestCase):
    def test_normalizer_frozen(self):
        self.assertEqual(normalize_answer("**96**"), "96")
        self.assertEqual(normalize_answer("`kMaxSeq`"), "kMaxSeq")
        self.assertEqual(normalize_answer("<think>not 96\n</THINK>\n```text\n**+096.0**\n```!"), "96")
        self.assertEqual(normalize_answer("1e-6."), "0.000001")
        self.assertEqual(normalize_answer("1,024"), "1024")
        self.assertEqual(normalize_answer("`Cfg :: kHidden`!"), "Cfg::kHidden")
        self.assertNotEqual(normalize_answer("kmaxseq"), normalize_answer("kMaxSeq"))
        self.assertNotEqual(normalize_answer("The answer is **96**."), "96")

    def test_chunks_are_ordered_and_lossless(self):
        body = "# a paragraph\n\n" * 180 + "X" * 1400 + "\nend"
        chunks = split_documents([Document("test.txt", body, 11), Document("test.txt", "last\n", 500)])
        self.assertEqual("".join(c.text for c in chunks), body + "last\n")
        self.assertEqual([c.index for c in chunks], list(range(len(chunks))))
        self.assertEqual(chunks[0].start_line, 11)
        self.assertEqual(chunks[-1].start_line, 500)
        self.assertIn("test.txt#0 L11-", render_chunks(chunks))
        self.assertTrue(all(0 < len(c.text) <= 1200 for c in chunks))

    def test_python_two_hops_with_aliased_imports(self):
        # Neither the relay definition nor the limit declaration mentions launch_job.
        docs = [Document("pkg/policy.py", "class Policy:\n    UPPER_LIMIT = 48\n"),
                Document("pkg/entry.py", "from .relay import helper as relay\n\ndef launch_job():\n    return relay()\n"),
                Document("pkg/relay.py", "import pkg.policy as policy\n\ndef helper():\n    return policy.Policy.UPPER_LIMIT\n"),
                Document("notes.txt", "launch_job summary: historical error."),
                Document("old.log", "launch_job launch_job timed out in queue")]
        expected = ["pkg/policy.py", "pkg/entry.py", "pkg/relay.py"]
        self.assertEqual(paths(compress(docs, "`launch_job`", max_chunks=3)), expected)
        self.assertNotEqual(paths(compress(docs, "`launch_job`", mode="bm25", max_chunks=3)), expected)
        self.assertEqual(paths(compress(docs, "launch_job", target_ratio=0.6)), expected)

    def test_metal_binding_then_shared_header(self):
        docs = [Document("shaders/layout.h", "#define LANES 32\nstruct Vec { int x[LANES]; };\n"),
                Document("host.mm", 'auto init_gpu() {\n  pso_vec = ctx.pipeline("vec.metal", "vec_kernel", err);\n}\n'),
                Document("shaders/vec.metal", '#include "layout.h"\nkernel void vec_kernel(device Vec* out) { out->x[0] = LANES; }\n'),
                Document("logs.txt", "pso_vec startup pso_vec retry"),
                Document("old.txt", "pso_vec record")]
        self.assertEqual(paths(compress(docs, "`pso_vec`", max_chunks=3)),
                         ["shaders/layout.h", "host.mm", "shaders/vec.metal"])

    def test_cpp_member_and_constexpr(self):
        docs = [Document("src/client.cpp", '#include "worker.h"\nint invoke() { return Worker::execute(); }\n'),
                Document("src/worker.h", "struct Worker {\n  static int execute() { return kBatch; }\n};\n"),
                Document("src/limits.h", "inline constexpr int kBatch = 64;\n"),
                Document("old.txt", "invoke earlier benchmark results")]
        self.assertEqual(paths(compress(docs, "`invoke`", max_chunks=3)), paths(docs[:3]))

    def test_prose_log_dependency_and_budget(self):
        docs = [Document("audit.log", "BLUEFIN-41 outcome tag is READY."),
                Document("directory.txt", "ORCHID-1 is mapped to BLUEFIN-41."),
                Document("notes.md", "Current audit outcome for the previous shift is unknown.")]
        self.assertEqual(paths(compress(docs, "ORCHID-1", max_chunks=2)), paths(docs[:2]))
        self.assertEqual(compress(docs, "ORCHID-1", max_chunks=0), ())
        self.assertEqual(compress([], "ORCHID-1"), ())
        for kw in ({"mode": "unknown"}, {"target_ratio": 0}, {"max_chunks": -1}):
            with self.assertRaises(ValueError):
                compress(docs, "ORCHID-1", **kw)


def fake_sse(usage, *, done=True):
    events = [b'data: {"choices":[{"delta":{"role":"assistant"}}]}',
              b'data: {"choices":[{"delta":{"reasoning_content":"thought"}}]}',
              b'data: {"choices":[{"delta":{"content":"**96**"},"finish_reason":"stop"}]}',
              b"data: " + json.dumps({"usage": usage}).encode()]
    if done:
        events.append(b"data: [DONE]")
    return io.BytesIO(b"\r\n\r\n".join(events) + b"\r\n\r\n")


class BenchmarkTest(unittest.TestCase):
    def test_cold_usage_is_strict(self):
        for cached in (None, 1, False, 0.0, "0"):
            with self.subTest(cached=cached), self.assertRaisesRegex(RuntimeError, "cold prefill not verified"):
                bench.read_stream(fake_sse({"prompt_tokens_details": {"cached_tokens": cached}}),
                                  time.perf_counter_ns(), 5)
        usage = {"prompt_tokens_details": {"cached_tokens": 0}, "prefix_cache_source": "none",
                 "prompt_tokens": 16384, "completion_tokens": 2}
        answer, first, actual, finish = bench.read_stream(fake_sse(usage), time.perf_counter_ns(), 5)
        self.assertEqual(normalize_answer(answer), "96")
        self.assertGreater(first, 0)
        self.assertEqual(actual, usage)
        self.assertEqual(finish, "stop")
        with self.assertRaisesRegex(RuntimeError, "missing \\[DONE\\]"):
            bench.read_stream(fake_sse(usage, done=False), time.perf_counter_ns(), 5)
        usage["prefix_cache_source"] = "disk"
        with self.assertRaisesRegex(RuntimeError, "cold prefill not verified"):
            bench.read_stream(fake_sse(usage), time.perf_counter_ns(), 5)

    def test_request_has_nonce_bypass_and_no_labels(self):
        calls = []

        class Opener:
            def open(self, request, timeout):
                calls.append((json.loads(request.data), {k.lower(): v for k, v in request.headers.items()}))
                return fake_sse({"prompt_tokens_details": {"cached_tokens": 0}, "prompt_tokens": 12,
                                 "completion_tokens": 2, "time_to_first_token": 0.012})

        prompt = bench.Input((Document("dummy.txt", "Context here"),), "exact answer?")
        chunks = split_documents(prompt.documents)
        item = bench.Prepared(prompt, render_chunks(chunks), chunks, frozenset(), ({"private label": "nope"},))
        case = SimpleNamespace(gold="96")
        for mode in ("full", "dep_q4"):
            row = bench.request(item, case, mode, "http://example.invalid", "model", Opener(), 5)
            self.assertTrue(row["correct"])
            self.assertEqual(row["server_ttft_ms"], 12)
            self.assertGreaterEqual(row["total_cold_ttft_ms"], row["request_to_first_token_ms"])
            self.assertEqual(calls[-1][1]["x-omlx-cache-store"], "off")
            content = calls[-1][0]["messages"][1]["content"]
            self.assertNotIn("private label", content)
            self.assertNotIn("96", content)
        self.assertNotEqual(calls[0][0]["messages"][0], calls[1][0]["messages"][0])

    def test_verdict_thresholds(self):
        def mode(ms, correct=True, evidence=True):
            return dict(compression_ms=1, server_ttft_ms=ms, total_cold_ttft_ms=ms, prompt_tokens=4,
                        correct=correct, evidence_retained=evidence)

        row = dict(id="query", modes={"full": mode(30), "bm25_q4": mode(8, correct=False), "dep_q4": mode(10)})
        summary = bench.summarize([row], bench.MODES)
        self.assertEqual(summary["dep_q4"]["verdict"], "GO")
        self.assertEqual(summary["bm25_q4"]["regression_ids"], ["query"])
        self.assertEqual(summary["bm25_q4"]["verdict"], "KILL")
        row["modes"]["dep_q4"]["evidence_retained"] = False
        self.assertEqual(bench.summarize([row], bench.MODES)["dep_q4"]["verdict"], "KILL")


if __name__ == "__main__":
    unittest.main()
