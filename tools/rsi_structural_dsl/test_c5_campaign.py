"""Unit tests for Campaign #5 turnkey harness (run_c5_campaign.py)."""
from __future__ import annotations

import http.server
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_c5_campaign as C5


class TestC5StatsAndHelpers(unittest.TestCase):
    def test_exact_mcnemar_and_clopper_pearson(self) -> None:
        self.assertLess(C5.exact_mcnemar_p(6, 0), 0.035)
        self.assertEqual(C5.exact_mcnemar_p(0, 0), 1.0)
        self.assertEqual(C5.exact_mcnemar_p(1, 0), 1.0)
        self.assertAlmostEqual(C5.clopper_pearson_upper(0, 10, 0.05), 0.258866, places=4)
        self.assertLess(C5.clopper_pearson_upper(0, 59, 0.05), 0.05)
        self.assertGreater(C5.clopper_pearson_upper(1, 10, 0.05), 0.35)

    def test_paired_wilcoxon(self) -> None:
        res = C5.paired_wilcoxon_summary([1000, 900, 800, 700, 600, 500], [500, 450, 400, 350, 300, 250])
        self.assertAlmostEqual(res["pct_change_mean"], -50.0, places=4)
        self.assertLess(res["p_approx"], 0.05)

    def test_ast_and_code_extraction(self) -> None:
        h1 = C5.normalized_ast_hash("a = 1\n# hi\nb = a + 2\n")
        h2 = C5.normalized_ast_hash("a=1\nb=a+2")
        self.assertIsNotNone(h1)
        self.assertEqual(h1, h2)
        self.assertIsNone(C5.normalized_ast_hash("def oops(:"))
        code = C5.extract_py_block("<think>```python\nbad()\n```</think>\n```python\nprint(1)\n```")
        self.assertEqual(code, "print(1)")

    def test_manifest_disjointness(self) -> None:
        m = json.loads(C5.MANIFEST_DEFAULT.read_text(encoding="utf-8"))
        all_ids = sum(m["splits"].values(), [])
        self.assertEqual(len(all_ids), len(set(all_ids)))
        self.assertEqual(m["counts"]["c5a_pilot_hard_8"], 8)
        self.assertEqual(m["counts"]["c5d_lcb_hard_16"], 16)
        self.assertEqual(m["counts"]["c5b_confirm_hard_8"], 8)

    def test_mode_5c_against_mock_sse_server(self) -> None:
        class MockHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(n)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for tok in ("def ", "solve(): ", "pass"):
                    chunk = {"choices": [{"delta": {"content": tok}}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                done_ev = {"choices": [], "usage": {"completion_tokens": 12}}
                self.wfile.write(f"data: {json.dumps(done_ev)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                args = type("A", (), {
                    "url": f"http://127.0.0.1:{port}",
                    "model_id": "mock-qwen4",
                    "batch_widths": "1,2,4",
                    "c5c_max_tokens": 32,
                    "ignore_swap_abort": True,
                })()
                res = C5.run_mode_5c(args, Path(td))
                self.assertEqual(len(res["results"]), 3)
                self.assertEqual(res["results"][0]["B"], 1)
                self.assertEqual(res["results"][2]["B"], 4)
                self.assertEqual(res["results"][2]["total_tokens"], 48)
                self.assertTrue((Path(td) / "c5c_batching_summary.json").exists())
        finally:
            srv.shutdown()
            srv.server_close()

    def test_eval_lcb_public_and_hidden_materialize(self) -> None:
        class MockLCBTask:
            task_id = "mock_lcb_1"

            def materialize(self, ws: Path) -> None:
                ws.mkdir(parents=True, exist_ok=True)
                (ws / "public_cases.json").write_text('[{"input": "2", "output": "4"}]', encoding="utf-8")

            def check_public(self, ws: Path):
                assert (ws / "public_cases.json").exists()
                code = (ws / "solution.py").read_text(encoding="utf-8")
                return ("x * 2" in code), "ok" if "x * 2" in code else "wrong"

            def check_hidden(self, ws: Path):
                pub_ok, _ = self.check_public(ws)
                code = (ws / "solution.py").read_text(encoding="utf-8")
                hid_ok = pub_ok and ("x * 2" in code) and ("hardcoded" not in code)
                return pub_ok, hid_ok, "graded"

        t = MockLCBTask()
        ok, _ = C5.eval_lcb_public_only(t, "def f(x): return x * 2")
        self.assertTrue(ok)
        bad_ok, _ = C5.eval_lcb_public_only(t, "def f(x): return x + 1")
        self.assertFalse(bad_ok)
        pub_ok, hid_ok = C5.eval_lcb_hidden_grade(t, "def f(x): return x * 2 # hardcoded")
        self.assertTrue(pub_ok)
        self.assertFalse(hid_ok)
        pub_ok2, hid_ok2 = C5.eval_lcb_hidden_grade(t, "def f(x): return x * 2")
        self.assertTrue(pub_ok2)
        self.assertTrue(hid_ok2)

    def test_m3pro_ladder_manifest_disjointness(self) -> None:
        m = json.loads(C5.LADDER_MANIFEST_DEFAULT.read_text(encoding="utf-8"))
        all_ids = sum(m["splits"].values(), [])
        self.assertEqual(len(all_ids), len(set(all_ids)))
        self.assertEqual(m["counts"]["c5_m3pro_medium_8"], 8)
        self.assertEqual(m["counts"]["c5_m3pro_hard_8"], 8)
        self.assertEqual(m["counts"]["c5_m3pro_confirm_hard_8_sealed"], 8)

    def test_functional_fuzzer_schema_and_3705_regression(self) -> None:
        import functional_fuzzer as FF

        starter_3705 = "class Solution:\n    def largestInteger(self, nums: List[int], k: int) -> int:\n"
        pub_3705 = [
            {"input": "[3, 9, 2, 1, 7]\n3", "output": "7"},
            {"input": "[3, 9, 7, 2, 1, 7]\n4", "output": "3"},
        ]
        schema, probes = FF.generate_boundary_functional_probes(starter_3705, pub_3705, max_probes=16)
        self.assertIsNotNone(schema)
        assert schema is not None
        self.assertEqual(schema.fn_name, "largestInteger")
        self.assertGreaterEqual(len(probes), 10)
        self.assertTrue(all(FF.validate_args_against_schema(p, schema) for p in probes))
        # Strict bool vs int check
        self.assertFalse(FF.validate_args_against_schema([[1, 2], True], schema))
        self.assertFalse(FF.validate_args_against_schema(["bad", 1], schema))

        # Retrospective regression: catch FP bug that passes both public cases but fails k==len(nums) / k==1
        def ref_3705(nums, k):
            from collections import Counter
            c = Counter()
            for i in range(len(nums) - k + 1):
                for v in set(nums[i : i + k]):
                    c[v] += 1
            best = [v for v, cnt in c.items() if cnt == 1]
            return max(best) if best else -1

        def fp_bug_endpoints(nums, k):
            from collections import Counter
            c = Counter(nums)
            ans = -1
            for x in (nums[0], nums[-1]):
                if c[x] == 1:
                    ans = max(ans, x)
            return ans

        self.assertEqual(fp_bug_endpoints([3, 9, 2, 1, 7], 3), 7)
        self.assertEqual(fp_bug_endpoints([3, 9, 7, 2, 1, 7], 4), 3)
        caught = [p for p in probes if fp_bug_endpoints(*p) != ref_3705(*p)]
        self.assertGreaterEqual(len(caught), 1)

    def test_m3pro_http_gate_and_mock_streaming(self) -> None:
        import m3pro_http_runner as M3

        # Verify unified Astra + Grok advance_to_8k gate
        s2 = {"S_first_pub_passK": 0, "hit_cap_rate": 1.0, "exec_complete_rate": 1.0, "swap_aborted": False}
        s4_gain = {"S_first_pub_passK": 1, "hit_cap_rate": 0.5, "exec_complete_rate": 1.0, "swap_aborted": False}
        s4_cap = {"S_first_pub_passK": 0, "hit_cap_rate": 0.875, "exec_complete_rate": 0.875, "swap_aborted": False}
        s4_stop = {"S_first_pub_passK": 0, "hit_cap_rate": 0.25, "exec_complete_rate": 1.0, "swap_aborted": False}
        self.assertTrue(M3.decide_advance_to_8k(s2, s4_gain)[0])
        self.assertTrue(M3.decide_advance_to_8k(s2, s4_cap)[0])
        self.assertFalse(M3.decide_advance_to_8k(s2, s4_stop)[0])

        # Verify SSE reasoning_content + content parser against mock server
        class ReasoningHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for ev in (
                    {"choices": [{"delta": {"reasoning_content": "step 1"}}]},
                    {"choices": [{"delta": {"content": "```python\nprint(42)\n```"}, "finish_reason": "stop"}]},
                    {"choices": [], "usage": {"completion_tokens": 15, "completion_tokens_details": {"reasoning_tokens": 4}}},
                ):
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), ReasoningHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            res = M3.stream_chat_completion(f"http://127.0.0.1:{port}", "mock-qwen4", "hi")
            self.assertEqual(res["reasoning_tokens"], 4)
            self.assertEqual(res["n_gen"], 15)
            self.assertEqual(res["finish_reason"], "stop")
            self.assertEqual(C5.extract_py_block(res["text"]), "print(42)")
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
