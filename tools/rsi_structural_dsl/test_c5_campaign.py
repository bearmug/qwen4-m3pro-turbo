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


if __name__ == "__main__":
    unittest.main()
