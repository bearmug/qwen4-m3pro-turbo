import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import unittest
from unittest.mock import patch

from tools.exec_certified import v4_hard_solver as solver


class PublicTask(dict):
    """Explode on hidden-field reads, including bulk copies/iteration."""

    def __getitem__(self, key):
        if key == "eval":
            raise AssertionError("hidden eval read")
        return super().__getitem__(key)

    def get(self, key, default=None):
        return self[key] if key in self else default

    def __contains__(self, key):
        if key == "eval":
            raise AssertionError("hidden eval probed")
        return super().__contains__(key)

    def _no_bulk(self, *args, **kwargs):
        raise AssertionError("bulk access to raw task")

    __iter__ = keys = items = values = copy = _no_bulk


def task(category, prompt, max_tokens=None):
    fixture = PublicTask(id="fixture", category=category, eval="SECRET_REFERENCE",
                         messages=[{"role": "user", "content": prompt}])
    if max_tokens is not None:
        fixture["max_tokens"] = max_tokens
    return fixture


def reply(text, finish="stop"):
    return {"choices": [{"message": {"content": text}, "finish_reason": finish}],
            "usage": {"completion_tokens": 9, "completion_tokens_details": {"reasoning_tokens": 4}}}


HE = '''Complete the function:
```python
def inc(x):
    """Return the successor.
    >>> inc(4)
    5
    >>> round(inc(
    ...     2.25), 1)
    3.2
    inc(-1) == 0
    """
```
'''
LCB = '''Read stdin and print twice the input.
Input
An integer X.
Output
The answer.
### Sample Input 1
```text
3
```
### Sample Output 1
```
6
```
Explanation: six.
Sample Input 2

5

Sample Output 2

10

Twice five is ten.
'''
METHOD = '''Example 1:
Input: nums = [1, 2, 4], enabled = true
Output: 7
Explanation: sum the list.
Starter code:
```python
class Solution:
    def total(self, nums: List[int], enabled: bool) -> int:
```
'''


class HardSolverTests(unittest.TestCase):
    def solve_http(self, category, prompt, responses, *, max_tokens=None, **kwargs):
        requests = []
        pending = iter(responses)

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                response = next(pending, None)
                if response is None:
                    self.send_error(500, "unexpected attempt")
                    return
                data = json.dumps(response).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
            worker.start()
            try:
                row = solver.solve_task(task(category, prompt, max_tokens),
                                        url=f"http://127.0.0.1:{server.server_port}", **kwargs)
            finally:
                server.shutdown()
                worker.join()
        for path, body in requests:
            self.assertEqual(path, "/v1/chat/completions")
            self.assertEqual(body["max_tokens"], 4096 if max_tokens is None else max_tokens)
            self.assertEqual(body["think_budget_reserve"], 1024)
            self.assertIn(body["reasoning_effort"], {"medium", "high"})
            self.assertNotIn("SECRET_REFERENCE", json.dumps(body))
        self.assertNotIn("SECRET_REFERENCE", json.dumps(row))
        self.assertIs(row["exec_certified"], True)
        self.assertEqual(row["attempts"], len(requests))
        self.assertGreaterEqual(row["wall_s"], 0)
        return row, [body for _, body in requests]

    def test_extract_humaneval_examples(self):
        self.assertEqual(solver.extract_he_examples(HE), [
            solver.Example("expr", "inc(4)", 5),
            solver.Example("expr", "round(inc(\n    2.25), 1)", 3.2),
            solver.Example("expr", "inc(-1)", 0),
        ])
        self.assertEqual(solver.extract_he_examples("assert inc(10) == 11"),
                         [solver.Example("expr", "inc(10)", 11)])

    def test_extract_lcb_samples(self):
        self.assertEqual(solver.extract_lcb_examples(LCB), [
            solver.Example("stdin", "3\n", "6"), solver.Example("stdin", "5\n", "10"),
        ])
        self.assertEqual(solver.extract_lcb_examples(METHOD), [
            solver.Example("method", ("total", [], {"nums": [1, 2, 4], "enabled": True}), 7),
        ])
        self.assertEqual(solver.extract_lcb_examples("Example 1\nInput\n2\nOutput\n4\n"),
                         [solver.Example("stdin", "2\n", "4")])

    def test_lcb_repair_feedback_and_stdin_isolation(self):
        row, reqs = self.solve_http("livecodebench", LCB, [
            reply("```python\nprint(int(input()) + 1)\n```"),
            reply("```python\nimport sys\nprint(2 * int(sys.stdin.buffer.readline()))\n```"),
        ])
        self.assertTrue(row["pass"], row)
        self.assertTrue(row["repair_used"])
        self.assertEqual(row["reason"], "public_examples_passed")
        self.assertEqual(row["public_examples"], 2)
        self.assertEqual(row["completion_tokens"], 18)
        self.assertEqual(row["reasoning_tokens"], 8)
        self.assertEqual([r["reasoning_effort"] for r in reqs], ["medium", "high"])
        self.assertEqual([r["temperature"] for r in reqs], [0.0, 0.0])
        self.assertEqual(reqs[0]["messages"][0]["content"], "Return the complete solution in one Python code block.")
        self.assertIn("actual='4\\n'", reqs[1]["messages"][-1]["content"])
        self.assertIn("expected='6'", reqs[1]["messages"][-1]["content"])

    def test_lcb_method_examples_run(self):
        row, _ = self.solve_http("livecodebench", METHOD, [reply(
            "class Solution:\n    def total(self, nums: List[int], enabled: bool) -> int:\n"
            "        return sum(nums) if enabled else 0"
        )])
        self.assertTrue(row["pass"], row)
        self.assertFalse(row["repair_used"])

    def test_humaneval_syntax_and_non_stop_repairs(self):
        for response, diagnostic in (
            (reply("def inc(:"), "SyntaxError"),
            (reply("<think>stall", "length"), "finish_reason='length'"),
            (reply("def inc(x): return x + 1", "content_filter"), "finish_reason='content_filter'"),
        ):
            with self.subTest(diagnostic=diagnostic):
                row, reqs = self.solve_http("humaneval_plus", HE, [
                    response, reply("<think>done</think>\n```python\ndef inc(x): return x + 1\n```"),
                ], max_tokens=4608)
                self.assertTrue(row["pass"], row)
                self.assertTrue(row["repair_used"])
                self.assertEqual([r["reasoning_effort"] for r in reqs], ["medium", "high"])
                self.assertIn(diagnostic, reqs[1]["messages"][-1]["content"])
                self.assertNotIn("stall", str(reqs[1]))

    def test_repair_limit_and_traceback(self):
        bad = reply("def inc(x): raise ValueError('public failure')")
        row, reqs = self.solve_http("humaneval_plus", HE, [bad, bad])
        self.assertFalse(row["pass"])
        self.assertEqual(row["reason"], "public_example_failed")
        self.assertEqual(len(reqs), 2)
        self.assertIn("ValueError: public failure", reqs[1]["messages"][-1]["content"])
        self.assertIn("Traceback", reqs[1]["messages"][-1]["content"])

    def test_unsafe_or_unverified_code_cannot_pass_or_trigger_repair(self):
        row, _ = self.solve_http("livecodebench", LCB, [reply("import os\nprint(6)")])
        self.assertFalse(row["pass"])
        self.assertFalse(row["repair_used"])
        self.assertEqual(row["reason"], "sandbox_rejected")
        row, _ = self.solve_http("humaneval_plus", "Implement f", [reply("def f(): return 42")])
        self.assertFalse(row["pass"])
        self.assertFalse(row["repair_used"])
        self.assertEqual(row["reason"], "no_public_examples")

    def test_sandbox_wall_timeout_is_a_public_failure(self):
        examples = [solver.Example("stdin", "2\n", "4")]
        with patch.object(solver, "WALL_TIMEOUT", 0.1):
            reason, detail = solver.verify_code("while True: pass", examples, stdio=True)
        self.assertEqual(reason, "public_example_failed")
        self.assertIn("timed out", detail)

    def test_extract_boxed(self):
        self.assertEqual(solver.extract_boxed(r"<think>\boxed{9}</think> \boxed{\frac{1}{2}}"), r"\frac{1}{2}")
        self.assertEqual(solver.extract_boxed(r"\boxed{1} then \boxed { 007 }"), "007")
        self.assertIsNone(solver.extract_boxed(r"<think>\boxed{9}"))
        self.assertIsNone(solver.extract_boxed(r"\boxed{1"))
        self.assertIsNone(solver.extract_boxed(r"\boxed{}"))

    def test_math_three_pass_majority_and_zero_eval_access(self):
        row, reqs = self.solve_http("aime", "What is 6 + 1?", [
            reply(r"\boxed{007}"), reply(r"\boxed{7}"), reply(r"\boxed{+7}"),
        ], max_tokens=6144, math_verify_k=3)
        self.assertTrue(row["pass"], row)
        self.assertEqual(row["answer"], "7")
        self.assertEqual(row["reason"], "majority_vote")
        self.assertEqual(row["pass_basis"], "math_answer_selected")
        self.assertEqual(row["votes"], ["7", "7", "7"])
        self.assertEqual([r["reasoning_effort"] for r in reqs], ["high", "medium", "medium"])
        self.assertEqual([r["temperature"] for r in reqs], [0.0, 0.6, 0.6])

    def test_math_fast_path_and_fallback(self):
        row, reqs = self.solve_http("math500", "What is 6 + 1?", [reply(r"\boxed{7}")], max_tokens=4096)
        self.assertEqual(row["reason"], "boxed_answer")
        self.assertEqual([r["reasoning_effort"] for r in reqs], ["high"])
        self.assertEqual(reqs[0]["temperature"], 0.0)
        for first in (reply(r"\boxed{99}", "length"), reply(r"\boxed{99}", "content_filter"),
                      reply("No final box")):
            with self.subTest(first=first):
                row, reqs = self.solve_http("math500", "What is 6 + 1?", [
                    first, reply(r"\boxed{7}"), reply(r"\boxed{7}"),
                ], max_tokens=4096)
                self.assertEqual(row["votes"], ["7", "7"])
                self.assertEqual(row["reason"], "majority_vote")
                self.assertEqual([r["reasoning_effort"] for r in reqs], ["high", "medium", "medium"])
                self.assertEqual([r["temperature"] for r in reqs], [0.0, 0.6, 0.6])

    def test_math_tiebreak_executes_and_must_match_a_vote(self):
        votes = [reply(r"\boxed{8}"), reply(r"\boxed{7}"), reply(r"\boxed{6}")]
        for script, reason in (("print(6 + 1)", "numeric_tiebreak"),
                               ("print(6 + 3)", "math_tie_unresolved"),
                               ("import os\nprint(7)", "math_tie_unresolved")):
            with self.subTest(script=script):
                row, reqs = self.solve_http("math500", "What is 6 + 1?", votes + [reply(script)], math_verify_k=3)
                self.assertEqual(row["reason"], reason)
                self.assertIs(row["pass"], reason == "numeric_tiebreak")
                self.assertEqual([r["reasoning_effort"] for r in reqs], ["high", "medium", "medium", "medium"])
                self.assertFalse(row["repair_used"])


if __name__ == "__main__":
    unittest.main()
