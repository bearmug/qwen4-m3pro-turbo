"""Unit + integration tests. No GPU and no real upstream needed: a mock
OpenAI-compatible upstream runs on an ephemeral localhost port.

    python3 -m unittest discover -s tools/exec_certified -p 'test_*.py' -v
"""

import hashlib
import json
import subprocess
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import router as R
import sandbox as S
import server as SRV


# --------------------------------------------------------------------------- #
# Mock upstream
# --------------------------------------------------------------------------- #

def completion(text):
    return {
        "id": "mock", "object": "chat.completion", "created": 0, "model": "mock",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


PASSTHROUGH_TEXT = "PASSTHROUGH-ANSWER"


class MockUpstream:
    def __init__(self):
        self.queue = []          # dicts returned in order for POST /v1/chat/completions
        self.requests = []       # (path, raw_bytes)
        self.request_headers = []
        self._lock = threading.Lock()
        mock = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, status, body):
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/health":
                    return self._send(200, b'{"status":"ok"}')
                if self.path == "/v1/models":
                    return self._send(200, b'{"object":"list","data":[{"id":"mock"}]}')
                self._send(404, b"{}")

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n)
                with mock._lock:
                    mock.requests.append((self.path, raw))
                    mock.request_headers.append({k.lower(): v for k, v in self.headers.items()})
                    item = mock.queue.pop(0) if mock.queue else completion(PASSTHROUGH_TEXT)
                self._send(200, json.dumps(item).encode())

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def chat_bodies(self):
        return [json.loads(raw) for path, raw in self.requests if path == "/v1/chat/completions"]


def post(url, obj=None, raw=None, headers=None):
    data = raw if raw is not None else json.dumps(obj).encode()
    hdrs = {"Content-Type": "application/json"}
    hdrs.update(headers or {})
    req = urllib.request.Request(url, data=data, method="POST", headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def chat_payload(text, **extra):
    p = {"model": "qwen4-35b-a3b-turbo", "messages": [{"role": "user", "content": text}]}
    p.update(extra)
    return p


TRACE_PROMPT = ("What does this print? Reply as JSON with key output.\n```python\n"
                "xs = [1, 2, 3]\nprint(sum(x * x for x in xs))\n```")
ROUND_ROBIN_PROMPT = ("Round-robin scheduling with quantum 2 for tasks A=5 and B=3 "
                      "(both arrive at t=0). Compute the makespan and print the number.")


# --------------------------------------------------------------------------- #
# Sandbox
# --------------------------------------------------------------------------- #

class SandboxTests(unittest.TestCase):

    def test_tricky_pure_python_exact_stdout_and_hash(self):
        code = (
            "def make():\n"
            "    n = 0\n"
            "    def inc():\n"
            "        nonlocal n\n"
            "        n += 1\n"
            "        return n\n"
            "    return inc\n"
            "f = make(); f(); f()\n"
            "def fib(k):\n"
            "    return k if k < 2 else fib(k - 1) + fib(k - 2)\n"
            "def gen():\n"
            "    yield from (i * i for i in range(4))\n"
            "a = [1, 2]; b = a; b.append(3)\n"
            "print(f(), fib(10), list(gen()), a is b, a)\n"
        )
        cert = S.execute(code, mode="direct_trace")
        self.assertTrue(cert.ok, cert.stderr)
        self.assertEqual(cert.stdout, "3 55 [0, 1, 4, 9] True [1, 2, 3]\n")
        self.assertEqual(cert.source_sha256, hashlib.sha256(code.encode()).hexdigest())
        self.assertEqual(cert.mode, "direct_trace")
        self.assertTrue(cert.certificate_id.startswith("cert_"))
        self.assertEqual(cert.exit_code, 0)
        self.assertFalse(cert.timed_out)
        self.assertIsNone(cert.rejected_reason)
        self.assertEqual(set(cert.to_dict()), {
            "certificate_id", "mode", "source_sha256", "ok", "exit_code", "stdout",
            "stderr", "duration_ms", "policy", "timed_out", "rejected_reason"})

    def test_blocked_dangerous_code_is_rejected_without_running(self):
        cases = [
            "import os\nprint(os.getcwd())",
            "import subprocess\nsubprocess.run(['ls'])",
            "import socket",
            "from urllib import request",
            "open('/etc/passwd').read()",
            "__import__('os')",
            "print(().__class__.__bases__)",
            "x = getattr(object, '__sub' + 'classes__')",
            "import time\ntime.sleep(10)",
        ]
        for code in cases:
            with self.subTest(code=code):
                self.assertIsNotNone(S.check_python_safety(code))
                cert = S.execute(code)
                self.assertFalse(cert.ok)
                self.assertIsNotNone(cert.rejected_reason)
                self.assertIsNone(cert.exit_code)  # never spawned an interpreter

    def test_allowed_stdlib_passes_check(self):
        for code in ("import math, heapq\nfrom collections import deque\nprint(math.pi)",
                     "import re, json, itertools, functools, fractions, decimal"):
            self.assertIsNone(S.check_python_safety(code))

    def test_infinite_loop_times_out_and_leaves_no_process(self):
        marker = "marker-" + hashlib.md5(self.id().encode()).hexdigest()[:10]
        code = f"# {marker}\nwhile True:\n    pass\n"
        cert = S.execute(code)
        self.assertFalse(cert.ok)
        self.assertTrue(cert.timed_out)
        self.assertLess(cert.duration_ms, 4000)
        left = subprocess.run(["pgrep", "-f", marker], capture_output=True)
        self.assertNotEqual(left.returncode, 0, "sandbox child process leaked")

    def test_runtime_error_and_output_cap(self):
        cert = S.execute("print(1/0)")
        self.assertFalse(cert.ok)
        self.assertIn("ZeroDivisionError", cert.stderr)
        big = S.execute("print('a' * 200000)")
        self.assertFalse(big.ok)
        self.assertIn("exceeded", big.rejected_reason)

    def test_ast_escapes_are_blocked(self):
        cases = [
            # frame/coroutine/generator/traceback attribute escape
            "def g():\n    yield\nf = g()\nprint(f.gi_frame.f_globals)",
            # aliased dynamic-attribute builtin
            "g = getattr\nprint(g(object, '__class__'))",
            # operator.attrgetter escape
            "import operator\nprint(operator.attrgetter('__class__')(object))",
            # dynamic-concat format bypass
            'print(("{0._" + "_class__}").format(1))',
        ]
        for code in cases:
            with self.subTest(code=code):
                self.assertIsNotNone(S.check_python_safety(code))
                cert = S.execute(code)
                self.assertFalse(cert.ok)
                self.assertIsNotNone(cert.rejected_reason)
                self.assertIsNone(cert.exit_code)  # never spawned an interpreter


# --------------------------------------------------------------------------- #
# Router
# --------------------------------------------------------------------------- #

class RouterTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.mock = MockUpstream()

    @classmethod
    def tearDownClass(cls):
        cls.mock.close()

    def setUp(self):
        self.mock.queue.clear()
        self.mock.requests.clear()
        self.mock.request_headers.clear()
        self.router = R.Router(R.RouterConfig(upstream=self.mock.url))

    def route(self, obj=None, raw=None):
        raw = raw if raw is not None else json.dumps(obj).encode()
        return self.router.route(json.loads(raw), raw)

    # Route A
    def test_direct_trace_certified(self):
        self.mock.queue.append(completion('{"output": 14}'))
        raw = json.dumps(chat_payload(TRACE_PROMPT, max_tokens=2000)).encode()
        out = self.route(raw=raw)
        self.assertEqual(out.mode, "direct_trace")
        self.assertIsNotNone(out.completion)
        self.assertEqual(out.completion["choices"][0]["message"]["content"], '{"output": 14}')
        meta = out.completion["x_execution_certificate"]
        self.assertTrue(meta["ok"])
        self.assertEqual(meta["stdout"], "14\n")
        self.assertEqual(meta["mode"], "direct_trace")
        self.assertTrue(meta["certificate_id"].startswith("cert_"))
        body = self.mock.chat_bodies()[0]
        self.assertEqual(body["temperature"], 0)
        self.assertLessEqual(body["max_tokens"], 512)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(body["reasoning_effort"], "off")
        self.assertIn("14\n", body["messages"][-1]["content"])
        self.assertNotIn("tools", body)
        self.assertEqual(self.router.stats()["cert_ok"], 1)

    def test_direct_trace_unsafe_snippet_falls_back_to_passthrough(self):
        text = "What does this print?\n```python\nimport os\nprint(os.getcwd())\n```"
        raw = json.dumps(chat_payload(text)).encode()
        out = self.route(raw=raw)
        self.assertEqual(out.mode, "passthrough")
        self.assertEqual(out.attempted, "direct_trace")
        self.assertEqual(out.raw_request, raw)
        self.assertEqual(self.mock.requests, [])  # no upstream call before passthrough
        st = self.router.stats()
        self.assertEqual(st["cert_fallback"], 1)
        self.assertEqual(st["passthrough"], 1)

    def test_direct_trace_runtime_error_falls_back(self):
        text = "What is the output?\n```python\nprint(1/0)\n```"
        out = self.route(chat_payload(text))
        self.assertEqual(out.mode, "passthrough")
        self.assertEqual(out.attempted, "direct_trace")

    def test_write_request_is_not_trace_route(self):
        text = ("Fix this function so it returns the sum.\n```python\n"
                "def s(a):\n    return a\n```\nWhat does it return now?")
        out = self.route(chat_payload(text))
        self.assertEqual(out.mode, "passthrough")
        self.assertIsNone(out.attempted)

    # Route B
    def test_program_aided_repairs_once_after_assertion_error(self):
        self.mock.queue.append(completion(
            "```python\nt = 5 + 4\nassert t == 8\nprint(t)\n```"))  # wrong synth
        self.mock.queue.append(completion(
            "```python\nprint(8)\n```"))  # fixed program
        out = self.route(chat_payload(ROUND_ROBIN_PROMPT))
        self.assertEqual(out.mode, "program_aided")
        self.assertEqual(out.completion["choices"][0]["message"]["content"], "8")
        meta = out.completion["x_execution_certificate"]
        self.assertEqual(meta["attempts"], 2)
        self.assertTrue(meta["ok"])
        bodies = self.mock.chat_bodies()
        self.assertEqual(len(bodies), 2)
        repair_text = bodies[1]["messages"][-1]["content"]
        self.assertIn("AssertionError", repair_text)

    def test_program_aided_double_failure_falls_back(self):
        bad = "```python\nassert False, 'nope'\nprint(1)\n```"
        self.mock.queue.append(completion(bad))
        self.mock.queue.append(completion(bad))
        raw = json.dumps(chat_payload(ROUND_ROBIN_PROMPT)).encode()
        out = self.route(raw=raw)
        self.assertEqual(out.mode, "passthrough")
        self.assertEqual(out.attempted, "program_aided")
        self.assertEqual(len(self.mock.requests), 2)  # synth + one repair only
        self.assertEqual(out.raw_request, raw)  # server relays these exact bytes

    def test_program_aided_json_format_enforced(self):
        self.mock.queue.append(completion("```python\nprint('not json')\n```"))
        self.mock.queue.append(completion('```python\nimport json\nprint(json.dumps({"makespan": 8}))\n```'))
        out = self.route(chat_payload(ROUND_ROBIN_PROMPT + " Output as JSON."))
        self.assertEqual(out.mode, "program_aided")
        self.assertEqual(json.loads(out.completion["choices"][0]["message"]["content"]),
                         {"makespan": 8})

    # Route C
    def test_tools_request_passes_through_byte_exact(self):
        raw = json.dumps(chat_payload(TRACE_PROMPT, tools=[{"type": "function", "function": {
            "name": "f", "parameters": {"type": "object"}}}])).encode()
        out = self.route(raw=raw)
        self.assertEqual(out.mode, "passthrough")
        self.assertIsNone(out.attempted)
        self.assertEqual(out.raw_request, raw)

    def test_long_context_passes_through(self):
        text = TRACE_PROMPT + "\n" + ("filler " * 2000)  # > 12,000 chars
        raw = json.dumps(chat_payload(text)).encode()
        out = self.route(raw=raw)
        self.assertEqual(out.mode, "passthrough")
        self.assertEqual(out.reason, "long context")
        self.assertEqual(self.mock.requests, [])

    def test_mode_toggle_disables_direct_trace(self):
        router = R.Router(R.RouterConfig(upstream=self.mock.url,
                                         modes=R.parse_modes("program_aided")))
        out = router.route(chat_payload(TRACE_PROMPT), json.dumps(chat_payload(TRACE_PROMPT)).encode())
        self.assertEqual(out.mode, "passthrough")
        self.assertIsNone(out.attempted)

    def test_parse_modes(self):
        self.assertEqual(R.parse_modes("all"), R.ALL_MODES)
        self.assertEqual(R.parse_modes("direct_trace"), frozenset({"direct_trace"}))
        self.assertEqual(R.parse_modes("none"), frozenset())
        with self.assertRaises(ValueError):
            R.parse_modes("bogus")

    def test_multi_block_trace_prompt_falls_back_to_passthrough(self):
        text = ("What do these print?\n```python\nprint(1)\n```\n"
                "```python\nprint(2)\n```")
        out = self.route(chat_payload(text))
        self.assertEqual(out.mode, "passthrough")
        self.assertIsNone(out.attempted)
        self.assertEqual(self.mock.requests, [])

    def test_bare_json_prompt_does_not_route_program_aided(self):
        out = self.route(chat_payload("Return JSON with keys a and b."))
        self.assertEqual(out.mode, "passthrough")
        self.assertIsNone(out.attempted)
        self.assertEqual(self.mock.requests, [])

    def test_multi_turn_prompt_skips_program_aided(self):
        msgs = [{"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": ROUND_ROBIN_PROMPT}]
        out = self.route({"model": "m", "messages": msgs})
        self.assertEqual(out.mode, "passthrough")
        self.assertIsNone(out.attempted)
        self.assertEqual(self.mock.requests, [])

    def test_system_prompt_skips_program_aided(self):
        msgs = [{"role": "system", "content": "Be terse."},
                {"role": "user", "content": ROUND_ROBIN_PROMPT}]
        out = self.route({"model": "m", "messages": msgs})
        self.assertEqual(out.mode, "passthrough")
        self.assertIsNone(out.attempted)
        self.assertEqual(self.mock.requests, [])


# --------------------------------------------------------------------------- #
# HTTP server end-to-end
# --------------------------------------------------------------------------- #

class ServerE2ETests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.mock = MockUpstream()
        cls.httpd = SRV.make_server("127.0.0.1", 0, cls.mock.url, modes="all")
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.mock.close()

    def setUp(self):
        self.mock.queue.clear()
        self.mock.requests.clear()
        self.mock.request_headers.clear()

    def test_health_reports_counters(self):
        with urllib.request.urlopen(self.base + "/health", timeout=10) as r:
            body = json.loads(r.read())
        self.assertTrue(body["exec_certified"])
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["upstream"], self.mock.url)
        for k in ("total", "direct_trace", "program_aided", "passthrough", "cert_ok", "cert_fallback"):
            self.assertIn(k, body["counters"])

    def test_models_proxied(self):
        with urllib.request.urlopen(self.base + "/v1/models", timeout=10) as r:
            self.assertEqual(json.loads(r.read())["data"][0]["id"], "mock")

    def test_chat_certified_non_stream_has_certificate(self):
        self.mock.queue.append(completion('{"output": 14}'))
        status, raw = post(self.base + "/v1/chat/completions", chat_payload(TRACE_PROMPT))
        self.assertEqual(status, 200)
        obj = json.loads(raw)
        self.assertEqual(obj["object"], "chat.completion")
        self.assertEqual(obj["choices"][0]["message"]["role"], "assistant")
        self.assertEqual(obj["choices"][0]["message"]["content"], '{"output": 14}')
        self.assertTrue(obj["x_execution_certificate"]["ok"])
        self.assertEqual(obj["x_execution_certificate"]["stdout"], "14\n")

    def test_chat_certified_stream_returns_sse(self):
        self.mock.queue.append(completion('{"output": 14}'))
        status, raw = post(self.base + "/v1/chat/completions",
                           chat_payload(TRACE_PROMPT, stream=True))
        text = raw.decode()
        self.assertEqual(status, 200)
        self.assertIn('"content": "{\\"output\\": 14}"', text)
        self.assertIn("x_execution_certificate", text)
        self.assertTrue(text.rstrip().endswith("data: [DONE]"))

    def test_chat_passthrough_is_byte_exact(self):
        self.mock.queue.append({"id": "x", "choices": [{"message": {"role": "assistant",
                                                                    "content": "tool"}}]})
        raw = json.dumps(chat_payload("hi", tools=[{"type": "function",
                                                    "function": {"name": "f"}}])).encode()
        status, body = post(self.base + "/v1/chat/completions", raw=raw)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["id"], "x")
        self.assertEqual(self.mock.requests[-1][1], raw)
        self.assertNotIn(b"x_execution_certificate", body)

    def test_cache_disable_header_forwarded_across_all_routes(self):
        hdrs = {"X-oMLX-Cache-Store": "off"}
        # 1. passthrough
        raw = json.dumps(chat_payload("hi", tools=[{"type": "function",
                                                    "function": {"name": "f"}}])).encode()
        status, _ = post(self.base + "/v1/chat/completions", raw=raw, headers=hdrs)
        self.assertEqual(status, 200)
        self.assertEqual(self.mock.request_headers[-1].get("x-omlx-cache-store"), "off")

        # 2. direct_trace
        self.mock.queue.append(completion('{"output": 14}'))
        status, _ = post(self.base + "/v1/chat/completions", chat_payload(TRACE_PROMPT), headers=hdrs)
        self.assertEqual(status, 200)
        self.assertEqual(self.mock.request_headers[-1].get("x-omlx-cache-store"), "off")

        # 3. program_aided (2 turns)
        c1 = completion("```python\nassert False\nprint(1)\n```")
        c1["usage"] = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110,
                       "prompt_tokens_per_second": 400.0, "generation_tokens_per_second": 50.0,
                       "completion_tokens_details": {"reasoning_tokens": 3},
                       "mtp_drafts_proposed": 8, "mtp_drafts_accepted": 6}
        c2 = completion("```python\nprint(8)\n```")
        c2["usage"] = {"prompt_tokens": 200, "completion_tokens": 20, "total_tokens": 220,
                       "prompt_tokens_per_second": 550.0, "generation_tokens_per_second": 80.0,
                       "completion_tokens_details": {"reasoning_tokens": 5},
                       "mtp_drafts_proposed": 12, "mtp_drafts_accepted": 10}
        self.mock.queue.append(c1)
        self.mock.queue.append(c2)
        status, raw_pa = post(self.base + "/v1/chat/completions", chat_payload(ROUND_ROBIN_PROMPT), headers=hdrs)
        self.assertEqual(status, 200)
        self.assertEqual(self.mock.request_headers[-2].get("x-omlx-cache-store"), "off")
        self.assertEqual(self.mock.request_headers[-1].get("x-omlx-cache-store"), "off")
        pa_obj = json.loads(raw_pa)
        self.assertEqual(pa_obj["usage"]["completion_tokens_details"]["reasoning_tokens"], 8)
        self.assertEqual(pa_obj["usage"]["mtp_drafts_proposed"], 20)
        self.assertEqual(pa_obj["usage"]["mtp_drafts_accepted"], 16)
        self.assertAlmostEqual(pa_obj["usage"]["prompt_tokens_per_second"], 500.0, places=3)
        self.assertAlmostEqual(pa_obj["usage"]["generation_tokens_per_second"], 70.0, places=3)

    def test_chat_certified_stream_preserves_usage_and_details(self):
        rich = completion('{"output": 14}')
        rich["usage"] = {
            "prompt_tokens": 120,
            "completion_tokens": 12,
            "total_tokens": 132,
            "prompt_tokens_details": {"cached_tokens": 0},
            "completion_tokens_details": {"reasoning_tokens": 4},
            "prompt_tokens_per_second": 480.5,
            "generation_tokens_per_second": 64.25,
            "mtp_drafts_proposed": 9,
            "mtp_drafts_accepted": 8,
            "mtp_rounds": 3,
            "prefix_cache_source": "none",
        }
        self.mock.queue.append(rich)
        status, raw = post(
            self.base + "/v1/chat/completions",
            chat_payload(TRACE_PROMPT, stream=True, stream_options={"include_usage": True}),
        )
        self.assertEqual(status, 200)
        events = [json.loads(line[6:]) for line in raw.decode().splitlines()
                  if line.startswith("data: {")]
        self.assertEqual(len(events), 2)
        usage = events[-1].get("usage")
        self.assertIsNotNone(usage)
        self.assertEqual(usage["completion_tokens_details"]["reasoning_tokens"], 4)
        self.assertEqual(usage["generation_tokens_per_second"], 64.25)
        self.assertEqual(usage["mtp_drafts_accepted"], 8)
        self.assertEqual(usage["prefix_cache_source"], "none")

        # Respect explicit include_usage=False
        self.mock.queue.append(rich)
        status, raw2 = post(
            self.base + "/v1/chat/completions",
            chat_payload(TRACE_PROMPT, stream=True, stream_options={"include_usage": False}),
        )
        self.assertEqual(status, 200)
        events2 = [json.loads(line[6:]) for line in raw2.decode().splitlines()
                   if line.startswith("data: {")]
        self.assertNotIn("usage", events2[-1])


if __name__ == "__main__":
    unittest.main()
