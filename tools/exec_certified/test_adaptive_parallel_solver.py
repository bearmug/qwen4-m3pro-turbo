import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import unittest

from tools.exec_certified import adaptive_parallel_solver as aps
from tools.exec_certified.test_v4_hard_solver import HE, LCB, METHOD, PublicTask, reply, task


class AdaptiveParallelSolverTests(unittest.TestCase):
    def run_http(self, category, prompt, responder, *, config=None, escalate_fn=None, max_tokens=None):
        requests = []
        lock = threading.Lock()

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with lock:
                    idx = len(requests)
                    requests.append((self.path, body))
                    resp = responder(idx, body)
                data = json.dumps(resp).encode()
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
                row = aps.solve_task_adaptive(
                    task(category, prompt, max_tokens),
                    url=f"http://127.0.0.1:{server.server_port}",
                    config=config,
                    escalate_fn=escalate_fn,
                )
            finally:
                server.shutdown()
                worker.join()

        for path, body in requests:
            self.assertEqual(path, "/v1/chat/completions")
            self.assertNotIn("SECRET_REFERENCE", json.dumps(body))
        self.assertNotIn("SECRET_REFERENCE", json.dumps(row))
        self.assertIs(row["exec_certified"], True)
        self.assertEqual(row["attempts"], len(requests))
        return row, [body for _, body in requests]

    def test_wave1_early_stop_and_no_escalation(self):
        escalated = []

        def responder(idx, body):
            sys_msg = body["messages"][0]["content"]
            if "adversarial test generator" in sys_msg.lower():
                return reply('```json\n["0\\n", "-7\\n"]\n```')
            return reply("```python\nprint(2 * int(input()))\n```")

        row, reqs = self.run_http(
            "livecodebench",
            LCB,
            responder,
            config=aps.AdaptiveConfig(waves=(2, 2, 4)),
            escalate_fn=lambda *a: escalated.append(a) or "should not run",
        )
        self.assertTrue(row["pass"], row)
        self.assertEqual(row["wave_solved"], 1)
        self.assertEqual(row["siblings_generated"], 2)
        self.assertEqual(row["adversarial_probes"], 2)
        self.assertFalse(row["escalation_used"])
        self.assertEqual(escalated, [])
        # Identical prefix across both siblings in Wave 1 (temps 0.0 and 0.6).
        sibling_reqs = [r for r in reqs if "adversarial" not in r["messages"][0]["content"].lower()]
        self.assertEqual(len(sibling_reqs), 2)
        self.assertEqual(sibling_reqs[0]["messages"], sibling_reqs[1]["messages"])
        self.assertEqual(sorted(r["temperature"] for r in sibling_reqs), [0.0, 0.6])

    def test_adversarial_crash_rejects_public_false_positive_and_escalates_wave(self):
        # Wave 1 siblings pass public inputs (3, 5) but crash with ZeroDivisionError on probe "0\n".
        # Wave 2 produces a clean solution that survives all adversarial probes.
        sibling_calls = 0

        def responder(idx, body):
            nonlocal sibling_calls
            sys_msg = body["messages"][0]["content"]
            if "adversarial test generator" in sys_msg.lower():
                return reply('```json\n["0\\n", "-4\\n"]\n```')
            sibling_calls += 1
            if sibling_calls <= 2:
                return reply("```python\nx = int(input())\n_ = 1 // x\nprint(2 * x)\n```")
            return reply("```python\nprint(2 * int(input()))\n```")

        row, _ = self.run_http(
            "livecodebench",
            LCB,
            responder,
            config=aps.AdaptiveConfig(waves=(2, 2, 4)),
        )
        self.assertTrue(row["pass"], row)
        self.assertEqual(row["wave_solved"], 2)
        self.assertEqual(row["siblings_generated"], 4)
        self.assertEqual(row["adversarial_rejected"], 2)
        self.assertEqual(row["reason"], "adversarial_consensus_passed")
        self.assertNotIn("1 // x", row["solution"])

    def test_differential_disagreement_escalates_and_selects_consensus_winner(self):
        # Wave 1: one buggy sibling (returns 999 on 0, passes 3 and 5) + one correct sibling.
        # Disagreement on probe "0\n" prevents early stop in Wave 1 -> Wave 2 breaks tie 3-to-1.
        sibling_calls = 0

        def responder(idx, body):
            nonlocal sibling_calls
            sys_msg = body["messages"][0]["content"]
            if "adversarial test generator" in sys_msg.lower():
                return reply('```json\n["0\\n", "100\\n"]\n```')
            sibling_calls += 1
            if sibling_calls == 1:
                # Deterministic temp=0.0 is the buggy overfit candidate!
                return reply("```python\nx = int(input())\nprint(999 if x == 0 else 2 * x)\n```")
            return reply("```python\nprint(2 * int(input()))\n```")

        row, _ = self.run_http(
            "livecodebench",
            LCB,
            responder,
            config=aps.AdaptiveConfig(waves=(2, 2)),
        )
        self.assertTrue(row["pass"], row)
        self.assertEqual(row["wave_solved"], 2)
        self.assertEqual(row["siblings_generated"], 4)
        self.assertTrue(row["differential_disagreement"])
        # Even though sibling 0 had temp=0.0, consensus (3 vs 1) selects the correct 2*x solution.
        self.assertNotIn("999", row["solution"])

    def test_residual_only_frontier_escalation_fires_only_after_all_local_waves_fail(self):
        esc_calls = []

        def escalate_fn(prompt, examples, diagnostics):
            esc_calls.append((len(examples), len(diagnostics)))
            self.assertNotIn("SECRET_REFERENCE", prompt)
            return "Invariant: multiply input integer x by 2 and handle negative and zero inputs."

        def responder(idx, body):
            sys_msg = body["messages"][0]["content"]
            if "adversarial test generator" in sys_msg.lower():
                return reply('```json\n["0\\n", "-2\\n"]\n```')
            if "algorithmic diagnosis" in body["messages"][-1]["content"].lower():
                return reply("```python\nprint(2 * int(input()))\n```")
            return reply("```python\nprint(int(input()) + 1)\n```")

        row, _ = self.run_http(
            "livecodebench",
            LCB,
            responder,
            config=aps.AdaptiveConfig(waves=(2, 2), escalation_siblings=2),
            escalate_fn=escalate_fn,
        )
        self.assertTrue(row["pass"], row)
        self.assertTrue(row["escalation_used"])
        self.assertGreater(row["escalation_words"], 5)
        self.assertEqual(row["reason"], "escalated_verified")
        self.assertEqual(row["wave_solved"], 3)
        self.assertEqual(row["siblings_generated"], 6)  # 4 failed local + 2 escalated local
        self.assertEqual(esc_calls, [(2, 4)])

    def test_method_and_humaneval_probes_reject_unsafe_expressions(self):
        safe_exprs = aps.parse_adversarial_probes(
            '```json\n["inc(0)", "__import__(\'os\').system(\'id\')", "inc(-100)", "not_a_call"]\n```',
            "expr",
            max_probes=4,
        )
        self.assertEqual(safe_exprs, ["inc(0)", "inc(-100)"])

        def responder(idx, body):
            sys_msg = body["messages"][0]["content"]
            if "adversarial test generator" in sys_msg.lower():
                return reply('```json\n[{"nums": [], "enabled": true}, {"nums": [1, -1], "enabled": false}]\n```')
            return reply(
                "```python\nclass Solution:\n"
                "    def total(self, nums: List[int], enabled: bool) -> int:\n"
                "        return sum(nums) if enabled else 0\n```"
            )

        row, _ = self.run_http(
            "livecodebench",
            METHOD,
            responder,
            config=aps.AdaptiveConfig(waves=(2, 2)),
        )
        self.assertTrue(row["pass"], row)
        self.assertEqual(row["adversarial_probes"], 2)
        self.assertEqual(row["wave_solved"], 1)

        def he_responder(idx, body):
            sys_msg = body["messages"][0]["content"]
            if "adversarial test generator" in sys_msg.lower():
                return reply('```json\n["inc(0)", "inc(-99)"]\n```')
            return reply("```python\ndef inc(x):\n    return x + 1\n```")

        he_row, _ = self.run_http(
            "humaneval_plus",
            HE,
            he_responder,
            config=aps.AdaptiveConfig(waves=(2,)),
        )
        self.assertTrue(he_row["pass"], he_row)
        self.assertEqual(he_row["adversarial_probes"], 2)

    def test_double_oracle_replenishment_catches_fp_and_triggers_ttsp_repair(self):
        # Wave 1 siblings pass public inputs (3 -> 6, 5 -> 10) but return 999 on 0.
        # bf_0 passes public, bf_1 fails public (stranded at valid_bfs=1),
        # Astra replenishment retry #1 succeeds -> valid_bfs=2 -> catches FP -> TTSP fixes bug.
        bf_calls = 0
        bf_prompts = []

        def responder(idx, body):
            nonlocal bf_calls
            sys_msg = body["messages"][0]["content"].lower()
            if "adversarial test generator" in sys_msg:
                return reply('```json\n["0\\n", "-3\\n"]\n```')
            if "naive reference solver" in sys_msg:
                bf_calls += 1
                bf_prompts.append(json.dumps(body["messages"]))
                if bf_calls == 2:
                    # Second initial BF fails public examples -> triggers replenishment!
                    return reply("```python\nprint(int(input()) + 1)\n```")
                return reply("```python\nx = int(input())\nprint(x + x)\n```")
            if "minimal failing counterexample" in sys_msg:
                return reply("```python\nprint(2 * int(input()))\n```")
            return reply("```python\nx = int(input())\nprint(999 if x == 0 else 2 * x)\n```")

        row, reqs = self.run_http(
            "livecodebench",
            LCB,
            responder,
            config=aps.AdaptiveConfig(
                waves=(2,),
                enable_double_oracle=True,
                double_oracle_replenish_retries=2,
                enable_ttsp_revision=True,
                ttsp_revision_lanes=2,
            ),
        )
        self.assertTrue(row["pass"], row)
        self.assertEqual(row["solver"], "adaptive_parallel_v2")
        self.assertEqual(row["double_oracle_bf_attempts"], 3)
        self.assertEqual(row["double_oracle_valid_bfs"], 2)
        self.assertTrue(row["double_oracle_replenished"])
        self.assertEqual(row["double_oracle_cases"], 2)
        self.assertEqual(row["double_oracle_rejected"], 2)
        self.assertTrue(row["ttsp_triggered"])
        self.assertEqual(row["ttsp_trigger_reason"], "double_oracle_counterexample")
        self.assertEqual(row["ttsp_lanes_run"], 2)
        self.assertEqual(row["reason"], "double_oracle_ttsp_passed")
        self.assertNotIn("999", row["solution"])
        # Candidate-blindness check: buggy candidate code must NEVER leak into BF prompts.
        for bp in bf_prompts:
            self.assertNotIn("999", bp)
        ttsp_reqs = [r for r in reqs if "minimal failing counterexample" in r["messages"][0]["content"].lower()]
        self.assertEqual(len(ttsp_reqs), 2)
        self.assertIn("Expected (unanimous double oracle): 0", ttsp_reqs[0]["messages"][-1]["content"])

    def test_double_oracle_reranks_to_correct_sibling_without_ttsp(self):
        # Sibling 0 (temp=0.0) has edge-case bug on 0; sibling 1 is correct.
        # Double oracle eliminates sibling 0 and selects sibling 1 with ZERO TTSP lanes.
        sibling_calls = 0

        def responder(idx, body):
            nonlocal sibling_calls
            sys_msg = body["messages"][0]["content"].lower()
            if "adversarial test generator" in sys_msg:
                return reply('```json\n["0\\n", "12\\n"]\n```')
            if "naive reference solver" in sys_msg:
                return reply("```python\nx = int(input())\nprint(x * 2)\n```")
            sibling_calls += 1
            if sibling_calls == 1:
                return reply("```python\nx = int(input())\nprint(999 if x == 0 else 2 * x)\n```")
            return reply("```python\nprint(2 * int(input()))\n```")

        row, _ = self.run_http(
            "livecodebench",
            LCB,
            responder,
            config=aps.AdaptiveConfig(
                waves=(2,),
                enable_double_oracle=True,
                enable_ttsp_revision=True,
                ttsp_revision_lanes=4,
            ),
        )
        self.assertTrue(row["pass"], row)
        self.assertEqual(row["double_oracle_valid_bfs"], 2)
        self.assertFalse(row["double_oracle_replenished"])
        self.assertEqual(row["double_oracle_rejected"], 1)
        self.assertFalse(row["ttsp_triggered"])
        self.assertEqual(row["ttsp_lanes_run"], 0)
        self.assertEqual(row["reason"], "double_oracle_verified")
        self.assertNotIn("999", row["solution"])

    def test_grok_predicate_gate_silent_when_valid_bfs_below_two(self):
        # Only bf_0 passes public examples; bf_1 and both replenish retries fail -> valid_bfs=1.
        # Strict double-oracle gate must return zero oracle cases and launch ZERO TTSP lanes.
        bf_calls = 0

        def responder(idx, body):
            nonlocal bf_calls
            sys_msg = body["messages"][0]["content"].lower()
            if "adversarial test generator" in sys_msg:
                return reply('```json\n["0\\n"]\n```')
            if "naive reference solver" in sys_msg:
                bf_calls += 1
                if bf_calls == 1:
                    return reply("```python\nprint(2 * int(input()))\n```")
                return reply("```python\nprint(int(input()) + 1)\n```")
            return reply("```python\nx = int(input())\nprint(999 if x == 0 else 2 * x)\n```")

        row, reqs = self.run_http(
            "livecodebench",
            LCB,
            responder,
            config=aps.AdaptiveConfig(
                waves=(2,),
                enable_double_oracle=True,
                double_oracle_replenish_retries=2,
                enable_ttsp_revision=True,
                ttsp_revision_lanes=4,
            ),
        )
        self.assertTrue(row["pass"], row)
        self.assertEqual(row["double_oracle_bf_attempts"], 4)  # 2 initial + 2 replenish retries
        self.assertEqual(row["double_oracle_valid_bfs"], 1)
        self.assertFalse(row["double_oracle_replenished"])
        self.assertEqual(row["double_oracle_cases"], 0)
        self.assertEqual(row["double_oracle_rejected"], 0)
        self.assertFalse(row["ttsp_triggered"])
        self.assertEqual(row["ttsp_lanes_run"], 0)
        ttsp_reqs = [r for r in reqs if "minimal failing counterexample" in r["messages"][0]["content"].lower()]
        self.assertEqual(ttsp_reqs, [])

    def test_grok_predicate_gate_skips_double_oracle_on_public_failure_and_runs_public_ttsp(self):
        # All Wave 1 candidates fail public examples -> Grok gate skips BF/oracle completely
        # and runs focused TTSP revision directly on the public failure diagnostic.
        def responder(idx, body):
            sys_msg = body["messages"][0]["content"].lower()
            if "adversarial test generator" in sys_msg:
                return reply('```json\n["0\\n"]\n```')
            if "minimal failing counterexample" in sys_msg:
                return reply("```python\nprint(2 * int(input()))\n```")
            return reply("```python\nprint(int(input()) + 1)\n```")

        row, reqs = self.run_http(
            "livecodebench",
            LCB,
            responder,
            config=aps.AdaptiveConfig(
                waves=(2,),
                enable_double_oracle=True,
                enable_ttsp_revision=True,
                ttsp_revision_lanes=2,
            ),
        )
        self.assertTrue(row["pass"], row)
        self.assertEqual(row["double_oracle_bf_attempts"], 0)
        self.assertEqual(row["double_oracle_valid_bfs"], 0)
        self.assertTrue(row["ttsp_triggered"])
        self.assertEqual(row["ttsp_trigger_reason"], "public_failure")
        self.assertEqual(row["ttsp_lanes_run"], 2)
        self.assertEqual(row["reason"], "public_ttsp_passed")
        bf_reqs = [r for r in reqs if "naive reference solver" in r["messages"][0]["content"].lower()]
        self.assertEqual(bf_reqs, [])


if __name__ == "__main__":
    unittest.main()
