"""Unit tests for the Phase 2 eval suite (no GPU, no external network; a localhost fake server is used)."""
import copy
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import build_phase2_eval as B  # noqa: E402
import run_phase2_eval as R  # noqa: E402

OUTS = None
RELEASE = None
FAST = None
TMP = None


def setUpModule():
    global OUTS, RELEASE, FAST, TMP
    OUTS = B.render_outputs()
    RELEASE = json.loads(OUTS[B.RELEASE_NAME])["tasks"]
    FAST = json.loads(OUTS[B.FAST_NAME])["tasks"]
    TMP = tempfile.TemporaryDirectory()
    for name, data in OUTS.items():
        (Path(TMP.name) / name).write_bytes(data)


def tearDownModule():
    TMP.cleanup()


def first(cat, stratum=None, release=None):
    for t in (release or RELEASE):
        if t["category"] == cat and (stratum is None or t["stratum"] == stratum):
            return t
    raise KeyError(cat)


class GeneratorTests(unittest.TestCase):
    def test_deterministic(self):
        again = B.render_outputs()
        self.assertEqual(again, OUTS)

    def test_counts(self):
        self.assertEqual(len(RELEASE), 240)
        self.assertEqual(len(FAST), 50)
        for cat in B.CATEGORIES:
            self.assertEqual(sum(t["category"] == cat for t in RELEASE), 48, cat)
            self.assertEqual(sum(t["category"] == cat for t in FAST), 10, cat)

    def test_fast_is_subset_by_id(self):
        by_id = {t["id"]: t for t in RELEASE}
        for t in FAST:
            self.assertEqual(by_id[t["id"]], t)
        self.assertEqual(len({t["id"] for t in RELEASE}), 240)

    def test_task_shape(self):
        for t in RELEASE:
            for k in ("id", "category", "messages", "expected", "grader", "reference"):
                self.assertIn(k, t)
            if t["category"] == "tool_calling":
                self.assertTrue(t["tools"])
            else:
                self.assertNotIn("tools", t)
            if t["category"] in ("code_trace", "structured_reasoning", "longctx_extract"):
                self.assertIn("only a JSON object", t["messages"][-1]["content"])

    def test_longctx_sizes(self):
        est = [t["est_tokens"] for t in RELEASE if t["category"] == "longctx_extract"]
        self.assertGreater(max(est), 8000)
        self.assertLess(max(est), 13000)
        fest = [t["est_tokens"] for t in FAST if t["category"] == "longctx_extract"]
        self.assertGreater(min(fest), 1500)
        self.assertLess(max(fest), 7200)

    def test_code_exec_variety(self):
        fns = {t["expected"]["function"] for t in RELEASE if t["category"] == "code_exec"}
        self.assertGreaterEqual(len(fns), 30)
        self.assertEqual(len({t["messages"][0]["content"] for t in RELEASE if t["category"] == "code_exec"}), 48)

    def test_no_holdout_overlap(self):
        if not B.HOLDOUT_PATH.is_file():
            self.skipTest("holdout v1 file not available")
        B.check_no_overlap(RELEASE)
        ids, hashes = B.holdout_fingerprints()
        self.assertTrue(ids and hashes)
        # a copied holdout prompt must be detected
        data = json.loads(B.HOLDOUT_PATH.read_text(encoding="utf-8"))
        bad = copy.deepcopy(RELEASE[0])
        bad["messages"] = data["cold_tasks"][0]["messages"]
        with self.assertRaises(AssertionError):
            B.check_no_overlap([bad])
        bad2 = copy.deepcopy(RELEASE[0])
        bad2["id"] = data["cold_tasks"][0]["id"]
        with self.assertRaises(AssertionError):
            B.check_no_overlap([bad2])

    def test_reference_solutions_pass(self):
        for t in FAST:
            content, calls, fr = B.reference_response(t)
            ok, reason = B.grade_task(t, content, calls, fr)
            self.assertTrue(ok, (t["id"], reason))
        # release references for the cheap (non-subprocess) categories
        for t in RELEASE:
            if t["category"] == "code_exec":
                continue
            content, calls, fr = B.reference_response(t)
            ok, reason = B.grade_task(t, content, calls, fr)
            self.assertTrue(ok, (t["id"], reason))

    def test_empty_response_never_passes(self):
        for t in FAST:
            self.assertFalse(B.grade_task(t, "", None, "stop")[0], t["id"])


class ManifestTests(unittest.TestCase):
    def _copy(self):
        d = tempfile.TemporaryDirectory()
        for name, data in OUTS.items():
            (Path(d.name) / name).write_bytes(data)
        return d

    def test_verify_ok(self):
        d = self._copy()
        self.addCleanup(d.cleanup)
        entries = B.verify_manifest(d.name)
        self.assertEqual(set(entries), {B.RELEASE_NAME, B.FAST_NAME})
        tasks, _ = R.load_suite("fast", d.name)
        self.assertEqual(len(tasks), 50)

    def test_tamper_detected(self):
        d = self._copy()
        self.addCleanup(d.cleanup)
        p = Path(d.name) / B.FAST_NAME
        p.write_bytes(p.read_bytes().replace(b"p2_code_exec_000", b"p2_code_exec_999", 1) if b"p2_code_exec_000" in p.read_bytes()
                      else p.read_bytes() + b" ")
        with self.assertRaises(ValueError):
            B.verify_manifest(d.name)
        with self.assertRaises(SystemExit) as cm:
            R.load_suite("fast", d.name)
        self.assertIn("INTEGRITY", str(cm.exception))

    def test_missing_manifest(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        with self.assertRaises(ValueError):
            B.verify_manifest(d.name)

    def test_runner_refuses_tampered(self):
        d = self._copy()
        self.addCleanup(d.cleanup)
        p = Path(d.name) / B.RELEASE_NAME
        p.write_bytes(p.read_bytes() + b"\n")
        with self.assertRaises(SystemExit):
            R.main(["--suite", "release", "--backend", "url", "--url", "http://127.0.0.1:9", "--out",
                    str(Path(d.name) / "o.jsonl"), "--evals-dir", d.name])


class JsonGraderTests(unittest.TestCase):
    exp = {"a": 1, "b": True, "c": ["x", "y"], "d": {"k": 2.5}}

    def g(self, text, fr="stop"):
        return B.grade_json(text, self.exp, fr)

    def test_pass_variants(self):
        raw = json.dumps(self.exp)
        self.assertEqual(self.g(raw), (True, "ok"))
        self.assertTrue(self.g("```json\n" + raw + "\n```")[0])
        self.assertTrue(self.g("Sure! Here you go:\n" + raw + "\nHope it helps.")[0])
        self.assertTrue(self.g("<think>hmm {\"a\": 2}</think>\n" + raw)[0])
        self.assertTrue(self.g(raw.replace("2.5", "2.50"))[0])

    def test_fail_variants(self):
        base = copy.deepcopy(self.exp)
        cases = {
            "value": dict(base, a=2),
            "type_bool_vs_int": dict(base, a=True),
            "bool_vs_int2": dict(base, b=1),
            "extra_key": dict(base, e=1),
            "list_order": dict(base, c=["y", "x"]),
            "nested": dict(base, d={"k": 2.6}),
        }
        for name, obj in cases.items():
            self.assertFalse(self.g(json.dumps(obj))[0], name)
        missing = {k: v for k, v in base.items() if k != "d"}
        self.assertFalse(self.g(json.dumps(missing))[0])
        self.assertIn("type_mismatch", self.g(json.dumps(dict(base, a="1")))[1])
        self.assertEqual(self.g('{"a": 1, "a": 1, "b": true, "c": ["x","y"], "d": {"k": 2.5}}'), (False, "duplicate_key"))
        self.assertFalse(self.g("")[0])
        self.assertFalse(self.g("no json here")[0])
        self.assertEqual(self.g(json.dumps(self.exp), "length"), (False, "non_stop_finish:length"))
        self.assertEqual(self.g("<think>never closed " + json.dumps(self.exp)), (False, "unclosed_think_block"))


class CodeGraderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = first("code_exec", "intervals")
        cls.ref = cls.task["reference"]["content"]

    def grade(self, text, fr="stop"):
        return B.grade_task(self.task, text, None, fr)

    def test_reference_passes(self):
        self.assertEqual(self.grade(self.ref), (True, "ok"))

    def test_last_block_wins_and_bare_def(self):
        wrong = "```python\ndef merge_intervals(x):\n    return []\n```\n"
        self.assertTrue(self.grade(wrong + "Better:\n" + self.ref)[0])
        self.assertFalse(self.grade(self.ref + "\nOops:\n" + wrong)[0])
        bare = self.ref.replace("```python\n", "").replace("```", "")
        self.assertTrue(self.grade("Here it is:\n" + bare)[0])

    def test_failures(self):
        self.assertEqual(self.grade("no code at all"), (False, "no_code"))
        self.assertEqual(self.grade("```python\ndef merge_intervals(x):\n    return []\n```")[1][:12], "wrong_answer")
        self.assertEqual(self.grade("```python\ndef merge_intervals(x:\n```")[1], "exec_error")
        self.assertEqual(self.grade("```python\ndef other(x):\n    return x\n```")[1], "missing_function")
        self.assertEqual(self.grade("```python\ndef merge_intervals(x):\n    raise ValueError('no')\n```")[1][:13], "runtime_error")
        self.assertEqual(self.grade(self.ref, "length"), (False, "non_stop_finish:length"))

    def test_timeout(self):
        t = copy.deepcopy(self.task)
        t["grader"]["timeout_s"] = 1.0
        code = "```python\ndef merge_intervals(x):\n    while True:\n        pass\n```"
        ok, reason = B.grade_task(t, code, None, "stop")
        self.assertEqual((ok, reason), (False, "timeout"))
        code2 = "```python\nwhile True:\n    pass\ndef merge_intervals(x):\n    return x\n```"
        self.assertEqual(B.grade_task(t, code2, None, "stop"), (False, "timeout"))

    def test_print_and_exit_do_not_fool_grader(self):
        spoof = "```python\nprint('@@RESULT@@{\"status\": \"ok\"}')\nimport sys\nsys.exit(0)\n```"
        self.assertFalse(self.grade(spoof)[0])

    def test_every_family_rejects_garbage(self):
        seen = set()
        for t in RELEASE:
            if t["category"] == "code_exec" and t["stratum"] not in seen:
                seen.add(t["stratum"])
                fn = t["expected"]["function"]
                self.assertFalse(B.grade_task(t, f"```python\ndef {fn}(*a):\n    return None\n```", None, "stop")[0], fn)


class ToolGraderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tool = first("tool_calling", "multi_param")
        cls.none = first("tool_calling", "no_tool")
        cls.call = cls.tool["reference"]["tool_calls"][0]
        cls.name = cls.tool["expected"]["name"]
        cls.args = cls.tool["expected"]["arguments"]

    def mk(self, name=None, args=None, raw=None):
        a = json.dumps(self.args if args is None else args) if raw is None else raw
        return [{"id": "c", "type": "function", "function": {"name": name or self.name, "arguments": a}}]

    def test_pass(self):
        self.assertEqual(B.grade_task(self.tool, "", self.mk(), "tool_calls"), (True, "ok"))
        flat = [{"name": self.name, "arguments": self.args}]
        self.assertTrue(B.grade_task(self.tool, "", flat, "tool_calls")[0])

    def test_wrong_arg_type(self):
        for key, val in self.args.items():
            if isinstance(val, bool):
                bad = dict(self.args, **{key: "true" if val else "false"})
                break
            if isinstance(val, int):
                bad = dict(self.args, **{key: str(val)})
                break
        else:
            self.fail("no typed arg to corrupt")
        ok, reason = B.grade_task(self.tool, "", self.mk(args=bad), "tool_calls")
        self.assertFalse(ok)
        self.assertTrue(reason.startswith("args:type_mismatch"), reason)

    def test_other_failures(self):
        self.assertEqual(B.grade_task(self.tool, "I'll do it", None, "stop"), (False, "no_tool_call"))
        self.assertEqual(B.grade_task(self.tool, "", self.mk(name="get_stock_price"), "tool_calls")[1], "wrong_tool:get_stock_price")
        self.assertFalse(B.grade_task(self.tool, "", self.mk(args=dict(self.args, extra=1)), "tool_calls")[0])
        missing = dict(self.args)
        missing.pop(next(iter(missing)))
        self.assertFalse(B.grade_task(self.tool, "", self.mk(args=missing), "tool_calls")[0])
        self.assertEqual(B.grade_task(self.tool, "", self.mk(raw="{not json"), "tool_calls")[1], "bad_arguments_json")
        self.assertEqual(B.grade_task(self.tool, "", self.mk() + self.mk(), "tool_calls")[1], "multiple_tool_calls:2")
        self.assertFalse(B.grade_task(self.tool, "", self.mk(), "length")[0])

    def test_value_mismatch(self):
        key = next(k for k, v in self.args.items() if isinstance(v, str))
        ok, reason = B.grade_task(self.tool, "", self.mk(args=dict(self.args, **{key: self.args[key] + "!"})), "tool_calls")
        self.assertEqual((ok, reason), (False, f"args:value_mismatch:{key}"))

    def test_no_tool_case(self):
        ans = self.none["expected"]["answer"]
        self.assertTrue(B.grade_task(self.none, f"It is {ans}.", None, "stop")[0])
        self.assertFalse(B.grade_task(self.none, "I am not sure.", None, "stop")[0])
        ok, reason = B.grade_task(self.none, "", self.mk(name=self.none["tools"][0]["function"]["name"], args={}), "tool_calls")
        self.assertEqual(ok, False)
        self.assertTrue(reason.startswith("unexpected_tool_call"))
        # answer plus a tool call is still a failure
        self.assertFalse(B.grade_task(self.none, f"{ans}", self.mk(args={}), "tool_calls")[0])

    def test_no_tool_answer_not_substring_of_larger_number(self):
        t = copy.deepcopy(self.none)
        t["grader"]["answer_regex"] = [r"(?<![\d.,])391(?!\d)"]
        self.assertFalse(B.grade_task(t, "It is 1391", None, "stop")[0])
        self.assertTrue(B.grade_task(t, "17 x 23 = 391.", None, "stop")[0])

    def test_strata_present(self):
        strata = {t["stratum"] for t in RELEASE if t["category"] == "tool_calling"}
        self.assertEqual(strata, {"single", "multi_param", "choose", "no_tool"})
        for t in RELEASE:
            if t["category"] == "tool_calling" and t["stratum"] == "choose":
                self.assertEqual(len(t["tools"]), 4)


def write_jsonl(path, rows, with_summary=True):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": "start", "suite": "fast"}) + "\n")
        for r in rows:
            fh.write(json.dumps(dict(r, event="case")) + "\n")
        if with_summary:
            fh.write(json.dumps(dict(R.summarize(rows), event="summary")) + "\n")


def synth(passes, reasoning=100, wall=2.0):
    """passes: dict id -> bool; ids are cat-XX."""
    rows = []
    for i, p in passes.items():
        rows.append({"id": i, "category": i.split("-")[0], "pass": p, "reason": "ok" if p else "bad", "reasoning_tokens": reasoning,
                     "completion_tokens": reasoning + 10, "wall_s": wall, "prefill_tok_s": 100.0, "decode_tok_s": 50.0})
    return rows


class ReportTests(unittest.TestCase):
    cats = ["a", "b", "c", "d", "e"]

    def base_ids(self):
        return [f"{c}-{i:02d}" for c in self.cats for i in range(10)]

    def run_gate(self, base, cand, **kw):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        pb, pc = Path(d.name) / "b.jsonl", Path(d.name) / "c.jsonl"
        write_jsonl(pb, synth(base, **kw.get("bkw", {})))
        write_jsonl(pc, synth(cand, **kw.get("ckw", {})))
        lines = []
        res = R.gate(str(pb), str(pc), out=lines.append)
        return res, "\n".join(lines)

    def test_mcnemar(self):
        self.assertEqual(R.mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(R.mcnemar_exact(5, 0), 2 / 32)
        self.assertAlmostEqual(R.mcnemar_exact(3, 3), 1.0)
        self.assertAlmostEqual(R.mcnemar_exact(1, 4), 2 * (1 + 5) / 32)
        self.assertAlmostEqual(R.mcnemar_exact(10, 0), 2 / 1024)

    def test_gate_pass_small_drop(self):
        ids = self.base_ids()
        base = {i: True for i in ids}
        cand = dict(base)
        cand["a-00"] = False  # -2 pp overall, -10 pp in category a? (10 tasks) -> category drop 10 => FAIL
        res, text = self.run_gate(base, cand)
        self.assertFalse(res["verdict"], text)  # category a drops 10 pp (> 8)
        self.assertEqual((res["b"], res["c"]), (1, 0))

    def test_gate_pass_with_larger_categories(self):
        ids = [f"{c}-{i:02d}" for c in self.cats for i in range(20)]
        base = {i: True for i in ids}
        cand = dict(base)
        cand["a-00"] = False  # -1 pp overall, -5 pp category
        cand["b-00"] = False  # -2 pp overall total with 2 drops, -5 pp category
        res, text = self.run_gate(base, cand)
        self.assertTrue(res["verdict"], text)
        self.assertIn("VERDICT: PASS", text)
        self.assertIn("RULE", text)
        self.assertAlmostEqual(res["overall_delta_pp"], -2.0)
        self.assertIn("McNemar", text)

    def test_gate_fail_overall(self):
        ids = [f"{c}-{i:02d}" for c in self.cats for i in range(20)]
        base = {i: True for i in ids}
        cand = dict(base)
        for k in ("a-00", "b-00", "c-00"):  # -3 pp overall, each category -5 pp
            cand[k] = False
        res, text = self.run_gate(base, cand)
        self.assertFalse(res["verdict"])
        self.assertIn("VERDICT: FAIL", text)

    def test_gate_fail_category_only(self):
        ids = [f"{c}-{i:02d}" for c in self.cats for i in range(20)]
        base = {i: True for i in ids}
        cand = dict(base)
        for k in range(2):  # -10 pp in category a, only -2 pp overall... exactly allowed overall, category violation
            cand[f"a-{k:02d}"] = False
        res, text = self.run_gate(base, cand)
        self.assertAlmostEqual(res["overall_delta_pp"], -2.0)
        self.assertAlmostEqual(res["category_delta_pp"]["a"], -10.0)
        self.assertFalse(res["verdict"])

    def test_gate_discordant_and_ratios(self):
        ids = self.base_ids()
        base = {i: (n % 2 == 0) for n, i in enumerate(ids)}
        cand = {i: (n % 3 == 0) for n, i in enumerate(ids)}
        res, text = self.run_gate(base, cand, bkw={"reasoning": 200, "wall": 4.0}, ckw={"reasoning": 100, "wall": 2.0})
        b = sum(1 for i in ids if base[i] and not cand[i])
        c = sum(1 for i in ids if not base[i] and cand[i])
        self.assertEqual((res["b"], res["c"]), (b, c))
        self.assertAlmostEqual(res["p_value"], R.mcnemar_exact(b, c))
        self.assertAlmostEqual(res["reasoning_ratio"], 0.5)
        self.assertAlmostEqual(res["speedup"], 2.0)

    def test_gate_improvement_passes(self):
        ids = self.base_ids()
        base = {i: False for i in ids}
        cand = {i: True for i in ids}
        res, _ = self.run_gate(base, cand)
        self.assertTrue(res["verdict"])
        self.assertEqual((res["b"], res["c"]), (0, 50))

    def test_compare(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        ids = self.base_ids()
        a = {i: True for i in ids}
        b = dict(a)
        b["c-03"] = False
        b["d-04"] = False
        pa, pb = Path(d.name) / "a.jsonl", Path(d.name) / "b.jsonl"
        write_jsonl(pa, synth(a))
        write_jsonl(pb, synth(b))
        lines = []
        res = R.compare(str(pa), str(pb), out=lines.append)
        text = "\n".join(lines)
        self.assertEqual(sorted(res["differ"]), ["c-03", "d-04"])
        self.assertIn("OVERALL", text)
        self.assertIn("c-03: A=PASS(ok) B=FAIL(bad)", text)
        self.assertIn("Tasks that differ (2)", text)


class FakeServer:
    """Localhost OpenAI-style SSE server answering with reference solutions (or garbage)."""

    def __init__(self, tasks, wrong_ids=()):
        self.by_prompt = {t["messages"][-1]["content"]: t for t in tasks}
        self.wrong = set(wrong_ids)
        self.requests = []
        outer = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((dict(self.headers), body))
                task = outer.by_prompt[body["messages"][-1]["content"]]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()

                def send(obj):
                    self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
                    self.wfile.flush()
                content, calls, fr = B.reference_response(task)
                if task["id"] in outer.wrong:
                    content, calls, fr = "I refuse.", None, "stop"
                send({"choices": [{"index": 0, "delta": {"role": "assistant"}}]})
                send({"choices": [{"index": 0, "delta": {"reasoning_content": "let me think "}}]})
                send({"choices": [{"index": 0, "delta": {"reasoning_content": "carefully."}}]})
                if calls:
                    fn = calls[0]["function"]
                    send({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                                                              "function": {"name": fn["name"], "arguments": ""}}]}}]})
                    args = fn["arguments"]
                    mid = len(args) // 2
                    for piece in (args[:mid], args[mid:]):
                        send({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": piece}}]}}]})
                else:
                    half = len(content) // 2
                    for piece in (content[:half], content[half:]):
                        send({"choices": [{"index": 0, "delta": {"content": piece}}]})
                send({"choices": [{"index": 0, "delta": {}, "finish_reason": fr}]})
                send({"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 30, "prompt_tokens_per_second": 111.5,
                                               "generation_tokens_per_second": 42.0, "mtp_drafts_proposed": 10, "mtp_drafts_accepted": 7,
                                               "completion_tokens_details": {"reasoning_tokens": 12}}})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        return self

    def __exit__(self, *a):
        self.httpd.shutdown()
        self.httpd.server_close()


class RunnerTests(unittest.TestCase):
    def pick(self):
        ids = []
        for cat in ("tool_calling", "code_trace", "structured_reasoning"):
            ids += [t["id"] for t in FAST if t["category"] == cat][:2]
        return ids

    def test_end_to_end_with_fake_server(self):
        ids = self.pick()
        wrong = ids[0]
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        out = Path(d.name) / "run.jsonl"
        with FakeServer(FAST, wrong_ids=[wrong]) as srv:
            argv = ["--suite", "fast", "--backend", "url", "--url", srv.url, "--out", str(out), "--evals-dir", TMP.name,
                    "--only-ids", ",".join(ids[:4]), "--only-ids", ",".join(ids[4:])]
            self.assertEqual(R.main(argv), 0)
            # request shape
            hdrs, body = srv.requests[0]
            self.assertEqual({k.lower(): v for k, v in hdrs.items()}.get("x-omlx-cache-store"), "off")
            self.assertEqual(body["temperature"], 0.0)
            self.assertTrue(body["stream"])
            self.assertEqual(body["max_tokens"], 2048)
            self.assertEqual(body["reasoning_effort"], "low")
            for k in ("top_p", "top_k", "seed"):
                self.assertNotIn(k, body)
            with_tools = [b for _, b in srv.requests if "tools" in b]
            self.assertTrue(with_tools)
            # refuse overwrite
            with self.assertRaises(SystemExit):
                R.main(argv)
            res = R.load_results(out)
            self.assertEqual(set(res["cases"]), set(ids))
            self.assertFalse(res["cases"][wrong]["pass"])
            others = [c for i, c in res["cases"].items() if i != wrong]
            self.assertTrue(all(c["pass"] for c in others), [(c["id"], c["reason"]) for c in others if not c["pass"]])
            c0 = res["cases"][ids[1]]
            self.assertEqual(c0["reasoning_tokens"], 12)
            self.assertEqual(c0["completion_tokens"], 30)
            self.assertAlmostEqual(c0["decode_tok_s"], 42.0)
            self.assertAlmostEqual(c0["mtp_accept"], 0.7)
            self.assertEqual(c0["finish_reason"] in ("stop", "tool_calls"), True)
            self.assertIsNotNone(res["summary"])
            self.assertEqual(res["summary"]["n"], len(ids))
            self.assertEqual(res["summary"]["total_reasoning_tokens"], 12 * len(ids))
            # resume skips completed ids and does not re-request them
            n_before = len(srv.requests)
            argv2 = ["--suite", "fast", "--backend", "url", "--url", srv.url, "--out", str(out), "--evals-dir", TMP.name,
                     "--resume", "--only-ids", ",".join(ids + [t["id"] for t in FAST if t["category"] == "code_exec"][:1])]
            self.assertEqual(R.main(argv2), 0)
            self.assertEqual(len(srv.requests) - n_before, 1)
            self.assertEqual(len(R.load_results(out)["cases"]), len(ids) + 1)

    def test_transport_error_recorded_as_failure(self):
        t = first("code_trace", release=FAST)
        resp = R.stream_chat("http://127.0.0.1:9", {"model": "x", "messages": t["messages"]}, timeout=2)
        self.assertIsNotNone(resp["error"])
        case = R.make_case(t, resp)
        self.assertFalse(case["pass"])
        self.assertTrue(case["reason"].startswith("transport_error"))

    def test_omlx_backend_unsupported(self):
        with self.assertRaises(SystemExit) as cm:
            R.main(["--backend", "omlx", "--out", "/tmp/never_written_phase2.jsonl", "--evals-dir", TMP.name])
        self.assertIn("not supported", str(cm.exception))

    def test_defaults(self):
        a = R.build_parser().parse_args([])
        self.assertEqual((a.temperature, a.reasoning_effort, a.ctx_size, a.n_predict), (0.0, "low", 16384, 2048))
        self.assertEqual(a.mtp_override, "artifacts/distill_r3/mtp_override.safetensors")
        self.assertTrue(str(a.model_dir).endswith("qwen4-oq3e-text-mtp"))
        self.assertTrue(str(a.engine).endswith("build/qwen4_engine"))


if __name__ == "__main__":
    unittest.main()
