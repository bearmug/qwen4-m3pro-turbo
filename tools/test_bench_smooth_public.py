# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
from collections import Counter

import pytest

import bench_smooth_public as bench


@pytest.mark.parametrize(("output", "response", "expected"), [
    ("[1, 2]", "[ANSWER][1, 2][/ANSWER]", True),
    ("[1, 2]", "[ANSWER][1, 3][/ANSWER]", False),
    ("'🙂'", '```python\n"🙂"\n```', True),
    ("None", "```text\nFalse\n```\n```python\nNone\n```", True),
    ("{'a': (1, 2)}", r"\boxed{{'a': (1, 2)}}", True),
    ("'}'", r"\boxed{'}'}", True),
    ("(1, [1.01])", "[ANSWER](1, [1.0100005])[/ANSWER]", True),
    ("(1, [1.01])", "[ANSWER](1, [1.01001])[/ANSWER]", False),
    ("(1, 2)", "[1, 2]", False),
    ("1", "True", False),
    ("'a b'", "'a  b'", False),
    ("raw text", "[ANSWER]\r\nraw text\r\n[/ANSWER]", True),
    ("[1]", "[ANSWER][1][/ANSWER] then [ANSWER][2][/ANSWER]", False),
    ("4", "[ANSWER]2 + 2[/ANSWER]", False),
])
def test_grade_crux(output, response, expected):
    assert bench.grade_crux({"output": output}, response)[0] is expected


def test_humaneval_plus_non_bmp_source_and_plus_inputs():
    task = {"eval": {"type": "humaneval_plus", "entry_point": "mark", "prompt": "def mark(n):\n",
                     "canonical_solution": "    return '🧪' * n\n",
                     "test": "def check(candidate):\n    assert candidate(1) == '🧪'\n",
                     "inputs": [[0], [1], [3]], "atol": 0}}
    assert bench.grade_dev(task, "```python\ndef mark(n):\n    return '🧪' * n\n```") == (True, "ok")
    ok, reason = bench.grade_dev(task, "```python\ndef mark(n):\n    return '🧪'\n```")
    assert not ok and "plus_input mismatch" in reason
    assert bench.grade_dev(task, "<think>not closed", "length") == (False, "unclosed_think_block")
    assert bench.grade_dev(task, "", "length") == (False, "non_stop_finish:length")


@pytest.mark.parametrize(("suite", "answer", "text", "finish", "ok"), [
    ("gpqa120", "C", "<think>Final Answer: B</think> Final Answer: **C**", "stop", True),
    ("gpqa120", "B", r"Previous guess \boxed{B}. Final Answer: C", "stop", False),
    ("gpqa120", "C", "Final Answer: C", "length", True),
    ("mmlu180", "J", r"\boxed{J}", "stop", True),
    ("mmlu180", "A", "I don't know.", "stop", False),
])
def test_multiple_choice(suite, answer, text, finish, ok):
    assert bench.grade(suite, {"answer": answer}, {"content": text}, finish)[0] is ok


def test_ifeval_requires_every_constraint_and_stop():
    task = {"instruction_id_list": ["detectable_format:title", "length_constraints:number_words", "punctuation:no_comma"],
            "kwargs": [{}, {"num_words": 4, "relation": "at least"}, {}]}
    assert bench.grade("ifeval60", task, {"content": "<<A Title>>\nRead this today."}, "stop") == (True, "ok")
    assert bench.grade("ifeval60", task, {"content": "<<A Title>>,"}, "stop") == (
        False, "failed:length_constraints:number_words,punctuation:no_comma")
    assert bench.grade("ifeval60", task, {}, "length") == (False, "non_stop:length")


def test_bfcl_unordered_calls_exact_keys_optional_parameters_and_tolerance():
    task = {"ground_truth": [{"add": {"value": [2.0], "note": ["", None]}}, {"clear": {}}]}
    def message(args, count=2):
        return {"tool_calls": [{"function": {"name": "clear", "arguments": {}}},
                               {"function": {"name": "add", "arguments": args}}][:count]}
    assert bench.grade("bfcl120", task, message('{"value": 2.00001}'), "tool_calls") == (True, "ok")
    assert bench.grade_bfcl(task, message({"value": 2.0, "extra": 1}), "tool_calls") == (False, "mismatch:add")
    assert bench.grade_bfcl(task, message("{oops"), "tool_calls") == (False, "bad_json_args")
    assert bench.grade_bfcl(task, message({}, 1), "tool_calls") == (False, "count_mismatch:1!=2")
    assert bench.grade_bfcl(task, {}, "stop") == (False, "no_tool_calls:stop")


@pytest.mark.parametrize("category", ["aime", "math500"])
def test_dev_integer_graders(category):
    task = {"category": category, "eval": {"type": "aime", "answer": 1234}}
    assert bench.grade_dev(task, r"\boxed{8} then \boxed{\text{1,234}}") == (True, "ok")
    assert bench.grade_dev(task, "from 999, we get 1234") == (True, "ok")
    assert bench.grade_dev(task, r"\boxed{234}") == (False, "wrong:234!=1234")
    assert bench.grade_dev(task, r"\boxed{1234}", "length") == (False, "non_stop_finish:length")


def test_livecodebench_function_and_stdin():
    function = {"eval": {"type": "livecodebench", "starter_code": "class Solution:", "func_name": "add",
                         "tests": [{"input": "1\n2\n", "output": "3"}]}}
    stdin = {"eval": {"type": "livecodebench", "tests": [{"input": "2\n", "output": "4\n"}]}}
    assert bench.grade_dev(function, "```python\nclass Solution:\n    def add(self, a, b): return a + b\n```") == (True, "ok")
    assert bench.grade_dev(stdin, "print(2 * int(input()))") == (True, "ok")
    assert bench.grade_dev(stdin, "print(input())") == (False, "wrong_answer@0")


def test_mcnemar_exact_and_paired_bootstrap():
    assert bench.mcnemar_exact([True]*5, [False]*5) == 0.0625
    assert bench.mcnemar_exact([True]+[False]*5, [False]+[True]*5) == 0.21875
    assert bench.mcnemar_exact([True, False], [True, False]) == 1
    assert bench.mcnemar_exact([False]+[True]*5, [True]+[False]*5) == 0.21875
    assert bench.paired_bootstrap_ci([True, False], [True, False]) == (0, 0)
    assert bench.paired_bootstrap_ci([True]*6, [False]*6) == (-1, -1)
    a, b = [False]*8, [True]*4+[False]*4
    assert bench.paired_bootstrap_ci(a, b) == (0.125, 0.875)
    assert bench.paired_bootstrap_ci(a, b[::-1]) == bench.paired_bootstrap_ci(a, b)
    with pytest.raises(ValueError):
        bench.mcnemar_exact([True], [])
    with pytest.raises(ValueError):
        bench.paired_bootstrap_ci([], [])


def fixture_dataset():
    gpqa = [{"question": f"Question {i}?", "answer": "A"} for i in range(198)]
    mmlu = [{"question_id": 100*c + j, "question": f"Question {c}/{j}?", "options": ["a", "b"],
             "answer": "B", "category": category}
            for c, category in enumerate(sorted(bench.MMLU_CATEGORIES)) for j in range(40)]
    crux = [{"id": f"sample_{i}", "code": "def f(x): return x", "input": str(i), "output": str(i)}
            for i in range(800)]
    cached_gpqa = [bench.gpqa_task(i, gpqa[i]) for i in reversed(range(0, 120, 2))]
    cached_mmlu = [bench.mmlu_task(r) for r in mmlu if r["question_id"] % 100 < 5][:60]
    cached_ifeval = [{"id": f"ifeval_{i}", "suite": "ifeval", "category": "instructions", "prompt": "Hi"}
                     for i in range(60)]
    bfcl = [{"id": f"bfcl_{i}", "category": "simple"} for i in range(120)]
    dev = [{"id": f"dev_{c}_{i}", "category": c, "split": "val"}
           for c, count in bench.DEV_COUNTS.items() for i in range(count)]
    train = {"id": "never_select", "category": "aime", "split": "train"}
    inputs = (cached_gpqa + cached_mmlu + cached_ifeval, bfcl, [train] + dev, gpqa, mmlu, crux)
    return bench.assemble_dataset(*inputs), inputs


def assert_dataset(dataset, adapter, bfcl, dev):
    bench.validate_dataset(dataset)
    assert dataset["seed"] == 20261217
    assert dataset["n"] == len(dataset["tasks"]) == 600
    assert {s: len(ids) for s, ids in dataset["suites"].items()} == bench.COUNTS
    assert len({t["id"] for t in dataset["tasks"] + dataset["controls"]}) == 616
    for s, base in (("gpqa120", "gpqa_diamond"), ("mmlu180", "mmlu_pro"), ("ifeval60", "ifeval")):
        cached = [t for t in adapter if t["suite"] == base]
        group = [t for _, t in bench.select_tasks(dataset, s)]
        assert group[:60] == cached
        assert {t["id"] for t in group[60:]}.isdisjoint(t["id"] for t in cached)
        assert {t["prompt"] for t in group[60:]}.isdisjoint(t["prompt"] for t in cached)
    assert [t for _, t in bench.select_tasks(dataset, "bfcl120")] == bfcl
    assert [t for _, t in bench.select_tasks(dataset, "dev_val60")] == [t for t in dev if t["split"] == "val"]
    assert len(list(bench.select_tasks(dataset, "all,gpqa60,bfcl120"))) == 616
    assert [t for _, t in bench.select_tasks(dataset, "gpqa60")] == [t for t in adapter if t["suite"] == "gpqa_diamond"]
    assert len(list(bench.select_tasks(dataset, "gpqa60,gpqa120"))) == 120
    mmlu_counts = Counter(t["category"] for _, t in bench.select_tasks(dataset, "mmlu180"))
    assert set(mmlu_counts) == bench.MMLU_CATEGORIES and len(mmlu_counts) == 14
    assert Counter(mmlu_counts.values()) == {12: 2, 13: 12}
    assert {t["id"] for t in dataset["tasks"]}.isdisjoint(t["id"] for t in dev if t["split"] == "train")
    assert all(t["code"] in t["prompt"] and t["input"] in t["prompt"] and "[ANSWER]" in t["prompt"]
               for _, t in bench.select_tasks(dataset, "crux60"))
    for t in dataset["controls"]:
        assert (len(t["prompt"]) > 9000) == t["category"].endswith("long")


def test_deterministic_schema_strata_and_disjointness():
    dataset, inputs = fixture_dataset()
    assert dataset == bench.assemble_dataset(*inputs)
    assert_dataset(dataset, *inputs[:3])
    dataset["tasks"][-1]["id"] = dataset["tasks"][0]["id"]
    with pytest.raises(ValueError, match="duplicate IDs"):
        bench.validate_dataset(dataset)


def test_frozen_dataset_if_built():
    if not bench.DATASET.exists():
        pytest.skip("build the network-backed artifact to verify its manifest and retained rows")
    raw = bench.DATASET.read_bytes()
    assert bench.MANIFEST.read_text().split() == [hashlib.sha256(raw).hexdigest(), bench.DATASET.name]
    assert_dataset(json.loads(raw), bench.read_tasks(bench.ROOT / "artifacts/public_adapter_ab_180.json"),
                   bench.read_tasks(bench.ROOT / "artifacts/public_bfcl_v3_120.json"),
                   bench.read_tasks(bench.ROOT / "evals/dev_hard_200.json"))


def test_rows_pagination_rejects_gaps(monkeypatch):
    def page(dataset, offset, length):
        assert dataset == "sample"
        return {"num_rows_total": 201, "rows": [{"row_idx": i, "row": {"i": i}}
                                                for i in range(offset, offset + length)]}
    monkeypatch.setattr(bench, "fetch_page", page)
    assert bench.fetch_rows("sample", 201) == [{"i": i} for i in range(201)]
    monkeypatch.setattr(bench, "fetch_page", lambda *a: {"num_rows_total": 201, "rows": []})
    with pytest.raises(ValueError, match="unexpected row count"):
        bench.fetch_rows("sample", 201)


def test_runner_resume_controls_and_comparison(tmp_path, monkeypatch, capsys):
    dataset, _ = fixture_dataset()
    data = tmp_path / "dataset.json"
    manifest = tmp_path / "SHA256"
    raw = json.dumps(dataset).encode()
    data.write_bytes(raw)
    manifest.write_text(f"{hashlib.sha256(raw).hexdigest()}  {data.name}\n")
    monkeypatch.setattr(bench, "DATASET", data)
    monkeypatch.setattr(bench, "MANIFEST", manifest)
    requests = []
    swap = iter(["used = 0.5G", "used = 515M", "used = 520M"])
    monkeypatch.setattr(bench.subprocess, "check_output", lambda *a, **k: next(swap))

    def http(url, payload=None, headers=None, timeout=None):
        if url.endswith("/health"):
            return {"rss_mib": 800, "phys_footprint_mib": 850, "metal_allocated_mib": 600}
        if url.endswith("/v1/models"):
            return {"data": [{"id": "mock"}]}
        assert url.endswith("/v1/chat/completions")
        assert headers["X-oMLX-Cache-Store"] == "off"
        requests.append(payload)
        if len(requests) == 2:
            raise TimeoutError("mock outage")
        control = payload.get("enable_thinking") is False
        return {"choices": [{"index": 1, "message": {"content": "Final Answer: D"}, "finish_reason": "stop"},
                            {"index": 0, "message": {"content": "Final Answer: A"},
                             "finish_reason": "length" if control else "stop"}],
                "usage": {"completion_tokens": 512 if control else 49, "prompt_tokens": 100,
                          "time_to_first_token": 0.1, "generation_tokens_per_second": 40,
                          "completion_tokens_details": {"reasoning_tokens": 10}, "mtp_drafts_proposed": 10,
                          "mtp_drafts_accepted": 8, "think_budget_forced": not control,
                          "quorum_stopped": not control, "quorum_lanes_cancelled": int(not control)}}
    monkeypatch.setattr(bench, "request_json", http)
    log = tmp_path / "results.jsonl"
    args = ["--run", "--out", str(log), "--slice", "gpqa60,controls16", "--no-cache", "--n", "2",
            "--temperature", "0.5", "--think-budget-reserve", "32", "--think-loop-window", "0",
            "--think-loop-min", "20", "--think-loop-min-span", "9", "--think-loop-rep", "3",
            "--max-tokens-override", "256", "--quorum-mode", "mcq", "--quorum-min-agree", "2"]
    assert bench.main(args) == 1
    assert len(bench.latest_cases(bench.read_events(log))) == 1
    with log.open("ab") as f:
        f.write(b'{"event": "case"')
    assert bench.main(args) == 0
    assert len(requests) == 77
    assert bench.main(args) == 0  # Nothing is reissued on a completed resume.
    events = bench.read_events(log)
    assert events[-1]["scored"] == events[-1]["passed"] == 60
    assert events[-1]["remaining"] == 0
    assert events[-1]["after"]["health"]["metal_allocated_mib"] == 600
    assert bench.swap_delta(events) == 8
    case = next(iter(bench.latest_cases(events).values()))
    assert case["pass"] is True and case["mtp_accept"] == 0.8
    assert case["ttft_s"] == 0.1 and case["reasoning_tokens"] == 10
    assert case["quorum_stopped"] and case["quorum_lanes_cancelled"] == 1
    payload = requests[0]
    assert payload["max_tokens"] == 256 and payload["n"] == 2 and payload["temperature"] == 0.5
    assert payload["think_loop_min_tokens"] == 20 and payload["think_loop_repeat_12gram"] == 3
    assert payload["think_loop_window"] == 0 and payload["think_loop_min_span"] == 9
    assert payload["quorum_mode"] == "mcq" and payload["quorum_min_agree"] == 2
    for payload in requests[-16:]:
        assert payload["max_tokens"] == 512 and payload["n"] == 1 and payload["temperature"] == 0
        assert "quorum_mode" not in payload and "think_loop_window" not in payload
    assert bench.main(["--compare", str(log), str(log)]) == 0
    report = capsys.readouterr().out
    assert "paired=76" in report and "| overall | 60 | 100.00/100.00 |" in report
    assert "8.00, B=8.00" in report and "Controls reaching 512 tokens (A/B): 16/16" in report


def test_performance_uses_token_weighted_harmonic_mean():
    rows = [{"wall_s": 4, "finish_reason": "stop", "completion_tokens": 100, "decode_tok_s": 50},
            {"wall_s": 8, "finish_reason": "length", "completion_tokens": 120, "decode_tok_s": 20,
             "think_budget_forced": True}]
    assert bench.performance(rows) == {"wall": 12, "length": 1, "forced": 1, "median": 35, "aggregate": 27.5}
