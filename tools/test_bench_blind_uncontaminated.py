# SPDX-License-Identifier: Apache-2.0
"""Offline verification. Run the benchmark's --build first to freeze the inputs."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys

import pytest

import bench_blind_uncontaminated as bench
from bench_adapter_ab_public import grade_ifeval


@pytest.fixture(scope="module")
def frozen():
    if not bench.DATASET.exists() or not bench.MANIFEST.exists():
        pytest.skip(f"{bench.DATASET} not built locally; run tools/bench_blind_uncontaminated.py --build first")
    return bench.load_frozen()[0]


def test_frozen_manifest_and_strata(frozen):
    assert frozen["seed"] == 2026121799
    assert frozen["n"] == 380
    assert Counter(t["suite"] for t in frozen["tasks"]) == bench.COUNTS
    assert Counter(t["category"] for t in frozen["tasks"] if t["suite"] == "bbh60") == dict.fromkeys(bench.BBH, 10)
    assert Counter(t["category"] for t in frozen["tasks"] if t["suite"] == "mmlu70") == dict.fromkeys(bench.MMLU, 5)
    assert Counter(t["level"] for t in frozen["tasks"] if t["suite"] == "math60") == {4: 30, 5: 30}
    assert frozen["audit"]["gpqa_eligible"] == 78
    assert frozen["audit"]["files"] == list(bench.BANNED)
    assert all(t["max_tokens"] == (4096 if t["suite"] in {"gpqa70", "mmlu70", "math60"} else 2048)
               for t in frozen["tasks"])
    assert len(list(bench.select_tasks(frozen["tasks"], "gpqa35,math15,bbh60"))) == 110
    assert len(list(bench.select_tasks(frozen["tasks"], "gpqa35,gpqa70,math15"))) == 85
    assert len(list(bench.select_tasks(frozen["tasks"], "all"))) == 380
    with pytest.raises(ValueError, match="Unknown slice"):
        list(bench.select_tasks(frozen["tasks"], "unknown"))


@pytest.mark.parametrize("prior", bench.BANNED)
def test_zero_id_and_text_overlap(frozen, prior):
    if not (bench.ROOT / prior).exists():
        pytest.skip(f"optional local prior artifact {prior} not present")
    ids, hashes, present = bench.collect_banned(paths=[prior])
    assert present == [prior] and ids and hashes
    assert not set.union(*(bench.task_keys(t)[0] for t in frozen["tasks"])) & ids
    assert not set.union(*(bench.task_keys(t)[1] for t in frozen["tasks"])) & hashes
    assert bench.overlap(frozen["tasks"], ids, hashes) == 0


def test_audit_aliases_wrappers_and_text_normalization(tmp_path):
    prior = [{"id": "v5_mmlu_777", "messages": [{"role": "user", "content": "Unrelated"}]},
             {"id": "dev_math500_test_algebra_15_json", "messages": [{"role": "user", "content":
               "Solve the following math problem. The final answer is an integer. Put it in \\boxed{}.\n\n"
               "Some  math\n with cafe\u0301."}]}]
    (tmp_path / "prior.json").write_text(json.dumps({"tasks": prior}), encoding="utf-8")
    ids, hashes, files = bench.collect_banned(tmp_path, ["prior.json", "missing.json"])
    assert files == ["prior.json"]
    assert "mmlu_pro_777" in ids
    assert "dev_math500_test_algebra_15_json" in set(bench.id_keys("test/algebra/15.json"))
    assert bench.text_sha("Some math with café.") in hashes
    probes = [{"id": "mmlu_pro_777", "prompt": "Totally different"},
              {"id": "new", "unique_id": "test/algebra/15.json", "prompt": "Different again"},
              {"id": "elsewhere", "prompt": "Different wrapper", "problem": "Some math with café."},
              {"id": "safe", "prompt": "No match"}]
    assert bench.overlap(probes, ids, hashes) == 3


def test_all_60_canonical_mbpp_pass(frozen):
    import numpy

    assert numpy.__version__ and sys.executable
    tasks = [t for t in frozen["tasks"] if t["suite"] == "mbpp60"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        grades = list(pool.map(lambda t: bench.grade_task(t, f"```python\n{t['canonical_code']}\n```"), tasks))
    assert len(tasks) == 60
    assert [(t["id"], grade[2]) for t, grade in zip(tasks, grades) if not grade[1]] == []


def test_mbpp_grade_and_containment(tmp_path):
    forbidden = tmp_path / "private.txt"
    forbidden.write_text("private", encoding="utf-8")
    task = dict(suite="mbpp60", test_imports=["import math"], test="assert f() == 'λ' * int(math.sqrt(4))")
    assert bench.grade_task(task, "```python\ndef f(): return 'λλ'\n```")[1]
    assert not bench.grade_task(task, "```python\ndef f(): return 'λ'\n```")[1]
    assert not bench.grade_task(task, "```python\ndef f(): return '\ud800'\n```")[1]
    assert bench.grade_task(task, "```python\ndef f(): return 'λλ'\n```\n```python\nprint(f())\n```")[1]
    assert not bench.grade_task(task, "no code fence at all")[1]
    assert bench.extract_bbh("Step 3\n\nFinal Answer: **False**") == "False"
    assert bench.extract_bbh("Conclusion:\n**Final Answer:** (B)") == "B"
    assert not bench.grade_task(task, "```python\nimport sys\nsys.exit(73)\n```")[1]
    containment = dict(test_imports=[], test="assert f()")
    code = ("import socket, subprocess\ndef f():\n"
            f"    for attempt in (lambda: open({str(forbidden)!r}).read(),\n"
            "                    lambda: open('side-effect', 'w'),\n"
            "                    lambda: socket.socket().bind(('127.0.0.1', 0)),\n"
            "                    lambda: subprocess.run(['/bin/true'], check=True)):\n"
            "        try:\n            attempt()\n        except OSError:\n            pass\n"
            "        else:\n            return False\n    return True\n")
    assert bench.grade_mbpp(containment, code) == (True, "ok")


def test_mbpp_timeout_and_same_interpreter(monkeypatch):
    def timeout(cmd, **kwargs):
        assert cmd[3] == sys.executable
        assert kwargs["timeout"] == 15
        assert Path(cmd[-1]).read_text(encoding="utf-8") == "import math\n\nx = 'é'\n\nassert x"
        raise subprocess.TimeoutExpired(cmd, 15)

    monkeypatch.setattr(bench.subprocess, "run", timeout)
    assert bench.grade_mbpp(dict(test_imports=["import math"], test="assert x"), "x = 'é'") == (False, "timeout")


@pytest.mark.parametrize("target,reply,good", [
    ("True", "Step 1.\nFinal Answer: true", True), ("False", "Final Answer: False.", False),
    ("Yes", "Final Answer: Yes", True), ("No", "Final Answer: none", False),
    ("(E)", "Final Answer: (E)", True), ("(A)", "Final Answer: A", True),
    ("(A)", "Final Answer: (A) or (B)", False), ("(B)", "(B)", False),
    ("Yes", "Final Answer: Yes\nMore prose", False), ("(A)", "Final Answer: F", False),
])
def test_bbh(target, reply, good):
    assert bench.grade_task(dict(suite="bbh60", answer=target), reply)[1] is good


@pytest.mark.parametrize("suite,target", [("gpqa70", "D"), ("mmlu70", "J")])
def test_mcq_grading(suite, target):
    task = dict(suite=suite, answer=target)
    assert bench.grade_task(task, f"<think>Answer: B</think>Final Answer: {target}")[1]
    assert not bench.grade_task(task, f"Answer: {target}", "length")[1]
    assert not bench.grade_task(task, f"<think>Final Answer: {target}")[1]
    assert not bench.grade_task(task, f"Maybe {target} looks good.")[1]


def test_strict_ifeval_reuse(frozen):
    task = dict(suite="ifeval60", instruction_id_list=["punctuation:no_comma", "startend:quotation"], kwargs=[{}, {}])
    for response, good in [('"Quote me"', True), ('"Quote, me"', False), ('Quote me', False)]:
        assert bench.grade_task(task, response)[1:] == grade_ifeval(response, task["instruction_id_list"], task["kwargs"])
        assert bench.grade_task(task, response)[1] is good
    for task in frozen["tasks"]:
        if task["suite"] == "ifeval60":
            assert set(task["instruction_id_list"]) <= bench.SUPPORTED_IFEVAL
            assert len(task["instruction_id_list"]) == len(task["kwargs"])


@pytest.mark.parametrize("expected,body,good", [
    ("19", "0019", True), ("19", "19x", False), (r"\frac{3}{2}", "1.5", True),
    (r"\frac{1}{2}", r"\frac12", True), ("1/2", "0.49", False),
    (r"2\sqrt{5}", r"\sqrt{20}", True), ("2x + 3x", "5x", True),
    (r"(-\infty, 2) \cup (3, \infty)", r"(3,\infty)\cup(-\infty,2)", True),
    ("(1,2)", "[1,2]", False), ("(1,2)", "(2,1)", False),
    (r"\begin{pmatrix} 1/5 \\ -18/5 \end{pmatrix}", r"\begin{bmatrix}0.2\\-3.6\end{bmatrix}", True),
    (r"36^\circ", "36°", True), ("x=2", "2x=4", True), ("x=2", "x=4", False),
    ("19", "__import__('os')", False),
])
def test_math_grading(expected, body, good):
    task = dict(suite="math60", answer=expected)
    assert bench.grade_task(task, "Work... " + r"\boxed{" + body + "}")[1] is good
    assert not bench.grade_task(task, f"Final Answer: {expected}")[1]
    assert not bench.grade_task(task, r"\boxed{" + body + "}", "length")[1]


def test_all_frozen_math_references(frozen):
    for t in frozen["tasks"]:
        if t["suite"] == "math60":
            assert bench.grade_task(t, r"\boxed{" + t["answer"] + "}")[1], t["id"]


EXTRACT_CASES = [
    ("", "", ""), ("Some text A is plausible", "", ""), ("Final Answer: b", "", ""),
    ("Final Answer:\n B prose", "", ""), ("Final Answer: Banana", "", ""),
    ("Final Answer: **[choice option (D)**", "D", ""), ("Final Answer: C\nAnswer: D", "C", ""),
    ("Answer is A. Answer is bad.", "", ""), ("Answer is A. Answer is D.", "D", ""),
    ("Answer: Jé", "J", ""), ("Answer: I_", "I", ""), ("Answer: J9", "", ""),
    ("bla\n \t**`($E$).`**\r\n\t", "E", ""), ("\u00a0C\u00a0", "", ""),
    ("Answer:" + " " * 24 + "A trailing", "A", ""), ("Answer:" + " " * 25 + "A trailing", "", ""),
    (r"Final Answer: J but \boxed{\text{(B)}}", "B", "(B)"), (r"\boxed{C: choice}", "C", "C: choice"),
    (r"\boxed{D} and last \boxed{", "", ""), (r"\boxed {A}", "", ""),
    (r"\boxed{\frac{1}{2}}", "", r"\frac{1}{2}"), (r"\boxed{ \mathrm{ $00019$ } }", "", "19"),
    (r"\boxed{000}", "", "0"), (r"\boxed{-019}", "", "-019"), (r"\boxed{0١}", "", "0١"),
    (r"\boxed{$ \text{ 019 } $}", "", r"\text{ 019 }"), (r"\boxed{\text{}}", "", r"\text{}"),
]


@pytest.mark.parametrize("text,mcq,boxed", EXTRACT_CASES)
def test_canonical_extractors(text, mcq, boxed):
    assert bench.extract_mcq_canonical(text) == mcq
    assert bench.extract_boxed_canonical(text) == boxed


def test_cpp_differential(tmp_path):
    cxx = shutil.which("c++")
    if cxx is None:
        pytest.skip("C++ compiler unavailable")
    # Hex encodes arbitrary whitespace, UTF-8 bytes and embedded newlines.
    source = r'''
#include "batch_quorum.h"
#include <iostream>
int main() {
    std::string hex;
    auto show = [](const std::string& value) {
        const char* digits = "0123456789abcdef";
        for (unsigned char c : value) std::cout << digits[c / 16] << digits[c % 16];
        std::cout << '\n';
    };
    while (std::getline(std::cin, hex)) {
        std::string text;
        for (size_t i = 0; i < hex.size(); i += 2)
            text.push_back(static_cast<char>(std::stoi(hex.substr(i, 2), nullptr, 16)));
        show(qwen4::extract_mcq_letter(text));
        show(qwen4::extract_last_boxed(text));
    }
}
'''
    executable = tmp_path / "extract"
    subprocess.run([cxx, "-std=c++17", "-I", str(bench.ROOT / "src"), "-x", "c++", "-", "-o", str(executable)],
                   input=source, text=True, check=True)
    rng = random.Random(42)
    fragments = [t[0] for t in EXTRACT_CASES] + ["J", "é", "option ", "Answer is:", "\u00a0", "\r\n", "$", "\x00", "}"]
    inputs = [t[0] for t in EXTRACT_CASES] + ["".join(rng.choices(fragments, k=rng.randrange(1, 7))) for _ in range(300)]
    result = subprocess.run([str(executable)], input="".join(s.encode().hex() + "\n" for s in inputs),
                            text=True, capture_output=True, check=True)
    assert result.stdout.splitlines() == [extract(s).encode().hex() for s in inputs
                                         for extract in (bench.extract_mcq_canonical, bench.extract_boxed_canonical)]


def test_paired_statistics():
    def row(i, good, tps, tokens):
        return {"id": str(i), "pass": good, "wall_s": 4, "decode_tok_s": tps, "completion_tokens": tokens}

    a = [row(i, False, 10 if i < 2 else 20, 20) for i in range(4)]
    b = [row(i, True, 20, 20) for i in range(4)]
    result = bench.paired_statistics(a, b)
    assert result["n"] == 4 and result["wins"] == 4 and result["losses"] == 0
    assert result["delta_pp"] == 100 and result["ci"] == (100, 100)
    assert result["p"] == 0.125
    assert result["a"]["median_decode"] == 15
    assert result["a"]["agg_decode"] == pytest.approx(80/6)
    assert bench.mcnemar_exact(3, 1) == 0.625
    assert bench.mcnemar_exact(1, 3) == 0.625
    assert bench.mcnemar_exact(0, 0) == 1
    assert bench.bootstrap_ci([0, 0, 0, 0]) == (0, 0)
    assert bench.bootstrap_ci([1, 1, 0, 0]) == (0, 100)
    assert bench.bootstrap_ci([-1, 0, 0, 1]) == (-75, 75)
    with pytest.raises(ValueError, match="aligned"):
        bench.paired_statistics(a, b[::-1])


def test_lane_voting_and_usage():
    task = dict(id="g", suite="gpqa70", category="science", answer="B")

    def choice(i, answer, score, finish="stop"):
        return dict(index=i, message={"content": f"Final Answer: {answer}"},
                    confidence={"conf_min_win64": score, "conf_mean": 200 - i}, finish_reason=finish)

    usage = dict(prompt_tokens=20, completion_tokens=40, completion_tokens_details={"reasoning_tokens": 30},
                 time_to_first_token=0.25, generation_tokens_per_second=100, mtp_drafts_accepted=4,
                 mtp_drafts_proposed=5, think_budget_forced=True, quorum_stopped=True, quorum_lanes_cancelled=1)
    choices = [choice(3, "B", 1000, "quorum_stop"), choice(1, "A", 2), choice(2, "B", 5), choice(0, "A", 1)]
    rec = bench.score_response(task, dict(choices=choices, usage=usage), 4, 0.65)
    assert [l["index"] for l in rec["lanes"]] == list(range(4))
    assert not rec["pass"] and not rec["maj_pass"] and not rec["pass1"]
    assert rec["pass_any"] and rec["dc_top50_pass"]
    assert rec["maj_answer"] == "A" and rec["dc_top50_answer"] == "B"
    assert rec["lanes"][3]["answer"] == ""
    assert (rec["wall_s"], rec["ttft_s"], rec["decode_tok_s"], rec["mtp_accept"]) == (0.65, 0.25, 100, 0.8)
    assert (rec["prompt_tokens"], rec["completion_tokens"], rec["reasoning_tokens"]) == (20, 40, 30)
    assert rec["think_budget_forced"] and rec["quorum_stopped"] and rec["quorum_lanes_cancelled"] == 1
    choices[-1]["confidence"].pop("conf_min_win64")
    assert bench.score_response(task, dict(choices=choices), 4, 1)["dc_top50_pass"] is None
    assert bench.score_response(task, dict(choices=[choice(0, "B", 1)]), 1, 1)["pass"]
    with pytest.raises(ValueError, match="indexes"):
        bench.score_response(task, dict(choices=[choice(1, "B", 1)]), 1, 1)


def test_run_resume_and_compare(tmp_path, monkeypatch, capsys):
    t = dict(id="g", suite="gpqa70", category="science", prompt="Pick B", answer="B", max_tokens=4096)
    monkeypatch.setattr(bench, "load_frozen", lambda: ({"tasks": [t]}, "example-sha"))
    calls = []
    swaps = iter([100, 101, 1000, 1004])
    monkeypatch.setattr(bench.subprocess, "check_output",
                        lambda *a, **kw: f"vm.swapusage: total = 10000.00M used = {next(swaps)}M free = 2M")

    def request(url, payload=None, headers=None, timeout=None):
        if url.endswith("/health"):
            return dict(rss_mib=1, phys_footprint_mib=2, metal_allocated_mib=3)
        calls.append(payload)
        assert url.endswith("/v1/chat/completions")
        assert headers[bench.CACHE_HEADER] == "off"
        assert payload["max_tokens"] == 4096 and payload["think_loop_min_tokens"] == 128
        assert "think_loop_window" not in payload and payload["seed"] == 42
        assert payload["think_loop_min_span"] == 0 and payload["quorum_mode"] == "off"
        return {"choices": [{"index": 0, "message": {"content": "Final Answer: " + ("A" if len(calls) == 1 else "B")},
                             "finish_reason": "stop"}], "usage": {"generation_tokens_per_second": 30, "completion_tokens": 10}}

    monkeypatch.setattr(bench, "request_json", request)
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    args = ["--run", "--slice", "gpqa35", "--think-loop-min", "128", "--no-cache", "--quorum-mode", "off", "--out"]
    assert bench.main([*args, str(a)]) == 0
    with a.open("ab") as f:
        f.write(b'{"id":"torn')
    assert bench.main([*args, str(a)]) == 0 and len(calls) == 1
    with pytest.raises(ValueError, match="different settings"):
        bench.main([*args, str(a), "--n", "2"])
    assert bench.main([*args, str(b)]) == 0
    rows, events = bench.read_log(b)
    assert rows["g"]["pass"]
    assert events[-1]["swap_delta_mb"] == 4
    assert events[-1]["before"]["health"] == dict(rss_mib=1, phys_footprint_mib=2, metal_allocated_mib=3)
    assert bench.main(["--compare", str(a), str(b)]) == 0
    printed = capsys.readouterr().out
    assert "gpqa70 (n=1): 0.00% → 100.00%" in printed and "+1/-0" in printed
    assert "1.00 → 4.00; incremental B−A 3.00" in printed
    assert bench.swap_used_mb("vm.swapusage: used = 1.5G") == 1536
    assert bench.swap_used_mb("invalid") is None
