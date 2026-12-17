import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.research_v5.self_cascade_code import (
    parse_public_examples,
    verify_candidate_prompt_only,
)


def test_humaneval_doctest_pass_and_fail_and_float():
    prompt = '''Complete the following Python function.
```python
def scale(xs):
    """
    >>> scale([1.0, 2.0, 3.0])
    [0.0, 0.5, 1.0]
    """
```'''
    good = "```python\ndef scale(xs):\n    lo, hi = min(xs), max(xs)\n    return [(x - lo) / (hi - lo) for x in xs]\n```"
    bad = "```python\ndef scale(xs):\n    return xs\n```"
    ok, why, n = verify_candidate_prompt_only(prompt, good)
    assert ok and why == "ok" and n == 1
    ok2, why2, n2 = verify_candidate_prompt_only(prompt, bad)
    assert not ok2 and "mismatch" in why2 and n2 == 1


def test_humaneval_arrow_and_eq_formats():
    prompt = '''Complete:
```python
def iscube(a):
    """
    iscube(1) ==> True
    iscube(2) ==> False
    """
```'''
    good = "```python\ndef iscube(a):\n    r = round(abs(a) ** (1/3))\n    return r ** 3 == abs(a)\n```"
    ok, why, n = verify_candidate_prompt_only(prompt, good)
    assert ok and why == "ok" and n == 2


def test_atcoder_stdio_pass_fail_and_timeout():
    prompt = """Problem: Print A + B.
Sample Input 1

3 4

Sample Output 1

7

Explanation text here about why 3+4 equals seven.

Sample Input 2

10 20

Sample Output 2

30
"""
    good = "```python\na, b = map(int, input().split())\nprint(a + b)\n```"
    bad = "```python\nprint(0)\n```"
    hang = "```python\nwhile True: pass\n```"
    ok, why, n = verify_candidate_prompt_only(prompt, good)
    assert ok and why == "ok" and n == 2
    ok2, why2, _ = verify_candidate_prompt_only(prompt, bad)
    assert not ok2 and "mismatch" in why2
    ok3, why3, _ = verify_candidate_prompt_only(prompt, hang, timeout_s=0.4)
    assert not ok3 and "timeout" in why3


def test_leetcode_solution_pass_and_fail_bool_null():
    prompt = """Solve in Python 3.
Example 1:

Input: nums = [1, 2, 3], flag = true
Output: [2, 4, 6]
Explanation: doubled.

Example 2:

Input: nums = [1, 2], flag = false
Output: null

Starter:
```python
class Solution:
    def transform(self, nums: list[int], flag: bool):
```"""
    good = "```python\nclass Solution:\n    def transform(self, nums, flag):\n        return [x * 2 for x in nums] if flag else None\n```"
    bad = "```python\nclass Solution:\n    def transform(self, nums, flag):\n        return nums\n```"
    ok, why, n = verify_candidate_prompt_only(prompt, good)
    assert ok and why == "ok" and n == 2
    ok2, why2, _ = verify_candidate_prompt_only(prompt, bad)
    assert not ok2 and "mismatch" in why2


def test_syntax_error_and_zero_examples_fail_closed():
    prompt_no_ex = "```python\ndef foo(x):\n    '''Compute foo.'''\n```"
    ok, why, n = verify_candidate_prompt_only(prompt_no_ex, "```python\ndef foo(x): return x\n```")
    assert not ok and why == "no_public_examples" and n == 0
    ok2, why2, _ = verify_candidate_prompt_only(prompt_no_ex, "```python\ndef foo(x:\n```")
    assert not ok2 and why2 == "syntax_error"


def test_dev_hard_train70_parser_coverage():
    data = json.loads((ROOT / "evals/dev_hard_200.json").read_text(encoding="utf-8"))
    code_tasks = [
        t for t in data["tasks"]
        if t.get("split") == "train" and t["category"] in ("humaneval_plus", "livecodebench")
    ]
    assert len(code_tasks) == 70
    parsed = 0
    for t in code_tasks:
        u = [m["content"] for m in t["messages"] if m.get("role") == "user"][-1]
        res = parse_public_examples(u)
        if res and res.get("examples"):
            parsed += 1
    assert parsed / len(code_tasks) >= 0.90, f"coverage too low: {parsed}/{len(code_tasks)}"
