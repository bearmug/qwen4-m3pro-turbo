"""Task router: decides between direct-trace certification, program-aided
certification and plain pass-through for a ``/v1/chat/completions`` request.

Routes
------
* ``direct_trace``  - the user supplies a Python snippet and asks for its output.
  The snippet is executed in the sandbox; the upstream model is then asked only
  to format the verified stdout in the requested format (low token budget).
* ``program_aided`` - a deterministic computational question. The upstream model
  writes a self-checking Python program; the sandbox runs it (max one repair
  turn). Its stdout is the certified answer.
* ``passthrough``  - everything else, forwarded untouched. Any certification
  failure also degrades to passthrough, so certification can never be worse
  than the upstream model alone for requests that are forwarded.
"""

from __future__ import annotations

import json
import re
import threading
import urllib.error
import urllib.request
import uuid
import time
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Optional

try:  # package import (python3 -m tools.exec_certified.server)
    from . import sandbox
except ImportError:  # flat import (unittest discover -s tools/exec_certified)
    import sandbox  # type: ignore

DEFAULT_UPSTREAM = "http://127.0.0.1:8000"
ALL_MODES = frozenset({"direct_trace", "program_aided"})
PASSTHROUGH_CHARS = 12000

CODE_BLOCK_RE = re.compile(r"```(?:python|py)[ \t]*\r?\n(.*?)```", re.S | re.I)
TRACE_ASK_RE = re.compile(
    r"\b(prints?|printed|printing|outputs?|stdout|traces?|tracing|evaluat\w*|"
    r"returns?|returned|result|final value)\b",
    re.I,
)
WRITE_REQ_RE = re.compile(
    r"\b(write|implement|fix|refactor|rewrite|debug|complete|create)\b"
    r"[^.?!\n]{0,40}\b(function|class|program|script|code|solution|"
    r"implementation|method|bug)s?\b",
    re.I,
)
SOLVER_RE = re.compile(
    r"\b(schedul\w*|round[- ]robin|makespan|topolog\w*|dependency order|"
    r"simulat\w*|state transitions?|permutations?|combinator\w*|"
    r"shortest job|"
    r"compute\b.*\b(exact|minimum|maximum|total|completion|makespan|count|sum)|"
    r"calculat\w*\b.*\b(exact|minimum|maximum|total|completion|makespan|count|sum))\b",
    re.I,
)
JSON_RE = re.compile(r"\bJSON\b", re.I)
THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)

CERT_CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}

FORMAT_PROMPT = (
    "[Execution certificate {cid}] The Python program in the request was executed "
    "in an isolated sandbox. Its exact standard output is:\n"
    "<<<STDOUT\n{stdout}STDOUT>>>\n"
    "Treat this verified output as ground truth. Answer the original request, "
    "following its required output format exactly. Do not re-derive or question "
    "the output. Be concise."
)

SYNTH_PROMPT = (
    "Solve the task below by writing a Python program. Do not answer in prose.\n\n"
    "TASK:\n{task}\n\n"
    "Requirements:\n"
    "- Reply with ONLY ONE fenced ```python code block and nothing else.\n"
    "- Compute the answer by simulation or direct computation; do not hard-code the final answer.\n"
    "- Encode every constraint stated in the task as an `assert` statement and check the computed result against them.\n"
    "- Print exactly the final answer in exactly the format the task requests{json_note}. Print nothing else.\n"
    "- Use only pure-computation standard library modules. Do not read input, files, or the network."
)

REPAIR_PROMPT = (
    "Running your program failed.\n{kind}:\n{detail}\n\n"
    "Fix the program. Reply with ONLY ONE fenced ```python code block containing the "
    "corrected complete program. It must still print only the final answer in the "
    "requested format."
)


class UpstreamError(RuntimeError):
    pass


@dataclass
class Outcome:
    mode: str                          # direct_trace | program_aided | passthrough
    completion: Optional[Dict[str, Any]] = None   # certified chat.completion
    certificate: Optional[Dict[str, Any]] = None
    attempted: Optional[str] = None    # route that was tried and fell back
    reason: str = ""                   # human-readable routing note
    raw_request: bytes = b""           # byte-exact body for passthrough


@dataclass
class RouterConfig:
    upstream: str = DEFAULT_UPSTREAM
    modes: FrozenSet[str] = ALL_MODES
    passthrough_chars: int = PASSTHROUGH_CHARS
    cert_max_tokens: int = 512
    synth_max_tokens: int = 3072
    max_repairs: int = 1
    upstream_timeout_s: float = 300.0


def parse_modes(spec: str) -> FrozenSet[str]:
    """``"all"`` / ``"none"`` / comma list of ``direct_trace,program_aided``."""
    spec = (spec or "").strip().lower()
    if spec in ("all", ""):
        return ALL_MODES
    if spec == "none":
        return frozenset()
    modes = frozenset(m.strip() for m in spec.split(",") if m.strip())
    unknown = modes - ALL_MODES
    if unknown:
        raise ValueError(f"unknown modes: {sorted(unknown)}; valid: {sorted(ALL_MODES)} or 'all'")
    return modes


# --------------------------------------------------------------------------- #
# Message helpers
# --------------------------------------------------------------------------- #

def _message_text(msg: Dict[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(p.get("text", "")) for p in content if isinstance(p, dict)
        )
    return ""


def _prompt_chars(messages: List[Dict[str, Any]]) -> int:
    return sum(len(_message_text(m)) for m in messages if isinstance(m, dict))


def _last_user_text(messages: List[Dict[str, Any]]) -> Optional[str]:
    for m in reversed(messages):
        if isinstance(m, dict) and m.get("role") == "user":
            return _message_text(m)
    return None


def _all_text(messages: List[Dict[str, Any]]) -> str:
    return "\n".join(_message_text(m) for m in messages if isinstance(m, dict))


def _extract_code(text: str) -> Optional[str]:
    blocks = CODE_BLOCK_RE.findall(text or "")
    if len(blocks) != 1:
        return None
    return blocks[0]


def _strip_think(text: str) -> str:
    text = THINK_RE.sub("", text or "")
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text


def _last_python_block(text: str) -> Optional[str]:
    blocks = CODE_BLOCK_RE.findall(_strip_think(text))
    return blocks[-1] if blocks else None


def _choice_text(resp: Dict[str, Any]) -> str:
    try:
        return resp["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        return ""


def _add_usage(total: Dict[str, Any], resp: Dict[str, Any]) -> None:
    usage = resp.get("usage") or {}
    for k in ("prompt_tokens", "completion_tokens", "total_tokens",
              "mtp_drafts_proposed", "mtp_drafts_accepted", "mtp_rounds"):
        if k in usage:
            total[k] = total.get(k, 0) + int(usage.get(k, 0) or 0)
    for outer, inner in (("prompt_tokens_details", "cached_tokens"),
                         ("completion_tokens_details", "reasoning_tokens")):
        sub = usage.get(outer) or {}
        if inner in sub:
            dst = total.setdefault(outer, {})
            dst[inner] = dst.get(inner, 0) + int(sub.get(inner, 0) or 0)
    # telemetry fields: exact copy on single call; on multiple calls keep the
    # latest non-null value, or a token-weighted average for rate fields.
    calls = total.get("_upstream_calls", 0) + 1
    total["_upstream_calls"] = calls
    rate_weights = {
        "prompt_tokens_per_second": int(usage.get("prompt_tokens", 0) or 0),
        "generation_tokens_per_second": int(usage.get("completion_tokens", 0) or 0),
    }
    telemetry_fields = (
        "prompt_tokens_per_second", "generation_tokens_per_second",
        "time_to_first_token", "time_to_first_visible_token",
        "prefix_cache_source", "prefix_disk_restore_ms",
    )
    for f in telemetry_fields:
        if f not in usage:
            continue
        val = usage[f]
        if f in rate_weights:
            w = rate_weights[f]
            rate_acc = total.setdefault("_rate_acc", {})
            prev_sum, prev_w = rate_acc.get(f, (0.0, 0))
            try:
                fval = float(val)
                new_sum = prev_sum + fval * w
                new_w = prev_w + w
                rate_acc[f] = (new_sum, new_w)
                total[f] = (new_sum / new_w) if (calls > 1 and new_w > 0) else (val if calls == 1 else val)
            except (TypeError, ValueError):
                if calls == 1 or val is not None:
                    total[f] = val
        elif calls == 1 or val is not None:
            total[f] = val


def _cert_meta(cert: sandbox.ExecutionCertificate, attempts: int = 1) -> Dict[str, Any]:
    d = cert.to_dict()
    d["attempts"] = attempts
    return d


def build_completion(model: str, content: str, cert_meta: Dict[str, Any],
                     usage: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    usage = {k: v for k, v in (usage or {}).items() if not k.startswith("_")} or None
    return {
        "id": "chatcmpl-exc-" + uuid.uuid4().hex[:20],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop",
        }],
        "usage": usage or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "x_execution_certificate": cert_meta,
    }


# --------------------------------------------------------------------------- #
# Router
# --------------------------------------------------------------------------- #

class Router:
    COUNTERS = ("total", "direct_trace", "program_aided", "passthrough",
                "cert_ok", "cert_fallback")

    def __init__(self, config: Optional[RouterConfig] = None):
        self.cfg = config or RouterConfig()
        self._lock = threading.Lock()
        self._counts: Dict[str, int] = {k: 0 for k in self.COUNTERS}

    # -- stats ------------------------------------------------------------- #
    def stats(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._counts)

    def _bump(self, key: str) -> None:
        with self._lock:
            self._counts[key] += 1

    # -- upstream ---------------------------------------------------------- #
    def upstream_post(self, path: str, body: Dict[str, Any],
                      headers: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        data = json.dumps(body).encode("utf-8")
        hdrs = {"Content-Type": "application/json"}
        for k, v in (headers or {}).items():
            if k.lower() != "content-type":  # keep our canonical Content-Type
                hdrs[k] = v
        req = urllib.request.Request(
            self.cfg.upstream.rstrip("/") + path, data=data, method="POST",
            headers=hdrs,
        )
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.upstream_timeout_s) as r:
                return json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise UpstreamError(str(exc)) from exc

    def _chat(self, payload: Dict[str, Any], messages: List[Dict[str, Any]],
              max_tokens: int, extra: Optional[Dict[str, Any]] = None,
              headers: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": payload.get("model"),
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if "reasoning_effort" in payload:
            body["reasoning_effort"] = payload["reasoning_effort"]
        if "chat_template_kwargs" in payload:
            body["chat_template_kwargs"] = payload["chat_template_kwargs"]
        if extra:
            body.update(extra)
        return self.upstream_post("/v1/chat/completions", body, headers=headers)

    # -- main entry -------------------------------------------------------- #
    def route(self, payload: Any, raw_request: bytes,
              headers: Optional[Dict[str, str]] = None) -> Outcome:
        self._bump("total")
        if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
            return self._passthrough(raw_request, "not a chat request")
        messages = payload["messages"]

        if payload.get("tools"):
            return self._passthrough(raw_request, "tools present")
        if _prompt_chars(messages) > self.cfg.passthrough_chars:
            return self._passthrough(raw_request, "long context")

        user = _last_user_text(messages)
        if not user:
            return self._passthrough(raw_request, "no user message")

        if "direct_trace" in self.cfg.modes and self._is_trace_request(user):
            out = self._direct_trace(payload, messages, user, headers=headers)
            if out is not None:
                return out
            return self._passthrough(raw_request, "direct_trace fallback",
                                     attempted="direct_trace")

        if ("program_aided" in self.cfg.modes and self._is_solver_request(user)
                and self._single_turn_no_system(messages)):
            out = self._program_aided(payload, user, headers=headers)
            if out is not None:
                return out
            return self._passthrough(raw_request, "program_aided fallback",
                                     attempted="program_aided")

        return self._passthrough(raw_request, "no certifiable route")

    def _passthrough(self, raw: bytes, reason: str, attempted: Optional[str] = None) -> Outcome:
        self._bump("passthrough")
        if attempted:
            self._bump("cert_fallback")
        return Outcome(mode="passthrough", reason=reason, attempted=attempted, raw_request=raw)

    # -- triggers ---------------------------------------------------------- #
    @staticmethod
    def _is_trace_request(user: str) -> bool:
        return (_extract_code(user) is not None
                and bool(TRACE_ASK_RE.search(user))
                and not WRITE_REQ_RE.search(user))

    @staticmethod
    def _is_solver_request(user: str) -> bool:
        return (bool(SOLVER_RE.search(user))
                and not CODE_BLOCK_RE.search(user)
                and not WRITE_REQ_RE.search(user))

    @staticmethod
    def _single_turn_no_system(messages: List[Dict[str, Any]]) -> bool:
        """program_aided discards context; only safe for single-turn user-only requests."""
        user_msgs = sum(1 for m in messages
                        if isinstance(m, dict) and m.get("role") == "user")
        if user_msgs != 1:
            return False
        for m in messages:
            if isinstance(m, dict) and m.get("role") != "user" and _message_text(m).strip():
                return False
        return True

    # -- Route A ----------------------------------------------------------- #
    def _direct_trace(self, payload: Dict[str, Any], messages: List[Dict[str, Any]],
                      user: str, headers: Optional[Dict[str, str]] = None) -> Optional[Outcome]:
        code = _extract_code(user)
        cert = sandbox.execute(code, mode="direct_trace")
        if not cert.ok or not cert.stdout.strip():
            return None
        meta = _cert_meta(cert)

        fmt_msgs = list(messages) + [{
            "role": "user",
            "content": FORMAT_PROMPT.format(cid=cert.certificate_id, stdout=cert.stdout),
        }]
        extra: Dict[str, Any] = {"reasoning_effort": "off"}
        ctk = dict(payload.get("chat_template_kwargs") or {})
        ctk.update(CERT_CHAT_TEMPLATE_KWARGS)
        extra["chat_template_kwargs"] = ctk
        req_max = payload.get("max_tokens") or payload.get("max_completion_tokens")
        max_tokens = min(int(req_max), self.cfg.cert_max_tokens) if isinstance(req_max, int) else self.cfg.cert_max_tokens
        try:
            resp = self._chat(payload, fmt_msgs, max_tokens, extra, headers=headers)
        except UpstreamError:
            return None

        content = _choice_text(resp)
        if not content.strip():
            return None
        usage: Dict[str, int] = {}
        _add_usage(usage, resp)
        self._bump("direct_trace")
        self._bump("cert_ok")
        completion = build_completion(payload.get("model") or resp.get("model", ""),
                                      content, meta, usage or None)
        return Outcome(mode="direct_trace", completion=completion, certificate=meta,
                       reason="verified trace output")

    # -- Route B ----------------------------------------------------------- #
    def _program_aided(self, payload: Dict[str, Any], user: str,
                       headers: Optional[Dict[str, str]] = None) -> Optional[Outcome]:
        json_req = bool(JSON_RE.search(user))
        json_note = " (valid JSON only)" if json_req else ""
        history: List[Dict[str, Any]] = [{
            "role": "user",
            "content": SYNTH_PROMPT.format(task=user, json_note=json_note),
        }]
        usage: Dict[str, int] = {}
        attempts = 0
        for turn in range(1 + max(0, self.cfg.max_repairs)):
            attempts += 1
            try:
                resp = self._chat(payload, history, self.cfg.synth_max_tokens, headers=headers)
            except UpstreamError:
                return None
            _add_usage(usage, resp)
            text = _choice_text(resp)
            history.append({"role": "assistant", "content": text})

            code = _last_python_block(text)
            if code is None:
                kind, detail = "No program", "reply contained no ```python block"
            else:
                cert = sandbox.execute(code, mode="program_aided")
                stdout = cert.stdout.strip()
                if cert.ok and stdout:
                    problem = None
                    if json_req:
                        try:
                            json.loads(stdout)
                        except ValueError as exc:
                            problem = f"stdout is not valid JSON: {exc}"
                    if problem is None:
                        self._bump("program_aided")
                        self._bump("cert_ok")
                        meta = _cert_meta(cert, attempts=attempts)
                        completion = build_completion(
                            payload.get("model") or resp.get("model", ""),
                            stdout, meta, usage or None)
                        return Outcome(mode="program_aided", completion=completion,
                                       certificate=meta, reason="program-aided certified")
                    kind, detail = "Output rejected", problem
                elif cert.timed_out:
                    kind = "Timeout"
                    detail = (cert.stderr or f"exit code {cert.exit_code}")[-2000:]
                elif cert.rejected_reason:
                    kind, detail = "Safety check failed", cert.rejected_reason
                elif not cert.ok:
                    kind = "Runtime error"
                    detail = (cert.stderr or f"exit code {cert.exit_code}")[-2000:]
                else:
                    kind, detail = "No output", "program printed nothing; print the final answer"

            if turn < self.cfg.max_repairs:
                history.append({
                    "role": "user",
                    "content": REPAIR_PROMPT.format(kind=kind, detail=detail),
                })
        return None
