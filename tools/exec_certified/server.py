"""OpenAI-compatible execution-certified proxy (stdlib only).

    python3 tools/exec_certified/server.py --port 8010 --upstream http://127.0.0.1:8000 \
        --modes direct_trace,program_aided
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Tuple

try:
    from . import router as router_mod
except ImportError:
    import router as router_mod  # type: ignore

FORWARD_REQ_HEADERS = ("Content-Type", "Authorization", "Accept", "X-oMLX-Cache-Store", "Cache-Control")
UPSTREAM_TIMEOUT_S = 300.0


def _sse_bytes(completion: Dict[str, Any], include_usage: bool = True) -> bytes:
    """Render a certified completion as a minimal OpenAI-style SSE stream."""
    base = {
        "id": completion["id"], "object": "chat.completion.chunk",
        "created": completion["created"], "model": completion["model"],
    }
    content = completion["choices"][0]["message"]["content"]
    first = dict(base, choices=[{"index": 0, "delta": {"role": "assistant", "content": content},
                                 "finish_reason": None}],
                 x_execution_certificate=completion.get("x_execution_certificate"))
    last = dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}])
    if include_usage and completion.get("usage") is not None:
        last["usage"] = completion["usage"]
    return (f"data: {json.dumps(first)}\n\n"
            f"data: {json.dumps(last)}\n\n"
            "data: [DONE]\n\n").encode("utf-8")


def make_handler(router: router_mod.Router, upstream: str):
    upstream = upstream.rstrip("/")

    class Handler(BaseHTTPRequestHandler):
        server_version = "exec-certified/0.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # quieter logs
            sys.stderr.write("[exec-certified] %s - %s\n" % (self.address_string(), fmt % args))

        # -- helpers ------------------------------------------------------ #
        def _send_json(self, status: int, obj: Dict[str, Any]) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _forward_headers(self) -> Dict[str, str]:
            out: Dict[str, str] = {}
            for h in FORWARD_REQ_HEADERS:
                vals = self.headers.get_all(h)
                if vals:
                    out[h] = ", ".join(vals)
            return out

        def _proxy(self, method: str, path: str, body: Optional[bytes]) -> Tuple[int, str, bytes]:
            req = urllib.request.Request(upstream + path, data=body, method=method,
                                         headers=self._forward_headers())
            try:
                with urllib.request.urlopen(req, timeout=UPSTREAM_TIMEOUT_S) as r:
                    return r.status, r.headers.get("Content-Type", "application/json"), r.read()
            except urllib.error.HTTPError as e:
                return e.code, e.headers.get("Content-Type", "application/json"), e.read()

        def _relay(self, method: str, path: str, body: Optional[bytes]) -> None:
            """Byte-faithful forward; streams chunks when upstream streams."""
            req = urllib.request.Request(upstream + path, data=body, method=method,
                                         headers=self._forward_headers())
            try:
                resp = urllib.request.urlopen(req, timeout=UPSTREAM_TIMEOUT_S)
                status, ctype = resp.status, resp.headers.get("Content-Type", "application/json")
            except urllib.error.HTTPError as e:
                resp, status, ctype = e, e.code, e.headers.get("Content-Type", "application/json")
            except (urllib.error.URLError, OSError) as exc:
                return self._send_json(502, {"error": {"message": f"upstream unreachable: {exc}",
                                                       "type": "upstream_error"}})
            with resp:
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Connection", "close")  # no length -> stream until close
                self.end_headers()
                while True:
                    # read1 returns as soon as any bytes arrive (keeps SSE live)
                    chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(4096)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()

        # -- verbs -------------------------------------------------------- #
        def do_GET(self) -> None:  # noqa: N802
            if self.path.split("?")[0] == "/health":
                try:
                    status, _ctype, body = self._proxy("GET", "/health", None)
                    try:
                        up = json.loads(body.decode("utf-8"))
                    except ValueError:
                        up = {"raw": body.decode("utf-8", "replace")}
                    up_ok = status < 400
                except (urllib.error.URLError, OSError) as exc:
                    up, up_ok = {"error": str(exc)}, False
                payload = dict(up) if isinstance(up, dict) else {"upstream": up}
                payload.update({
                    "status": "ok" if up_ok else "upstream_unavailable",
                    "upstream": upstream,
                    "exec_certified": True,
                    "modes": sorted(router.cfg.modes),
                    "counters": router.stats(),
                })
                return self._send_json(200, payload)
            if self.path.split("?")[0] == "/v1/models":
                return self._relay("GET", self.path, None)
            return self._send_json(404, {"error": {"message": "not found", "type": "not_found"}})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b""
            path = self.path.split("?")[0]
            if path != "/v1/chat/completions":
                return self._relay("POST", self.path, raw)

            try:
                payload = json.loads(raw.decode("utf-8"))
            except ValueError:
                payload = None
            try:
                outcome = router.route(payload, raw, headers=self._forward_headers())
            except Exception as exc:  # never fail a request because certification broke
                sys.stderr.write(f"[exec-certified] router error, passthrough: {exc!r}\n")
                outcome = router_mod.Outcome(mode="passthrough", raw_request=raw,
                                             reason="router error")

            if outcome.completion is None:  # passthrough, byte-exact
                return self._relay("POST", self.path, outcome.raw_request)

            if isinstance(payload, dict) and payload.get("stream"):
                stream_options = payload.get("stream_options")
                include_usage = (
                    stream_options.get("include_usage", True) is not False
                    if isinstance(stream_options, dict)
                    else True
                )
                body = _sse_bytes(outcome.completion, include_usage=include_usage)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                return None
            return self._send_json(200, outcome.completion)

    return Handler


def make_server(host: str = "127.0.0.1", port: int = 8010,
                upstream: str = router_mod.DEFAULT_UPSTREAM,
                modes: str = "all", **router_kwargs: Any) -> ThreadingHTTPServer:
    cfg = router_mod.RouterConfig(upstream=upstream,
                                  modes=router_mod.parse_modes(modes), **router_kwargs)
    router = router_mod.Router(cfg)
    handler = make_handler(router, upstream)
    httpd = ThreadingHTTPServer((host, port), handler)
    httpd.daemon_threads = True
    httpd.router = router  # type: ignore[attr-defined]
    return httpd


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description="Execution-certified OpenAI-compatible proxy")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--upstream", default=router_mod.DEFAULT_UPSTREAM)
    ap.add_argument("--modes", default="direct_trace,program_aided",
                    help="comma list of direct_trace,program_aided; 'all' or 'none'")
    args = ap.parse_args(argv)
    httpd = make_server(args.host, args.port, args.upstream, args.modes)
    print(f"exec-certified listening on http://{args.host}:{args.port} -> {args.upstream} "
          f"modes={sorted(httpd.router.cfg.modes)}", flush=True)  # type: ignore[attr-defined]
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
