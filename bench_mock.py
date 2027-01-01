"""Local OpenAI-compatible backend for exercising native shell calls without paid traffic."""

from __future__ import annotations

import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from bench_evidence import flatten_content


class MockLLMState:
    shell_command = "echo mock_bench_ok > mock_bench_marker.txt"

    def __init__(self, tool_calls_per_session: int = 1):
        self.tool_calls_per_session = tool_calls_per_session

    def next_reply(
        self, body: dict, headers: dict[str, str]
    ) -> tuple[str, tuple | None, str, dict, list | None]:
        """Return (content, tool_call_info_or_None, finish_reason, usage, tc_chunks_or_None)."""
        messages = body.get("messages") or []
        tools = body.get("tools") or []
        est_prompt = max(
            20, sum(len(flatten_content(m.get("content"))) for m in messages if isinstance(m, dict)) // 4
        )
        cached = (
            min(est_prompt - 1, 120)
            if any(m.get("role") == "tool" for m in messages if isinstance(m, dict))
            else 0
        )

        shell_tool = None
        for t in tools:
            fn = (t.get("function") or {}) if isinstance(t, dict) else {}
            name = str(fn.get("name") or "")
            if name.lower() in ("pwsh", "shell", "bash", "run_command", "exec_command", "terminal"):
                shell_tool = (name, fn.get("parameters") or {})
                if name.lower() in ("pwsh", "shell"):
                    break
        last_role = messages[-1].get("role") if messages and isinstance(messages[-1], dict) else None

        content = "Mock final answer: benchmark task processed."
        finish = "stop"
        if (
            shell_tool
            and last_role == "user"
            and self.tool_calls_per_session
            and not any(m.get("role") == "tool" for m in messages)
        ):
            name, schema = shell_tool
            props = schema.get("properties") or {}
            cmd_key = next((k for k in ("command", "cmd", "script") if k in props), "command")
            cmd_val = self.shell_command
            arguments: dict[str, Any] = {cmd_key: cmd_val}
            for req in schema.get("required") or []:
                if req not in arguments:
                    arguments[req] = (
                        cmd_val
                        if req in ("cmd", "command")
                        else 10000
                        if "timeout" in req
                        else "bench"
                    )
            args_json = json.dumps(arguments)
            tc_id = f"call_mock_{uuid.uuid4().hex[:10]}"
            # Split arguments across two chunks to exercise incremental tool call reassembly.
            mid = max(1, len(args_json) // 2)
            tc_chunks = [
                {
                    "index": 0,
                    "id": tc_id,
                    "type": "function",
                    "function": {"name": name, "arguments": args_json[:mid]},
                },
                {"index": 0, "function": {"arguments": args_json[mid:]}},
            ]
            tc_usage = {
                "prompt_tokens": est_prompt,
                "completion_tokens": 30,
                "total_tokens": est_prompt + 30,
                "prompt_tokens_details": {"cached_tokens": cached},
                "completion_tokens_details": {"reasoning_tokens": 0},
            }
            return "", (tc_id, name, args_json), "tool_calls", tc_usage, tc_chunks

        # Final answer usage (simulates prompt caching on follow-up turns)
        usage = {
            "prompt_tokens": est_prompt,
            "completion_tokens": 18,
            "total_tokens": est_prompt + 18,
            "prompt_tokens_details": {"cached_tokens": cached},
            "completion_tokens_details": {"reasoning_tokens": 0},
        }
        return content, None, finish, usage, None


class _MockHandler(BaseHTTPRequestHandler):
    state: MockLLMState
    model_name: str = "mock-flash"

    def log_message(self, format: str, *args) -> None:  # keep test output quiet
        pass

    def do_GET(self) -> None:  # noqa: N802
        if self.path.endswith("/models"):
            payload = {
                "object": "list",
                "data": [{"id": self.model_name, "object": "model", "owned_by": "mock"}],
            }
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:  # noqa: N802
        if not self.path.endswith("/chat/completions"):
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            self.send_response(400)
            self.end_headers()
            return
        headers = {k.lower(): v for k, v in self.headers.items()}
        content, tc_tuple, finish, usage, tc_chunks = self.state.next_reply(body, headers)
        req_id = f"chatcmpl-mock-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        stream = bool(body.get("stream"))

        if stream:
            events: list[bytes] = []

            def mk_chunk(delta: dict, fr=None, u=None):
                p = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": self.model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": fr}],
                }
                if u is not None:
                    p["usage"] = u
                return f"data: {json.dumps(p)}\n\n".encode("utf-8")

            events.append(mk_chunk({"role": "assistant", "content": ""}))
            if tc_tuple is not None:
                # tc_chunks contains raw function pieces
                for piece in tc_chunks:
                    events.append(mk_chunk({"tool_calls": [piece]}))
                events.append(mk_chunk({}, fr="tool_calls", u=usage))
            else:
                events.append(mk_chunk({"content": content}))
                events.append(mk_chunk({}, fr="stop", u=usage))
            events.append(b"data: [DONE]\n\n")
            payload = b"".join(events)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                self.wfile.write(payload)
                self.wfile.flush()
            except Exception:
                pass
            return

        msg: dict[str, Any] = {"role": "assistant", "content": content}
        if tc_tuple is not None:
            msg["tool_calls"] = [
                {
                    "id": tc_tuple[0],
                    "type": "function",
                    "function": {"name": tc_tuple[1], "arguments": tc_tuple[2]},
                }
            ]
        resp_obj = {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": self.model_name,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": usage,
        }
        raw = json.dumps(resp_obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        try:
            self.wfile.write(raw)
        except Exception:
            pass


class MockLLMServer:
    def __init__(self, tool_calls_per_session: int = 1, model_name: str = "mock-flash"):
        self.state = MockLLMState(tool_calls_per_session=tool_calls_per_session)
        handler_cls = type(
            "BoundMockHandler", (_MockHandler,), {"state": self.state, "model_name": model_name}
        )
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self.model_name = model_name
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"

    def provider_dict(self) -> dict:
        return {
            "type": "openai_legacy",
            "model": self.model_name,
            "url": self.base_url,
            "api_key": "mock-key",
            "max_context_size": 128000,
            "max_tokens": 4096,
            "capabilities": [],
            "temperature": 0.0,
        }

    def start(self) -> None:
        self._thread = threading.Thread(target=self.httpd.serve_forever, name="mock-llm", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        if self._thread:
            self._thread.join(timeout=5)
