"""Agent-agnostic local HTTP telemetry proxy (pure Python stdlib, zero extra dependencies).

Sits passively between any AI agent or workflow (Hermes Agent, Claude Code, Clawdbot,
n8n HTTP/LLM nodes, or custom apps) and an upstream OpenAI/Anthropic/OpenRouter/local endpoint.

Features:
- Forwards standard JSON and Server-Sent Events (`text/event-stream`) streaming responses.
- Normalizes usage across OpenAI, Anthropic, OpenRouter, Gemini, Mistral, and Ollama schemas:
  input/prompt tokens, output/completion tokens, KV-cache read/write tokens, and reasoning tokens.
- Injects `stream_options.include_usage = true` on OpenAI-compatible `/chat/completions` streams
  when absent so streamed agent turns still report exact token telemetry.
- Counts PII patterns locally (emails, phone numbers, SIN/SSN, postal codes) without writing
  raw prompts, completions, or API keys to disk.
"""

from __future__ import annotations

from dataclasses import dataclass
from http.client import HTTPConnection, HTTPSConnection, HTTPResponse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any
from urllib.parse import urlsplit

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")
_SIN_SSN_RE = re.compile(r"\b\d{3}[-\s]\d{2,3}[-\s]\d{3,4}\b")
_CA_POSTAL_RE = re.compile(r"\b[ABCEGHJ-NPRSTVXY]\d[ABCEGHJ-NPRSTV-Z][ -]?\d[ABCEGHJ-NPRSTV-Z]\d\b", re.IGNORECASE)

_HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
}


def scan_pii_counts(payload_obj: Any) -> dict[str, int]:
    """Count potential PII pattern occurrences in outbound request text without storing raw text."""
    if payload_obj is None:
        return {}
    text = payload_obj if isinstance(payload_obj, str) else json.dumps(payload_obj, ensure_ascii=False)
    counts: dict[str, int] = {}
    for label, pattern in (
        ("email", _EMAIL_RE),
        ("phone", _PHONE_RE),
        ("gov_id_pattern", _SIN_SSN_RE),
        ("ca_postal_code", _CA_POSTAL_RE),
    ):
        matches = len(pattern.findall(text))
        if matches > 0:
            counts[label] = matches
    return counts


def extract_normalized_usage(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract normalized token counters and optional explicit cost from any provider response."""
    u = payload.get("usage")
    if not isinstance(u, dict):
        msg = payload.get("message")
        u = msg.get("usage") if isinstance(msg, dict) and isinstance(msg.get("usage"), dict) else {}

    details_in = u.get("prompt_tokens_details") or u.get("input_tokens_details") or {}
    details_out = u.get("completion_tokens_details") or u.get("output_tokens_details") or {}

    cached_read = int(
        details_in.get("cached_tokens")
        or u.get("cache_read_input_tokens")
        or u.get("cache_read_tokens")
        or u.get("cached_tokens")
        or 0
    )
    cached_write = int(
        u.get("cache_creation_input_tokens")
        or u.get("cache_write_tokens")
        or details_in.get("cache_creation_tokens")
        or 0
    )
    reasoning = int(
        details_out.get("reasoning_tokens")
        or u.get("reasoning_tokens")
        or u.get("thinking_tokens")
        or 0
    )

    if "prompt_tokens" in u and u["prompt_tokens"] is not None:
        # OpenAI / OpenRouter: prompt_tokens already includes cached_tokens; completion_tokens includes reasoning_tokens
        raw_in = int(u.get("prompt_tokens") or 0)
        raw_out_total = int(u.get("completion_tokens") or 0)
        # Keep visible output vs reasoning separate so energy_input(n_out + n_reasoning) never double-counts
        visible_out = max(0, raw_out_total - reasoning) if reasoning > 0 and raw_out_total >= reasoning else raw_out_total
        total_in = raw_in
    elif "input_tokens" in u and u["input_tokens"] is not None:
        # Anthropic / Responses API: Anthropic input_tokens excludes cache_read/write; Responses API includes cached
        raw_in = int(u.get("input_tokens") or 0)
        raw_out = int(u.get("output_tokens") or 0)
        if "cache_read_input_tokens" in u or "cache_creation_input_tokens" in u:
            total_in = raw_in + cached_read + cached_write
            visible_out = raw_out
        else:
            total_in = raw_in
            visible_out = max(0, raw_out - reasoning) if reasoning > 0 and raw_out >= reasoning else raw_out
    else:
        total_in = int(u.get("eval_prompt_count") or 0)
        visible_out = int(u.get("eval_count") or 0)

    explicit_cost = u.get("cost") if isinstance(u.get("cost"), (int, float)) else payload.get("cost_usd")
    return {
        "tokens_in": max(0, total_in),
        "tokens_out": max(0, visible_out),
        "tokens_cached_read": max(0, cached_read),
        "tokens_cached_write": max(0, cached_write),
        "tokens_reasoning": max(0, reasoning),
        "explicit_cost_usd": float(explicit_cost) if isinstance(explicit_cost, (int, float)) else None,
        "has_usage": bool(u),
    }


def extract_sse_usage_and_model(sse_bytes: bytes) -> tuple[str | None, dict[str, Any]]:
    """Reconstruct model identifier and final usage counters from an SSE event stream."""
    model: str | None = None
    # Anthropic splits input_tokens in message_start and output_tokens in message_delta
    merged_usage: dict[str, Any] = {}
    explicit_cost: float | None = None

    text = sse_bytes.decode("utf-8", errors="replace")
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if not data_str or data_str == "[DONE]":
            continue
        try:
            evt = json.loads(data_str)
        except json.JSONDecodeError:
            continue
        if not isinstance(evt, dict):
            continue

        if evt.get("model"):
            model = str(evt["model"])
        msg = evt.get("message")
        if isinstance(msg, dict):
            if msg.get("model"):
                model = str(msg["model"])
            if isinstance(msg.get("usage"), dict):
                merged_usage.update(msg["usage"])

        resp_obj = evt.get("response")
        if isinstance(resp_obj, dict):
            if resp_obj.get("model"):
                model = str(resp_obj["model"])
            if isinstance(resp_obj.get("usage"), dict):
                merged_usage.update(resp_obj["usage"])

        if isinstance(evt.get("usage"), dict) and evt["usage"]:
            merged_usage.update(evt["usage"])

    norm = extract_normalized_usage({"usage": merged_usage})
    if explicit_cost is not None and norm["explicit_cost_usd"] is None:
        norm["explicit_cost_usd"] = explicit_cost
    return model, norm


_OPENAI_TOOLCALL_ID_RE = re.compile(r'"id"\s*:\s*"call_[^"]*"')
_ANTHROPIC_TOOL_USE_RE = re.compile(r'"type"\s*:\s*"tool_use"')


def count_tool_calls(raw_resp: bytes, is_sse: bool) -> int:
    """Best-effort count of tool calls emitted in a model response (body is not stored).

    - OpenAI-compatible JSON: choices[].message.tool_calls length
    - OpenAI-compatible SSE: each streamed tool call carries one `"id": "call_..."` in its
      first delta chunk (counted via pattern)
    - Anthropic JSON: content blocks of type `tool_use`
    - Anthropic SSE: `content_block_start` with `"type": "tool_use"`

    Heuristic counter for data-pull amplification, not a protocol parser.
    """
    text = raw_resp.decode("utf-8", errors="replace")
    if not is_sse:
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            return 0
        if not isinstance(obj, dict):
            return 0
        total = 0
        for choice in obj.get("choices") or []:
            if isinstance(choice, dict):
                msg = choice.get("message") or {}
                if isinstance(msg, dict) and isinstance(msg.get("tool_calls"), list):
                    total += len(msg["tool_calls"])
        content = obj.get("content")
        if isinstance(content, list):
            total += sum(1 for blk in content if isinstance(blk, dict) and blk.get("type") == "tool_use")
        return total
    return len(_OPENAI_TOOLCALL_ID_RE.findall(text)) + len(_ANTHROPIC_TOOL_USE_RE.findall(text))


@dataclass
class ProxyConfig:
    upstream_url: str = "https://api.openai.com"
    log_path: Path = Path("telemetry.jsonl")
    default_task_id: str = "default_task"
    scan_pii: bool = True
    inject_stream_usage: bool = True
    timeout_s: float = 120.0


class TelemetryProxyServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying ProxyConfig and a thread-safe JSONL file lock."""

    def __init__(self, server_address: tuple[str, int], config: ProxyConfig):
        super().__init__(server_address, TelemetryProxyHandler)
        self.config = config
        self.log_lock = threading.Lock()


class TelemetryProxyHandler(BaseHTTPRequestHandler):
    """Forwards HTTP requests to upstream LLM APIs and writes sanitized JSONL telemetry."""

    server_version = "ThermDashProxy/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _handle_proxy(self, method: str) -> None:
        srv: TelemetryProxyServer = self.server  # type: ignore[assignment]
        cfg = srv.config

        if method == "GET" and self.path == "/_thermdash/health":
            body = json.dumps({"status": "ok", "upstream": cfg.upstream_url, "log_path": str(cfg.log_path)}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        content_len = int(self.headers.get("Content-Length", "0") or "0")
        req_body = self.rfile.read(content_len) if content_len > 0 else b""

        req_json: dict[str, Any] = {}
        if req_body:
            try:
                parsed = json.loads(req_body.decode("utf-8"))
                if isinstance(parsed, dict):
                    req_json = parsed
            except Exception:
                req_json = {}

        # Inject stream_options.include_usage on OpenAI-compatible chat/completions streams if missing
        if (
            cfg.inject_stream_usage
            and req_json.get("stream") is True
            and "chat/completions" in self.path
            and "stream_options" not in req_json
        ):
            modified = dict(req_json)
            modified["stream_options"] = {"include_usage": True}
            req_body = json.dumps(modified).encode("utf-8")

        task_id = (
            self.headers.get("X-ThermDash-Task-Id")
            or self.headers.get("X-Session-Id")
            or str((req_json.get("metadata") or {}).get("task_id") or req_json.get("user") or "")
            or cfg.default_task_id
        )
        accepted_hdr = self.headers.get("X-ThermDash-Accepted")
        accepted: bool | None = None
        if accepted_hdr is not None:
            accepted = accepted_hdr.strip().lower() in ("1", "true", "yes", "accepted")

        pii_counts = scan_pii_counts(req_json.get("messages") or req_json.get("input") or req_json.get("prompt")) if cfg.scan_pii else {}

        upstream_parts = urlsplit(cfg.upstream_url.rstrip("/"))
        base_path = upstream_parts.path.rstrip("/")
        req_path = self.path if self.path.startswith("/") else f"/{self.path}"
        # Avoid "/v1/v1/..." duplication when upstream_url already ends with /v1
        if base_path.endswith("/v1") and req_path.startswith("/v1/"):
            target_path = f"{base_path}{req_path[3:]}"
        else:
            target_path = f"{base_path}{req_path}"

        forward_headers: dict[str, str] = {}
        for k, v in self.headers.items():
            kl = k.lower()
            if kl in _HOP_BY_HOP_HEADERS or kl in ("host", "content-length", "accept-encoding") or kl.startswith("x-thermdash-"):
                continue
            forward_headers[k] = v
        forward_headers["Host"] = upstream_parts.netloc
        forward_headers["Accept-Encoding"] = "identity"
        if req_body:
            forward_headers["Content-Length"] = str(len(req_body))

        t0 = time.perf_counter()
        conn_cls = HTTPSConnection if upstream_parts.scheme == "https" else HTTPConnection
        conn = conn_cls(upstream_parts.netloc, timeout=cfg.timeout_s)
        try:
            conn.request(method, target_path, body=req_body if req_body else None, headers=forward_headers)
            up_resp: HTTPResponse = conn.getresponse()
            content_type = up_resp.getheader("Content-Type", "application/octet-stream")
            is_sse = "text/event-stream" in content_type.lower()

            self.send_response(up_resp.status)
            resp_headers_sent_cl = False
            for hk, hv in up_resp.getheaders():
                hkl = hk.lower()
                if hkl in _HOP_BY_HOP_HEADERS:
                    continue
                if is_sse and hkl == "content-length":
                    continue
                if hkl == "content-length":
                    resp_headers_sent_cl = True
                self.send_header(hk, hv)

            if is_sse:
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.close_connection = True
                self.end_headers()
                collected = bytearray()
                while True:
                    chunk = up_resp.read(4096)
                    if not chunk:
                        break
                    collected.extend(chunk)
                    self.wfile.write(chunk)
                    self.wfile.flush()
                raw_resp_bytes = bytes(collected)
            else:
                raw_resp_bytes = up_resp.read()
                if not resp_headers_sent_cl:
                    self.send_header("Content-Length", str(len(raw_resp_bytes)))
                self.end_headers()
                if raw_resp_bytes:
                    self.wfile.write(raw_resp_bytes)
                    self.wfile.flush()

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if method == "POST":
                self._record_telemetry(
                    cfg=cfg,
                    lock=srv.log_lock,
                    endpoint=f"{upstream_parts.scheme}://{upstream_parts.netloc}{target_path}",
                    task_id=task_id,
                    accepted=accepted,
                    req_json=req_json,
                    raw_resp=raw_resp_bytes,
                    is_sse=is_sse,
                    status_code=up_resp.status,
                    latency_ms=latency_ms,
                    pii_counts=pii_counts,
                )
        except Exception as exc:
            err_body = json.dumps({"error": f"ThermDash proxy upstream error: {exc}"}).encode("utf-8")
            self.send_response(502)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err_body)))
            self.end_headers()
            self.wfile.write(err_body)
        finally:
            conn.close()

    def _record_telemetry(
        self,
        cfg: ProxyConfig,
        lock: threading.Lock,
        endpoint: str,
        task_id: str,
        accepted: bool | None,
        req_json: dict[str, Any],
        raw_resp: bytes,
        is_sse: bool,
        status_code: int,
        latency_ms: float,
        pii_counts: dict[str, int],
    ) -> None:
        model_req = str(req_json.get("model") or "unknown")
        if is_sse:
            sse_model, usage = extract_sse_usage_and_model(raw_resp)
            model = sse_model or model_req
        else:
            try:
                res_json = json.loads(raw_resp.decode("utf-8"))
                if not isinstance(res_json, dict):
                    res_json = {}
            except Exception:
                res_json = {}
            model = str(res_json.get("model") or model_req)
            usage = extract_normalized_usage(res_json)

        tool_calls_count = count_tool_calls(raw_resp, is_sse)

        record: dict[str, Any] = {
            "timestamp": round(time.time(), 3),
            "source_type": "proxy_jsonl",
            "task_id": task_id,
            "endpoint": endpoint,
            "model": model,
            "stream": is_sse,
            "status_code": status_code,
            "tokens_in": usage["tokens_in"],
            "tokens_out": usage["tokens_out"],
            "tokens_cached": usage["tokens_cached_read"],
            "tokens_cached_write": usage["tokens_cached_write"],
            "tokens_reasoning": usage["tokens_reasoning"],
            "latency_ms": latency_ms,
            "tool_calls": tool_calls_count,
            "pii_counts": pii_counts,
        }
        if usage["explicit_cost_usd"] is not None:
            record["cost_usd"] = usage["explicit_cost_usd"]
        if accepted is not None:
            record["accepted"] = accepted

        cfg.log_path.parent.mkdir(parents=True, exist_ok=True)
        with lock:
            with cfg.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")

    def do_GET(self) -> None:  # noqa: N802
        self._handle_proxy("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._handle_proxy("POST")


def create_proxy_server(
    host: str = "127.0.0.1",
    port: int = 4000,
    upstream_url: str | None = None,
    log_path: str | Path | None = None,
    default_task_id: str | None = None,
    scan_pii: bool = True,
) -> TelemetryProxyServer:
    """Create a configured TelemetryProxyServer instance."""
    cfg = ProxyConfig(
        upstream_url=upstream_url or os.environ.get("UPSTREAM_URL", "https://api.openai.com"),
        log_path=Path(log_path or os.environ.get("THERMDASH_LOG", "telemetry.jsonl")),
        default_task_id=default_task_id or os.environ.get("THERMDASH_TASK_ID", "default_task"),
        scan_pii=scan_pii,
    )
    return TelemetryProxyServer((host, port), cfg)


def run_proxy_server(
    host: str = "127.0.0.1",
    port: int = 4000,
    upstream_url: str = "https://api.openai.com",
    log_path: str | Path = "telemetry.jsonl",
    default_task_id: str = "default_task",
    scan_pii: bool = True,
) -> None:
    """Start the local telemetry capture proxy and block until interrupted."""
    server = create_proxy_server(
        host=host,
        port=port,
        upstream_url=upstream_url,
        log_path=log_path,
        default_task_id=default_task_id,
        scan_pii=scan_pii,
    )
    actual_port = server.server_address[1]
    print(f"ThermDash Telemetry Proxy listening at http://{host}:{actual_port}")
    print(f"Forwarding to: {server.config.upstream_url} | Logging to: {server.config.log_path}")
    print("Point OPENAI_BASE_URL / ANTHROPIC_BASE_URL / `hermes model` custom endpoint here. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down ThermDash Telemetry Proxy...")
    finally:
        server.server_close()
