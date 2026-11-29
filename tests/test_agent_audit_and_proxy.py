"""End-to-end tests for agnostic telemetry ingestion, live proxy capture, Hermes SQLite, Claude Code, and CLI."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import threading
import time
import urllib.request

import pytest

from cli import main as cli_main
from token_dashboard.agent_audit import audit_telemetry
from token_dashboard.inventory import inventory_from_agent_audit
from token_dashboard.pdf_report import generate_agent_audit_pdf
from token_dashboard.proxy_capture import create_proxy_server


class _MockUpstreamHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        if req.get("stream"):
            # Verify proxy auto-injected stream_options.include_usage
            assert req.get("stream_options", {}).get("include_usage") is True
            chunks = [
                'data: {"id":"chatcmpl-1","model":"gpt-4o-mini-2024-07-18","choices":[{"delta":{"content":"OK"}}]}\n\n',
                'data: {"id":"chatcmpl-1","model":"gpt-4o-mini-2024-07-18","choices":[],"usage":{"prompt_tokens":1200,"completion_tokens":150,"prompt_tokens_details":{"cached_tokens":800}}}\n\n',
                "data: [DONE]\n\n",
            ]
            payload = "".join(chunks).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(payload)
        else:
            resp = {
                "id": "chatcmpl-2",
                "model": req.get("model", "gpt-4o"),
                "usage": {
                    "prompt_tokens": 1800,
                    "completion_tokens": 320,
                    "prompt_tokens_details": {"cached_tokens": 600},
                    "completion_tokens_details": {"reasoning_tokens": 120},
                },
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)


def test_live_proxy_json_and_sse_streaming_to_audit_and_pdf(tmp_path: Path):
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstreamHandler)
    up_port = upstream.server_address[1]
    up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    up_thread.start()

    log_file = tmp_path / "proxy_telemetry.jsonl"
    proxy = create_proxy_server(
        host="127.0.0.1",
        port=0,
        upstream_url=f"http://127.0.0.1:{up_port}/v1",
        log_path=log_file,
        default_task_id="fallback_task",
        scan_pii=True,
    )
    prx_port = proxy.server_address[1]
    prx_thread = threading.Thread(target=proxy.serve_forever, daemon=True)
    prx_thread.start()

    try:
        # 1. Non-streaming call with PII in messages (ensure PII counted but raw email never written to disk)
        req1 = urllib.request.Request(
            f"http://127.0.0.1:{prx_port}/v1/chat/completions",
            data=json.dumps({
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Invoice for billing@clientcorp.ca phone 514-555-0199 H2X 1Y4"}],
            }).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer sk-secret-never-log-me",
                "X-ThermDash-Task-Id": "inv_ok",
            },
            method="POST",
        )
        with urllib.request.urlopen(req1, timeout=5) as r1:
            assert r1.status == 200

        # 2. Streaming SSE call (as Hermes Agent / Claude Code emit by default)
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{prx_port}/v1/chat/completions",
            data=json.dumps({
                "model": "gpt-4o-mini",
                "stream": True,
                "messages": [{"role": "user", "content": "Retry failed extraction"}],
            }).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "X-ThermDash-Task-Id": "inv_fail",
            },
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=5) as r2:
            sse_out = r2.read().decode("utf-8")
            assert "[DONE]" in sse_out
    finally:
        proxy.shutdown()
        proxy.server_close()
        upstream.shutdown()
        upstream.server_close()

    raw_log = log_file.read_text(encoding="utf-8")
    assert "sk-secret-never-log-me" not in raw_log
    assert "billing@clientcorp.ca" not in raw_log
    lines = [json.loads(line) for line in raw_log.splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0]["pii_counts"]["email"] == 1
    assert lines[0]["pii_counts"]["phone"] == 1
    assert lines[0]["pii_counts"]["ca_postal_code"] == 1
    # OpenAI completion_tokens=320 included 120 reasoning_tokens -> visible tokens_out=200, tokens_reasoning=120
    assert lines[0]["tokens_out"] == 200
    assert lines[0]["tokens_reasoning"] == 120
    assert lines[1]["stream"] is True
    assert lines[1]["tokens_in"] == 1200
    assert lines[1]["tokens_cached"] == 800
    assert lines[1]["tokens_out"] == 150

    report = audit_telemetry(
        source=log_file,
        ref_energy_j=0.04,
        ref_cost_usd=0.0015,
        failed_tasks={"inv_fail"},
        audit_name="Live Proxy Hermes Benchmark",
    )
    assert report.loss_report.total_attempts == 2
    assert report.loss_report.accepted_outcomes == 1
    assert report.pii_exposure_counts["email"] == 1
    assert report.loss_report.cost.x_failure > 0

    inv = inventory_from_agent_audit(report)
    assert len(inv) == 2

    pdf_path = tmp_path / "agent_loss.pdf"
    generate_agent_audit_pdf(report, pdf_path, monthly_tasks=1000)
    assert pdf_path.exists()
    assert pdf_path.stat().st_size > 2000


def test_hermes_sqlite_ingestion_with_subagent_rollup(tmp_path: Path):
    db_path = tmp_path / "state.db"
    conn = sqlite3.connect(str(db_path))
    now = time.time()
    conn.executescript(
        """
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            model TEXT,
            parent_session_id TEXT,
            started_at REAL NOT NULL,
            ended_at REAL,
            input_tokens INTEGER DEFAULT 0,
            output_tokens INTEGER DEFAULT 0,
            cache_read_tokens INTEGER DEFAULT 0,
            cache_write_tokens INTEGER DEFAULT 0,
            reasoning_tokens INTEGER DEFAULT 0,
            billing_provider TEXT,
            billing_base_url TEXT,
            actual_cost_usd REAL,
            api_call_count INTEGER DEFAULT 0
        );
        CREATE TABLE session_model_usage (
            session_id TEXT NOT NULL,
            model TEXT NOT NULL,
            billing_provider TEXT NOT NULL DEFAULT '',
            billing_base_url TEXT NOT NULL DEFAULT '',
            billing_mode TEXT NOT NULL DEFAULT '',
            task TEXT NOT NULL DEFAULT '',
            api_call_count INTEGER NOT NULL DEFAULT 0,
            input_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            cache_read_tokens INTEGER NOT NULL DEFAULT 0,
            cache_write_tokens INTEGER NOT NULL DEFAULT 0,
            reasoning_tokens INTEGER NOT NULL DEFAULT 0,
            estimated_cost_usd REAL NOT NULL DEFAULT 0,
            actual_cost_usd REAL NOT NULL DEFAULT 0
        );
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT
        );
        """
    )
    # Parent session + delegated child subagent session using a smaller model
    conn.execute(
        "INSERT INTO sessions (id, source, model, parent_session_id, started_at, ended_at, api_call_count) VALUES (?, 'cli', 'anthropic/claude-opus-5.5', NULL, ?, ?, 5)",
        ("sess_root_1", now - 25.0, now - 5.0),
    )
    conn.execute(
        "INSERT INTO sessions (id, source, model, parent_session_id, started_at, ended_at, api_call_count) VALUES (?, 'subagent', 'openai/gpt-4o-mini', 'sess_root_1', ?, ?, 3)",
        ("sess_child_1", now - 18.0, now - 8.0),
    )
    conn.execute(
        "INSERT INTO session_model_usage VALUES ('sess_root_1', 'anthropic/claude-opus-5.5', 'openrouter', 'https://openrouter.ai/api/v1', '', '', 5, 12000, 1400, 9000, 1500, 800, 0.0, 0.0)",
    )
    conn.execute(
        "INSERT INTO session_model_usage VALUES ('sess_child_1', 'openai/gpt-4o-mini', 'openai', 'https://api.openai.com/v1', '', 'delegate', 3, 4500, 600, 2000, 0, 0, 0.0, 0.0)",
    )
    conn.execute(
        "INSERT INTO messages (session_id, role, content) VALUES ('sess_root_1', 'user', 'Send summary to ops@entreprise-qc.ca')",
    )
    conn.commit()
    conn.close()

    rep = audit_telemetry(db_path, ref_energy_j=1.5, ref_cost_usd=0.015, scan_pii=True)
    # Child subagent rolled into sess_root_1 -> 1 logical task with 8 combined API calls across 2 models
    assert rep.subagent_sessions_rolled_up == 1
    assert rep.loss_report.total_attempts == 1
    assert rep.loss_report.total_api_calls == 8
    assert len(rep.model_breakdown) == 2
    assert rep.pii_exposure_counts.get("email") == 1
    assert rep.loss_report.cost.x_total > 0.0
    assert rep.loss_report.energy.x_total > 0.0


def test_claude_code_transcript_dedup_and_n8n_reference_comparison(tmp_path: Path):
    # Claude Code writes multiple partial snapshots with identical message.id during streaming
    claude_jsonl = tmp_path / "claude_session.jsonl"
    rows = [
        {"type": "user", "sessionId": "cc_1", "message": {"role": "user", "content": "Contact jean@clinique.qc.ca"}},
        {
            "type": "assistant",
            "sessionId": "cc_1",
            "message": {
                "id": "msg_01ABC",
                "model": "claude-3-5-sonnet-20241022",
                "usage": {"input_tokens": 500, "cache_read_input_tokens": 2000, "output_tokens": 40},
            },
        },
        {
            "type": "assistant",
            "sessionId": "cc_1",
            "message": {
                "id": "msg_01ABC",
                "model": "claude-3-5-sonnet-20241022",
                "usage": {"input_tokens": 500, "cache_read_input_tokens": 2000, "output_tokens": 310},
            },
        },
    ]
    claude_jsonl.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    # Deterministic n8n reference workflow on gpt-4o-mini
    ref_n8n = tmp_path / "ref_n8n.json"
    ref_n8n.write_text(
        json.dumps({
            "name": "Deterministic Invoice Extractor",
            "nodes": [
                {
                    "name": "Mini Extractor",
                    "type": "@n8n/n8n-nodes-langchain.lmChatOpenAi",
                    "parameters": {"model": {"value": "gpt-4o-mini"}},
                }
            ],
            "connections": {},
        }),
        encoding="utf-8",
    )

    rep = audit_telemetry(source=claude_jsonl, reference_telemetry=ref_n8n, scan_pii=True)
    # Deduplicated msg_01ABC -> exactly 1 API call with output_tokens == 310, input_tokens == 2500
    assert rep.loss_report.total_api_calls == 1
    assert rep.model_breakdown[0]["tokens_out"] == 310
    assert rep.model_breakdown[0]["tokens_in"] == 2500
    assert rep.pii_exposure_counts.get("email") == 1
    assert "matched_reference:Deterministic Invoice Extractor" == rep.loss_report.reference_label
    assert rep.loss_report.cost.delta_x > 0


def test_cli_commands_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    # 1. calc-energy with --cached
    rc = cli_main(["calc-energy", "--model", "gpt-4o", "--in", "2000", "--cached", "1500", "--out", "300"])
    assert rc == 0
    calc_out = json.loads(capsys.readouterr().out)
    assert calc_out["e_in_joules"] > 0

    # 2. audit-n8n (verifies refactored WorkflowAuditReport fields don't crash CLI)
    wf_file = tmp_path / "wf.json"
    wf_file.write_text(
        json.dumps({
            "name": "CLI Workflow",
            "nodes": [{"name": "LLM", "type": "@n8n/n8n-nodes-langchain.lmChatOpenAi", "parameters": {"model": "gpt-4o-mini"}}],
            "connections": {},
        }),
        encoding="utf-8",
    )
    rc = cli_main(["audit-n8n", str(wf_file)])
    assert rc == 0
    n8n_stdout = capsys.readouterr().out
    assert "CLI Workflow" in n8n_stdout
    assert "BASELINE_ESTIMATE" in n8n_stdout

    # 3. audit-jsonl alias with PDF and CSV deliverables
    log_file = tmp_path / "run.jsonl"
    log_file.write_text(
        json.dumps({"task_id": "t1", "model": "gpt-4o", "tokens_in": 1500, "tokens_out": 300, "endpoint": "https://api.openai.com/v1/chat/completions"}) + "\n",
        encoding="utf-8",
    )
    inv_csv = tmp_path / "inv.csv"
    loss_pdf = tmp_path / "loss.pdf"
    rc = cli_main([
        "audit-jsonl",
        str(log_file),
        "--ref-energy", "0.02",
        "--ref-cost", "0.001",
        "--inventory-out", str(inv_csv),
        "--pdf-out", str(loss_pdf),
    ])
    assert rc == 0
    aj_out = json.loads(capsys.readouterr().out)
    assert aj_out["tasks_audited"] == 1
    assert inv_csv.exists()
    assert loss_pdf.exists()
