#!/usr/bin/env python3
"""Unified CLI for ThermDash Complete.

Subcommands:
- `calc-energy`     — Per-call energy with KV-cache split, reasoning tokens, and IQR bounds
- `audit-n8n`       — Static + runtime n8n workflow audit, Mermaid graph, Law 25 CSV, PDF
- `audit-telemetry` — Agnostic baseline-loss audit (Proxy JSONL, Hermes SQLite/JSONL, Claude Code, n8n)
- `audit-jsonl`     — Alias for `audit-telemetry`
- `proxy`           — Local OpenAI/Anthropic-compatible telemetry capture proxy (stdlib, streaming-safe)
- `serve` / `ui`    — Local interactive ThermDash Studio web UI
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from token_dashboard.agent_audit import audit_telemetry
from token_dashboard.cost_structure import CostStack
from token_dashboard.energy_table import lookup
from token_dashboard.inventory import (
    export_inventory_csv,
    export_inventory_json,
    inventory_from_agent_audit,
    inventory_from_n8n,
)
from token_dashboard.n8n_audit import N8nWorkflowAuditor
from token_dashboard.pdf_report import generate_agent_audit_pdf, generate_audit_pdf
from token_dashboard.proxy_capture import run_proxy_server
from token_dashboard.thermodynamics import efficiency
from token_dashboard.web_ui import run_server


def cmd_calc_energy(args: argparse.Namespace) -> int:
    c = lookup(args.model)
    rep = efficiency(
        n_in=args.tokens_in,
        n_out=args.tokens_out,
        c=c,
        q=args.quality,
        n_reasoning=args.reasoning_tokens,
        rework_turns=args.rework_turns,
        latency_ms=args.latency_ms,
        n_cached=args.cached_tokens,
    )
    print(
        json.dumps(
            {
                "model": c.model,
                "gpu": c.gpu,
                "quantization": c.quantization,
                "measured": c.measured,
                "e_in_joules": round(rep.e_in, 6),
                "e_in_iqr_low_joules": round(rep.e_in_low, 6),
                "e_in_iqr_high_joules": round(rep.e_in_high, 6),
                "w_useful_joules": round(rep.w_useful, 6),
                "eta": round(rep.eta, 4),
                "waste_share": round(rep.waste_share, 4),
                "rework_turns": rep.rework_turns,
                "latency_ms": rep.latency_ms,
            },
            indent=2,
        )
    )
    return 0


def cmd_audit_n8n(args: argparse.Namespace) -> int:
    auditor = N8nWorkflowAuditor.from_file(args.workflow)
    exec_data = json.loads(Path(args.execution_log).read_text(encoding="utf-8")) if args.execution_log else None
    report = auditor.audit(
        assumed_in_tokens=args.tokens_in,
        assumed_out_tokens=args.tokens_out,
        execution_data=exec_data,
    )
    cost_str = f"${report.estimated_run_cost_usd:.4f}" if report.estimated_run_cost_usd is not None else "Not quantified"
    est_envs = [e for e in report.environmental_estimates if e.get("status") == "estimated" and e.get("energy_kwh") is not None]
    if est_envs:
        total_kwh = sum(float(e["energy_kwh"]) for e in est_envs)
        eco_str = f"{total_kwh:.6f} kWh ({len(est_envs)}/{len(report.environmental_estimates)} nodes)"
    else:
        eco_str = "Not estimated"

    print(f"=== ThermDash Complete — n8n Audit: {report.workflow_name} ===")
    print(f"Cost Basis: {report.cost_source.upper()} | Active Nodes: {report.total_nodes}")
    print(f"Est. API Cost/Run: {cost_str} | Extra Model Calls: {report.extra_model_calls}")
    print(f"EcoLogits Cloud Energy/Run: {eco_str}\n")

    if args.inventory_out:
        items = inventory_from_n8n(report)
        if args.inventory_out.endswith(".csv"):
            export_inventory_csv(items, args.inventory_out)
        else:
            export_inventory_json(items, args.inventory_out)
        print(f"Inventory written to: {args.inventory_out}")

    if args.mermaid_out:
        Path(args.mermaid_out).write_text(report.mermaid_graph, encoding="utf-8")
        print(f"Mermaid graph written to: {args.mermaid_out}")

    if args.pdf_out:
        generate_audit_pdf(
            report,
            args.pdf_out,
            monthly_runs=args.monthly_runs,
            staff_hourly_rate_usd=args.hourly_rate,
        )
        print(f"Executive PDF report written to: {args.pdf_out}")

    return 0


def cmd_audit_telemetry(args: argparse.Namespace) -> int:
    failed = {s.strip() for s in args.failed_tasks.split(",") if s.strip()} if args.failed_tasks else set()
    people_usd = (
        (args.ops_hours_monthly + args.eval_hours_monthly + args.governance_hours_monthly)
        * args.hourly_rate
    )
    fixed_costs = CostStack(
        reserved_capacity_usd=args.reserved_capacity_monthly_usd,
        data_usd=args.data_monthly_usd,
        people_usd=people_usd,
        tools_usd=args.tools_monthly_usd,
        window_days=args.cost_window_days,
    )
    report = audit_telemetry(
        source=args.log_file,
        ref_energy_j=args.ref_energy,
        ref_cost_usd=args.ref_cost,
        reference_telemetry=args.reference_telemetry,
        reference_execution_log=args.reference_execution_log,
        execution_log=args.execution_log,
        failed_tasks=failed,
        reference_label=args.ref_label,
        audit_name=args.name,
        datacenter_location=args.datacenter_location,
        scan_pii=not args.no_pii_scan,
        fixed_costs=fixed_costs,
        monthly_tasks=args.monthly_tasks,
        sla_ms=args.sla_ms,
    )
    payload = report.to_dict()

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Audit JSON written to: {args.json_out}", file=sys.stderr)

    if args.inventory_out:
        items = inventory_from_agent_audit(report)
        if args.inventory_out.endswith(".csv"):
            export_inventory_csv(items, args.inventory_out)
        else:
            export_inventory_json(items, args.inventory_out)
        print(f"Inventory written to: {args.inventory_out}", file=sys.stderr)

    if args.pdf_out:
        generate_agent_audit_pdf(report, args.pdf_out, monthly_tasks=args.monthly_tasks)
        print(f"Executive Loss PDF written to: {args.pdf_out}", file=sys.stderr)

    print(json.dumps(payload, indent=2))
    return 0


def cmd_proxy(args: argparse.Namespace) -> int:
    run_proxy_server(
        host=args.host,
        port=args.port,
        upstream_url=args.upstream,
        log_path=args.log,
        default_task_id=args.task_id,
        scan_pii=not args.no_pii_scan,
    )
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    run_server(host=args.host, port=args.port, open_browser=not args.no_browser)
    return 0


def _add_telemetry_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "log_file",
        help="Path to telemetry (.jsonl proxy/Claude/Hermes log, Hermes state.db SQLite, or n8n .json)",
    )
    parser.add_argument("--ref-energy", type=float, default=None, help="Reference Joules per accepted outcome")
    parser.add_argument("--ref-cost", type=float, default=None, help="Reference USD per accepted outcome")
    parser.add_argument(
        "--reference-telemetry",
        default=None,
        help="Optional matched reference telemetry file (e.g., optimized Hermes JSONL or deterministic n8n JSON)",
    )
    parser.add_argument("--reference-execution-log", default=None, help="Optional n8n execution log for reference")
    parser.add_argument("--execution-log", default=None, help="Optional n8n execution log when auditing an n8n JSON")
    parser.add_argument("--failed-tasks", default="", help="Comma-separated task_ids that failed QA")
    parser.add_argument("--ref-label", default=None, help="Custom label for the reference baseline")
    parser.add_argument("--name", default=None, help="Human-readable audit title for PDF and Law 25 inventory")
    parser.add_argument("--datacenter-location", default=None, help="Optional EcoLogits ISO-3 datacenter country code")
    parser.add_argument("--monthly-tasks", type=int, default=1000, help="Monthly task volume for PDF projection")
    # --- Fully-loaded cost per accepted task: client-declared monthly fixed cost lines ---
    parser.add_argument("--cost-window-days", type=int, default=30, help="Billing window (days) the declared fixed costs refer to")
    parser.add_argument("--reserved-capacity-monthly-usd", type=float, default=0.0, help="Declared USD/month for reserved/provisioned capacity (latency driver)")
    parser.add_argument("--data-monthly-usd", type=float, default=0.0, help="Declared USD/month for vector DB, storage, egress")
    parser.add_argument("--tools-monthly-usd", type=float, default=0.0, help="Declared USD/month for monitoring/orchestration/tool subscriptions")
    parser.add_argument("--ops-hours-monthly", type=float, default=0.0, help="Declared monthly hours: prompt/system maintenance")
    parser.add_argument("--eval-hours-monthly", type=float, default=0.0, help="Declared monthly hours: output evaluation/acceptance review")
    parser.add_argument("--governance-hours-monthly", type=float, default=0.0, help="Declared monthly hours: governance/compliance upkeep")
    parser.add_argument("--hourly-rate", type=float, default=45.0, help="Hourly rate (USD) applied to declared ops/eval/governance hours")
    parser.add_argument("--sla-ms", type=float, default=None, help="Declared interactive latency SLA (ms); flagged for chat/agent workloads only")
    parser.add_argument("--no-pii-scan", action="store_true", help="Disable local PII pattern counting")
    parser.add_argument("--inventory-out", default=None, help="Export Law 25 tool inventory (.csv or .json)")
    parser.add_argument("--pdf-out", default=None, help="Export formatted executive baseline-loss PDF (.pdf)")
    parser.add_argument("--json-out", default=None, help="Write full JSON audit report to file")
    parser.set_defaults(func=cmd_audit_telemetry)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="thermdash", description="ThermDash Complete CLI")
    sub = p.add_subparsers(dest="command", required=True)

    calc = sub.add_parser("calc-energy", help="Compute per-call energy with KV-cache split and IQR bounds")
    calc.add_argument("--model", required=True)
    calc.add_argument("--in", dest="tokens_in", type=int, required=True)
    calc.add_argument("--out", dest="tokens_out", type=int, required=True)
    calc.add_argument("--cached", dest="cached_tokens", type=int, default=0, help="KV-cached prompt tokens")
    calc.add_argument("--reasoning", dest="reasoning_tokens", type=int, default=0)
    calc.add_argument("--quality", type=float, default=None)
    calc.add_argument("--rework-turns", type=int, default=1)
    calc.add_argument("--latency-ms", type=float, default=None)
    calc.set_defaults(func=cmd_calc_energy)

    n8n = sub.add_parser("audit-n8n", help="Audit an n8n workflow JSON for cost, EcoLogits impact, and Law 25 flags")
    n8n.add_argument("workflow", help="Path to n8n workflow JSON")
    n8n.add_argument("--execution-log", default=None, help="Optional n8n execution JSON for runtime token counts")
    n8n.add_argument("--in", dest="tokens_in", type=int, default=1000)
    n8n.add_argument("--out", dest="tokens_out", type=int, default=400)
    n8n.add_argument("--monthly-runs", type=int, default=1000)
    n8n.add_argument("--hourly-rate", type=float, default=45.0)
    n8n.add_argument("--inventory-out", default=None, help="Export Law 25 tool inventory (.csv or .json)")
    n8n.add_argument("--mermaid-out", default=None, help="Export Mermaid dependency graph (.mmd)")
    n8n.add_argument("--pdf-out", default=None, help="Export formatted executive PDF report (.pdf)")
    n8n.set_defaults(func=cmd_audit_n8n)

    at = sub.add_parser(
        "audit-telemetry",
        help="Audit agent-agnostic telemetry (Proxy JSONL, Hermes state.db, Claude Code, Clawdbot, or n8n)",
    )
    _add_telemetry_args(at)

    aj = sub.add_parser("audit-jsonl", help="Alias for audit-telemetry")
    _add_telemetry_args(aj)

    prx = sub.add_parser("proxy", help="Start local OpenAI/Anthropic-compatible telemetry logging proxy")
    prx.add_argument("--host", default="127.0.0.1")
    prx.add_argument("--port", type=int, default=4000)
    prx.add_argument("--upstream", default="https://api.openai.com", help="Upstream API base URL")
    prx.add_argument("--log", default="telemetry.jsonl", help="Output JSONL telemetry file path")
    prx.add_argument("--task-id", default="default_task", help="Default task_id when X-ThermDash-Task-Id header is absent")
    prx.add_argument("--no-pii-scan", action="store_true", help="Disable local PII pattern counter")
    prx.set_defaults(func=cmd_proxy)

    for cmd_name in ("serve", "ui"):
        srv = sub.add_parser(cmd_name, help="Launch the local ThermDash Studio web UI")
        srv.add_argument("--host", default="127.0.0.1")
        srv.add_argument("--port", type=int, default=8501)
        srv.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
        srv.set_defaults(func=cmd_serve)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
