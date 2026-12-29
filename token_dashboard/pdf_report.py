"""Executive PDF report generator for ThermDash Complete (ReportLab).

Design principles:
- Leads with business outcomes, financial operating spend/loss, and reliability amplification.
- Computes and displays financial API spend loss (L_C) and energy loss (L_E) strictly separately.
- Preserves negative deltas when a tested workflow outperforms the reference baseline.
- Explicitly labels missing or unmeasured data as 'Not quantified' / 'Not estimated'.
- Includes mandatory provenance footnotes distinguishing cloud inference grid regions from the
  client's local grid (e.g., Quebec hydro) and clarifying non-legal Law 25 discovery flags.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .n8n_audit import WorkflowAuditReport

if TYPE_CHECKING:
    from .agent_audit import AgentAuditReport


def _fmt_signed_usd(val: float) -> str:
    sign = "+" if val >= 0 else "-"
    return f"{sign}${abs(val):.4f}"


def _make_styles() -> dict[str, ParagraphStyle]:
    styles = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "TDTitle", parent=styles["Title"], fontSize=17, leading=21, textColor=colors.HexColor("#1B263B"), spaceAfter=3, alignment=0
        ),
        "subtitle": ParagraphStyle(
            "TDSub", parent=styles["Normal"], fontSize=9.0, leading=11.5, textColor=colors.HexColor("#415A77"), spaceAfter=10
        ),
        "h2": ParagraphStyle(
            "TDH2", parent=styles["Heading2"], fontSize=11.5, leading=14, textColor=colors.HexColor("#1B263B"), spaceBefore=9, spaceAfter=4
        ),
        "body": ParagraphStyle("TDBody", parent=styles["Normal"], fontSize=9.0, leading=12.2, spaceAfter=2),
        "cell": ParagraphStyle("TDCell", parent=styles["Normal"], fontSize=8.1, leading=10.5),
        "cell_hdr": ParagraphStyle(
            "TDCellHdr", parent=styles["Normal"], fontSize=8.1, leading=10.5, textColor=colors.white, fontName="Helvetica-Bold"
        ),
        "footnote": ParagraphStyle(
            "TDFoot", parent=styles["Normal"], fontSize=7.8, leading=10.5, textColor=colors.HexColor("#475569"), spaceBefore=4
        ),
        "hero_label": ParagraphStyle(
            "TDHeroLabel", parent=styles["Normal"], fontSize=9.0, leading=11, textColor=colors.HexColor("#1E293B"), fontName="Helvetica-Bold"
        ),
        "hero_value": ParagraphStyle(
            "TDHeroVal", parent=styles["Title"], fontSize=18.5, leading=22, textColor=colors.HexColor("#0F172A"), alignment=0, spaceAfter=2
        ),
    }


def generate_audit_pdf(
    report: WorkflowAuditReport,
    out_path: str | Path,
    monthly_runs: int = 1000,
    staff_hourly_rate_usd: float = 45.0,
) -> Path:
    """Generate a formatted executive PDF audit report for an n8n workflow."""
    dest = Path(out_path)
    doc = SimpleDocTemplate(
        str(dest),
        pagesize=LETTER,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )
    st = _make_styles()

    story = []
    story.append(Paragraph(f"AI Workflow Assessment: {escape(report.workflow_name)}", st["title"]))
    source_label = escape(report.cost_source.replace("_", " ").upper())
    story.append(
        Paragraph(
            f"Prepared by Central 73 | Generated: {datetime.now().strftime('%Y-%m-%d')} | Cost Basis: <b>{source_label}</b>",
            st["subtitle"],
        )
    )

    if report.estimated_run_cost_usd is not None:
        monthly_api_cost = report.estimated_run_cost_usd * monthly_runs
        headline = f"${monthly_api_cost:,.2f} USD / month (Estimated API Spend)"
        detail = (
            f"Projected at {monthly_runs:,} runs/month (${report.estimated_run_cost_usd:.4f}/run). "
            f"Extra model calls observed: {report.extra_model_calls}/run (verify whether retries or required steps). "
            f"Staff correction cost is not automatically inferred; use actual observed minutes @ ${staff_hourly_rate_usd:.0f}/hr."
        )
    else:
        headline = "Financial Spend: Not Yet Quantified"
        detail = "No pinned models with pricing data were found, or external service invoices are required."

    hero_table = Table(
        [
            [Paragraph("OPERATING COST SUMMARY", st["hero_label"])],
            [Paragraph(escape(headline), st["hero_value"])],
            [Paragraph(escape(detail), st["body"])],
        ],
        colWidths=[7.0 * inch],
    )
    hero_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
            ("BOX", (0, 0), (-1, -1), 1.25, colors.HexColor("#475569")),
            ("LEFTPADDING", (0, 0), (-1, -1), 14),
            ("RIGHTPADDING", (0, 0), (-1, -1), 14),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ])
    )
    story.append(hero_table)
    story.append(Spacer(1, 10))

    story.append(Paragraph("1. LLM Nodes &amp; Token Cost Breakdown", st["h2"]))
    if report.llm_features:
        rows = [[
            Paragraph("Node", st["cell_hdr"]),
            Paragraph("Model", st["cell_hdr"]),
            Paragraph("Basis", st["cell_hdr"]),
            Paragraph("Tokens (In/Out)", st["cell_hdr"]),
            Paragraph("Runs", st["cell_hdr"]),
            Paragraph("API Cost/Run", st["cell_hdr"]),
            Paragraph("EcoLogits", st["cell_hdr"]),
        ]]
        for f in report.llm_features:
            cost_str = f"${f['cost_usd']:.4f}" if f["cost_usd"] is not None else "Not quantified"
            env_str = (
                f"{f['env_energy_kwh']:.5f} kWh"
                if f["env_status"] == "estimated" and f["env_energy_kwh"] is not None
                else "Not estimated"
            )
            rows.append([
                Paragraph(escape(str(f["node_name"])), st["cell"]),
                Paragraph(escape(str(f["model"])), st["cell"]),
                Paragraph(escape(str(f["basis"])), st["cell"]),
                Paragraph(f"{f['tokens_in']} / {f['tokens_out']}", st["cell"]),
                Paragraph(str(f["runs"]), st["cell"]),
                Paragraph(cost_str, st["cell"]),
                Paragraph(env_str, st["cell"]),
            ])
        t = Table(rows, colWidths=[1.25 * inch, 1.35 * inch, 0.95 * inch, 1.0 * inch, 0.45 * inch, 0.95 * inch, 1.05 * inch])
        t.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B263B")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("PADDING", (0, 0), (-1, -1), 5),
            ])
        )
        story.append(t)
    else:
        story.append(Paragraph("No pinned LLM models detected in this workflow.", st["body"]))

    if report.agent_harness_nodes:
        story.append(Paragraph("2. Agent Harness &amp; Orchestration", st["h2"]))
        for item in report.agent_harness_nodes:
            story.append(Paragraph(f"- {escape(item)}", st["body"]))

    story.append(Paragraph("3. AI Automation Diagnostics &amp; Review Flags", st["h2"]))
    story.append(
        Paragraph(
            f"Active nodes: {report.total_nodes} (sticky notes ignored: {report.sticky_notes_ignored}) | "
            f"Observed latency: {report.total_latency_ms:.0f} ms",
            st["body"],
        )
    )
    for flag in report.red_flags[:8]:
        story.append(Paragraph(f"<b>[RED]</b> {escape(flag)}", st["body"]))
    for flag in report.yellow_flags[:6]:
        story.append(Paragraph(f"<b>[YELLOW]</b> {escape(flag)}", st["body"]))
    for mig in report.migrations[:6]:
        story.append(Paragraph(f"<b>[OPTION]</b> {escape(mig)}", st["body"]))

    story.append(Paragraph("4. Environmental &amp; Provenance Appendix", st["h2"]))
    story.append(
        Paragraph(
            "Cloud environmental estimates use EcoLogits when the provider/model is supported; unsupported models are "
            "marked 'Not estimated' rather than zero. Do not apply client-local grid intensity (such as Quebec hydro) "
            "to remote cloud API calls unless the provider's data-center region is verified. Environmental figures are "
            "strictly separated from financial API charges, and Law 25 notes are engineering discovery indicators only.",
            st["footnote"],
        )
    )

    doc.build(story)
    return dest


def generate_agent_audit_pdf(
    report: "AgentAuditReport",
    out_path: str | Path,
    monthly_tasks: int = 1000,
) -> Path:
    """Generate an executive baseline-loss PDF report for any audited agent or AI service."""
    dest = Path(out_path)
    doc = SimpleDocTemplate(
        str(dest),
        pagesize=LETTER,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    st = _make_styles()
    lr = report.loss_report
    c_loss = lr.cost
    e_loss = lr.energy

    scale = monthly_tasks / max(1, lr.total_attempts)
    proj_spend_mo = c_loss.x_total * scale
    proj_delta_mo = c_loss.delta_x * scale

    story = []
    story.append(Paragraph(f"AI Service Loss &amp; Governance Audit: {escape(report.audit_name)}", st["title"]))
    sources_str = escape(", ".join(report.source_types).upper())
    cost_basis_str = escape(report.cost_source.replace("_", " ").upper())
    story.append(
        Paragraph(
            f"Prepared by Central 73 | Date: {datetime.now().strftime('%Y-%m-%d')} | "
            f"Telemetry: <b>{sources_str}</b> | Cost Basis: <b>{cost_basis_str}</b>",
            st["subtitle"],
        )
    )

    if report.cost_source == "unquantified":
        hero_headline = "API Spend & Loss: Unquantified (Add Model Rates to pricing.json)"
    elif proj_delta_mo >= 0:
        hero_headline = (
            f"${proj_delta_mo:,.2f} USD / mo Avoidable Spend Delta "
            f"({c_loss.loss_fraction * 100:.1f}% of ${proj_spend_mo:,.2f}/mo)"
        )
    else:
        hero_headline = (
            f"-${abs(proj_delta_mo):,.2f} USD / mo Net Savings vs. Reference "
            f"(Beat baseline by {abs(c_loss.loss_fraction) * 100:.1f}%)"
        )

    hero_detail = (
        f"Audited {lr.total_attempts} task attempt(s): {lr.accepted_outcomes} accepted ({lr.acceptance_rate * 100:.1f}%), "
        f"{lr.failed_attempts} failed. One user task triggered {lr.calls_per_attempt:.1f} API calls on average "
        f"({lr.total_api_calls} total calls). Projected at {monthly_tasks:,} tasks/month against reference "
        f"'{lr.reference_label}'."
    )

    hero_bg = "#FEF2F2" if proj_delta_mo > 0 and report.cost_source != "unquantified" else "#F1F5F9"
    hero_border = "#DC2626" if proj_delta_mo > 0 and report.cost_source != "unquantified" else "#475569"

    hero_table = Table(
        [
            [Paragraph("EXECUTIVE FINANCIAL &amp; RELIABILITY SUMMARY", st["hero_label"])],
            [Paragraph(escape(hero_headline), st["hero_value"])],
            [Paragraph(escape(hero_detail), st["body"])],
        ],
        colWidths=[7.2 * inch],
    )
    hero_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(hero_bg)),
            ("BOX", (0, 0), (-1, -1), 1.25, colors.HexColor(hero_border)),
            ("LEFTPADDING", (0, 0), (-1, -1), 12),
            ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ])
    )
    story.append(hero_table)
    story.append(Spacer(1, 10))

    # Section 1: Four-Row Matched Baseline vs. Reference Table (Separate Cost, Energy, Cloud Env)
    story.append(Paragraph("1. Outcome-Conditioned Baseline Loss Accounting", st["h2"]))

    iqr_txt = (
        f" (IQR: {e_loss.x_total_low:.2f}–{e_loss.x_total_high:.2f} J)"
        if e_loss.x_total_low is not None and e_loss.x_total_high is not None
        else ""
    )
    eco = report.ecologits_summary
    dc_label = str(eco.get("datacenter_location") or "provider default").replace("_", " ")
    if eco.get("status") == "estimated" and eco.get("energy_kwh") is not None:
        eco_obs = (
            f"{eco['energy_kwh']:.5f} kWh | {eco.get('gwp_kgco2eq') or 0.0:.5f} kgCO2e | "
            f"{eco.get('wcf_liters') or 0.0:.4f} L H2O"
        )
        eco_part = f"Coverage: {eco['estimated_calls']}/{eco['total_cloud_calls']} cloud calls ({dc_label})"
    else:
        eco_obs = "Not estimated"
        eco_part = f"0/{eco.get('total_cloud_calls', 0)} cloud calls supported by EcoLogits"

    pii_total_count = sum(report.pii_exposure_counts.values())
    gov_delta = f"{len(report.external_endpoints)} cloud endpoint(s); {pii_total_count} PII match(es)"
    ref_display = lr.reference_label.replace("_", " ")

    loss_rows = [
        [
            Paragraph("Audit Dimension", st["cell_hdr"]),
            Paragraph("Observed Total", st["cell_hdr"]),
            Paragraph("Reference (S * x_ref)", st["cell_hdr"]),
            Paragraph("Failure + Excess Partition", st["cell_hdr"]),
            Paragraph("Loss Fraction", st["cell_hdr"]),
        ],
        [
            Paragraph("<b>Accepted Outcomes (S)</b>", st["cell"]),
            Paragraph(f"{lr.accepted_outcomes} / {lr.total_attempts} tasks", st["cell"]),
            Paragraph(escape(ref_display), st["cell"]),
            Paragraph(f"{lr.failed_attempts} failed | {lr.calls_per_attempt:.1f} calls/task", st["cell"]),
            Paragraph(f"{(1.0 - lr.acceptance_rate) * 100:.1f}% fail rate", st["cell"]),
        ],
        [
            Paragraph("<b>API Spend Loss (L_C)</b>", st["cell"]),
            Paragraph(f"${c_loss.x_total:.4f} USD", st["cell"]),
            Paragraph(f"${c_loss.x_ref_total:.4f} USD (${c_loss.x_ref_per_outcome:.4f}/ok)", st["cell"]),
            Paragraph(
                f"Fail: ${c_loss.x_failure:.4f} | Excess: {_fmt_signed_usd(c_loss.excess_on_success)} "
                f"(Delta: {_fmt_signed_usd(c_loss.delta_x)})",
                st["cell"],
            ),
            Paragraph(f"{c_loss.loss_fraction * 100:+.1f}%", st["cell"]),
        ],
        [
            Paragraph("<b>Energy Loss (L_E)</b>", st["cell"]),
            Paragraph(escape(f"{e_loss.x_total:.3f} J{iqr_txt}"), st["cell"]),
            Paragraph(f"{e_loss.x_ref_total:.3f} J ({e_loss.x_ref_per_outcome:.3f} J/ok)", st["cell"]),
            Paragraph(
                f"Fail: {e_loss.x_failure:.3f} J | Excess: {e_loss.excess_on_success:+.3f} J "
                f"(Delta: {e_loss.delta_x:+.3f} J)",
                st["cell"],
            ),
            Paragraph(f"{e_loss.loss_fraction * 100:+.1f}%", st["cell"]),
        ],
        [
            Paragraph("<b>Cloud Env &amp; Law 25</b>", st["cell"]),
            Paragraph(escape(eco_obs), st["cell"]),
            Paragraph("Separate physical/gov layer", st["cell"]),
            Paragraph(escape(eco_part), st["cell"]),
            Paragraph(escape(gov_delta), st["cell"]),
        ],
    ]
    loss_table = Table(loss_rows, colWidths=[1.25 * inch, 1.55 * inch, 1.45 * inch, 1.95 * inch, 1.0 * inch])
    loss_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B263B")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("PADDING", (0, 0), (-1, -1), 5),
        ])
    )
    story.append(loss_table)

    # Section 1b: Workload classification & demand diagnostics
    lat = report.latency_profile or {}
    traf = report.traffic_profile or {}
    diag_parts = [f"<b>Workload classification:</b> {escape(report.workload.upper())}"]
    if lat.get("latency_p50_ms") is not None:
        diag_parts.append(
            f"<b>Latency p50/p95:</b> {lat.get('latency_p50_ms')}/{lat.get('latency_p95_ms')} ms"
            + (f" (SLA {lat.get('sla_ms')} ms, {lat.get('accepted_tasks_over_sla')} accepted over)" if lat.get("sla_ms") else "")
        )
    if traf.get("peak_to_mean_ratio") is not None:
        diag_parts.append(f"<b>Traffic peak/mean:</b> {traf.get('peak_to_mean_ratio')}x")
    if report.total_tool_calls:
        diag_parts.append(f"<b>Tool/data calls:</b> {report.data_calls_per_attempt:.1f} per task")
    story.append(Paragraph(" &nbsp;|&nbsp; ".join(diag_parts), st["footnote"]))
    story.append(Spacer(1, 4))

    # Section 2: Fully-Loaded Cost per Accepted Task (Unit Economics)
    story.append(Paragraph("2. Fully-Loaded Cost per Accepted Task (Unit Economics)", st["h2"]))
    cs = report.cost_structure or {}
    sticker = cs.get("sticker_cost_per_accepted_task_usd")
    effective = cs.get("effective_cost_per_accepted_task_usd")
    mult = cs.get("hidden_cost_multiplier")
    fixed_m = float(cs.get("monthly_fixed_usd") or 0.0)
    if cs and sticker is not None and effective is not None:
        if fixed_m > 0:
            story.append(
                Paragraph(
                    f"<b>Sticker (token layer):</b> ${sticker:.4f} per accepted task &nbsp;→&nbsp; "
                    f"<b>Fully loaded:</b> ${effective:.4f} per accepted task &nbsp;|&nbsp; "
                    f"<b>Hidden-cost multiplier:</b> {mult:.2f}x &nbsp;|&nbsp; "
                    f"<b>Outside-model share:</b> {(cs.get('outside_model_share') or 0.0) * 100:.1f}%",
                    st["body"],
                )
            )
            fl = cs.get("fixed_lines_monthly") or {}
            shares = cs.get("driver_shares") or {}
            cost_rows = [
                [
                    Paragraph("Cost Line (monthly, USD)", st["cell_hdr"]),
                    Paragraph("Monthly USD", st["cell_hdr"]),
                    Paragraph("Share of Total", st["cell_hdr"]),
                    Paragraph("Provenance", st["cell_hdr"]),
                ],
                [
                    Paragraph("<b>Token variable (API spend)</b>", st["cell"]),
                    Paragraph(f"${float(cs.get('monthly_token_usd') or 0.0):.4f}", st["cell"]),
                    Paragraph(f"{(cs.get('token_share') or 0.0) * 100:.1f}%", st["cell"]),
                    Paragraph("measured / priced telemetry", st["cell"]),
                ],
            ]
            for key, label in (
                ("reserved_capacity", "Reserved capacity (latency driver)"),
                ("data", "Data (vector DB, storage, egress)"),
                ("people", "People (ops + evaluation + governance hours)"),
                ("tools", "Tools (monitoring, orchestration, subscriptions)"),
            ):
                val = float(fl.get(key) or 0.0)
                if val <= 0:
                    continue
                cost_rows.append(
                    [
                        Paragraph(escape(label), st["cell"]),
                        Paragraph(f"${val:.4f}", st["cell"]),
                        Paragraph(f"{(shares.get(key) or 0.0) * 100:.1f}%", st["cell"]),
                        Paragraph("declared client input", st["cell"]),
                    ]
                )
            cost_rows.append(
                [
                    Paragraph("<b>Total monthly AI cost</b>", st["cell"]),
                    Paragraph(f"<b>${float(cs.get('monthly_total_usd') or 0.0):.4f}</b>", st["cell"]),
                    Paragraph("100.0%", st["cell"]),
                    Paragraph(f"{cs.get('monthly_accepted_outcomes')} accepted tasks/mo", st["cell"]),
                ]
            )
            cost_table = Table(cost_rows, colWidths=[3.0 * inch, 1.15 * inch, 1.05 * inch, 2.0 * inch])
            cost_table.setStyle(
                TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B263B")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ])
            )
            story.append(cost_table)
            story.append(
                Paragraph(
                    "Fixed cost lines are <b>client-declared allocations (estimated)</b>, not measured; the token line "
                    "is measured or priced telemetry. Loss fractions (L_C, L_E) above remain variable-layer metrics and "
                    "exclude these fixed lines by construction.",
                    st["footnote"],
                )
            )
        else:
            story.append(
                Paragraph(
                    f"<b>Sticker (token layer):</b> ${sticker:.4f} per accepted task. No fixed cost lines declared — "
                    "effective cost equals sticker cost (hidden-cost multiplier 1.00x). Declare reserved capacity, data, "
                    "people (ops/eval/governance hours) and tools to expose the fully-loaded cost per accepted task.",
                    st["body"],
                )
            )
            story.append(
                Paragraph(
                    "Build/training amortization and infrastructure dollarization are out of scope by decision "
                    "(see docs/METHOD.md). Fixed cost lines are client-declared, not measured.",
                    st["footnote"],
                )
            )
    else:
        story.append(Paragraph("Unit economics unavailable (no accepted outcomes in the audited window).", st["body"]))
    story.append(Spacer(1, 4))

    # Section 3: Per-Model / Route Attribution
    story.append(Paragraph("3. Model &amp; Provider Attribution Breakdown", st["h2"]))
    m_rows = [[
        Paragraph("Provider", st["cell_hdr"]),
        Paragraph("Model", st["cell_hdr"]),
        Paragraph("Calls", st["cell_hdr"]),
        Paragraph("Tokens (In / Cache / Out+Reas)", st["cell_hdr"]),
        Paragraph("API Cost", st["cell_hdr"]),
        Paragraph("Est. Energy", st["cell_hdr"]),
    ]]
    for m in report.model_breakdown:
        c_txt = f"${m['cost_usd']:.4f}" if m["cost_usd"] is not None else "Not quantified"
        e_txt = f"{m['energy_joules']:.3f} J" if m["energy_joules"] is not None else "Unmapped"
        out_plus_reas = int(m["tokens_out"]) + int(m["tokens_reasoning"])
        m_rows.append([
            Paragraph(escape(f"{m['provider']} ({'cloud' if m['is_cloud'] else 'local'})"), st["cell"]),
            Paragraph(escape(str(m["model"])), st["cell"]),
            Paragraph(str(m["api_calls"]), st["cell"]),
            Paragraph(f"{m['tokens_in']} / {m['tokens_cached_read']} / {out_plus_reas}", st["cell"]),
            Paragraph(c_txt, st["cell"]),
            Paragraph(e_txt, st["cell"]),
        ])
    m_table = Table(m_rows, colWidths=[1.15 * inch, 1.65 * inch, 0.55 * inch, 1.85 * inch, 0.95 * inch, 1.05 * inch])
    m_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B263B")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("PADDING", (0, 0), (-1, -1), 5),
        ])
    )
    story.append(m_table)

    # Section 4: Governance, Privacy & Reliability Flags
    story.append(Paragraph("4. Governance, Law 25 Discovery &amp; Reliability Diagnostics", st["h2"]))
    if report.external_endpoints:
        ep_list = ", ".join(report.external_endpoints[:5])
        story.append(Paragraph(f"<b>External Endpoints Contacted:</b> {escape(ep_list)}", st["body"]))
    for flag in report.red_flags:
        story.append(Paragraph(f"<b>[RED]</b> {escape(flag)}", st["body"]))
    for flag in report.yellow_flags:
        story.append(Paragraph(f"<b>[YELLOW]</b> {escape(flag)}", st["body"]))
    for flag in report.green_flags:
        story.append(Paragraph(f"<b>[GREEN]</b> {escape(flag)}", st["body"]))

    # Section 5: Mandatory Provenance & Grid-Region Footnote
    story.append(Paragraph("5. Methodology &amp; Grid-Region Provenance", st["h2"]))
    story.append(
        Paragraph(
            "1) <b>Separate Accounting</b>: Financial loss (L_C) and energy loss (L_E) are calculated independently via "
            "Delta_X = X_failure + (X_success - S * x_ref); Joule waste percentage is never equated to API dollar waste. "
            "2) <b>Grid-Region Boundary</b>: Cloud environmental figures (EcoLogits operational + embodied impacts and water "
            "footprint) reflect remote inference data-center assumptions—do not substitute the client's local electricity "
            "grid (such as Quebec hydro) unless inference physically runs in that region. Local hardware replacements "
            "should be metered directly with CodeCarbon or a wall power meter. "
            "3) <b>Engineering Scope</b>: Quebec Law 25 Art. 17 notes and local PII pattern counts are technical discovery "
            "indicators only and do not constitute legal advice.",
            st["footnote"],
        )
    )

    doc.build(story)
    return dest
