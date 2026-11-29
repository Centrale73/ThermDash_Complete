"""Law 25 / Governance AI Tool Inventory exporter.

Aggregates detected AI tools from n8n workflows and/or service-agnostic agent telemetry
into structured CSV or JSON inventories (source_type, source_name, tool_or_node, vendor,
model, is_cloud, review_note).
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import io
import json
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

from .n8n_audit import WorkflowAuditReport

if TYPE_CHECKING:
    from .agent_audit import AgentAuditReport


@dataclass(frozen=True)
class InventoryItem:
    source_type: str  # e.g., "n8n_workflow", "proxy_jsonl", "hermes_sqlite", "claude_code_jsonl"
    source_name: str
    tool_or_node: str
    vendor: str
    model: str
    is_cloud: bool
    review_note: str = ""


def inventory_from_n8n(report: WorkflowAuditReport) -> list[InventoryItem]:
    items: list[InventoryItem] = []
    for node in report.detected_nodes:
        if node["vendor"] in ("native_logic", "native_trigger", "native_data", "native_ui"):
            continue
        note = "Verify Law 25 Art. 17 cross-border transfer & PIA" if node["is_cloud"] else "Local / internal node"
        items.append(
            InventoryItem(
                source_type="n8n_workflow",
                source_name=report.workflow_name,
                tool_or_node=node["node_name"],
                vendor=node["vendor"],
                model=node["model"] or "unpinned",
                is_cloud=bool(node["is_cloud"]),
                review_note=note,
            )
        )
    return items


def inventory_from_agent_audit(report: "AgentAuditReport") -> list[InventoryItem]:
    """Build Law 25 discovery inventory rows from an agnostic AgentAuditReport."""
    items: list[InventoryItem] = []
    src_label = "+".join(report.source_types) if report.source_types else "agent_telemetry"
    has_pii = bool(report.pii_exposure_counts)
    for row in report.model_breakdown:
        is_cloud = bool(row["is_cloud"])
        if is_cloud:
            note = "Verify Law 25 Art. 17 cross-border transfer & PIA"
            if has_pii:
                note += " (PII patterns detected in session)"
        else:
            note = "Local / self-hosted inference endpoint"
        items.append(
            InventoryItem(
                source_type=src_label,
                source_name=report.audit_name,
                tool_or_node=f"{row['provider']}:{row['api_calls']}_calls",
                vendor=str(row["provider"]),
                model=str(row["model"]) or "unpinned",
                is_cloud=is_cloud,
                review_note=note,
            )
        )
    return items


def export_inventory_json(items: Iterable[InventoryItem], out_path: str | Path | None = None) -> str:
    payload = json.dumps([asdict(i) for i in items], indent=2)
    if out_path:
        Path(out_path).write_text(payload, encoding="utf-8")
    return payload


def export_inventory_csv(items: Iterable[InventoryItem], out_path: str | Path | None = None) -> str:
    buf = io.StringIO()
    fieldnames = ["source_type", "source_name", "tool_or_node", "vendor", "model", "is_cloud", "review_note"]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for item in items:
        writer.writerow(asdict(item))
    content = buf.getvalue()
    if out_path:
        Path(out_path).write_text(content, encoding="utf-8")
    return content
