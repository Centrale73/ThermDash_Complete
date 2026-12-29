"""Service-agnostic AI telemetry ingestor and outcome-conditioned loss auditor.

Ingests telemetry across heterogeneous AI services into a unified audit pipeline:
- ThermDash local proxy JSONL (`proxy_capture.py`)
- NousResearch Hermes Agent SQLite (`state.db`: `sessions` + `session_model_usage` + subagent lineage)
- Hermes trajectory JSONL, Claude Code / Clawdbot transcript JSONL, and raw OpenAI/Anthropic logs
- n8n workflow JSON (+ optional n8n runtime execution JSON)

Connects three independent engines without conflating their outputs:
1. Financial Engine (`pricing.json` or explicit billed telemetry) -> C_total, C_failure, C_excess, L_C
2. Energy & Environmental Engine (`thermodynamics.py` + `energy.json` + `environmental.py` EcoLogits/CodeCarbon)
   -> E_total (with IQR bounds), E_failure, E_excess, L_E, plus cloud kWh / kgCO2eq / water L
3. Privacy & Governance Engine -> external endpoints, vendor concentration, subagent/call amplification,
   unpinned models, and local PII exposure counts for Quebec Law 25 discovery.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
import sqlite3
from typing import Any

from .cost_structure import CostStack, cost_structure_audit
from .energy_table import lookup as lookup_energy
from .environmental import LocalEnergyMeasurement, estimate_cloud_impact
from .n8n_audit import N8nWorkflowAuditor, REGULATORY_HINTS
from .proxy_capture import extract_normalized_usage, scan_pii_counts
from .thermodynamics import (
    BaselineLossReport,
    MissingEnergyConstantsError,
    TaskAttempt,
    baseline_loss_audit,
    energy_input,
)

_DEFAULT_PRICING_JSON = Path(__file__).parent.parent / "pricing.json"
_SNAPSHOT_RE = re.compile(r"-(\d{4}-\d{2}-\d{2}|\d{8}|\d{4}|latest)$")
_PINNED_SNAPSHOT_RE = re.compile(r"(\d{4}-\d{2}-\d{2}|\d{8}|\d+\.\d+)")


@dataclass(frozen=True)
class TelemetryEvent:
    """Normalized model invocation or route attribution record from any AI service."""

    source_type: str
    task_id: str
    provider: str
    endpoint: str
    model: str
    is_cloud: bool
    tokens_in: int
    tokens_out: int
    tokens_cached_read: int = 0
    tokens_cached_write: int = 0
    tokens_reasoning: int = 0
    api_calls: int = 1
    latency_ms: float = 0.0
    explicit_cost_usd: float | None = None
    pii_counts: dict[str, int] = field(default_factory=dict)
    accepted: bool | None = None
    timestamp: float | None = None  # epoch seconds (proxy JSONL); drives traffic profile
    tool_calls: int = 0  # tool/data calls observed for this invocation


@dataclass
class AgentAuditReport:
    """Complete multi-engine loss and governance report for any audited AI service."""

    audit_name: str
    source_types: list[str]
    loss_report: BaselineLossReport
    cost_source: str  # "explicit_telemetry", "pricing_table", "mixed", "local_zero_api", "unquantified"
    energy_coverage_ratio: float  # Share of API calls mapped in energy.json
    model_breakdown: list[dict[str, Any]] = field(default_factory=list)
    task_breakdown: list[dict[str, Any]] = field(default_factory=list)
    ecologits_summary: dict[str, Any] = field(default_factory=dict)
    local_codecarbon: dict[str, Any] | None = None
    external_endpoints: list[str] = field(default_factory=list)
    pii_exposure_counts: dict[str, int] = field(default_factory=dict)
    subagent_sessions_rolled_up: int = 0
    unpriced_models: list[str] = field(default_factory=list)
    unmapped_energy_models: list[str] = field(default_factory=list)
    red_flags: list[str] = field(default_factory=list)
    yellow_flags: list[str] = field(default_factory=list)
    green_flags: list[str] = field(default_factory=list)
    datacenter_location: str | None = None
    workload: str = "unclassified"  # chat | batch | agent | unclassified
    cost_structure: dict[str, Any] = field(default_factory=dict)  # sticker vs fully-loaded cost/task
    latency_profile: dict[str, Any] = field(default_factory=dict)  # p50/p95 per task attempt
    traffic_profile: dict[str, Any] = field(default_factory=dict)  # demand variability from timestamps
    total_tool_calls: int = 0
    data_calls_per_attempt: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["financial_loss_usd"] = asdict(self.loss_report.cost)
        data["energy_loss_joules"] = asdict(self.loss_report.energy)
        data["tasks_audited"] = self.loss_report.total_attempts
        data["accepted_outcomes"] = self.loss_report.accepted_outcomes
        data["acceptance_rate"] = self.loss_report.acceptance_rate
        data["total_api_calls"] = self.loss_report.total_api_calls
        data["calls_per_task"] = self.loss_report.calls_per_attempt
        return data


def infer_provider_and_cloud(model: str, endpoint: str = "", explicit_provider: str = "") -> tuple[str, bool]:
    """Infer canonical provider name and whether inference traverses an external cloud."""
    ep_lower = (endpoint or "").lower()
    prov_lower = (explicit_provider or "").lower()
    mod_lower = (model or "").lower()
    combined = f"{prov_lower} {mod_lower} {ep_lower}"

    is_local_host = any(
        loc in ep_lower
        for loc in ("11434", "1234", "ollama", "lmstudio", "llama.cpp", "vllm-local")
    ) or prov_lower in ("ollama", "local_ollama", "lmstudio", "local_lmstudio", "local", "llamacpp")

    if is_local_host:
        if "lmstudio" in combined or "1234" in ep_lower:
            return "local_lmstudio", False
        return "local_ollama", False

    if "/" in model:
        prefix = model.split("/", 1)[0].lower()
        if prefix in ("anthropic", "openai", "google", "mistralai", "mistral", "cohere"):
            norm = "mistral" if prefix == "mistralai" else prefix
            return norm, True

    if "anthropic" in combined or "claude" in mod_lower:
        return "anthropic", True
    if "gemini" in mod_lower or "googleapis.com" in ep_lower or prov_lower in ("google", "google_genai", "vertex"):
        return "google", True
    if "mistral" in combined or "codestral" in mod_lower:
        return "mistral", True
    if "cohere" in combined or "command-r" in mod_lower:
        return "cohere", True
    if "openrouter" in ep_lower or prov_lower == "openrouter":
        return "openrouter", True
    if "nousresearch" in combined or "hermes" in mod_lower:
        return "nous_portal", True
    if "deepseek" in combined:
        return "deepseek", True
    if any(tok in mod_lower for tok in ("gpt-", "o1", "o3", "o4")) or "openai.com" in ep_lower or prov_lower == "openai":
        return "openai", True

    if ep_lower.startswith(("http://127.0.0.1", "http://localhost", "http://0.0.0.0")):
        return (prov_lower or "local_endpoint"), False
    return (prov_lower or "openai"), True


def load_pricing_models(pricing_path: Path | None = None) -> dict[str, dict[str, Any]]:
    p = pricing_path or _DEFAULT_PRICING_JSON
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("models"), dict):
        return raw["models"]
    return raw if isinstance(raw, dict) else {}


def estimate_event_cost_usd(
    event: TelemetryEvent,
    pricing: dict[str, dict[str, Any]],
) -> tuple[float | None, str]:
    """Compute USD cost for one TelemetryEvent using explicit billing or pricing.json."""
    if event.explicit_cost_usd is not None and event.explicit_cost_usd >= 0.0:
        return float(event.explicit_cost_usd), "explicit_telemetry"

    if not event.is_cloud:
        return 0.0, "local_zero_api"

    raw_model = (event.model or "").strip()
    if not raw_model or raw_model == "unknown":
        return None, "unquantified"

    stripped_prov = raw_model.split("/")[-1].strip() if "/" in raw_model else raw_model
    stripped_snap = _SNAPSHOT_RE.sub("", stripped_prov)
    dot_snap = re.sub(r"(?<=\d)-(?=\d)", ".", stripped_snap)

    rates = (
        pricing.get(raw_model)
        or pricing.get(stripped_prov)
        or pricing.get(stripped_snap)
        or pricing.get(dot_snap)
    )
    if not rates:
        lower_snap = stripped_snap.lower()
        best_len = 0
        for k, v in pricing.items():
            kl = k.lower()
            if lower_snap.startswith(kl) or kl.startswith(lower_snap):
                if len(kl) > best_len and isinstance(v, dict):
                    rates = v
                    best_len = len(kl)

    if not isinstance(rates, dict):
        return None, "unquantified"

    in_rate = float(rates.get("input_per_1m", rates.get("input", 0.0)))
    out_rate = float(rates.get("output_per_1m", rates.get("output", 0.0)))
    cached_rate = float(rates.get("cached_input_per_1m", rates.get("cached_input", in_rate)))

    cached_in = min(event.tokens_in, max(0, event.tokens_cached_read))
    uncached_in = max(0, event.tokens_in - cached_in)
    billed_out = max(0, event.tokens_out) + max(0, event.tokens_reasoning)

    usd = (uncached_in * in_rate + cached_in * cached_rate + billed_out * out_rate) / 1_000_000.0
    return usd, "pricing_table"


def _is_sqlite_file(path: Path) -> bool:
    if path.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
        return True
    try:
        with path.open("rb") as fh:
            return fh.read(16).startswith(b"SQLite format 3")
    except OSError:
        return False


def _load_hermes_sqlite(db_path: Path, scan_pii: bool = False) -> tuple[list[TelemetryEvent], int]:
    """Extract TelemetryEvents from a NousResearch Hermes Agent `state.db` SQLite store."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        tables = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "sessions" not in tables:
            raise ValueError(f"SQLite database '{db_path}' does not contain a Hermes 'sessions' table")

        sessions_rows = conn.execute("SELECT * FROM sessions").fetchall()
        parent_map: dict[str, str | None] = {}
        sessions_by_id: dict[str, sqlite3.Row] = {}
        for r in sessions_rows:
            sid = str(r["id"])
            sessions_by_id[sid] = r
            parent_map[sid] = str(r["parent_session_id"]) if r["parent_session_id"] else None

        def resolve_root(sid: str) -> tuple[str, bool]:
            cur = sid
            seen: set[str] = {cur}
            rolled = False
            while parent_map.get(cur) and parent_map[cur] in sessions_by_id and parent_map[cur] not in seen:
                nxt = parent_map[cur]
                assert nxt is not None
                seen.add(nxt)
                cur = nxt
                rolled = True
            return cur, rolled

        subagents_rolled = 0
        for sid in sessions_by_id:
            _, rolled = resolve_root(sid)
            if rolled:
                subagents_rolled += 1

        pii_by_root: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        if scan_pii and "messages" in tables:
            for mrow in conn.execute("SELECT session_id, role, content FROM messages WHERE role='user'").fetchall():
                if mrow["content"]:
                    root_id, _ = resolve_root(str(mrow["session_id"]))
                    for k, cnt in scan_pii_counts(str(mrow["content"])).items():
                        pii_by_root[root_id][k] += cnt

        route_rows_by_session: dict[str, list[sqlite3.Row]] = defaultdict(list)
        if "session_model_usage" in tables:
            for urow in conn.execute("SELECT * FROM session_model_usage").fetchall():
                route_rows_by_session[str(urow["session_id"])].append(urow)

        events: list[TelemetryEvent] = []
        attached_pii_roots: set[str] = set()

        for sid, srow in sessions_by_id.items():
            root_id, _ = resolve_root(sid)
            s_keys = srow.keys()
            started = float(srow["started_at"] or 0.0) if "started_at" in s_keys else 0.0
            ended = float(srow["ended_at"] or 0.0) if "ended_at" in s_keys and srow["ended_at"] else 0.0
            dur_ms = max(0.0, (ended - started) * 1000.0) if ended > started else 0.0

            pii_for_event: dict[str, int] = {}
            if root_id in pii_by_root and root_id not in attached_pii_roots:
                pii_for_event = dict(pii_by_root[root_id])
                attached_pii_roots.add(root_id)

            r_list = route_rows_by_session.get(sid, [])
            if r_list:
                per_route_lat = dur_ms / len(r_list) if dur_ms > 0 else 0.0
                for idx, urow in enumerate(r_list):
                    uk = urow.keys()
                    model = str(urow["model"] or srow["model"] or "unknown")
                    b_prov = str(urow["billing_provider"] or "") if "billing_provider" in uk else ""
                    b_url = str(urow["billing_base_url"] or "") if "billing_base_url" in uk else ""
                    provider, is_cloud = infer_provider_and_cloud(model, b_url, b_prov)
                    actual_cost = (
                        float(urow["actual_cost_usd"])
                        if "actual_cost_usd" in uk and urow["actual_cost_usd"] not in (None, 0, 0.0)
                        else None
                    )
                    calls = max(1, int(urow["api_call_count"] or 1)) if "api_call_count" in uk else 1
                    events.append(
                        TelemetryEvent(
                            source_type="hermes_sqlite",
                            task_id=root_id,
                            provider=provider,
                            endpoint=b_url or f"hermes://{provider}",
                            model=model,
                            is_cloud=is_cloud,
                            tokens_in=int(urow["input_tokens"] or 0),
                            tokens_out=int(urow["output_tokens"] or 0),
                            tokens_cached_read=int(urow["cache_read_tokens"] or 0) if "cache_read_tokens" in uk else 0,
                            tokens_cached_write=int(urow["cache_write_tokens"] or 0) if "cache_write_tokens" in uk else 0,
                            tokens_reasoning=int(urow["reasoning_tokens"] or 0) if "reasoning_tokens" in uk else 0,
                            api_calls=calls,
                            latency_ms=round(per_route_lat, 2),
                            explicit_cost_usd=actual_cost,
                            pii_counts=pii_for_event if idx == 0 else {},
                        )
                    )
                    pii_for_event = {}
            else:
                in_t = int(srow["input_tokens"] or 0) if "input_tokens" in s_keys else 0
                out_t = int(srow["output_tokens"] or 0) if "output_tokens" in s_keys else 0
                calls_raw = int(srow["api_call_count"] or 0) if "api_call_count" in s_keys else 0
                if in_t == 0 and out_t == 0 and calls_raw == 0:
                    continue
                model = str(srow["model"] or "unknown") if "model" in s_keys else "unknown"
                b_prov = str(srow["billing_provider"] or "") if "billing_provider" in s_keys else ""
                b_url = str(srow["billing_base_url"] or "") if "billing_base_url" in s_keys else ""
                provider, is_cloud = infer_provider_and_cloud(model, b_url, b_prov)
                actual_cost = (
                    float(srow["actual_cost_usd"])
                    if "actual_cost_usd" in s_keys and srow["actual_cost_usd"] not in (None, 0, 0.0)
                    else None
                )
                events.append(
                    TelemetryEvent(
                        source_type="hermes_sqlite",
                        task_id=root_id,
                        provider=provider,
                        endpoint=b_url or f"hermes://{provider}",
                        model=model,
                        is_cloud=is_cloud,
                        tokens_in=in_t,
                        tokens_out=out_t,
                        tokens_cached_read=int(srow["cache_read_tokens"] or 0) if "cache_read_tokens" in s_keys else 0,
                        tokens_cached_write=int(srow["cache_write_tokens"] or 0) if "cache_write_tokens" in s_keys else 0,
                        tokens_reasoning=int(srow["reasoning_tokens"] or 0) if "reasoning_tokens" in s_keys else 0,
                        api_calls=max(1, calls_raw),
                        latency_ms=round(dur_ms, 2),
                        explicit_cost_usd=actual_cost,
                        pii_counts=pii_for_event,
                    )
                )

        return events, subagents_rolled
    finally:
        conn.close()


def _events_from_records(records: list[dict[str, Any]], scan_pii: bool = False) -> list[TelemetryEvent]:
    """Normalize heterogeneous JSON/JSONL records (Proxy, Claude Code, Clawdbot, Hermes, OpenAI/Anthropic)."""
    # Deduplicate Claude Code streaming assistant snapshots keyed by (task_id, message.id)
    deduped_records: list[dict[str, Any]] = []
    msg_id_index: dict[tuple[str, str], int] = {}
    pending_pii_by_task: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for rec in records:
        if not isinstance(rec, dict):
            continue

        task_id = str(
            rec.get("task_id")
            or rec.get("session_id")
            or rec.get("sessionId")
            or rec.get("conversation_id")
            or rec.get("run_id")
            or "default_task"
        )

        # Capture user-message PII in transcript formats (Claude Code / Hermes trajectories) before skipping non-usage rows
        rec_type = str(rec.get("type") or rec.get("role") or "").lower()
        if scan_pii and rec_type == "user":
            msg_content = (rec.get("message") or {}).get("content") if isinstance(rec.get("message"), dict) else rec.get("content")
            for k, cnt in scan_pii_counts(msg_content).items():
                pending_pii_by_task[task_id][k] += cnt

        msg_obj = rec.get("message") if isinstance(rec.get("message"), dict) else None
        msg_id = str(msg_obj.get("id")) if msg_obj and msg_obj.get("id") else None
        if msg_id:
            key = (task_id, msg_id)
            if key in msg_id_index:
                deduped_records[msg_id_index[key]] = rec
            else:
                msg_id_index[key] = len(deduped_records)
                deduped_records.append(rec)
        else:
            deduped_records.append(rec)

    events: list[TelemetryEvent] = []
    flushed_pii_tasks: set[str] = set()

    for rec in deduped_records:
        task_id = str(
            rec.get("task_id")
            or rec.get("session_id")
            or rec.get("sessionId")
            or rec.get("conversation_id")
            or rec.get("run_id")
            or "default_task"
        )

        has_direct_tokens = any(
            k in rec
            for k in ("tokens_in", "tokens_out", "input_tokens", "output_tokens", "prompt_tokens", "completion_tokens")
        )
        norm = extract_normalized_usage(rec)

        if not has_direct_tokens and not norm["has_usage"]:
            continue

        if has_direct_tokens:
            t_in = int(rec.get("tokens_in", rec.get("input_tokens", rec.get("prompt_tokens", 0))) or 0)
            t_out = int(rec.get("tokens_out", rec.get("output_tokens", rec.get("completion_tokens", 0))) or 0)
            t_cache_r = int(
                rec.get("tokens_cached", rec.get("tokens_cached_read", rec.get("cache_read_tokens", rec.get("cached_tokens", 0))))
                or 0
            )
            t_cache_w = int(rec.get("tokens_cached_write", rec.get("cache_write_tokens", 0)) or 0)
            t_reas = int(rec.get("tokens_reasoning", rec.get("reasoning_tokens", 0)) or 0)
        else:
            t_in = norm["tokens_in"]
            t_out = norm["tokens_out"]
            t_cache_r = norm["tokens_cached_read"]
            t_cache_w = norm["tokens_cached_write"]
            t_reas = norm["tokens_reasoning"]

        msg_obj = rec.get("message") if isinstance(rec.get("message"), dict) else {}
        model = str(rec.get("model") or msg_obj.get("model") or "unknown")
        endpoint = str(rec.get("endpoint") or rec.get("base_url") or rec.get("billing_base_url") or "")
        explicit_prov = str(rec.get("provider") or rec.get("billing_provider") or "")
        provider, is_cloud = infer_provider_and_cloud(model, endpoint, explicit_prov)

        src_type = str(rec.get("source_type") or "")
        if not src_type:
            if "sessionId" in rec and isinstance(rec.get("message"), dict):
                src_type = "claude_code_jsonl"
            elif "billing_provider" in rec or "cache_read_tokens" in rec:
                src_type = "hermes_jsonl"
            else:
                src_type = "generic_jsonl"

        explicit_cost: float | None = None
        for ck in ("cost_usd", "actual_cost_usd", "costUSD"):
            if isinstance(rec.get(ck), (int, float)):
                explicit_cost = float(rec[ck])
                break
        if explicit_cost is None and norm["explicit_cost_usd"] is not None:
            explicit_cost = norm["explicit_cost_usd"]

        pii_merged: dict[str, int] = {}
        if isinstance(rec.get("pii_counts"), dict):
            for k, v in rec["pii_counts"].items():
                if int(v) > 0:
                    pii_merged[str(k)] = int(v)
        if scan_pii and not pii_merged:
            raw_prompt = rec.get("messages") or rec.get("prompt") or rec.get("input")
            for k, v in scan_pii_counts(raw_prompt).items():
                pii_merged[k] = pii_merged.get(k, 0) + v
        if task_id in pending_pii_by_task and task_id not in flushed_pii_tasks:
            for k, v in pending_pii_by_task[task_id].items():
                pii_merged[k] = pii_merged.get(k, 0) + v
            flushed_pii_tasks.add(task_id)

        accepted_val: bool | None = rec.get("accepted") if isinstance(rec.get("accepted"), bool) else None
        calls = max(1, int(rec.get("api_calls", rec.get("runs", 1)) or 1))
        latency_ms = float(rec.get("latency_ms", rec.get("durationMs", 0.0)) or 0.0)
        raw_ts = rec.get("timestamp", rec.get("ts"))
        timestamp_val: float | None = None
        if isinstance(raw_ts, (int, float)):
            timestamp_val = float(raw_ts)
        raw_tc = rec.get("tool_calls", rec.get("tool_call_count", 0))
        tool_calls_val = max(0, int(raw_tc)) if isinstance(raw_tc, (int, float)) else 0

        events.append(
            TelemetryEvent(
                source_type=src_type,
                task_id=task_id,
                provider=provider,
                endpoint=endpoint,
                model=model,
                is_cloud=is_cloud,
                tokens_in=max(0, t_in),
                tokens_out=max(0, t_out),
                tokens_cached_read=max(0, t_cache_r),
                tokens_cached_write=max(0, t_cache_w),
                tokens_reasoning=max(0, t_reas),
                api_calls=calls,
                latency_ms=max(0.0, latency_ms),
                explicit_cost_usd=explicit_cost,
                pii_counts=pii_merged,
                accepted=accepted_val,
                timestamp=timestamp_val,
                tool_calls=tool_calls_val,
            )
        )

    return events


# ---------------------------------------------------------------------------
# Workload classification and demand/latency profiles
# ---------------------------------------------------------------------------


def classify_workload(
    total_attempts: int,
    total_api_calls: int,
    calls_per_attempt: float,
    subagent_sessions_rolled_up: int = 0,
    total_tool_calls: int = 0,
) -> str:
    """Classify an audited workload into chat | batch | agent | unclassified.

    Signals already present in the telemetry:
    - agent: multi-call attempts (calls_per_attempt > 1.5), delegated subagents, or tool calls
    - chat: single smooth call per attempt without delegation or tools
    - batch: many single-call attempts where no chat-style single-user session is identifiable
    - unclassified: too little signal

    The classification drives which cost drivers the report emphasizes (IBM driver set):
    chat -> inference + latency + traffic; batch -> total inference + infrastructure;
    agent -> inference x steps + data + tools.
    """
    if total_attempts <= 0:
        return "unclassified"
    if calls_per_attempt > 1.5 or subagent_sessions_rolled_up > 0 or total_tool_calls > 0:
        return "agent"
    if calls_per_attempt <= 1.25:
        # Distinguish chat from batch by volume shape: batch shows many distinct task ids
        # each with a single call and no delegated lineage.
        if total_attempts >= 3:
            return "batch"
        return "chat"
    return "unclassified"


def _percentile(values: list[float], pct: float) -> float | None:
    """Linear-interpolated percentile on a sorted copy; None for empty input."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    frac = k - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def build_latency_profile(
    per_task_latency_ms: list[float],
    accepted_latencies_ms: list[float],
    sla_ms: float | None = None,
    workload: str = "unclassified",
) -> dict[str, Any]:
    """p50/p95 latency across attempts, with an SLA comparison when a tier is declared."""
    all_p50 = _percentile(per_task_latency_ms, 50.0)
    all_p95 = _percentile(per_task_latency_ms, 95.0)
    acc_p50 = _percentile(accepted_latencies_ms, 50.0)
    acc_p95 = _percentile(accepted_latencies_ms, 95.0)
    above_sla = None
    if sla_ms is not None and accepted_latencies_ms:
        above_sla = sum(1 for v in accepted_latencies_ms if v > sla_ms)
    return {
        "tasks_with_latency": len(per_task_latency_ms),
        "latency_p50_ms": round(all_p50, 2) if all_p50 is not None else None,
        "latency_p95_ms": round(all_p95, 2) if all_p95 is not None else None,
        "accepted_latency_p50_ms": round(acc_p50, 2) if acc_p50 is not None else None,
        "accepted_latency_p95_ms": round(acc_p95, 2) if acc_p95 is not None else None,
        "sla_ms": sla_ms,
        "accepted_tasks_over_sla": above_sla,
        "sla_applicable": workload in ("chat", "agent"),
    }


def build_traffic_profile(timestamps: list[float]) -> dict[str, Any]:
    """Demand variability from event timestamps (epoch seconds).

    Reports the peak-to-mean request ratio over active hour buckets: a high ratio means
    peak-sized capacity sits largely unused off-peak (the traffic cost driver).
    """
    if not timestamps:
        return {"status": "no_timestamps", "timestamped_events": 0}
    span_s = max(timestamps) - min(timestamps)
    buckets: dict[int, int] = defaultdict(int)
    for t in timestamps:
        buckets[int(t // 3600)] += 1
    counts = list(buckets.values())
    active_hours = len(counts)
    peak = max(counts)
    mean = sum(counts) / active_hours
    return {
        "status": "estimated_from_event_timestamps",
        "timestamped_events": len(timestamps),
        "span_hours": round(span_s / 3600.0, 2),
        "active_hours": active_hours,
        "requests_per_hour_mean": round(mean, 2),
        "peak_hour_requests": peak,
        "peak_to_mean_ratio": round(peak / mean, 2) if mean > 0 else None,
    }


def _load_n8n_as_events(
    workflow_obj: dict[str, Any],
    execution_data: dict[str, Any] | None = None,
    assumed_in_tokens: int = 1000,
    assumed_out_tokens: int = 400,
) -> list[TelemetryEvent]:
    """Convert an n8n workflow (+ optional execution log) into canonical TelemetryEvents."""
    report = N8nWorkflowAuditor(workflow_obj).audit(
        assumed_in_tokens=assumed_in_tokens,
        assumed_out_tokens=assumed_out_tokens,
        execution_data=execution_data,
    )
    wf_task_id = report.workflow_name or "n8n_workflow"
    events: list[TelemetryEvent] = []
    for feat in report.llm_features:
        vendor = str(feat["vendor"])
        is_cloud = vendor not in ("local_ollama", "local_lmstudio")
        events.append(
            TelemetryEvent(
                source_type="n8n_workflow",
                task_id=wf_task_id,
                provider=vendor,
                endpoint=f"n8n://{vendor}/{feat['node_name']}",
                model=str(feat["model"]),
                is_cloud=is_cloud,
                tokens_in=int(feat["tokens_in"]),
                tokens_out=int(feat["tokens_out"]),
                api_calls=max(1, int(feat["runs"])),
                latency_ms=float(report.total_latency_ms) / max(1, len(report.llm_features)),
                explicit_cost_usd=feat.get("cost_usd"),
            )
        )
    return events


def load_telemetry_events(
    source: str | Path | list[dict[str, Any]],
    execution_log: str | Path | dict[str, Any] | None = None,
    scan_pii: bool = False,
) -> tuple[list[TelemetryEvent], int]:
    """Auto-detect and load telemetry events from SQLite, JSONL, JSON array, or n8n JSON.

    Returns (events, subagent_sessions_rolled_up).
    """
    if isinstance(source, list):
        return _events_from_records(source, scan_pii=scan_pii), 0

    if isinstance(source, Path) or (isinstance(source, str) and "\n" not in source and Path(source).exists()):
        path = Path(source)
        if _is_sqlite_file(path):
            return _load_hermes_sqlite(path, scan_pii=scan_pii)
        raw_text = path.read_text(encoding="utf-8").strip()
    elif isinstance(source, str):
        raw_text = source.strip()
        if not raw_text:
            raise ValueError("Telemetry source is empty")
        # If passed a nonexistent file path string without JSON characters, raise FileNotFoundError
        if raw_text[0] not in ("{", "["):
            raise FileNotFoundError(f"Telemetry file not found: {source}")
    else:
        raise TypeError(f"Unsupported telemetry source type: {type(source)}")

    if not raw_text:
        return [], 0

    # Try whole-document JSON first (n8n workflow object, single event dict, or JSON array)
    try:
        parsed_doc = json.loads(raw_text)
        if isinstance(parsed_doc, dict) and isinstance(parsed_doc.get("nodes"), list):
            exec_obj: dict[str, Any] | None = None
            if isinstance(execution_log, dict):
                exec_obj = execution_log
            elif execution_log is not None:
                exec_obj = json.loads(Path(execution_log).read_text(encoding="utf-8"))
            return _load_n8n_as_events(parsed_doc, execution_data=exec_obj), 0
        if isinstance(parsed_doc, list):
            return _events_from_records(parsed_doc, scan_pii=scan_pii), 0
        if isinstance(parsed_doc, dict):
            if isinstance(parsed_doc.get("events"), list):
                return _events_from_records(parsed_doc["events"], scan_pii=scan_pii), 0
            return _events_from_records([parsed_doc], scan_pii=scan_pii), 0
    except json.JSONDecodeError:
        pass

    # Fallback: newline-delimited JSONL
    records: list[dict[str, Any]] = []
    for idx, line in enumerate(raw_text.splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                records.append(obj)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {idx}: {exc}") from exc

    return _events_from_records(records, scan_pii=scan_pii), 0


def audit_telemetry(
    source: str | Path | list[dict[str, Any]],
    ref_energy_j: float | None = None,
    ref_cost_usd: float | None = None,
    reference_telemetry: str | Path | list[dict[str, Any]] | None = None,
    reference_execution_log: str | Path | dict[str, Any] | None = None,
    execution_log: str | Path | dict[str, Any] | None = None,
    failed_tasks: set[str] | None = None,
    reference_label: str | None = None,
    audit_name: str | None = None,
    datacenter_location: str | None = None,
    scan_pii: bool = True,
    local_measurement: LocalEnergyMeasurement | None = None,
    pricing_path: Path | None = None,
    energy_path: Path | None = None,
    fixed_costs: CostStack | None = None,
    monthly_tasks: int | None = None,
    sla_ms: float | None = None,
) -> AgentAuditReport:
    """Run an integral financial, energy/environmental, and governance loss audit.

    `fixed_costs` optionally supplies client-declared monthly fixed cost lines
    (reserved capacity, data, people, tools); with `monthly_tasks` this yields the
    fully-loaded cost per accepted task alongside the token-layer sticker cost.
    """
    failed = {t.strip() for t in (failed_tasks or set()) if t and t.strip()}
    pricing = load_pricing_models(pricing_path)

    events, subagents_rolled = load_telemetry_events(source, execution_log=execution_log, scan_pii=scan_pii)
    if not events:
        raise ValueError("No auditable LLM telemetry events found in source")

    # Derive reference baseline from a matched reference telemetry source if provided
    if reference_telemetry is not None and (ref_energy_j is None or ref_cost_usd is None):
        ref_report = audit_telemetry(
            source=reference_telemetry,
            ref_energy_j=0.0,
            ref_cost_usd=0.0,
            execution_log=reference_execution_log,
            scan_pii=False,
            pricing_path=pricing_path,
            energy_path=energy_path,
        )
        ref_s = max(1, ref_report.loss_report.accepted_outcomes)
        if ref_energy_j is None:
            ref_energy_j = ref_report.loss_report.energy.x_success / ref_s
        if ref_cost_usd is None:
            ref_cost_usd = ref_report.loss_report.cost.x_success / ref_s
        if not reference_label:
            reference_label = f"matched_reference:{ref_report.audit_name}"

    task_agg: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "energy_j": 0.0,
            "energy_low_j": 0.0,
            "energy_high_j": 0.0,
            "cost_usd": 0.0,
            "api_calls": 0,
            "latency_ms": 0.0,
            "tokens_in": 0,
            "tokens_out": 0,
            "tokens_cached_read": 0,
            "tokens_reasoning": 0,
            "tool_calls": 0,
            "accepted_override": None,
        }
    )
    timestamps: list[float] = []
    model_agg: dict[tuple[str, str, bool], dict[str, Any]] = defaultdict(
        lambda: {
            "tokens_in": 0,
            "tokens_out": 0,
            "tokens_cached_read": 0,
            "tokens_reasoning": 0,
            "api_calls": 0,
            "energy_j": 0.0,
            "cost_usd": 0.0,
            "cost_quantified": True,
            "energy_mapped": True,
            "eco_energy_kwh": 0.0,
            "eco_gwp_kgco2eq": 0.0,
            "eco_estimated_calls": 0,
        }
    )

    cost_sources_seen: set[str] = set()
    unpriced_models: set[str] = set()
    unmapped_energy_models: set[str] = set()
    unpinned_models: set[str] = set()
    endpoints: set[str] = set()
    cloud_vendors: set[str] = set()
    pii_totals: dict[str, int] = defaultdict(int)

    total_calls_all = 0
    energy_mapped_calls = 0

    eco_total_kwh = 0.0
    eco_usage_kwh = 0.0
    eco_gwp_kg = 0.0
    eco_embodied_gwp_kg = 0.0
    eco_wcf_liters = 0.0
    eco_estimated_calls = 0
    eco_cloud_calls = 0
    eco_warnings: set[str] = set()

    for ev in events:
        total_calls_all += ev.api_calls

        # 1. Financial Engine
        ev_cost, c_src = estimate_event_cost_usd(ev, pricing)
        cost_sources_seen.add(c_src)
        if ev_cost is None:
            unpriced_models.add(ev.model)
            ev_cost_val = 0.0
            cost_ok = False
        else:
            ev_cost_val = ev_cost
            cost_ok = True

        # 2. Thermodynamic Energy Engine (per-call tokens + KV-cache prefill split)
        try:
            constants = lookup_energy(ev.model, path=energy_path)
            ev_e_j = energy_input(
                n_in=ev.tokens_in,
                n_out=ev.tokens_out,
                c=constants,
                n_reasoning=ev.tokens_reasoning,
                n_cached=ev.tokens_cached_read,
            )
            ev_e_low = ev_e_j * constants.iqr_low
            ev_e_high = ev_e_j * constants.iqr_high
            energy_mapped_calls += ev.api_calls
            energy_ok = True
        except MissingEnergyConstantsError:
            unmapped_energy_models.add(ev.model)
            ev_e_j = 0.0
            ev_e_low = 0.0
            ev_e_high = 0.0
            energy_ok = False

        # 3. Cloud Environmental Engine (EcoLogits)
        m_key = (ev.provider, ev.model, ev.is_cloud)
        if ev.is_cloud:
            eco_cloud_calls += ev.api_calls
            lat_s = max(0.05, (ev.latency_ms / 1000.0)) if ev.latency_ms > 0 else 1.0
            eco = estimate_cloud_impact(
                provider=ev.provider,
                model_name=ev.model,
                output_tokens=max(1, ev.tokens_out + ev.tokens_reasoning),
                request_latency_s=lat_s,
                input_tokens=ev.tokens_in,
                cache_read_tokens=ev.tokens_cached_read,
                cache_write_tokens=ev.tokens_cached_write,
                datacenter_location=datacenter_location,
            )
            if eco.status == "estimated" and eco.energy_kwh is not None:
                eco_total_kwh += eco.energy_kwh
                eco_usage_kwh += eco.usage_energy_kwh or eco.energy_kwh
                eco_gwp_kg += eco.gwp_kgco2eq or 0.0
                eco_embodied_gwp_kg += eco.embodied_gwp_kgco2eq or 0.0
                eco_wcf_liters += eco.wcf_liters or 0.0
                eco_estimated_calls += ev.api_calls
                model_agg[m_key]["eco_energy_kwh"] += eco.energy_kwh
                model_agg[m_key]["eco_gwp_kgco2eq"] += eco.gwp_kgco2eq or 0.0
                model_agg[m_key]["eco_estimated_calls"] += ev.api_calls
            for w in eco.warnings:
                eco_warnings.add(w)

        # 4. Governance & Privacy Exposure
        if ev.is_cloud:
            cloud_vendors.add(ev.provider)
            if ev.endpoint:
                endpoints.add(ev.endpoint)
            for p_cat, p_cnt in ev.pii_counts.items():
                pii_totals[p_cat] += p_cnt

        if not ev.model or ev.model == "unknown" or ev.model.endswith("-latest") or not _PINNED_SNAPSHOT_RE.search(ev.model):
            unpinned_models.add(ev.model or "unpinned")

        t_slot = task_agg[ev.task_id]
        t_slot["energy_j"] += ev_e_j
        t_slot["energy_low_j"] += ev_e_low
        t_slot["energy_high_j"] += ev_e_high
        t_slot["cost_usd"] += ev_cost_val
        t_slot["api_calls"] += ev.api_calls
        t_slot["latency_ms"] += ev.latency_ms
        t_slot["tokens_in"] += ev.tokens_in
        t_slot["tokens_out"] += ev.tokens_out
        t_slot["tokens_cached_read"] += ev.tokens_cached_read
        t_slot["tokens_reasoning"] += ev.tokens_reasoning
        t_slot["tool_calls"] += ev.tool_calls
        if ev.timestamp is not None:
            timestamps.append(ev.timestamp)
        if ev.accepted is False:
            t_slot["accepted_override"] = False
        elif ev.accepted is True and t_slot["accepted_override"] is None:
            t_slot["accepted_override"] = True

        m_slot = model_agg[m_key]
        m_slot["tokens_in"] += ev.tokens_in
        m_slot["tokens_out"] += ev.tokens_out
        m_slot["tokens_cached_read"] += ev.tokens_cached_read
        m_slot["tokens_reasoning"] += ev.tokens_reasoning
        m_slot["api_calls"] += ev.api_calls
        m_slot["energy_j"] += ev_e_j
        m_slot["cost_usd"] += ev_cost_val
        if not cost_ok:
            m_slot["cost_quantified"] = False
        if not energy_ok:
            m_slot["energy_mapped"] = False

    attempts: list[TaskAttempt] = []
    task_rows: list[dict[str, Any]] = []
    for tid, vals in task_agg.items():
        is_accepted = (tid not in failed) and (vals["accepted_override"] is not False)
        attempts.append(
            TaskAttempt(
                task_id=tid,
                energy_joules=vals["energy_j"],
                cost_usd=vals["cost_usd"],
                accepted=is_accepted,
                energy_low_joules=vals["energy_low_j"],
                energy_high_joules=vals["energy_high_j"],
                api_calls=vals["api_calls"],
                latency_ms=vals["latency_ms"],
            )
        )
        task_rows.append(
            {
                "task_id": tid,
                "accepted": is_accepted,
                "api_calls": vals["api_calls"],
                "tokens_in": vals["tokens_in"],
                "tokens_out": vals["tokens_out"],
                "tokens_cached_read": vals["tokens_cached_read"],
                "tokens_reasoning": vals["tokens_reasoning"],
                "cost_usd": round(vals["cost_usd"], 6),
                "energy_joules": round(vals["energy_j"], 6),
                "latency_ms": round(vals["latency_ms"], 2),
                "tool_calls": vals["tool_calls"],
            }
        )

    # Default reference when none provided: observed mean per accepted outcome (isolates pure failure waste)
    accepted_list = [a for a in attempts if a.accepted]
    if ref_energy_j is None:
        ref_energy_j = (sum(a.energy_joules for a in accepted_list) / len(accepted_list)) if accepted_list else 0.0
        defaulted_ref = True
    else:
        defaulted_ref = False

    if ref_cost_usd is None:
        ref_cost_usd = (sum(a.cost_usd for a in accepted_list) / len(accepted_list)) if accepted_list else 0.0
        defaulted_ref = True

    eff_ref_label = reference_label or (
        "observed_accepted_mean (failure_waste_only)" if defaulted_ref else "validated_baseline"
    )
    loss_report = baseline_loss_audit(
        attempts=attempts,
        ref_energy_per_outcome_j=ref_energy_j,
        ref_cost_per_outcome_usd=ref_cost_usd,
        reference_label=eff_ref_label,
    )

    # --- Workload classification (drives which cost drivers get emphasized) ---
    total_tool_calls = sum(vals["tool_calls"] for vals in task_agg.values())
    workload = classify_workload(
        total_attempts=loss_report.total_attempts,
        total_api_calls=loss_report.total_api_calls,
        calls_per_attempt=loss_report.calls_per_attempt,
        subagent_sessions_rolled_up=subagents_rolled,
        total_tool_calls=total_tool_calls,
    )

    # --- Latency profile: p50/p95 per task attempt, with optional declared SLA ---
    latency_profile = build_latency_profile(
        per_task_latency_ms=[a.latency_ms for a in attempts if a.latency_ms > 0],
        accepted_latencies_ms=[a.latency_ms for a in attempts if a.accepted and a.latency_ms > 0],
        sla_ms=sla_ms,
        workload=workload,
    )

    # --- Traffic profile: demand variability from proxy timestamps ---
    traffic_profile = build_traffic_profile(timestamps)

    # --- Fully-loaded unit economics: sticker vs effective cost per accepted task ---
    effective_stack = fixed_costs if fixed_costs is not None else CostStack()
    cost_struct = cost_structure_audit(
        token_total_usd=loss_report.cost.x_total,
        accepted_outcomes=loss_report.accepted_outcomes,
        total_attempts=loss_report.total_attempts,
        stack=effective_stack,
        monthly_tasks=monthly_tasks,
    )

    # Determine unified cost_source label
    non_unquant = cost_sources_seen - {"unquantified"}
    if not non_unquant:
        overall_cost_source = "unquantified"
    elif len(cost_sources_seen) == 1:
        overall_cost_source = next(iter(cost_sources_seen))
    else:
        overall_cost_source = "mixed"

    # Build governance / reliability flags
    red_flags: list[str] = []
    yellow_flags: list[str] = []
    green_flags: list[str] = []

    if cloud_vendors:
        red_flags.append(
            f"External cloud AI providers active ({', '.join(sorted(cloud_vendors))}). {REGULATORY_HINTS['cross_border']}"
        )
    if pii_totals:
        summary_pii = ", ".join(f"{k}: {v}" for k, v in sorted(pii_totals.items()))
        red_flags.append(
            f"Potential PII patterns transmitted to external cloud endpoints ({summary_pii}). {REGULATORY_HINTS['cross_border']}"
        )
    if loss_report.failed_attempts > 0:
        red_flags.append(
            f"{loss_report.failed_attempts}/{loss_report.total_attempts} task attempts failed QA, "
            f"consuming ${loss_report.cost.x_failure:.4f} USD and {loss_report.energy.x_failure:.4f} J without accepted output."
        )
    if loss_report.calls_per_attempt > 3.0:
        yellow_flags.append(
            f"Agentic call amplification: {loss_report.calls_per_attempt:.1f} API calls per task attempt "
            f"({loss_report.total_api_calls} calls across {loss_report.total_attempts} tasks) — inspect retry/tool loops."
        )
    if subagents_rolled > 0:
        yellow_flags.append(
            f"{subagents_rolled} delegated subagent session(s) rolled into parent tasks — verify subagent model tiering."
        )
    if unpinned_models:
        yellow_flags.append(
            f"Models lacking explicit date/version pins ({', '.join(sorted(unpinned_models))}). {REGULATORY_HINTS['unpinned_model']}"
        )
    if unpriced_models:
        yellow_flags.append(
            f"Unpriced model(s) in pricing.json ({', '.join(sorted(unpriced_models))}); financial totals exclude unquantified calls."
        )
    if unmapped_energy_models:
        yellow_flags.append(
            f"Unmapped model(s) in energy.json ({', '.join(sorted(unmapped_energy_models))}); Joule totals reflect mapped calls only."
        )
    if any(not is_c for (_, _, is_c) in model_agg):
        green_flags.append(
            "Local inference endpoints detected (reduces external API spend and cross-border transfer exposure; measure wall/GPU draw via CodeCarbon)."
        )

    # --- Workload-aware cost-driver diagnostics ---
    data_calls_per_attempt = (
        round(total_tool_calls / max(1, loss_report.total_attempts), 4) if total_tool_calls else 0.0
    )
    if workload == "agent" and total_tool_calls > 0:
        yellow_flags.append(
            f"Data-pull amplification: {data_calls_per_attempt:.1f} tool/data call(s) per task attempt — "
            "data and tool costs are a dominant driver for agent workloads; declare --data-monthly-usd and "
            "--tools-monthly-usd to price them."
        )
    if workload == "chat" and sla_ms is not None and latency_profile.get("accepted_tasks_over_sla"):
        yellow_flags.append(
            f"Interactive latency above declared SLA: {latency_profile['accepted_tasks_over_sla']} accepted task(s) "
            f"over {sla_ms:.0f} ms (p95 {latency_profile.get('accepted_latency_p95_ms')} ms). "
            "Smaller model tier or reserved capacity are the levers."
        )
    if workload == "batch" and sla_ms is not None:
        green_flags.append(
            "Batch workload: latency SLA not applicable — batch work can wait for spare capacity and run on cheaper infrastructure."
        )
    ptr = traffic_profile.get("peak_to_mean_ratio")
    if ptr is not None and ptr >= 2.0:
        yellow_flags.append(
            f"Demand variability: peak-hour traffic is {ptr:.1f}x the active-hour mean — "
            "peak-sized capacity sits idle off-peak (traffic cost driver)."
        )

    model_rows: list[dict[str, Any]] = []
    for (prov, mod, is_c), mv in sorted(model_agg.items(), key=lambda x: (-x[1]["cost_usd"], -x[1]["api_calls"])):
        model_rows.append(
            {
                "provider": prov,
                "model": mod,
                "is_cloud": is_c,
                "api_calls": mv["api_calls"],
                "tokens_in": mv["tokens_in"],
                "tokens_out": mv["tokens_out"],
                "tokens_cached_read": mv["tokens_cached_read"],
                "tokens_reasoning": mv["tokens_reasoning"],
                "cost_usd": round(mv["cost_usd"], 6) if mv["cost_quantified"] else None,
                "energy_joules": round(mv["energy_j"], 6) if mv["energy_mapped"] else None,
                "eco_energy_kwh": round(mv["eco_energy_kwh"], 6) if mv["eco_estimated_calls"] > 0 else None,
                "eco_gwp_kgco2eq": round(mv["eco_gwp_kgco2eq"], 6) if mv["eco_estimated_calls"] > 0 else None,
            }
        )

    if audit_name:
        inferred_name = audit_name
    elif all(e.source_type == "n8n_workflow" for e in events) and events[0].task_id:
        inferred_name = events[0].task_id
    elif isinstance(source, (str, Path)) and "\n" not in str(source):
        inferred_name = Path(source).stem
    else:
        inferred_name = "Agent Telemetry Audit"

    return AgentAuditReport(
        audit_name=inferred_name,
        source_types=sorted({e.source_type for e in events}),
        loss_report=loss_report,
        cost_source=overall_cost_source,
        energy_coverage_ratio=round(energy_mapped_calls / max(1, total_calls_all), 4),
        model_breakdown=model_rows,
        task_breakdown=task_rows,
        ecologits_summary={
            "status": "estimated" if eco_estimated_calls > 0 else "not_estimated",
            "estimated_calls": eco_estimated_calls,
            "total_cloud_calls": eco_cloud_calls,
            "energy_kwh": round(eco_total_kwh, 6) if eco_estimated_calls > 0 else None,
            "usage_energy_kwh": round(eco_usage_kwh, 6) if eco_estimated_calls > 0 else None,
            "gwp_kgco2eq": round(eco_gwp_kg, 6) if eco_estimated_calls > 0 else None,
            "embodied_gwp_kgco2eq": round(eco_embodied_gwp_kg, 6) if eco_estimated_calls > 0 else None,
            "wcf_liters": round(eco_wcf_liters, 6) if eco_estimated_calls > 0 else None,
            "datacenter_location": datacenter_location or "provider_default_unspecified",
            "warnings": sorted(eco_warnings),
        },
        local_codecarbon=asdict(local_measurement) if local_measurement is not None else None,
        external_endpoints=sorted(endpoints),
        pii_exposure_counts=dict(sorted(pii_totals.items())),
        subagent_sessions_rolled_up=subagents_rolled,
        unpriced_models=sorted(unpriced_models),
        unmapped_energy_models=sorted(unmapped_energy_models),
        red_flags=red_flags,
        yellow_flags=yellow_flags,
        green_flags=green_flags,
        datacenter_location=datacenter_location,
        workload=workload,
        cost_structure=cost_struct.to_dict(),
        latency_profile=latency_profile,
        traffic_profile=traffic_profile,
        total_tool_calls=total_tool_calls,
        data_calls_per_attempt=data_calls_per_attempt,
    )


def audit_jsonl_telemetry(
    jsonl_path: str | Path,
    ref_energy_j: float | None = None,
    ref_cost_usd: float | None = None,
    failed_tasks: set[str] | None = None,
    reference_label: str = "validated_baseline",
    datacenter_location: str | None = None,
) -> dict[str, Any]:
    """Convenience wrapper returning a JSON-serializable audit dictionary."""
    rep = audit_telemetry(
        source=jsonl_path,
        ref_energy_j=ref_energy_j,
        ref_cost_usd=ref_cost_usd,
        failed_tasks=failed_tasks,
        reference_label=reference_label,
        datacenter_location=datacenter_location,
    )
    return rep.to_dict()
