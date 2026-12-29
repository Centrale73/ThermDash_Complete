"""Tests for fully-loaded unit economics (CostStack), workload classification, and demand profiles."""

from __future__ import annotations

import pytest

from token_dashboard.agent_audit import (
    build_latency_profile,
    build_traffic_profile,
    classify_workload,
)
from token_dashboard.cost_structure import CostStack, cost_structure_audit
from token_dashboard.proxy_capture import count_tool_calls
from token_dashboard.thermodynamics import TaskAttempt, baseline_loss_audit


# ---------------------------------------------------------------------------
# CostStack / cost_structure_audit
# ---------------------------------------------------------------------------


def test_effective_cost_and_hidden_cost_multiplier():
    stack = CostStack(
        reserved_capacity_usd=100.0,
        data_usd=50.0,
        people_usd=300.0,
        tools_usd=50.0,
    )
    assert stack.fixed_monthly_usd == pytest.approx(500.0)
    rep = cost_structure_audit(
        token_total_usd=0.20,
        accepted_outcomes=10,
        total_attempts=12,
        stack=stack,
        monthly_tasks=1000,
    )
    # scale = 1000/12; monthly token = 0.20*83.333 = 16.6667; monthly accepted = 833.33
    assert rep.monthly_token_usd == pytest.approx(0.20 * 1000 / 12, rel=1e-4)
    assert rep.monthly_fixed_usd == pytest.approx(500.0)
    assert rep.monthly_total_usd == pytest.approx(500.0 + 0.20 * 1000 / 12, rel=1e-4)
    assert rep.sticker_cost_per_accepted_task_usd == pytest.approx(0.02)
    assert rep.effective_cost_per_accepted_task_usd == pytest.approx(
        (500.0 + 0.20 * 1000 / 12) / (10 * 1000 / 12), rel=1e-4
    )
    assert rep.hidden_cost_multiplier == pytest.approx(
        rep.effective_cost_per_accepted_task_usd / 0.02, rel=1e-4
    )
    assert rep.hidden_cost_multiplier > 1.0
    assert rep.outside_model_share == pytest.approx(350.0 / rep.monthly_total_usd, rel=1e-4)
    assert rep.driver_shares["token_variable"] + sum(
        rep.driver_shares[k] for k in ("reserved_capacity", "data", "people", "tools")
    ) == pytest.approx(1.0, abs=1e-4)
    # Provenance labels
    assert rep.line_provenance["token_variable"] == "measured_or_priced_telemetry"
    assert rep.line_provenance["people"] == "declared_client_input"
    assert rep.line_provenance["reserved_capacity"] == "declared_client_input"


def test_no_fixed_costs_multiplier_is_one():
    rep = cost_structure_audit(
        token_total_usd=1.50,
        accepted_outcomes=5,
        total_attempts=6,
        stack=CostStack(),
        monthly_tasks=600,
    )
    assert rep.monthly_fixed_usd == 0.0
    assert rep.sticker_cost_per_accepted_task_usd == pytest.approx(0.30)
    assert rep.effective_cost_per_accepted_task_usd == pytest.approx(0.30)
    assert rep.hidden_cost_multiplier == pytest.approx(1.0)
    assert rep.outside_model_share == 0.0
    assert rep.line_provenance["data"] == "not_declared"


def test_zero_accepted_outcomes_no_division_by_zero():
    rep = cost_structure_audit(
        token_total_usd=0.40,
        accepted_outcomes=0,
        total_attempts=2,
        stack=CostStack(people_usd=100.0),
        monthly_tasks=100,
    )
    assert rep.sticker_cost_per_accepted_task_usd is None
    assert rep.effective_cost_per_accepted_task_usd is None
    assert rep.hidden_cost_multiplier is None
    assert rep.monthly_accepted_outcomes == 0.0
    # monthly token = 0.40 * (100/2) = 20; monthly total = fixed 100 + 20
    assert rep.monthly_total_usd == pytest.approx(120.0)


def test_window_days_normalizes_to_month():
    stack = CostStack(tools_usd=100.0, window_days=60)
    assert stack.fixed_monthly_usd == pytest.approx(50.0)
    assert stack.components_monthly()["tools"] == pytest.approx(50.0)


def test_window_days_quarterly_multiplies():
    stack = CostStack(people_usd=100.0, window_days=15)
    assert stack.fixed_monthly_usd == pytest.approx(200.0)


def test_negative_inputs_raise():
    with pytest.raises(ValueError):
        CostStack(people_usd=-1.0)
    with pytest.raises(ValueError):
        CostStack(tools_usd=10.0, window_days=0)
    with pytest.raises(ValueError):
        cost_structure_audit(1.0, 2, 1, CostStack())  # accepted > attempts
    with pytest.raises(ValueError):
        cost_structure_audit(-0.1, 1, 1, CostStack())


def test_fixed_costs_never_enter_loss_fractions():
    attempts = [
        TaskAttempt(task_id="t1", energy_joules=100.0, cost_usd=0.05, accepted=True, api_calls=4),
        TaskAttempt(task_id="t2", energy_joules=80.0, cost_usd=0.03, accepted=False, api_calls=2),
    ]
    base = baseline_loss_audit(attempts, ref_energy_per_outcome_j=50.0, ref_cost_per_outcome_usd=0.02)
    # baseline_loss_audit takes no CostStack; the financial loss is purely variable-layer
    assert base.cost.x_total == pytest.approx(0.08)
    assert base.cost.loss_fraction == pytest.approx((0.08 - 0.02) / 0.08, rel=1e-5)
    assert base.energy.loss_fraction == pytest.approx((180.0 - 50.0) / 180.0, rel=1e-5)


def test_outside_model_share_includes_only_people_and_tools():
    stack = CostStack(reserved_capacity_usd=100.0, data_usd=100.0, people_usd=100.0, tools_usd=100.0)
    rep = cost_structure_audit(1.0, 10, 10, stack, monthly_tasks=10)
    assert rep.monthly_total_usd == pytest.approx(401.0)
    assert rep.outside_model_share == pytest.approx(200.0 / 401.0, rel=1e-4)


# ---------------------------------------------------------------------------
# Workload classification
# ---------------------------------------------------------------------------


def test_classify_agent_by_calls_or_subagents_or_tools():
    assert classify_workload(5, 30, 6.0) == "agent"
    assert classify_workload(5, 5, 1.0, subagent_sessions_rolled_up=2) == "agent"
    assert classify_workload(5, 5, 1.0, total_tool_calls=3) == "agent"


def test_classify_batch_vs_chat():
    assert classify_workload(10, 10, 1.0) == "batch"
    assert classify_workload(2, 2, 1.0) == "chat"
    assert classify_workload(0, 0, 0.0) == "unclassified"


# ---------------------------------------------------------------------------
# Latency & traffic profiles
# ---------------------------------------------------------------------------


def test_latency_percentiles_and_sla_count():
    lat = build_latency_profile(
        per_task_latency_ms=[100.0, 200.0, 300.0, 400.0],
        accepted_latencies_ms=[100.0, 300.0, 400.0],
        sla_ms=250.0,
        workload="chat",
    )
    assert lat["latency_p50_ms"] == pytest.approx(250.0)
    assert lat["latency_p95_ms"] == pytest.approx(385.0)
    assert lat["accepted_tasks_over_sla"] == 2
    assert lat["sla_applicable"] is True
    batch = build_latency_profile([100.0], [100.0], sla_ms=250.0, workload="batch")
    assert batch["sla_applicable"] is False


def test_traffic_profile_peak_to_mean():
    base = 1_700_000_000.0
    # 3 timestamps in hour 0, 1 timestamp in hour 1 -> buckets [3, 1], mean 2.0, peak 3 -> 1.5x
    ts = [base, base + 10, base + 20, base + 3600]
    prof = build_traffic_profile(ts)
    assert prof["status"] == "estimated_from_event_timestamps"
    assert prof["active_hours"] == 2
    assert prof["peak_hour_requests"] == 3
    assert prof["peak_to_mean_ratio"] == pytest.approx(1.5)
    assert build_traffic_profile([])["status"] == "no_timestamps"


# ---------------------------------------------------------------------------
# Proxy tool-call counter
# ---------------------------------------------------------------------------


def test_count_tool_calls_json_and_sse():
    openai_json = b'{"choices":[{"message":{"tool_calls":[{"id":"call_1"},{"id":"call_2"}]}}]}'
    assert count_tool_calls(openai_json, is_sse=False) == 2
    anthropic_json = b'{"content":[{"type":"text"},{"type":"tool_use"}]}'
    assert count_tool_calls(anthropic_json, is_sse=False) == 1
    sse = b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_abc","function":{"name":"lookup"}}]}}]}\n\n'
    assert count_tool_calls(sse, is_sse=True) == 1
    assert count_tool_calls(b'{"choices":[]}', is_sse=False) == 0
    assert count_tool_calls(b"not json", is_sse=False) == 0


# ---------------------------------------------------------------------------
# End-to-end: audit_telemetry with fixed costs, timestamps and tool calls
# ---------------------------------------------------------------------------


def _agent_records():
    base = 1_700_000_000.0
    return [
        {
            "timestamp": base,
            "source_type": "proxy_jsonl",
            "task_id": "refund_01",
            "model": "gpt-4o",
            "endpoint": "https://api.openai.com/v1/chat/completions",
            "tokens_in": 1200,
            "tokens_out": 150,
            "latency_ms": 900.0,
            "tool_calls": 2,
            "accepted": True,
        },
        {
            "timestamp": base + 5,
            "source_type": "proxy_jsonl",
            "task_id": "refund_01",
            "model": "gpt-4o",
            "endpoint": "https://api.openai.com/v1/chat/completions",
            "tokens_in": 1400,
            "tokens_out": 180,
            "latency_ms": 1100.0,
            "tool_calls": 1,
            "accepted": True,
        },
        {
            "timestamp": base + 3600,
            "source_type": "proxy_jsonl",
            "task_id": "refund_02",
            "model": "gpt-4o",
            "endpoint": "https://api.openai.com/v1/chat/completions",
            "tokens_in": 900,
            "tokens_out": 100,
            "latency_ms": 4000.0,
            "accepted": False,
        },
        {
            "timestamp": base + 3600,
            "source_type": "proxy_jsonl",
            "task_id": "refund_02",
            "model": "gpt-4o",
            "endpoint": "https://api.openai.com/v1/chat/completions",
            "tokens_in": 900,
            "tokens_out": 100,
            "latency_ms": 4200.0,
            "accepted": False,
        },
    ]


def test_audit_telemetry_cost_structure_workload_and_profiles():
    from token_dashboard.agent_audit import audit_telemetry

    records = _agent_records()
    stack = CostStack(people_usd=220.0, tools_usd=80.0, data_usd=40.0, reserved_capacity_usd=160.0)

    rep_with = audit_telemetry(
        source=records,
        ref_cost_usd=0.01,
        ref_energy_j=10.0,
        failed_tasks={"refund_02"},
        fixed_costs=stack,
        monthly_tasks=1000,
        sla_ms=3000.0,
        scan_pii=False,
    )
    rep_without = audit_telemetry(
        source=records,
        ref_cost_usd=0.01,
        ref_energy_j=10.0,
        failed_tasks={"refund_02"},
        monthly_tasks=1000,
        sla_ms=3000.0,
        scan_pii=False,
    )

    # Loss fractions unchanged by declared fixed costs
    assert rep_with.loss_report.cost.loss_fraction == pytest.approx(
        rep_without.loss_report.cost.loss_fraction
    )
    assert rep_with.loss_report.energy.loss_fraction == pytest.approx(
        rep_without.loss_report.energy.loss_fraction
    )

    # Workload: 2 calls per task on refund_01 -> agent
    assert rep_with.workload == "agent"
    assert rep_with.data_calls_per_attempt == pytest.approx(3 / 2)

    # Latency profile: per-task totals are refund_01 = 2000 ms, refund_02 = 8200 ms
    lat = rep_with.latency_profile
    assert lat["latency_p50_ms"] == pytest.approx(5100.0)
    assert lat["latency_p95_ms"] == pytest.approx(2000.0 + (8200.0 - 2000.0) * 0.95)
    assert lat["accepted_tasks_over_sla"] == 0  # only refund_01 (2000 ms total) accepted

    # Traffic profile: hour buckets [2, 2] -> ratio 1.0
    assert rep_with.traffic_profile["status"] == "estimated_from_event_timestamps"
    assert rep_with.traffic_profile["timestamped_events"] == 4

    # Cost structure
    cs = rep_with.cost_structure
    assert cs["monthly_fixed_usd"] == pytest.approx(500.0)
    assert cs["hidden_cost_multiplier"] > 1.0
    assert cs["effective_cost_per_accepted_task_usd"] > cs["sticker_cost_per_accepted_task_usd"]
    cs0 = rep_without.cost_structure
    assert cs0["hidden_cost_multiplier"] == pytest.approx(1.0)

    # Agent + tool calls -> data-pull yellow flag
    assert any("Data-pull amplification" in f for f in rep_with.yellow_flags)


def test_audit_telemetry_no_timestamps_no_traffic():
    from token_dashboard.agent_audit import audit_telemetry

    recs = [
        {"task_id": "t1", "model": "gpt-4o", "tokens_in": 500, "tokens_out": 50, "latency_ms": 500.0},
    ]
    rep = audit_telemetry(source=recs, ref_cost_usd=0.001, ref_energy_j=1.0, scan_pii=False)
    assert rep.traffic_profile["status"] == "no_timestamps"
    assert rep.workload in ("chat", "batch", "agent", "unclassified")
    assert rep.cost_structure["monthly_fixed_usd"] == 0.0
