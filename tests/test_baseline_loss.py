"""Tests for outcome-conditioned baseline-loss accounting and KV-cache prefill physics."""

from __future__ import annotations

import pytest

from token_dashboard.energy_table import lookup
from token_dashboard.thermodynamics import TaskAttempt, baseline_loss_audit, energy_input


def test_separate_energy_and_financial_loss_fractions():
    attempts = [
        TaskAttempt(task_id="inv_01", energy_joules=142.0, cost_usd=0.048, accepted=True, api_calls=4),
        TaskAttempt(task_id="inv_02", energy_joules=210.0, cost_usd=0.071, accepted=False, api_calls=7),
        TaskAttempt(task_id="inv_03", energy_joules=155.0, cost_usd=0.052, accepted=True, api_calls=3),
    ]
    rep = baseline_loss_audit(
        attempts=attempts,
        ref_energy_per_outcome_j=60.0,
        ref_cost_per_outcome_usd=0.015,
        reference_label="n8n_deterministic_v1",
    )
    assert rep.total_attempts == 3
    assert rep.accepted_outcomes == 2
    assert rep.failed_attempts == 1
    assert rep.total_api_calls == 14

    # Energy partition: X_total = 507, X_ref = 120, X_failure = 210, excess_on_success = 177, delta = 387
    assert rep.energy.x_total == pytest.approx(507.0)
    assert rep.energy.x_failure == pytest.approx(210.0)
    assert rep.energy.excess_on_success == pytest.approx(177.0)
    assert rep.energy.delta_x == pytest.approx(387.0)
    assert rep.energy.loss_fraction == pytest.approx(387.0 / 507.0, rel=1e-5)

    # Financial partition: X_total = 0.171, X_ref = 0.030, X_failure = 0.071, excess = 0.070, delta = 0.141
    assert rep.cost.x_total == pytest.approx(0.171)
    assert rep.cost.x_failure == pytest.approx(0.071)
    assert rep.cost.excess_on_success == pytest.approx(0.070)
    assert rep.cost.delta_x == pytest.approx(0.141)
    assert rep.cost.loss_fraction == pytest.approx(0.141 / 0.171, rel=1e-5)

    # Energy loss % and Financial loss % are distinct quantities
    assert rep.energy.loss_fraction != rep.cost.loss_fraction


def test_negative_delta_preserved_when_beating_reference():
    attempts = [
        TaskAttempt(task_id="t1", energy_joules=25.0, cost_usd=0.004, accepted=True),
        TaskAttempt(task_id="t2", energy_joules=27.0, cost_usd=0.005, accepted=True),
    ]
    rep = baseline_loss_audit(
        attempts=attempts,
        ref_energy_per_outcome_j=40.0,
        ref_cost_per_outcome_usd=0.010,
    )
    assert rep.energy.delta_x == pytest.approx(-28.0)
    assert rep.energy.loss_fraction < 0.0
    assert rep.cost.delta_x == pytest.approx(-0.011)
    assert rep.cost.loss_fraction < 0.0


def test_zero_accepted_outcomes_no_division_by_zero():
    attempts = [TaskAttempt(task_id="fail_1", energy_joules=90.0, cost_usd=0.03, accepted=False)]
    rep = baseline_loss_audit(attempts, ref_energy_per_outcome_j=30.0, ref_cost_per_outcome_usd=0.01)
    assert rep.accepted_outcomes == 0
    assert rep.acceptance_rate == 0.0
    assert rep.energy.x_ref_total == 0.0
    assert rep.energy.delta_x == pytest.approx(90.0)
    assert rep.energy.loss_fraction == pytest.approx(1.0)
    assert rep.cost.loss_fraction == pytest.approx(1.0)


def test_kv_cache_reduces_prefill_energy_without_changing_uncached_baseline():
    c = lookup("gpt-4o")
    uncached_e = energy_input(n_in=4000, n_out=200, c=c, n_cached=0)
    cached_e = energy_input(n_in=4000, n_out=200, c=c, n_cached=3000)
    assert cached_e < uncached_e
    # 3000 cached tokens save 90% of prefill energy on those 3000 tokens
    expected_saving = 3000 * c.e_prefill * 0.90 * c.kappa
    assert (uncached_e - cached_e) == pytest.approx(expected_saving)
