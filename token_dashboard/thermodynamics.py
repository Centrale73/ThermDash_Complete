"""Thermodynamic energy estimation and outcome-conditioned baseline-loss accounting.

Provides two distinct layers:
1. Per-call inference energy estimation (`energy_input`) with prefill vs. KV-cache read
   separation, reasoning/test-time-scaling support, and IQR uncertainty bounds, plus the
   legacy decode-work score (`useful_work`, `efficiency`).
2. Outcome-conditioned baseline-loss accounting (`baseline_loss_audit`), partitioning observed
   or estimated consumption into failed-attempt waste and excess over a validated reference:
       X_total = X_success + X_failure
       X_ref   = S * x_ref
       delta_X = X_total - X_ref = X_failure + (X_success - X_ref)
       L_X     = delta_X / X_total   (for X_total > 0)
   Financial cost loss (L_C) and energy loss (L_E) are computed strictly separately and
   negative deltas are preserved when a workflow outperforms the reference baseline.

All energy units in Joules unless suffixed otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_CACHE_PREFILL_RATIO = 0.10


class MissingEnergyConstantsError(ValueError):
    """Raised when no energy constants exist for a given model or alias."""


@dataclass(frozen=True)
class EnergyConstants:
    """Per-model-GPU energy constants for LLM inference."""

    model: str
    gpu: str
    e_prefill: float  # Joules per uncached input token
    e_decode: float  # Joules per output token
    kappa: float = 1.0  # Model scaling factor
    source: str = ""  # Citation for measurement / interpolation
    measured: bool = False  # False if estimated/interpolated
    is_reasoning: bool = False  # True for test-time-scaling models
    reasoning_multiplier: float = 1.0  # Applied when reasoning tokens are not explicitly provided
    iqr_low: float = 0.52  # Lower bound multiplier (Joule 2026 IQR 0.16/0.31)
    iqr_high: float = 1.94  # Upper bound multiplier (Joule 2026 IQR 0.60/0.31)
    quantization: str = "fp16"  # Assumed precision (fp16, fp8, int8, int4)
    e_cache_read: float | None = None  # Joules per KV-cached input token (defaults to 0.10 * e_prefill)


@dataclass(frozen=True)
class EfficiencyReport:
    """Legacy decode-work efficiency diagnostics for a single LLM response."""

    e_in: float  # Joules — median total energy consumed
    e_in_low: float  # Joules — lower IQR bound
    e_in_high: float  # Joules — upper IQR bound
    e_out: float  # Joules — decode-phase energy (kappa * n_out * e_decode)
    w_useful: float  # Joules — legacy decode allocation (Q * e_out / rework_factor)
    q: float | None  # Quality gate score [0, 1], or None if unassessed
    quality_adjusted: bool  # True only if q was provided from real scoring
    eta: float  # Score (w_useful / e_in), clamped to [0, 1]
    waste_joules: float  # Unallocated energy (e_in - w_useful)
    waste_share: float  # Unallocated share (1 - eta)
    rework_turns: int  # Number of retry/correction turns (1 = no rework)
    latency_ms: float | None  # Observed response latency in ms
    constants: EnergyConstants


@dataclass(frozen=True)
class TaskAttempt:
    """Observed or estimated resource consumption and outcome for one task attempt."""

    task_id: str
    energy_joules: float
    cost_usd: float
    accepted: bool
    energy_low_joules: float | None = None
    energy_high_joules: float | None = None
    api_calls: int = 1
    latency_ms: float = 0.0


@dataclass(frozen=True)
class ResourceLoss:
    """Baseline-referenced loss partitioning for a single resource (energy or cost).

    Preserves negative `delta_x` and `loss_fraction` values when the audited workflow
    consumes less than the validated reference per accepted outcome.
    """

    x_total: float  # X_success + X_failure
    x_success: float  # Consumption on accepted attempts
    x_failure: float  # Consumption on failed attempts
    x_ref_per_outcome: float  # Reference consumption per accepted outcome (x_ref)
    x_ref_total: float  # S * x_ref
    delta_x: float  # X_total - (S * x_ref) = X_failure + excess_on_success
    excess_on_success: float  # X_success - (S * x_ref)
    loss_fraction: float  # delta_x / X_total (0.0 if X_total == 0)
    x_total_low: float | None = None  # Lower IQR bound on total (when applicable)
    x_total_high: float | None = None  # Upper IQR bound on total (when applicable)


@dataclass(frozen=True)
class BaselineLossReport:
    """Outcome-conditioned loss audit comparing attempts against a validated reference."""

    total_attempts: int
    accepted_outcomes: int
    failed_attempts: int
    acceptance_rate: float
    total_api_calls: int
    calls_per_attempt: float
    total_latency_ms: float
    energy: ResourceLoss
    cost: ResourceLoss
    reference_label: str


def energy_input(
    n_in: int,
    n_out: int,
    c: EnergyConstants,
    n_reasoning: int = 0,
    n_cached: int = 0,
) -> float:
    """Calculate total energy input E_in in Joules.

    Separates KV-cached prompt tokens (`n_cached`) from uncached prefill tokens so multi-turn
    agent loops do not price cached context reads at full uncached attention prefill cost.

    If explicit reasoning tokens (n_reasoning) are provided:
        E_in = kappa * (E_prefill_effective + (n_out + n_reasoning) * e_decode)
    Otherwise, if c.is_reasoning is True:
        E_in = kappa * (E_prefill_effective + n_out * e_decode * c.reasoning_multiplier)
    """
    if n_in < 0 or n_out < 0 or n_reasoning < 0 or n_cached < 0:
        raise ValueError("Token counts must be non-negative")

    cached_in = min(n_in, n_cached)
    uncached_in = max(0, n_in - cached_in)
    e_cache = c.e_cache_read if c.e_cache_read is not None else (DEFAULT_CACHE_PREFILL_RATIO * c.e_prefill)
    prefill_energy = uncached_in * c.e_prefill + cached_in * e_cache

    if n_reasoning > 0:
        decode_energy = (n_out + n_reasoning) * c.e_decode
    elif c.is_reasoning:
        decode_energy = n_out * c.e_decode * c.reasoning_multiplier
    else:
        decode_energy = n_out * c.e_decode

    return float(c.kappa * (prefill_energy + decode_energy))


def useful_work(
    n_out: int,
    c: EnergyConstants,
    q: float,
    rework_turns: int = 1,
) -> float:
    """Calculate legacy decode-allocated work W_useful in Joules, discounted by rework turns."""
    if n_out < 0:
        raise ValueError("Token counts must be non-negative")
    turns = max(1, int(rework_turns))
    q_clamped = max(0.0, min(1.0, float(q)))
    e_out = float(c.kappa * n_out * c.e_decode)
    return float((q_clamped * e_out) / turns)


def efficiency(
    n_in: int,
    n_out: int,
    c: EnergyConstants,
    q: float | None = None,
    n_reasoning: int = 0,
    rework_turns: int = 1,
    latency_ms: float | None = None,
    n_cached: int = 0,
) -> EfficiencyReport:
    """Compute per-call energy with IQR bounds and legacy decode-allocation diagnostics.

    Note: For multi-turn workflows and autonomous agents, prefer `baseline_loss_audit()` so
    necessary prompt processing and reasoning are evaluated against a validated task baseline
    rather than treated as unallocated prefill energy.
    """
    if n_in < 0 or n_out < 0 or n_reasoning < 0 or n_cached < 0:
        raise ValueError("Token counts must be non-negative")

    turns = max(1, int(rework_turns))
    quality_adjusted = q is not None
    q_eff = 1.0 if q is None else max(0.0, min(1.0, float(q)))

    e_in = energy_input(n_in, n_out, c, n_reasoning=n_reasoning, n_cached=n_cached)
    e_in_low = float(e_in * c.iqr_low)
    e_in_high = float(e_in * c.iqr_high)
    e_out = float(c.kappa * n_out * c.e_decode)
    w_useful = float((q_eff * e_out) / turns)

    if e_in <= 0.0:
        eta = 0.0
        waste_joules = 0.0
        waste_share = 0.0
    else:
        eta = max(0.0, min(1.0, w_useful / e_in))
        waste_joules = max(0.0, e_in - w_useful)
        waste_share = max(0.0, min(1.0, 1.0 - eta))

    return EfficiencyReport(
        e_in=e_in,
        e_in_low=e_in_low,
        e_in_high=e_in_high,
        e_out=e_out,
        w_useful=w_useful,
        q=q,
        quality_adjusted=quality_adjusted,
        eta=eta,
        waste_joules=waste_joules,
        waste_share=waste_share,
        rework_turns=turns,
        latency_ms=latency_ms,
        constants=c,
    )


def _partition_resource(
    x_success: float,
    x_failure: float,
    accepted_outcomes: int,
    x_ref_per_outcome: float,
    x_total_low: float | None = None,
    x_total_high: float | None = None,
) -> ResourceLoss:
    if x_success < 0.0 or x_failure < 0.0 or x_ref_per_outcome < 0.0:
        raise ValueError("Resource consumption values and reference baseline must be non-negative")

    x_total = x_success + x_failure
    x_ref_total = accepted_outcomes * x_ref_per_outcome
    excess_on_success = x_success - x_ref_total
    delta_x = x_total - x_ref_total
    loss_fraction = 0.0 if x_total <= 0.0 else (delta_x / x_total)

    return ResourceLoss(
        x_total=round(x_total, 6),
        x_success=round(x_success, 6),
        x_failure=round(x_failure, 6),
        x_ref_per_outcome=round(x_ref_per_outcome, 6),
        x_ref_total=round(x_ref_total, 6),
        delta_x=round(delta_x, 6),
        excess_on_success=round(excess_on_success, 6),
        loss_fraction=round(loss_fraction, 6),
        x_total_low=round(x_total_low, 6) if x_total_low is not None else None,
        x_total_high=round(x_total_high, 6) if x_total_high is not None else None,
    )


def baseline_loss_audit(
    attempts: list[TaskAttempt],
    ref_energy_per_outcome_j: float,
    ref_cost_per_outcome_usd: float,
    reference_label: str = "validated_baseline",
) -> BaselineLossReport:
    """Partition total energy and API cost into failed-attempt consumption and reference excess.

    Computes energy loss (L_E) and financial API spend loss (L_C) independently.
    Does not clamp negative deltas: a negative `delta_x` indicates the audited workflow
    outperformed the reference baseline per accepted outcome.
    """
    if not attempts:
        raise ValueError("attempts must contain at least one TaskAttempt")

    for a in attempts:
        if a.energy_joules < 0.0 or a.cost_usd < 0.0:
            raise ValueError(f"Negative resource value in TaskAttempt '{a.task_id}'")

    total_attempts = len(attempts)
    accepted_outcomes = sum(1 for a in attempts if a.accepted)
    failed_attempts = total_attempts - accepted_outcomes

    e_success = sum(a.energy_joules for a in attempts if a.accepted)
    e_failure = sum(a.energy_joules for a in attempts if not a.accepted)
    c_success = sum(a.cost_usd for a in attempts if a.accepted)
    c_failure = sum(a.cost_usd for a in attempts if not a.accepted)

    has_bounds = all(a.energy_low_joules is not None and a.energy_high_joules is not None for a in attempts)
    e_low_total = sum(a.energy_low_joules or 0.0 for a in attempts) if has_bounds else None
    e_high_total = sum(a.energy_high_joules or 0.0 for a in attempts) if has_bounds else None

    total_calls = sum(max(0, int(a.api_calls)) for a in attempts)
    total_latency_ms = sum(float(a.latency_ms or 0.0) for a in attempts)

    return BaselineLossReport(
        total_attempts=total_attempts,
        accepted_outcomes=accepted_outcomes,
        failed_attempts=failed_attempts,
        acceptance_rate=round(accepted_outcomes / total_attempts, 4),
        total_api_calls=total_calls,
        calls_per_attempt=round(total_calls / total_attempts, 4),
        total_latency_ms=round(total_latency_ms, 2),
        energy=_partition_resource(
            e_success,
            e_failure,
            accepted_outcomes,
            ref_energy_per_outcome_j,
            x_total_low=e_low_total,
            x_total_high=e_high_total,
        ),
        cost=_partition_resource(
            c_success,
            c_failure,
            accepted_outcomes,
            ref_cost_per_outcome_usd,
        ),
        reference_label=reference_label,
    )
