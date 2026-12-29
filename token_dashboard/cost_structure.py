"""Fully-loaded cost-per-accepted-task unit economics (CostStack).

Widens the token-layer cost per accepted outcome into an *effective* cost per accepted
task by adding client-declared fixed cost lines that token pricing never shows:

- Reserved capacity (the latency driver: capacity held in a ready state for fast answers)
- Data (vector databases, storage, egress for retrieval-heavy workloads)
- People (ops / evaluation / governance hours)
- Tools (monitoring, orchestration, tool-calling subscriptions)

Design boundary (deliberate):
- Build / model-training amortization is NOT modeled here (out of scope by decision).
- Infrastructure dollarization is NOT modeled here (deployment-mode dependent; see docs/METHOD.md).

Loss fractions in `thermodynamics.baseline_loss_audit` remain variable-layer only.
This module produces level metrics (unit economics), never loss fractions: fixed costs
do not scale with waste, so folding them into L_C / L_E would corrupt both.

Every fixed-cost line is client-declared (estimated), not measured — the report labels
it as such, mirroring the measured/estimated convention of energy.json.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

DECLARED_LINE_SOURCE = "declared_client_input"
TOKEN_LINE_SOURCE = "measured_or_priced_telemetry"


@dataclass(frozen=True)
class CostStack:
    """Client-declared monthly fixed cost lines outside the token bill.

    All amounts are USD per the declared billing window (`window_days`, default 30).
    """

    reserved_capacity_usd: float = 0.0  # latency driver: SLA / provisioned throughput
    data_usd: float = 0.0  # vector DB, storage, egress
    people_usd: float = 0.0  # ops + evaluation + governance hours × hourly rate
    tools_usd: float = 0.0  # monitoring, orchestration, tool subscriptions
    window_days: int = 30  # billing period the declared amounts refer to

    def __post_init__(self) -> None:
        for name in ("reserved_capacity_usd", "data_usd", "people_usd", "tools_usd"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"CostStack.{name} must be non-negative")
        if self.window_days <= 0:
            raise ValueError("CostStack.window_days must be positive")

    @property
    def fixed_monthly_usd(self) -> float:
        """Normalized to a 30-day month."""
        raw = self.reserved_capacity_usd + self.data_usd + self.people_usd + self.tools_usd
        return raw * (30.0 / float(self.window_days))

    def components_monthly(self) -> dict[str, float]:
        """Fixed components normalized to a 30-day month, in waterfall order."""
        f = 30.0 / float(self.window_days)
        return {
            "reserved_capacity": round(self.reserved_capacity_usd * f, 6),
            "data": round(self.data_usd * f, 6),
            "people": round(self.people_usd * f, 6),
            "tools": round(self.tools_usd * f, 6),
        }

    def is_empty(self) -> bool:
        return self.fixed_monthly_usd <= 0.0


@dataclass
class CostStructureReport:
    """Sticker vs. fully-loaded cost per accepted task, with driver shares."""

    sticker_cost_per_accepted_task_usd: float | None
    effective_cost_per_accepted_task_usd: float | None
    hidden_cost_multiplier: float | None
    monthly_token_usd: float
    monthly_fixed_usd: float
    monthly_total_usd: float
    monthly_accepted_outcomes: float
    token_share: float
    outside_model_share: float
    driver_shares: dict[str, float] = field(default_factory=dict)
    fixed_lines_monthly: dict[str, float] = field(default_factory=dict)
    accepted_outcomes: int = 0
    total_attempts: int = 0
    monthly_tasks: int = 0
    projection_basis: str = ""
    line_provenance: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def cost_structure_audit(
    token_total_usd: float,
    accepted_outcomes: int,
    total_attempts: int,
    stack: CostStack,
    monthly_tasks: int | None = None,
) -> CostStructureReport:
    """Compute sticker vs. fully-loaded cost per accepted task.

    - Sticker cost per accepted task = token-layer spend / accepted outcomes (window).
    - Effective cost per accepted task = (monthly token spend + monthly fixed) / monthly accepted.
    - Hidden-cost multiplier = effective / sticker.

    The window is projected to a month via `monthly_tasks / total_attempts` (same
    projection the executive PDF already uses). When `monthly_tasks` is None the
    audited window is treated as one month (projection_basis = audit_window_as_month).
    """
    if token_total_usd < 0.0:
        raise ValueError("token_total_usd must be non-negative")
    if accepted_outcomes < 0 or total_attempts < 0:
        raise ValueError("Outcome counts must be non-negative")
    if accepted_outcomes > total_attempts:
        raise ValueError("accepted_outcomes cannot exceed total_attempts")

    fixed_monthly = stack.fixed_monthly_usd
    components = stack.components_monthly()

    if monthly_tasks is None:
        scale = 1.0
        basis = "audit_window_as_month"
        eff_monthly_tasks = total_attempts
    else:
        if monthly_tasks <= 0:
            raise ValueError("monthly_tasks must be positive when provided")
        scale = float(monthly_tasks) / max(1, total_attempts)
        basis = "monthly_tasks_projection"
        eff_monthly_tasks = int(monthly_tasks)

    monthly_token = token_total_usd * scale
    monthly_accepted = accepted_outcomes * scale
    monthly_total = monthly_token + fixed_monthly

    sticker = (token_total_usd / accepted_outcomes) if accepted_outcomes > 0 else None
    effective = (monthly_total / monthly_accepted) if monthly_accepted > 0 else None
    multiplier = (
        (effective / sticker)
        if (effective is not None and sticker is not None and sticker > 0.0)
        else None
    )

    token_share = (monthly_token / monthly_total) if monthly_total > 0 else 0.0
    outside_model_share = ((components["people"] + components["tools"]) / monthly_total) if monthly_total > 0 else 0.0

    shares: dict[str, float] = {}
    if monthly_total > 0:
        shares["token_variable"] = round(monthly_token / monthly_total, 6)
        for k, v in components.items():
            shares[k] = round(v / monthly_total, 6)

    provenance = {"token_variable": TOKEN_LINE_SOURCE}
    for k, v in components.items():
        provenance[k] = DECLARED_LINE_SOURCE if v > 0 else "not_declared"

    notes: list[str] = []
    if stack.is_empty():
        notes.append(
            "No fixed cost lines declared; effective cost equals sticker token-layer cost "
            "(hidden-cost multiplier 1.0). Declare reserved capacity, data, people and tools "
            "to expose the fully-loaded cost per accepted task."
        )
    notes.append(
        "Fixed cost lines are client-declared allocations (estimated), not measured. "
        "Loss fractions L_C and L_E remain variable-layer metrics and exclude these lines."
    )

    return CostStructureReport(
        sticker_cost_per_accepted_task_usd=round(sticker, 6) if sticker is not None else None,
        effective_cost_per_accepted_task_usd=round(effective, 6) if effective is not None else None,
        hidden_cost_multiplier=round(multiplier, 4) if multiplier is not None else None,
        monthly_token_usd=round(monthly_token, 6),
        monthly_fixed_usd=round(fixed_monthly, 6),
        monthly_total_usd=round(monthly_total, 6),
        monthly_accepted_outcomes=round(monthly_accepted, 4),
        token_share=round(token_share, 6),
        outside_model_share=round(outside_model_share, 6),
        driver_shares=shares,
        fixed_lines_monthly=components,
        accepted_outcomes=accepted_outcomes,
        total_attempts=total_attempts,
        monthly_tasks=eff_monthly_tasks,
        projection_basis=basis,
        line_provenance=provenance,
        notes=notes,
    )
