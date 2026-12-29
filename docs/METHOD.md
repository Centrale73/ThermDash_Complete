# ThermDash Methodology — Outcome-Conditioned Loss and Unit Economics

This document defines the accounting method behind ThermDash Complete's two views of an
audited AI service:

1. **Loss accounting** (`thermodynamics.baseline_loss_audit`) — where resources were wasted
   relative to a validated reference per accepted outcome.
2. **Unit economics** (`cost_structure.cost_structure_audit`) — what one accepted outcome
   actually costs once client-declared fixed cost lines are added to the token bill.

The cost-driver taxonomy follows IBM Technology's *What Drives AI Costs? From Model Size to
AI Agents* (https://www.youtube.com/watch?v=TDVSP1ragTA): build vs. run costs, the run-side
drivers (inference, latency, traffic), the cross-cutting drivers (data, infrastructure), the
outside-the-model costs (people, tools, governance), and workload-specific emphasis
(chat vs. batch vs. agents).

---

## 1. Loss accounting (variable layer)

For each resource `X` (API dollars `C`, inference energy `E`), evaluated independently:

```
X_total = X_success + X_failure
X_ref   = S * x_ref
Delta_X = X_total - X_ref = X_failure + (X_success - S * x_ref)
L_X     = Delta_X / X_total
```

- `L_C` and `L_E` are never equated; negative deltas are preserved.
- **Fixed costs never enter `L_C` or `L_E`.** Fixed costs do not scale with waste, so folding
  them into a loss fraction would corrupt both the financial and energy measures.
- The reference `x_ref` is a validated baseline consumption per accepted outcome (matched
  reference telemetry, deterministic n8n workflow, or a pinned smaller-model run).

---

## 2. Unit economics (fully-loaded layer)

```
Sticker cost per accepted task  = token_total_usd / S
Effective cost per accepted task = (monthly_token_usd + monthly_fixed_usd) / monthly_accepted_outcomes
Hidden-cost multiplier           = effective / sticker
Outside-model share              = (people + tools) / monthly_total
```

`monthly_token_usd` is the observed token-layer spend projected to a month via
`monthly_tasks / total_attempts` (the same projection the executive PDF uses). When
`monthly_tasks` is omitted the audit window is treated as one month
(`projection_basis = audit_window_as_month`).

### 2.1 CostStack — what is included

| Line | Driver (IBM taxonomy) | Source |
|---|---|---|
| Token variable (API spend) | inference | measured or priced telemetry |
| Reserved capacity | latency (capacity held ready) | client-declared USD/month |
| Data | data (vector DB, storage, egress) | client-declared USD/month |
| People | outside-the-model (ops, evaluation, governance hours × rate) | client-declared |
| Tools | outside-the-model (monitoring, orchestration, subscriptions) | client-declared USD/month |

Declared amounts refer to a billing window (`CostStack.window_days`, default 30) and are
normalized to a 30-day month.

### 2.2 Deliberately out of scope

- **Build / model-training amortization** is not modeled (decision: SMB clients rent
  inference; fine-tuning build exposure is handled as a qualitative note, not a cost line).
- **Infrastructure dollarization** is not modeled (deployment-mode dependent: for API-rented
  inference, infrastructure is already embedded in the token price and must not be added
  twice; self-hosted dollarization via electricity + hardware amortization is a separate,
  pending decision).

### 2.3 Provenance labelling

Every cost line carries provenance:

- `measured_or_priced_telemetry` — the token line.
- `declared_client_input` — every fixed cost line (an estimate supplied by the client).
- `not_declared` — a line with zero amount.

This mirrors the measured/estimated convention of `energy.json` and must be stated whenever
the effective cost per task is quoted.

---

## 3. Workload classification

`agent_audit.classify_workload()` assigns `chat | batch | agent | unclassified` from signals
already in the telemetry:

| Signal | Classification |
|---|---|
| calls_per_attempt > 1.5, or subagents rolled up, or tool calls observed | `agent` |
| calls_per_attempt <= 1.25 and many distinct single-call tasks (>= 3) | `batch` |
| calls_per_attempt <= 1.25 and few tasks | `chat` |

The classification determines which drivers the report emphasizes:

- **chat** — inference + latency + traffic (interactive SLA applies; latency flag can fire)
- **batch** — total inference volume + infrastructure (latency SLA not applicable)
- **agent** — inference × steps + data + tools (data-pull amplification flag; ~4× chat tokens
  for agents and ~15× for multi-agent systems as reported by one model provider, per the IBM
  video, as external calibration)

Diagnostics produced alongside the classification:

- **Latency profile** — p50/p95 per task attempt, accepted-task p50/p95, accepted tasks over a
  declared `--sla-ms`.
- **Traffic profile** — from proxy event timestamps: span, active hours, peak-hour requests,
  peak-to-mean ratio (>= 2.0 raises a demand-variability flag).

---

## 4. Boundaries

- Fixed cost lines are **client-declared allocations**, not measured invoices; the report
  labels them and no claim of measurement is made.
- Traffic estimates are modeled from event timestamps, not billing data.
- `data_calls_per_attempt` counts tool calls emitted in responses (best-effort proxy counter)
  and is an amplification indicator, not a billing quantity.
- Loss fractions and unit economics are separate outputs; neither substitutes for the other.
