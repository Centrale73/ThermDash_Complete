# Autonomous Agent vs. Baseline Benchmark Playbook

This playbook documents the repeatable protocol for auditing autonomous agents (such as [NousResearch Hermes Agent](https://github.com/NousResearch/hermes-agent), Claude Code, or Clawdbot) with ThermDash Complete to produce defensible engineering and executive loss reports.

---

## 1. Benchmark Architecture: Three Deliverable Archetypes

1. **Benchmark Report A — Autonomous Agent Baseline vs. Optimized**:
   Run an identical multi-document business task (for example, reconciling 5 messy PDF invoices into a validated CSV) twice:
   - **Baseline Run**: Default frontier model, unconstrained retries, unpinned model alias.
   - **Optimized Run**: Pinned smaller model tier, bounded retry turns, structured prompt.
   Compare the Baseline against the Optimized run using `--reference-telemetry optimized.jsonl`.
2. **Benchmark Report B — Autonomous Agent vs. Deterministic Pipeline (`n8n`)**:
   Compare the autonomous agent run directly against a deterministic `n8n` workflow (`--reference-telemetry workflow.json --reference-execution-log exec.json`) delivering the same accepted output.
3. **Client Diagnostic Deliverable — Executive Loss PDF + Law 25 Inventory CSV**:
   Combine a 48-hour passive proxy capture (`telemetry.jsonl`) or `n8n` export with QA acceptance tags to deliver a 1-page financial/reliability/energy summary and an auditable Law 25 AI tool register.

---

## 2. Capturing Hermes Agent Telemetry

### Path A: Live Agnostic Proxy (Recommended — Captures Per-Turn Latency, Retries & PII Counts)

1. Start the local ThermDash proxy in Terminal 1:
   ```bash
   python cli.py proxy \
     --upstream https://api.openai.com \
     --port 4000 \
     --log hermes_baseline.jsonl \
     --task-id inv_batch_01
   ```
   *(For OpenRouter, set `--upstream https://openrouter.ai/api/v1`; for Anthropic, set `--upstream https://api.anthropic.com`.)*
2. Point Hermes Agent (via `hermes model` custom endpoint) or any OpenAI/Anthropic client (`OPENAI_BASE_URL=http://127.0.0.1:4000/v1`) to `http://127.0.0.1:4000`. Streaming (`text/event-stream`) remains fully supported.
3. Tag individual benchmark tasks dynamically with the `X-ThermDash-Task-Id: inv_01` HTTP header (or restart/rotate `--task-id` per task), then inspect outputs and note any task IDs that failed business QA.

### Path B: Direct Hermes SQLite Ingestion (`state.db`)

Hermes persists session counters, multi-model route attributions (`session_model_usage`), and delegated subagent lineages (`parent_session_id`) inside `~/.hermes/state.db`. ThermDash reads this SQLite database directly and rolls subagent child sessions into their root parent task:

```bash
python cli.py audit-telemetry ~/.hermes/state.db \
  --ref-cost 0.015 \
  --ref-energy 60.0 \
  --failed-tasks <failed_session_id> \
  --inventory-out hermes_law25_inventory.csv \
  --pdf-out hermes_loss_audit.pdf
```

---

## 3. Scientific & Methodological References

- **Inference Energy Benchmarking**: Samsi et al., *From Words to Watts: Benchmarking the Energy Costs of Large Language Model Inference* (2023), https://arxiv.org/abs/2310.03003
- **Serving Configuration & Token Energy**: *TokenPowerBench* (2025), https://arxiv.org/abs/2512.03024
- **Constrained Energy Optimization**: *The ML.ENERGY Benchmark* (2025), https://arxiv.org/abs/2505.06371
- **Joint Agent Cost & Accuracy Evaluation**: Kapoor et al., *AI Agents That Matter* (2024), https://arxiv.org/abs/2407.01502
- **Cloud Operational, Embodied & Water Impacts**: Rincé & Banse, *EcoLogits: Evaluating the Environmental Impacts of Generative AI*, JOSS (2025), https://github.com/genai-impact/ecologits
- **Local Hardware Power Metering**: *CodeCarbon*, https://github.com/mlco2/codecarbon

---

## 4. Report D — Fully-Loaded Unit Economics (Sticker vs. Effective Cost per Accepted Task)

Same benchmark telemetry as Reports A–C, plus client-declared monthly fixed cost lines:

```bash
python cli.py audit-telemetry hermes_benchmark.jsonl \
  --monthly-tasks 2000 \
  --ops-hours-monthly 6 --eval-hours-monthly 4 --governance-hours-monthly 1 --hourly-rate 55 \
  --tools-monthly-usd 80 --data-monthly-usd 40 --reserved-capacity-monthly-usd 150 \
  --sla-ms 4000 \
  --pdf-out unit_economics_report.pdf
```

The report then carries, next to the baseline-loss table:

- **Sticker cost per accepted task** (token layer) vs. **effective cost per accepted task** (fully loaded)
- **Hidden-cost multiplier** = effective / sticker
- **Outside-model share** = (people + tools) / total monthly AI cost
- Workload classification (`chat`/`batch`/`agent`) and latency/traffic diagnostics

Rules: all fixed lines are client-declared estimates; `L_C` and `L_E` remain variable-layer
metrics; build amortization and infrastructure dollarization are out of scope (see `docs/METHOD.md`).
