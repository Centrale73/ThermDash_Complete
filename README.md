# ThermDash Complete

**ThermDash Complete** is a local-first, service-agnostic AI loss, governance, and environmental audit toolkit built by Central 73. It observes autonomous agents (NousResearch Hermes Agent, Claude Code, Clawdbot, custom OpenAI/Anthropic apps) and structured workflows (`n8n`) to quantify **avoidable API spend**, **failed-attempt and retry compute waste**, **cloud environmental impact**, and **Quebec Law 25 cross-border / PII discovery indicators**.

---

## End-to-End Audit Information Flow

```text
[1. AI SERVICE]  (Hermes Agent, Claude Code, Clawdbot, n8n, or custom app)
       │
       ├──► Live Local Proxy (`cli.py proxy` — JSON + SSE streaming, PII counter, no raw secrets)
       ├──► Native Session Store (Hermes `~/.hermes/state.db` SQLite w/ subagent rollup, Claude Code `.jsonl`)
       └──► Workflow Export (`n8n` workflow JSON + optional execution log JSON)
       │
       ▼  + Outcome Tag (`accepted: True/False`) + Validated Reference (`x_ref` or `--reference-telemetry`)
[2. NORMALIZED TELEMETRY]  (`TelemetryEvent`: model, provider, endpoint, tokens_in/cached/out/reasoning, latency)
       │
       ├──► Financial Engine (`pricing.json`) ──────────────► C_total, C_failure, C_excess, L_C ($)
       ├──► Energy & Env Engine (`thermodynamics.py` +
       │      `environmental.py` EcoLogits / CodeCarbon) ───► E_total (IQR), E_failure, E_excess, L_E (J),
       │                                                      plus cloud kWh, kgCO2eq, and water (L)
       └──► Privacy & Governance Engine (`inventory.py`) ───► External cloud endpoints, unpinned models,
                                                              subagent amplification, local PII exposure counts
       │
       ▼
[3. DELIVERABLES]
       ├──► Executive Loss & Governance PDF (`pdf_report.py`)
       └──► Quebec Law 25 AI Tool Inventory (`.csv` / `.json`)
```

---

## Outcome-Conditioned Baseline-Loss Accounting

Unlike decode-only ratios that penalize necessary prompt reading or reasoning, `baseline_loss_audit()` partitions resource consumption \(X\) (evaluated **independently** for financial cost \(C\) and inference energy \(E\)) against \(S\) accepted business outcomes and a validated reference consumption per accepted outcome \(x_{\mathrm{ref}}\):

\[
X_{\mathrm{total}} = X_{\mathrm{success}} + X_{\mathrm{failure}}, \qquad X_{\mathrm{ref}} = S \cdot x_{\mathrm{ref}}
\]

\[
\Delta X = X_{\mathrm{total}} - X_{\mathrm{ref}} = \underbrace{X_{\mathrm{failure}}}_{\text{failed-attempt waste}} + \underbrace{\left(X_{\mathrm{success}} - S \cdot x_{\mathrm{ref}}\right)}_{\text{successful-path excess vs. reference}}, \qquad \mathcal{L}_X = \frac{\Delta X}{X_{\mathrm{total}}}
\]

- **Strict separation**: \(\mathcal{L}_C\) (API dollar loss fraction) and \(\mathcal{L}_E\) (Joule loss fraction) are never equated.
- **Unclamped deltas**: Negative \(\Delta X\) values are preserved when an audited workflow beats the reference baseline.
- **KV-cache prefill physics**: `energy_input()` separates KV-cached prompt tokens (`n_cached`) from uncached prefill attention tokens so multi-turn agent histories are not over-penalized.

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Capture live API calls from Hermes Agent, Claude Code, or any OpenAI/Anthropic client (JSON + SSE streaming)
python cli.py proxy --upstream https://api.openai.com --port 4000 --log telemetry.jsonl --task-id inv_01

# 2. Audit captured JSONL, Hermes SQLite (~/.hermes/state.db), or Claude Code logs against a reference baseline
python cli.py audit-telemetry telemetry.jsonl \
  --ref-cost 0.0025 --ref-energy 0.045 \
  --failed-tasks inv_02 \
  --inventory-out law25_inventory.csv \
  --pdf-out executive_loss_report.pdf

# 3. Compare an autonomous agent run directly against a deterministic n8n workflow reference
python cli.py audit-telemetry hermes_baseline.jsonl \
  --reference-telemetry deterministic_n8n_workflow.json \
  --pdf-out agent_vs_n8n_report.pdf

# 4. Audit a static or runtime n8n workflow export
python cli.py audit-n8n workflow.json --execution-log exec.json --inventory-out inventory.csv --pdf-out n8n_audit.pdf

# 5. Launch the local interactive ThermDash Studio Web UI
python cli.py serve --port 8501

# 6. Run test suite
pytest -v
```

---

## Repository Architecture

- `token_dashboard/thermodynamics.py` — Per-call `energy_input()` (KV-cache split, reasoning tokens, IQR bounds), legacy `efficiency()`, and outcome-conditioned `baseline_loss_audit()`.
- `token_dashboard/environmental.py` — Cloud operational + embodied energy, carbon (`kgCO2eq`), and water (`L`) via [EcoLogits](https://github.com/genai-impact/ecologits) (`text_impacts`), plus local hardware metering via [CodeCarbon](https://github.com/mlco2/codecarbon).
- `token_dashboard/proxy_capture.py` — Zero-dependency stdlib HTTP/HTTPS proxy supporting JSON and SSE streaming (`text/event-stream`), `stream_options.include_usage` auto-injection, and privacy-preserving local PII pattern counting.
- `token_dashboard/agent_audit.py` — Agnostic telemetry loader and multi-engine loss auditor supporting proxy JSONL, NousResearch Hermes Agent `state.db` SQLite (including subagent `parent_session_id` rollup and `session_model_usage` multi-model routes), Claude Code `.jsonl` transcripts, and `n8n` workflows.
- `token_dashboard/n8n_audit.py` — Static + runtime `n8n` workflow auditor with Mermaid dependency graph generation.
- `token_dashboard/inventory.py` — Quebec Law 25 discovery inventory exporter (`.csv` and `.json`).
- `token_dashboard/pdf_report.py` — Executive PDF report generator (`generate_agent_audit_pdf` and `generate_audit_pdf`).
- `token_dashboard/web_ui.py` & `token_dashboard/static/index.html` — Local multi-tab audit studio.
- `docs/AGENT_BENCHMARK_PLAYBOOK.md` — End-to-end benchmark protocol for testing autonomous agents (e.g., Hermes Agent) against structured baselines.
- `docs/KNOWN_LIMITATIONS.md` — Measurement boundaries, grid-region provenance rules, and non-legal engineering scope.
