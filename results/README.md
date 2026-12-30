# BodyOrWorld Benchmark Results (`results/`)

This directory mirrors the lightweight evaluation outputs from `runs/` (which is gitignored to avoid committing ~270 MB of raw camera PNGs and MP4 videos). It contains:

- `core/head_to_head_report.{md,json}`: 60-episode Core Dynamic head-to-head evaluation (`Gemini Neon` vs. `GPT-6.3 Astra`).
- `core/<model>/{report,leakage_audit,protocol_verification}.{md,json}`, `manifest.json`, and per-episode `{episode_summary.json, trajectory.jsonl}`.
- `expansions/<model>/manifest.json`, `expansion_report.{md,json}`, and per-episode `{episode_summary.json, trajectory.jsonl}` for Expansion A (Raised-Lip Dynamic, 24 episodes) and Expansion B (Kinematic Joint-Range Contrast, 36 episodes).

## Reproducing All Tables and Reports

All **120 / 120** episodes (60 Core Dynamic, 24 Expansion A Raised-Lip Dynamic, and 36 Expansion B Kinematic Joint-Range Contrast across Gemini Neon and GPT-6.3 Astra) have complete `episode_summary.json` and `trajectory.jsonl` logs and pass static anti-leakage audits with zero violations. To regenerate the summary tables from this directory:

```bash
PYTHONPATH=. .venv/bin/python -m eval_audit.paper_tables --root results --md-out results/paper_tables.md
```
