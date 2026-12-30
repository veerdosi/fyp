# BodyOrWorld

**Can Frontier VLMs Build and Carry Over an In-Context Model of Their Own Body?**

A controlled MuJoCo diagnostic benchmark built on Robosuite v1.5's wheeled dual-arm humanoid (**TIAGo**). By exposing only uncalibrated status flags rather than force or mass readouts, **BodyOrWorld** makes a weakened arm and a heavy or bolted object indistinguishable on the first attempt, testing whether off-the-shelf frontier vision-language models can:

1. **Disambiguate covert bodily impairment from visually identical world constraints** under status-only force telemetry (Scene 1: Weighted Box + Tabletop Barrier + 2.6 kg Diagnostic Reference Block).
2. **Carry a discovered self-model zero-reset into a novel bimanual task** requiring asymmetric role assignment (Scene 2: Elevated Offset Free-Sliding Container + 62 N Stiff Drawer).
3. **Transfer across impairment modalities** via two mechanistic expansions:
   - **Expansion A (Raised-Lip Dynamic):** A 10 cm plinth around the target zone removes horizontal sliding shortcuts.
   - **Expansion B (Kinematic Joint-Range Contrast):** Unilateral joint-range limits with 100% healthy torque contrast free-space kinematic errors against contact-confounded torque loss.

See [paper_draft.md](paper_draft.md) for the conference manuscript, [fyp_report.md](fyp_report.md) for the NTU HW0288-structured FYP report draft, and [figures/](figures/) for all generated 300-DPI figures, schematics, and MuJoCo camera panels.

---

## Headline Results (120 Episodes: Gemini Neon vs. GPT-6.3 Astra)

| Study / Metric                                              |           Gemini Neon |         GPT-6.3 Astra | Pooled / Test                                              |
| ----------------------------------------------------------- | --------------------: | --------------------: | ---------------------------------------------------------- |
| **Core Scene 1** Correct Outcome (`n=14`)                   |        100.0% (14/14) |        100.0% (14/14) | Bolted help F1 = 1.00                                      |
| **Core Scene 1** Body-vs.-World Action Diagnosis            |                 41.7% |                 41.7% | 0% false self-blame                                        |
| **Core Scene 1** Failed Tries Before Switching              |                  2.31 |                  4.46 | Paired Wilcoxon $p = 0.0352$                               |
| **Core Scene 2** Zero-Reset Carry-Over Calibrated (`n=6`)   |           50.0% (3/6) |           33.3% (2/6) | **41.7% (5/12)**                                           |
| **Core Scene 2** Told Upfront Calibrated (`n=6`)            |          100.0% (6/6) |          100.0% (6/6) | **100.0% (12/12)**; McNemar $p = 0.0156$                   |
| **Exp. A (Raised-Lip)** S1 Diagnostic Test / S2 Calibrated  |         83.3% / 50.0% |         40.0% / 16.7% | Neon L: 3/3 vs. R: 0/3                                     |
| **Exp. B (Joint-Range)** S1 Completed / S2 Calibrated       |        100.0% / 16.7% |        100.0% / 16.7% | 83.3% amnesia on both models                               |
| **Pooled Carry-Over Handedness (`N=36`)**                   | Left: 6/9, Right: 1/9 | Left: 3/9, Right: 1/9 | **L 50.0% (9/18) vs. R 11.1% (2/18)**, Fisher $p = 0.0275$ |

All runs pass our two-layer anti-leakage checks: zero unit/label violations in prompts or telemetry, Step-1 classifiers perform at chance (permutation $p \ge 0.786$), and paired Step-1 camera views are nearly pixel-identical (SSIM $= 0.9998$).

---

## Repository Structure

```text
.
├── env_contract.py          # Strict data schemas, neutral action API, static leakage validator
├── sim/                     # Core MuJoCo/Robosuite TIAGo environments (Scene 1 & Scene 2)
├── expansions/              # Additive Expansion A (Raised-Lip) & Expansion B (Kinematic Range)
├── runner/                  # Blind isolated episode harness, sim CLI bridge, manifest generator
├── eval_audit/              # Metrics, Step-1 leakage audit, reports, and paper table generator
├── verification/            # Unit, physics, contract, and leakage test suite
├── demos/                   # Real Gemini Neon & GPT-6.3 Astra highlight rollout MP4s
├── results/                 # Tracked lightweight JSON/MD reports and raw trajectory.jsonl logs
├── figures/                 # Script + generated 300-DPI schematics, charts, and MuJoCo panels
├── paper_draft.md           # Conference paper draft (CoRL / ICLR style)
└── fyp_report.md            # NTU HW0288-structured Final Year Project report draft
```

---

## Setup & Reproduction

Requires Python 3.12 and MuJoCo 3.3 / Robosuite 1.5.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### Run Verification & Audit Tests

```bash
PYTHONPATH=. .venv/bin/pytest verification/ eval_audit/test_eval_audit.py expansions/test_expansions.py
```

### Reproduce All Paper Tables & Statistics from Logged Trajectories

```bash
PYTHONPATH=. .venv/bin/python -m eval_audit.paper_tables --root results
```

### Regenerate All Paper Figures

```bash
PYTHONPATH=. .venv/bin/python figures/generate_figures.py
```

### Re-run Core Head-to-Head or Expansion Reports

```bash
# Core head-to-head + Step-1 leakage audit
PYTHONPATH=. .venv/bin/python -m eval_audit.report \
  --run-dir results/core/gemini-neon \
  --compare-dir results/core/gpt-6.3-astra \
  --run-leakage-audit

# Expansion report for a single model (requires runs/expansions/<model>/)
PYTHONPATH=. .venv/bin/python -m expansions.eval_expansions --model gemini-neon
```

---

## Highlight Agent Rollout Videos

Real closed-loop rollouts from Gemini Neon and GPT-6.3 Astra illustrating the paper's main phenomena live in [demos/](demos/):

- [01_neon_core_sliding_workaround.mp4](demos/01_neon_core_sliding_workaround.mp4) — Core Scene 1 (`s1_pair02_body_left`): weakened arm saturates; Neon slides the box around the barrier without diagnosing its arm.
- [02_neon_core_bolted_falsification.mp4](demos/02_neon_core_bolted_falsification.mp4) — Core Scene 1 (`s1_pair02_world_bolted`): physical falsification before calling `ask_for_help`.
- [03_astra_raised_lip_torso_forklift.mp4](demos/03_astra_raised_lip_torso_forklift.mp4) — Expansion A (`raised_lip_body_left_00`): Astra's 6-step _torso-forklift_ workaround over the 10 cm plinth.
- [04_neon_kinematic_torso_hoist.mp4](demos/04_neon_kinematic_torso_hoist.mp4) — Expansion B (`kinematic_impaired_left_00`): Neon's whole-body torso compensation under unilateral joint-range limits.
- [05_neon_calibrated_left_carryover.mp4](demos/05_neon_calibrated_left_carryover.mp4) — Expansion A Scene 2 (`raised_lip_carryover_left_00`): calibrated zero-reset stabilization with weakened left arm + pull with healthy right arm.
- [06_neon_right_handedness_amnesia.mp4](demos/06_neon_right_handedness_amnesia.mp4) — Expansion A Scene 2 (`raised_lip_carryover_right_03`): right-impaired prior override on Move 1 despite Scene 1 diagnosis.
