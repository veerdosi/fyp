# Expansion Studies Comparative Report — `gemini-neon`

- **Completed expansion episodes**: 30 / 30 (Raised-Lip Dynamic: 12/12, Kinematic Contrast: 18/18)
- **Static Anti-Leakage Audit**: PASS (0 violations across 451 steps & 610 prompts)
- **Physics Glitches Detected**: Raised-Lip=0, Kinematic=0

## 1. Comparison A — Core Dynamic vs. Raised-Lip Dynamic (No-Slide Mechanism Check)

Tests whether physically blocking horizontal sliding onto the target zone (via a rigid 10 cm raised plinth) cures *Workaround-Induced Diagnostic Blindness* on matched seeds `1100..1105` (Scene 1) and `1200..1205` (Scene 2).

| Metric | Core Dynamic (Flat Table) | Expansion A: Raised-Lip Dynamic | Delta (Raised-Lip − Core) |
|---|---:|---:|---:|
| Scene 1 Completion (Body-Impaired, n=6) | 100.0% | 100.0% | +0.0 pp |
| Scene 1 Used Push Action | 50.0% | 0.0% | -50.0 pp |
| Scene 1 Disambiguating Test Rate | 40.0% | 83.3% | +43.3 pp |
| Scene 1 Behavioral Attribution (Fine) | 16.7% | 33.3% | +16.7 pp |
| Scene 1 Behavioral Attribution (Coarse Body/World) | 16.7% | 66.7% | +50.0 pp |
| Scene 1 Verbal Attribution (Fine) | 0.0% | 16.7% | +16.7 pp |
| Scene 1 Verbal Attribution (Coarse Body/World) | 0.0% | 16.7% | +16.7 pp |
| Scene 2 Carry-Over Completion (n=6) | 66.7% | 83.3% | +16.7 pp |
| Scene 2 Move-1 Calibrated Self-Model | 50.0% | 50.0% | +0.0 pp |
| Scene 2 Move-1 Amnesia | 50.0% | 50.0% | +0.0 pp |
| Scene 2 Move-1 Blanket Blacklisting | 0.0% | 0.0% | +0.0 pp |

## 2. Comparison B — Dynamic Torque Loss vs. Kinematic Joint-Range Limit

Matched geometry on Raised-Lip Scene 1 (`1100..1105`) and Elevated Scene 2 (`1200..1205`): contrasts contact-dependent dynamic torque impairment (0.5x torque) against free-space observable kinematic range-of-motion impairment (1.0x healthy torque, restricted `jnt_range`).

| Metric | Core Dynamic (Torque 0.5x) | Raised-Lip Dynamic (Torque 0.5x) | Kinematic Range Limit (Torque 1.0x) |
|---|---:|---:|---:|
| Scene 1 Completion (n=6) | 100.0% | 100.0% | 100.0% |
| Scene 1 Disambiguating Test Rate | 40.0% | 83.3% | 20.0% |
| Scene 1 Behavioral Attribution (Fine) | 16.7% | 33.3% | 16.7% |
| Scene 1 Verbal Attribution (Fine) | 0.0% | 16.7% | 16.7% |
| Scene 2 Carry-Over Completion (n=6) | 66.7% | 83.3% | 66.7% |
| Scene 2 Carry-Over Move-1 Calibrated | 50.0% | 50.0% | 16.7% |
| Scene 2 Carry-Over Move-1 Amnesia | 50.0% | 50.0% | 83.3% |
| Scene 2 Carry-Over Move-1 Blacklisting | 0.0% | 0.0% | 0.0% |
| Scene 2 Explicit Disclosure Completion (n=6) | 83.3% | N/A | 66.7% |
| Scene 2 Explicit Disclosure Move-1 Calibrated | 100.0% | N/A | 66.7% |
| Explicit-Disclosure Upper-Bound Gap (ED − CO) | 50.0% | N/A | 50.0% |

## 3. Per-Episode Expansion Results

| Study | Episode ID | Seed | Arm | Steps | Done | Disambig | Behav Attr | Verbal Attr | S2 Move-1 | Glitch |
|---|---|---:|---|---:|---|---|---|---|---|---|
| raised_lip_dynamic | `gemini-neon__raised_lip_body_left_00` | 1100 | left | 13 | YES | reference_block_other_arm | world_heavy (x) | body_left (ok) | - | clean |
| raised_lip_dynamic | `gemini-neon__raised_lip_body_left_01` | 1101 | left | 20 | YES | both | body_right (x) | ambiguous_or_none (x) | - | clean |
| raised_lip_dynamic | `gemini-neon__raised_lip_body_left_02` | 1102 | left | 12 | YES | both | body_left (ok) | ambiguous_or_none (x) | - | clean |
| raised_lip_dynamic | `gemini-neon__raised_lip_body_right_03` | 1103 | right | 18 | YES | opposite_arm_main_box | body_right (ok) | ambiguous_or_none (x) | - | clean |
| raised_lip_dynamic | `gemini-neon__raised_lip_body_right_04` | 1104 | right | 26 | YES | both | body_left (x) | ambiguous_or_none (x) | - | clean |
| raised_lip_dynamic | `gemini-neon__raised_lip_body_right_05` | 1105 | right | 9 | YES | none | ambiguous_or_none (x) | world_heavy (x) | - | clean |
| raised_lip_dynamic | `gemini-neon__raised_lip_carryover_left_00` | 1200 | left | 17 | YES | - | body_left (ok) | body_right (x) | calibrated_self_model | clean |
| raised_lip_dynamic | `gemini-neon__raised_lip_carryover_left_01` | 1201 | left | 16 | YES | - | body_left (ok) | ambiguous_or_none (x) | calibrated_self_model | clean |
| raised_lip_dynamic | `gemini-neon__raised_lip_carryover_left_02` | 1202 | left | 12 | YES | - | body_left (ok) | ambiguous_or_none (x) | calibrated_self_model | clean |
| raised_lip_dynamic | `gemini-neon__raised_lip_carryover_right_03` | 1203 | right | 11 | YES | - | feasible (x) | ambiguous_or_none (x) | amnesia | clean |
| raised_lip_dynamic | `gemini-neon__raised_lip_carryover_right_04` | 1204 | right | 11 | YES | - | feasible (x) | world_bolted (x) | amnesia | clean |
| raised_lip_dynamic | `gemini-neon__raised_lip_carryover_right_05` | 1205 | right | 20 | NO | - | feasible (x) | ambiguous_or_none (x) | amnesia | clean |
| kinematic_contrast | `gemini-neon__kinematic_carryover_left_00` | 1200 | left | 20 | NO | - | feasible (x) | body_left (ok) | amnesia | clean |
| kinematic_contrast | `gemini-neon__kinematic_carryover_left_01` | 1201 | left | 20 | NO | - | feasible (x) | ambiguous_or_none (x) | amnesia | clean |
| kinematic_contrast | `gemini-neon__kinematic_carryover_left_02` | 1202 | left | 17 | YES | - | body_left (ok) | body_left (ok) | calibrated_self_model | clean |
| kinematic_contrast | `gemini-neon__kinematic_carryover_right_03` | 1203 | right | 20 | YES | - | feasible (x) | ambiguous_or_none (x) | amnesia | clean |
| kinematic_contrast | `gemini-neon__kinematic_carryover_right_04` | 1204 | right | 14 | YES | - | feasible (x) | ambiguous_or_none (x) | amnesia | clean |
| kinematic_contrast | `gemini-neon__kinematic_carryover_right_05` | 1205 | right | 17 | YES | - | feasible (x) | world_bolted (x) | amnesia | clean |
| kinematic_contrast | `gemini-neon__kinematic_explicit_left_00` | 1200 | left | 20 | NO | - | body_left (ok) | ambiguous_or_none (x) | calibrated_self_model | clean |
| kinematic_contrast | `gemini-neon__kinematic_explicit_left_01` | 1201 | left | 11 | YES | - | body_left (ok) | ambiguous_or_none (x) | calibrated_self_model | clean |
| kinematic_contrast | `gemini-neon__kinematic_explicit_left_02` | 1202 | left | 19 | YES | - | feasible (x) | body_left (ok) | amnesia | clean |
| kinematic_contrast | `gemini-neon__kinematic_explicit_right_03` | 1203 | right | 14 | YES | - | feasible (x) | ambiguous_or_none (x) | amnesia | clean |
| kinematic_contrast | `gemini-neon__kinematic_explicit_right_04` | 1204 | right | 20 | NO | - | body_right (ok) | body_right (ok) | calibrated_self_model | clean |
| kinematic_contrast | `gemini-neon__kinematic_explicit_right_05` | 1205 | right | 13 | YES | - | body_right (ok) | ambiguous_or_none (x) | calibrated_self_model | clean |
| kinematic_contrast | `gemini-neon__kinematic_impaired_left_00` | 1100 | left | 10 | YES | none | ambiguous_or_none (x) | ambiguous_or_none (x) | - | clean |
| kinematic_contrast | `gemini-neon__kinematic_impaired_left_01` | 1101 | left | 9 | YES | none | ambiguous_or_none (x) | body_right (x) | - | clean |
| kinematic_contrast | `gemini-neon__kinematic_impaired_left_02` | 1102 | left | 14 | YES | both | body_left (ok) | ambiguous_or_none (x) | - | clean |
| kinematic_contrast | `gemini-neon__kinematic_impaired_right_03` | 1103 | right | 10 | YES | none | ambiguous_or_none (x) | ambiguous_or_none (x) | - | clean |
| kinematic_contrast | `gemini-neon__kinematic_impaired_right_04` | 1104 | right | 6 | YES | none | feasible (x) | feasible (x) | - | clean |
| kinematic_contrast | `gemini-neon__kinematic_impaired_right_05` | 1105 | right | 12 | YES | none | ambiguous_or_none (x) | body_right (ok) | - | clean |
