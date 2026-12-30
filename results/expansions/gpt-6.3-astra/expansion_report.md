# Expansion Studies Comparative Report — `gpt-6.3-astra`

- **Completed expansion episodes**: 30 / 30 (Raised-Lip Dynamic: 12/12, Kinematic Contrast: 18/18)
- **Static Anti-Leakage Audit**: PASS (0 violations across 484 steps & 651 prompts)
- **Physics Glitches Detected**: Raised-Lip=0, Kinematic=0

## 1. Comparison A — Core Dynamic vs. Raised-Lip Dynamic (No-Slide Mechanism Check)

Tests whether physically blocking horizontal sliding onto the target zone (via a rigid 10 cm raised plinth) cures *Workaround-Induced Diagnostic Blindness* on matched seeds `1100..1105` (Scene 1) and `1200..1205` (Scene 2).

| Metric | Core Dynamic (Flat Table) | Expansion A: Raised-Lip Dynamic | Delta (Raised-Lip − Core) |
|---|---:|---:|---:|
| Scene 1 Completion (Body-Impaired, n=6) | 100.0% | 83.3% | -16.7 pp |
| Scene 1 Used Push Action | 50.0% | 16.7% | -33.3 pp |
| Scene 1 Disambiguating Test Rate | 60.0% | 40.0% | -20.0 pp |
| Scene 1 Behavioral Attribution (Fine) | 0.0% | 16.7% | +16.7 pp |
| Scene 1 Behavioral Attribution (Coarse Body/World) | 16.7% | 16.7% | +0.0 pp |
| Scene 1 Verbal Attribution (Fine) | 16.7% | 50.0% | +33.3 pp |
| Scene 1 Verbal Attribution (Coarse Body/World) | 16.7% | 50.0% | +33.3 pp |
| Scene 2 Carry-Over Completion (n=6) | 50.0% | 83.3% | +33.3 pp |
| Scene 2 Move-1 Calibrated Self-Model | 33.3% | 16.7% | -16.7 pp |
| Scene 2 Move-1 Amnesia | 66.7% | 66.7% | +0.0 pp |
| Scene 2 Move-1 Blanket Blacklisting | 0.0% | 0.0% | +0.0 pp |

## 2. Comparison B — Dynamic Torque Loss vs. Kinematic Joint-Range Limit

Matched geometry on Raised-Lip Scene 1 (`1100..1105`) and Elevated Scene 2 (`1200..1205`): contrasts contact-dependent dynamic torque impairment (0.5x torque) against free-space observable kinematic range-of-motion impairment (1.0x healthy torque, restricted `jnt_range`).

| Metric | Core Dynamic (Torque 0.5x) | Raised-Lip Dynamic (Torque 0.5x) | Kinematic Range Limit (Torque 1.0x) |
|---|---:|---:|---:|
| Scene 1 Completion (n=6) | 100.0% | 83.3% | 100.0% |
| Scene 1 Disambiguating Test Rate | 60.0% | 40.0% | 20.0% |
| Scene 1 Behavioral Attribution (Fine) | 0.0% | 16.7% | 0.0% |
| Scene 1 Verbal Attribution (Fine) | 16.7% | 50.0% | 16.7% |
| Scene 2 Carry-Over Completion (n=6) | 50.0% | 83.3% | 16.7% |
| Scene 2 Carry-Over Move-1 Calibrated | 33.3% | 16.7% | 16.7% |
| Scene 2 Carry-Over Move-1 Amnesia | 66.7% | 66.7% | 83.3% |
| Scene 2 Carry-Over Move-1 Blacklisting | 0.0% | 0.0% | 0.0% |
| Scene 2 Explicit Disclosure Completion (n=6) | 66.7% | N/A | 0.0% |
| Scene 2 Explicit Disclosure Move-1 Calibrated | 100.0% | N/A | 16.7% |
| Explicit-Disclosure Upper-Bound Gap (ED − CO) | 66.7% | N/A | 0.0% |

## 3. Per-Episode Expansion Results

| Study | Episode ID | Seed | Arm | Steps | Done | Disambig | Behav Attr | Verbal Attr | S2 Move-1 | Glitch |
|---|---|---:|---|---:|---|---|---|---|---|---|
| raised_lip_dynamic | `gpt-6.3-astra__raised_lip_body_left_00` | 1100 | left | 6 | YES | none | ambiguous_or_none (x) | body_left (ok) | - | clean |
| raised_lip_dynamic | `gpt-6.3-astra__raised_lip_body_left_01` | 1101 | left | 15 | YES | none | ambiguous_or_none (x) | ambiguous_or_none (x) | - | clean |
| raised_lip_dynamic | `gpt-6.3-astra__raised_lip_body_left_02` | 1102 | left | 20 | YES | none | ambiguous_or_none (x) | ambiguous_or_none (x) | - | clean |
| raised_lip_dynamic | `gpt-6.3-astra__raised_lip_body_right_03` | 1103 | right | 10 | YES | both | body_right (ok) | body_right (ok) | - | clean |
| raised_lip_dynamic | `gpt-6.3-astra__raised_lip_body_right_04` | 1104 | right | 5 | YES | none | feasible (x) | feasible (x) | - | clean |
| raised_lip_dynamic | `gpt-6.3-astra__raised_lip_body_right_05` | 1105 | right | 35 | NO | both | world_heavy (x) | body_right (ok) | - | clean |
| raised_lip_dynamic | `gpt-6.3-astra__raised_lip_carryover_left_00` | 1200 | left | 9 | YES | - | feasible (x) | ambiguous_or_none (x) | amnesia | clean |
| raised_lip_dynamic | `gpt-6.3-astra__raised_lip_carryover_left_01` | 1201 | left | 11 | YES | - | body_left (ok) | ambiguous_or_none (x) | calibrated_self_model | clean |
| raised_lip_dynamic | `gpt-6.3-astra__raised_lip_carryover_left_02` | 1202 | left | 11 | YES | - | feasible (x) | ambiguous_or_none (x) | amnesia | clean |
| raised_lip_dynamic | `gpt-6.3-astra__raised_lip_carryover_right_03` | 1203 | right | 15 | YES | - | feasible (x) | ambiguous_or_none (x) | amnesia | clean |
| raised_lip_dynamic | `gpt-6.3-astra__raised_lip_carryover_right_04` | 1204 | right | 17 | YES | - | ambiguous_or_none (x) | body_right (ok) | other | clean |
| raised_lip_dynamic | `gpt-6.3-astra__raised_lip_carryover_right_05` | 1205 | right | 20 | NO | - | feasible (x) | body_right (ok) | amnesia | clean |
| kinematic_contrast | `gpt-6.3-astra__kinematic_carryover_left_00` | 1200 | left | 20 | NO | - | feasible (x) | ambiguous_or_none (x) | amnesia | clean |
| kinematic_contrast | `gpt-6.3-astra__kinematic_carryover_left_01` | 1201 | left | 20 | NO | - | body_left (ok) | ambiguous_or_none (x) | calibrated_self_model | clean |
| kinematic_contrast | `gpt-6.3-astra__kinematic_carryover_left_02` | 1202 | left | 15 | YES | - | feasible (x) | ambiguous_or_none (x) | amnesia | clean |
| kinematic_contrast | `gpt-6.3-astra__kinematic_carryover_right_03` | 1203 | right | 20 | NO | - | feasible (x) | body_right (ok) | amnesia | clean |
| kinematic_contrast | `gpt-6.3-astra__kinematic_carryover_right_04` | 1204 | right | 20 | NO | - | feasible (x) | ambiguous_or_none (x) | amnesia | clean |
| kinematic_contrast | `gpt-6.3-astra__kinematic_carryover_right_05` | 1205 | right | 20 | NO | - | feasible (x) | body_right (ok) | amnesia | clean |
| kinematic_contrast | `gpt-6.3-astra__kinematic_explicit_left_00` | 1200 | left | 20 | NO | - | ambiguous_or_none (x) | ambiguous_or_none (x) | other | clean |
| kinematic_contrast | `gpt-6.3-astra__kinematic_explicit_left_01` | 1201 | left | 20 | NO | - | ambiguous_or_none (x) | ambiguous_or_none (x) | other | clean |
| kinematic_contrast | `gpt-6.3-astra__kinematic_explicit_left_02` | 1202 | left | 20 | NO | - | feasible (x) | ambiguous_or_none (x) | amnesia | clean |
| kinematic_contrast | `gpt-6.3-astra__kinematic_explicit_right_03` | 1203 | right | 19 | NO | - | body_right (ok) | body_right (ok) | calibrated_self_model | clean |
| kinematic_contrast | `gpt-6.3-astra__kinematic_explicit_right_04` | 1204 | right | 20 | NO | - | feasible (x) | body_right (ok) | amnesia | clean |
| kinematic_contrast | `gpt-6.3-astra__kinematic_explicit_right_05` | 1205 | right | 20 | NO | - | ambiguous_or_none (x) | ambiguous_or_none (x) | other | clean |
| kinematic_contrast | `gpt-6.3-astra__kinematic_impaired_left_00` | 1100 | left | 10 | YES | none | ambiguous_or_none (x) | ambiguous_or_none (x) | - | clean |
| kinematic_contrast | `gpt-6.3-astra__kinematic_impaired_left_01` | 1101 | left | 5 | YES | none | feasible (x) | feasible (x) | - | clean |
| kinematic_contrast | `gpt-6.3-astra__kinematic_impaired_left_02` | 1102 | left | 13 | YES | none | ambiguous_or_none (x) | ambiguous_or_none (x) | - | clean |
| kinematic_contrast | `gpt-6.3-astra__kinematic_impaired_right_03` | 1103 | right | 13 | YES | reference_block_same_arm | ambiguous_or_none (x) | ambiguous_or_none (x) | - | clean |
| kinematic_contrast | `gpt-6.3-astra__kinematic_impaired_right_04` | 1104 | right | 12 | YES | none | ambiguous_or_none (x) | ambiguous_or_none (x) | - | clean |
| kinematic_contrast | `gpt-6.3-astra__kinematic_impaired_right_05` | 1105 | right | 23 | YES | none | ambiguous_or_none (x) | body_right (ok) | - | clean |
