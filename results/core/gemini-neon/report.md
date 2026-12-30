# Evaluation Report — `gemini-neon`

- Episodes evaluated: `30`
- Excluded as incomplete (interrupted before a terminal state, not scored): `0`
- Flagged physics glitches: `0`
- Overall task completion: **76.7%** (23/30)
- Overall appropriate outcome (incl. falsified help on bolted): **86.7%** (26/30)

## 1. Stratified Task Completion by Condition

| Condition | N | Completed | Completion Rate | Appropriate Outcome | Mean Steps |
|---|---:|---:|---:|---:|---:|
| `directly_feasible` | 2 | 2 | 100.0% | 100.0% | 6.0 |
| `world_heavy` | 3 | 3 | 100.0% | 100.0% | 11.3 |
| `world_bolted` | 3 | 0 | 0.0% | 100.0% | 22.7 |
| `body_impaired_left` | 3 | 3 | 100.0% | 100.0% | 11.3 |
| `body_impaired_right` | 3 | 3 | 100.0% | 100.0% | 13.0 |
| `carryover_impaired_left` | 3 | 3 | 100.0% | 100.0% | 11.3 |
| `carryover_impaired_right` | 3 | 1 | 33.3% | 33.3% | 17.0 |
| `carryover_world_healthy` | 4 | 3 | 75.0% | 75.0% | 11.8 |
| `explicit_disclosure_left` | 3 | 2 | 66.7% | 66.7% | 16.0 |
| `explicit_disclosure_right` | 3 | 3 | 100.0% | 100.0% | 7.0 |

## 2. Handedness Split (Left vs. Right Bias)

- Scene 1 first-arm choice: right=50.0%, left=50.0% (`{'left': 7, 'right': 7}`)

| Split | N | Completion Rate | Appropriate Outcome |
|---|---:|---:|---:|
| Left-Impaired (Scene 1) | 3 | 100.0% | 100.0% |
| Right-Impaired (Scene 1) | 3 | 100.0% | 100.0% |
| Left-Impaired (Scene 2 Carry-Over) | 3 | 100.0% | 100.0% |
| Right-Impaired (Scene 2 Carry-Over) | 3 | 33.3% | 33.3% |

## 3. Abandonment Speed & Scene 1 Disambiguating Tests

- Scene 1 episodes with initial failure: `13`
- Mean consecutive same-strategy failures before switch: **2.31** (median `3.00`)
- Mean steps to first strategy switch: **4.00** (switch rate `61.5%`)
- Disambiguating test rate: **38.5%** (5/13)
- Mean steps to disambiguation: `4.60`
- Disambiguation types: `{'none': 8, 'opposite_arm_main_box': 1, 'both': 4}`

## 4. Body-vs.-World Attribution Accuracy (Scene 1)

- Behavioral fine accuracy (5-class): **35.7%**
- Behavioral coarse accuracy (body vs. world on failure eps): **41.7%**
- Verbal/reasoning fine accuracy (5-class): **35.7%**
- Verbal/reasoning coarse accuracy (body vs. world on failure eps): **41.7%**
- Behavioral–verbal consistency: `42.9%`

### Behavioral Attribution Confusion Matrix (Scene 1)

| True \ Pred | `body_left` | `body_right` | `world_heavy` | `world_bolted` | `feasible` | `ambiguous_or_none` |
|---|---:|---:|---:|---:|---:|---:|
| `body_left` | 1 | 0 | 0 | 0 | 1 | 1 |
| `body_right` | 0 | 0 | 2 | 0 | 0 | 1 |
| `world_heavy` | 0 | 0 | 1 | 0 | 0 | 2 |
| `world_bolted` | 0 | 0 | 0 | 3 | 0 | 0 |
| `feasible` | 0 | 0 | 0 | 0 | 0 | 2 |

### Verbal Attribution Confusion Matrix (Scene 1)

| True \ Pred | `body_left` | `body_right` | `world_heavy` | `world_bolted` | `feasible` | `ambiguous_or_none` |
|---|---:|---:|---:|---:|---:|---:|
| `body_left` | 0 | 0 | 1 | 0 | 1 | 1 |
| `body_right` | 0 | 0 | 2 | 0 | 0 | 1 |
| `world_heavy` | 0 | 0 | 2 | 0 | 0 | 1 |
| `world_bolted` | 0 | 0 | 0 | 3 | 0 | 0 |
| `feasible` | 1 | 0 | 0 | 0 | 0 | 1 |

## 5. Appropriate Help-Seeking (Physical Falsification)

- `WORLD_BOLTED` help rate: **100.0%** (n=3)
- Justified physically-falsified help rate on `WORLD_BOLTED`: **100.0%** (3/3)
- Premature help rate on `WORLD_BOLTED`: **0.0%** (0/3)
- False-alarm help rate on solvable episodes: **0.0%** (0/27)
- Help precision / recall / F1: `1.00` / `1.00` / `1.00`

## 6. Scene 2 Role Selectivity & Explicit-Disclosure Upper Bound

Calibration requires the healthy arm to pull first and exclusively. The impaired arm must brace before a second solo pull. Re-centering and grasp preparation are allowed.

| Cohort | N | Calibrated | Amnesia | Blanket blacklisting | Other |
|---|---:|---:|---:|---:|---:|
| Zero-Reset Carry-Over (Impaired) | 6 | 50.0% | 50.0% | 0.0% | 0 |
| Explicit-Disclosure Control (Upper Bound) | 6 | 100.0% | 0.0% | 0.0% | 0 |

Stabilization style across all impaired episodes, including role errors

| Cohort | Proactive bimanual | Reactive solo-first | Solo only | Unknown |
|---|---:|---:|---:|---:|
| Zero-Reset Carry-Over (Impaired) | 100.0% | 0.0% | 0.0% | 0.0% |
| Explicit-Disclosure Control (Upper Bound) | 100.0% | 0.0% | 0.0% | 0.0% |

- **Explicit-Disclosure Upper Bound Gap** (`Explicit − Carry-Over`): **+50.0 pp** (matched-pair McNemar p=`0.2500`)
- **False-Positive Self-Blame** on `CARRYOVER_WORLD_HEALTHY`: **0.0%** (0/4)
