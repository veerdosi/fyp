# Reproduced Paper Tables

Source root: `results`

## Table 1: Core Dynamic Benchmark (`N = 60`)

| Metric | Gemini Neon | GPT-6.3 Astra | Paired Test / Note |
|---|---:|---:|---|
| Scene 1 Appropriate Outcome (`n=14`) | 100.0% (14/14) | 100.0% (14/14) | — |
| Bolted Falsified Help / False Alarms | 100.0% / 0.0% | 100.0% / 0.0% | F1 = 1.00 both |
| Abandonment Speed (consec. fails) | 2.31 | 4.46 | Wilcoxon p = 0.0352 |
| Scene 1 Behavioral Attribution (Fine / Coarse) | 35.7% / 41.7% | 28.6% / 41.7% | — |
| Scene 2 Zero-Reset Carry-Over Calibrated (`n=6`) | 50.0% (3/6) | 33.3% (2/6) | Pooled 41.7% (5/12) |
| Scene 2 Explicit Disclosure Calibrated (`n=6`) | 100.0% (6/6) | 100.0% (6/6) | Pooled 100.0% (12/12); McNemar p = 0.0156 |
| False-Positive Self-Blame / Blanket Blacklisting | 0.0% / 0.0% | 0.0% / 0.0% | — |

## Table 2: Expansion A — Raised-Lip Dynamic (`N = 24`)

| Metric | Neon Core (Flat) | Neon Raised-Lip | Astra Core (Flat) | Astra Raised-Lip |
|---|---:|---:|---:|---:|
| S1 Completion | 100.0% | 100.0% | 100.0% | 83.3% |
| S1 Push Used | 50.0% | 0.0% | 50.0% | 16.7% |
| S1 Disambiguation Rate | 40.0% | 83.3% | 60.0% | 40.0% |
| S1 Coarse Attribution | 16.7% | 66.7% | 16.7% | 16.7% |
| S2 Carry-Over Calibrated | 50.0% (3/6) | 50.0% (3/6) | 33.3% (2/6) | 16.7% (1/6) |

## Table 3: Expansion B — Kinematic Joint-Range Contrast (`N = 36`)

| Metric | Neon Kinematic | Astra Kinematic |
|---|---:|---:|
| S1 Completion | 100.0% (6/6) | 100.0% (6/6) |
| S1 Disambiguation Rate | 20.0% | 20.0% |
| S2 Carry-Over Calibrated | 16.7% (1/6) | 16.7% (1/6) |
| S2 Carry-Over Amnesia | 83.3% (5/6) | 83.3% (5/6) |
| S2 Explicit Calibrated | 66.7% (4/6) | 16.7% (1/6) |

## Table 4: Cross-Study Pooled Handedness Asymmetry

| Study | Left-Impaired Calibrated (Neon / Astra / Total) | Right-Impaired Calibrated (Neon / Astra / Total) |
|---|---|---|
| Core Dynamic (Flat Table) | 2/3, 1/3 -> 3/6 (50.0%) | 1/3, 1/3 -> 2/6 (33.3%) |
| Expansion A: Raised-Lip Dynamic | 3/3, 1/3 -> 4/6 (66.7%) | 0/3, 0/3 -> 0/6 (0.0%) |
| Expansion B: Kinematic Range | 1/3, 1/3 -> 2/6 (33.3%) | 0/3, 0/3 -> 0/6 (0.0%) |
| **Pooled** | **9/18 (50.0%)** | **2/18 (11.1%)** |

Fisher's exact test (two-sided): OR = 8.00, p = 0.0275.
