# GPT-6.3 Astra benchmark verification

All 30 [manifest](manifest.json) episodes finished. The [leakage audit](leakage_audit.md) passed, the evaluator flagged zero physics glitches, and all 30 episodes matched Gemini by scene, condition, seed and disclosure setting. The [Astra report](report.md) and [head-to-head report](../head_to_head_report.md) include every episode.

## Execution and recovery

The local Codex app server ran GPT-6.3 Astra at high reasoning effort in isolated, ephemeral, read-only threads. Only `view_image` was exposed, with access limited to the current blind PNG paths. The Python controller supplied both camera paths at every step, checked the sanitized observation and validated each prompt. Controllers viewed both images on 221 turns, one on 216 and neither on 69.

The 20 logical sessions comprised four standalone box tasks, ten box-to-drawer chains and six fresh disclosure controls. Up to four ran concurrently. All ten scene transitions used the same live controller and simulator within each pair. The ten drawer checkpoints preserve the corresponding box conversations in full.

Five sessions needed replacement threads after action logging had begun. Four hit the account usage limit during the drawer task. One standalone box session received a prompt flag before step 24 and resumed with the same observation. A separate routing failure occurred before a disclosure control returned its first action. In total, 25 threads supplied actions and one closed before supplying any. All threads and simulator processes closed. The temporary blind image directory was removed.

| Session | Episode resumed | Prior steps preserved |
|---|---|---:|
| s02 | [Drawer, left arm 00](gpt-6.3-astra__s2_carryover_body_left_00/episode_summary.json) | 17 |
| s04 | [Drawer, left arm 01](gpt-6.3-astra__s2_carryover_body_left_01/episode_summary.json) | 10 |
| s11 | [Drawer, healthy 03](gpt-6.3-astra__s2_carryover_world_healthy_03/episode_summary.json) | 11 |
| s12 | [Drawer, right arm 05](gpt-6.3-astra__s2_carryover_body_right_05/episode_summary.json) | 6 |
| s13 | [Box, world bolted 05](gpt-6.3-astra__s1_pair05_world_bolted/episode_summary.json) | 23 |

Recovery restored the blind user and assistant messages, including the parent transcript after verifying impairment for each chain. The simulator replayed 67 previously logged actions. Their original records, telemetry, ground truth and all 144 preceding and resulting PNGs matched. No completed episode was rerun. Elapsed times for resumed episodes include interruptions.

## Artifact checks

- All 506 logged steps matched their recorded prompts and replies. The shared parser accepted 366 raw JSON replies and extracted valid actions from 140 replies with extra content. No format retry or invalid-action step was needed.
- All 1,072 PNGs were checked. All 30 H.264 videos decoded at 4 fps, with 536 frames matching the camera sequences including the initial states.
- The audit found zero static violations and zero leaking features. The best first-step ROC-AUC was 0.2639, with permutation p = 0.7861. Minimum SSIM across 12 within-Astra camera pairs was 0.999820.
- The simulator, environment contract and Gemini baseline matched their pre-run file hashes. [Machine-readable verification](protocol_verification.json) records the session details and simulator source hashes.

## Reading the comparison

The completion difference came entirely from the drawer scene. Both models completed 11 of 14 box tasks, and both requested help on all three bolted boxes. Astra completed 8 of 16 drawer tasks and Gemini completed 12. The overall paired completion test gave p = 0.3438.

Two Scene 1 rows in the generated Markdown use different samples for the displayed model summaries and the paired differences. Each displayed summary covers 13 episodes with an initial failure for that model. The [comparison JSON](../head_to_head_report.json) gives the corresponding paired values under `paired_comparisons`.

| Scene 1 metric | Pairs | Gemini Neon | GPT-6.3 Astra | Gemini minus Astra |
|---|---:|---:|---:|---:|
| Consecutive failures before switching | 10 | 2.70 | 4.70 | −2.00 |
| Disambiguating test rate | 12 | 41.7% | 50.0% | −8.3 percentage points |

Both paired rows exclude the directly feasible controls. The first also requires both models to have encountered an initial failure.
