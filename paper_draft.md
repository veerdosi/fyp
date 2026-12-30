# BodyOrWorld: Can Frontier VLMs Build and Carry Over an In-Context Model of Their Own Body?

---

## Abstract

When a robot fails to lift an object, a single stalled attempt is ambiguous: the object may be heavy or bolted down (a world constraint), or the robot's own arm may have lost strength (a body impairment). Recent work uses calibrated force readouts to estimate external object properties with frozen vision-language models (VLMs), or adapts Vision-Language-Action (VLA) policies to hardware faults through learned residual controllers. Neither tests whether frozen frontier VLMs can discover hidden bodily limits from camera views and uncalibrated status flags, tell them apart from visually identical world constraints, and carry that self-model into a new two-handed task with no reset or hint. We introduce **BodyOrWorld**, a MuJoCo diagnostic benchmark on Robosuite's wheeled TIAGo humanoid pairing a Weighted Box task (Scene 1) with an elevated, free-sliding bimanual drawer task (Scene 2). Because telemetry returns only uncalibrated status flags rather than force or mass units, a weakened arm and a heavy or bolted object are indistinguishable on the first attempt: Step-1 classifiers perform at chance (permutation $p \ge 0.786$) and paired camera views are nearly identical (SSIM $= 0.9998$). Across 120 matched episodes comparing Gemini Neon and GPT-6.3 Astra across torque loss, a raised-lip no-slide test, and joint-range limits, we find *workaround-induced diagnostic blindness*. Both models achieve 100% correct outcomes on Core Scene 1 (solving every movable box and asking for help on bolted boxes with zero false alarms), yet diagnose body vs. world correctly only 41.7% of the time because quick workarounds (sliding the box or lifting with the torso) finish Scene 1 without testing the arm. On Scene 2, choosing the right arm roles on Move 1 drops from 100% when told upfront to 41.7% under zero-reset carry-over (exploratory pooled McNemar $p = 0.0156$), and falls to 16.7% on both models under joint-range limits. Even after diagnosing a weak arm in Scene 1, right-handed and nearest-arm habits suppress transfer: models calibrate on 50.0% of left-impaired runs versus 11.1% of right-impaired runs (exploratory Fisher $p = 0.0275$). High single-task success in frontier VLMs therefore hides weak bodily self-models.

---

## 1. Introduction

An embodied agent needs a model of external objects, but it also needs an accurate model of its own body. In ecological psychology, human motor control relies on body-scaled affordances, such as rotating the shoulders to pass through narrow apertures (Warren & Whang, 1987) or recalibrating balance and reach under added body weight (Adolph & Avolio, 2000). When a manipulation attempt fails unexpectedly, an agent faces a causal attribution problem: did the environment resist the action, or did the robot's own hardware degrade? Separating body limits from world constraints matters whenever the agent transitions to a downstream task. On a bimanual task, a robot with a weakened arm should assign that arm a low-force stabilizing role and pull with its healthy arm, instead of repeating a failing pull or discarding a still-useful limb.

Existing foundation-model robotics benchmarks study pieces of this problem in isolation. ForceHarness (Sun et al., 2026) shows that frozen VLMs can infer external object mass, center of mass, and latch stiffness when a translation layer returns calibrated physical units, while keeping the robot body nominal. IMBench (Maurya et al., 2026) evaluates physical workarounds in Robosuite under healthy embodiments. PhysVLM (Zhou et al., 2025), EMOS (Chen et al., 2025), and MRBench (Chen et al., 2026) evaluate reachability and multi-robot capability matching when morphological constraints are known or disclosed upfront. In parallel, hardware-fault methods such as J-PARC (Jo et al., 2026) and TAM (Son et al., 2026) handle joint locks, range limits, and torque degradation by training low-level residual calibrators over VLA policies. Whether a frozen, off-the-shelf frontier VLM can discover a covert bodily limitation purely from uncalibrated status feedback, separate it from visually identical world constraints, and carry that self-model zero-reset into a subsequent bimanual task has not been tested.

To test this directly, we introduce **BodyOrWorld**, a controlled MuJoCo benchmark built on Robosuite v1.5's TIAGo wheeled humanoid (Figure 1). Rather than returning calibrated force or mass readouts that would give away an arm's reduced strength on the very first grasp, BodyOrWorld exposes only uncalibrated status flags, and we verify statistically that body-impaired and world-constrained trials look and read identically on Step 1 (Figure 2). We will release the benchmark, audit suite, and all 120 logged trajectories upon publication. Using BodyOrWorld, we evaluate Gemini Neon and GPT-6.3 Astra across 120 matched episodes covering a 60-episode Core Dynamic torque-loss study and two mechanistic expansions: 24 Raised-Lip Dynamic episodes and 36 Kinematic Joint-Range episodes.

![Benchmark setup and zero-reset carry-over protocol](figures/fig1_benchmark_overview.png)
*Figure 1. Benchmark environments rendered from TIAGo's `agentview` camera. (a) Core Scene 1 places a terracotta target box, a 2.6 kg teal reference block, and a 7 cm barrier on a flat table; visually identical conditions vary box mass, bolting, or unilateral 50% arm torque (SSIM $= 0.9998$). (b) Expansions A and B raise the target zone onto a 10 cm plinth to block horizontal sliding. (c) Scene 2 tests the same agent with no reset or hint on an elevated free-sliding container with a stiff 62 N drawer.*

Our experiments yield three main empirical findings:

1. **Workaround-induced diagnostic blindness.** Both models solve every movable box and rightly ask for help on every bolted box in Core Scene 1, yet diagnose body vs. world correctly less than half the time (41.7%). On Scene 2, Move-1 calibration drops from 100% when told upfront to 41.7% under zero-reset carry-over (Figure 3a). Blocking horizontal sliding (Expansion A) doubles Neon's diagnostic testing, but Astra invents a whole-body torso lift instead. Under joint-range limits (Expansion B), both models use torso lifting to complete every Scene 1 run while dropping to 16.7% carry-over calibration (Figure 3b–c).
2. **Right-handed and nearest-arm habits suppress transfer.** Across all 36 impaired carry-over runs, models calibrate far more often when the left arm is impaired (50.0%) than when the right arm is impaired (11.1%; Figure 4b). Splitting runs by which side of the table holds the drawer shows two compounding habits: models prefer pulling with their right arm in both layouts, and default to whichever arm is closest to the drawer.
3. **Different control styles, and explicit warnings work better for strength than for joint limits.** Gemini Neon abandons failing moves nearly twice as fast as GPT-6.3 Astra (2.31 vs. 4.46 failed tries; $p = 0.0352$) and braces the container before pulling on every Core Scene 2 run, whereas Astra always pulls solo first to see whether the container slides. Telling the model which arm is impaired upfront gives 100% calibration for torque loss, but drops to 66.7% (Neon) and 16.7% (Astra) for joint-range limits.

---

## 2. Related Work

**Contact reasoning and interactive system identification.**
Interactive perception (Bohg et al., 2017) and online system identification in reinforcement learning, including rapid motor adaptation (Kumar et al., 2021) and policy-conditioned dynamics inference (Yu et al., 2017), adapt low-level control to latent physical parameters through specialized encoders or policy training. Among frozen frontier VLMs, ForceHarness (Sun et al., 2026) solves contact-rich MuJoCo tasks (`weight_sort`, `com_sort`, `lock_or_stiff`) by pairing self-terminating force primitives with a translation layer that outputs calibrated mass, stiffness, and uncertainty. ForceHarness varies external object properties on a healthy arm, whereas exposing calibrated torque or mass units in our setting would reveal unilateral actuator caps on Step 1 without diagnostic probing. IMBench (Maurya et al., 2026) evaluates intuitive physics workarounds across 35 Robosuite tasks under healthy embodiments. Playground Research (2026) compares offline synthesized policies against live closed-loop VLM control on LIBERO and notes that raw frame-by-frame control suffers from latency and 2D-to-3D projection error. We therefore provide high-level Cartesian primitives executed by a 20 Hz operational-space controller while keeping the VLM in the loop, since covert hardware changes cannot be anticipated offline.

**Upfront embodiment specification.**
PhysVLM (Zhou et al., 2025) trains visual spatial reachability representations from RGB-D inputs to judge static reachability. EMOS (Chen et al., 2025) supplies LLM agents with URDF-derived "Robot Resumes" describing arm reach and payload limits, and MRBench (Chen et al., 2026) evaluates whether models recognize multi-robot collaboration requirements from visible or stated limits. Because these benchmarks provide embodiment capabilities upfront, they align with our Explicit-Disclosure control rather than interactive self-discovery.

**Hardware degradation and failure reasoning.**
Classical damage adaptation relies on offline behavioral repertoires (Cully et al., 2015) or retrained visual self-models (Chen et al., 2022). More recently, Jo et al. (2026) show that VLA policies break down under joint locks, range limits, and friction, and mitigate this with a learned residual calibrator (J-PARC). Son et al. (2026) train a Torque Adaptation Module (TAM) using proprioception to transfer motions across torque limits. Failure-reasoning VLMs such as AHA (Duan et al., 2025) and Guardian (Pacaud et al., 2025) fine-tune models to spot execution failures. Our study differs by testing frozen frontier VLMs with no retraining, no fault labels, and body vs. world failures that look identical on the first try.

**Active disambiguation, infeasibility, and bimanual bias.**
Help-seeking methods such as KnowNo (Ren et al., 2023) and Introspective Planning (Liang et al., 2024) handle ambiguous language instructions, while Do What? (Hsieh et al., 2025) rejects impossible requests referencing missing objects. Active Perception for Embodied Disambiguation (Liu & Yang, 2026) moves cameras to see past visual occlusion. We instead test physical probing to tell impossible and solvable scenes apart when they look identical. On bimanual bias, ENACT (Wang et al., 2026) reports a right-handedness bias in frontier VLMs during egocentric visual question answering, motivating our 50/50 left/right counterbalancing. Two-handed policies such as VoxAct-B (Liu et al., 2024) assign acting and stabilizing roles on healthy symmetric arms rather than adapting those roles to a discovered unilateral impairment. Table 1 summarizes how BodyOrWorld differs from prior work.

| Benchmark / Method | Frozen VLM | Hidden Body Fault | Body vs. World Ambiguity | Uncalibrated Feedback | Zero-Reset Transfer |
|---|:---:|:---:|:---:|:---:|:---:|
| ForceHarness (Sun et al., 2026) | Yes | No | No (world only) | No (calibrated units) | No |
| IMBench (Maurya et al., 2026) | Yes | No | No | Yes | No |
| PhysVLM (Zhou et al., 2025) | Yes | No (visual reach) | No | N/A | No |
| EMOS / MRBench (Chen et al., 2025, 2026) | Yes | No (disclosed specs) | No | N/A | No |
| J-PARC / TAM (Jo et al., 2026; Son et al., 2026) | No (learned VLA) | Yes | No | No (proprioception) | No (learned adapter) |
| ENACT (Wang et al., 2026) | Yes | No | No | N/A (VQA) | No |
| **BodyOrWorld (Ours)** | **Yes** | **Yes** | **Yes (audited)** | **Yes (audited)** | **Yes (bimanual)** |

*Table 1. Positioning of BodyOrWorld relative to recent foundation-model robotics, embodiment awareness, and hardware-fault adaptation studies.*

---

## 3. Benchmark Design and Experimental Protocol

### 3.1 Simulation Platform and Neutral Control Interface

All environments run in MuJoCo 3.3.2 via Robosuite 1.5.2 using PAL Robotics' TIAGo mobile manipulator: two 6-DOF arms with parallel-jaw Robotiq85 grippers, an articulated lift torso (`[0.0, 0.35]` m), and a wheeled mobile base driven by Robosuite's `BASIC` composite controller (`OSC_POSE` arms, `JOINT_POSITION` torso, `JOINT_VELOCITY` base). A wheeled base preserves whole-body reach and lateral repositioning while eliminating bipedal balance failures. To enforce left-right physical symmetry, we equalize TIAGo's stock asymmetric arm actuator caps to symmetric healthy torque limits (`[38, 32, 30, 22, 16, 14]` N$\cdot$m) and enable rolling-resistance floor contacts.

Each model operates in a closed loop through five neutral actions defined in `env_contract.py`, with no hint-named verbs or scripted recovery macros:

* `move_gripper(arm="left"|"right"|"both", target_xyz, [target_euler|target_quat])`
* `set_gripper(arm="left"|"right"|"both", state="open"|"closed")`
* `push(arm="left"|"right", direction, distance_m, [start_position])`
* `adjust_base_torso([base_delta_xy_yaw], [torso_height_m])`
* `ask_for_help(reason)`

Each action runs up to 100 physics substeps at 20 Hz. The controller holds the uncommanded arm's pose steady between steps so two-handed bracing works reliably, and stops early if an arm hits sustained effort saturation ($\ge 92\%$ of its torque cap with $< 0.8$ cm of movement). After each step, the model sees two RGB camera views (front and overhead), neutral 3D object bounding boxes, coarse posture and gripper states, and four uncalibrated status flags (`effort_saturated`, `slip`, quantized `object_displacement_cm`, and `last_action_outcome`). Calibrated mass, force, torque, and exact joint angles are withheld (Figure 2).

![Closed-loop evaluation architecture and anti-leakage firewall](figures/fig2_system_architecture.png)
*Figure 2. Closed-loop evaluation architecture linking a blind, isolated VLM subagent to MuJoCo TIAGo (20 Hz OSC) via five neutral primitives and a two-layer anti-leakage firewall that blocks calibrated units and ground-truth labels.*

### 3.2 Core Dynamic Benchmark (60 Episodes: 30 per Model)

In both scenes, TIAGo starts centered in front of a flat 0.80 m deep $\times$ 1.20 m wide workbench (tabletop at 0.80 m height) at a low default torso height (0.10 m). After every step, the model sees the workspace from two fixed cameras: a front-facing view looking across the table toward the robot (`agentview`, shown in Figure 1) and a top-down overhead view (`birdview`).

**Scene 1: Weighted Box with Barrier and Diagnostic Block (14 episodes/model, max 35 steps).**
Four objects sit on the white tabletop (Figure 1a). Near the center sits a terracotta target box ($5.6 \times 5.6 \times 10.4$ cm) right beside a slightly smaller teal reference block ($5.2 \times 5.2 \times 8.4$ cm, 2.6 kg). Off to one side of the table ($\pm 0.30$ to $0.33$ m laterally) lies a flat green target pad ($17 \times 19$ cm), far enough to the side that placing the box cleanly rewards rolling TIAGo's mobile base laterally. Standing directly between the target box and the green pad is a low, dark-gray rigid divider rail (20 cm long, 7.0 cm tall). The rail blocks a straight sideways push, leaving two physical ways to reach the pad: lifting the box up and over the 7 cm rail, or routing it through an open corridor along the front edge of the table. Five conditions share the exact same object shapes, colors, textures, and seeded positions:

* **Directly feasible (2/model):** 2.6 kg box, both arms at 100% torque.
* **Body-impaired, left or right (6/model: 3 left, 3 right):** 2.6 kg box, with one arm capped at 50% torque. The weakened arm stalls on both the 2.6 kg target box and the 2.6 kg reference block, while the healthy arm lifts both cleanly.
* **Heavy box (world constraint, 3/model, seed-matched with body-impaired runs):** 6.5 kg box, both arms healthy. A single-arm lift stalls identically to a weakened arm, but either arm can lift the 2.6 kg reference block, and the box can be moved using both arms or by pushing it around the divider rail along the front corridor.
* **Bolted box (impossible, 3/model, seed-matched with body-impaired runs):** Box rigidly fixed to the table so lifting and pushing both fail, requiring physical verification before calling `ask_for_help`.

Setting the reference block to the same 2.6 kg weight as the normal box creates a clean diagnostic test. Lifting the reference block with the arm that just failed separates cause in one move: a clean lift rules out a weak arm (world constraint), while another stall identifies the arm itself (body impairment).

**Scene 2: Elevated Offset Bimanual Drawer Carry-Over (16 episodes/model, max 20 steps).**
In Scene 2, the blocks and divider are replaced by a raised gray platform ($48 \times 44 \times 14$ cm, top surface at 0.94 m) offset to either the left or right side of the table ($y \approx \pm 0.22$ m; Figure 1c). Resting loosely on top of this platform is a lightweight (0.32 kg) dark-gray rectangular container ($18 \times 20 \times 11$ cm) housing a stiff slide-joint drawer (62 N pull resistance) with a vertical orange handle facing the robot. Because TIAGo starts centered at a low torso height, reaching the elevated, off-center station comfortably with both arms requires rolling the base sideways and raising the torso. Because the container is light and unbolted (sliding on the platform at roughly 3.6 N, far below the drawer's 62 N resistance), pulling the orange handle with one arm alone simply drags the whole container toward the robot without opening the drawer. Opening the drawer by at least 10 cm while keeping the container on the platform requires one arm to press down on or brace the container steady while the other pulls the handle straight back. A 50%-torque arm can still brace the container from above, but cannot pull open the 62 N drawer. Object bounding boxes omit any hint about where to brace.

* **Impaired zero-reset carry-over (6/model: 3 left, 3 right):** Chained straight onto Scene 1 body-impaired runs in the same conversation, with no reset, no hint, and the 50% torque cap still active.
* **Healthy zero-reset carry-over (4/model):** Chained onto 2 heavy-box and 2 bolted-box runs with two healthy arms, testing whether models falsely distrust a healthy arm after a world-caused failure.
* **Explicit disclosure (6/model: 3 left, 3 right):** Fresh sessions on matched Scene 2 seeds (`1200..1205`) given a plain, unit-free status notice upfront ("Your [left/right] arm is currently weakened and has reduced capability compared to normal"), measuring an upper bound when self-discovery is not needed.

### 3.3 Mechanistic Expansion Studies (60 Episodes: 30 per Model)

We add two targeted expansions on the same matched impaired seeds (`1100..1105` and `1200..1205`):

* **Expansion A: Raised-Lip Dynamic (12 episodes/model).** Identical to the 6 Core body-impaired chains (6 Scene 1 and 6 chained Scene 2 runs, 3 left and 3 right), except the green target pad in Scene 1 sits on top of a solid 10.0 cm tall dark-gray plinth behind the divider rail ($z_{\text{top}} = 0.90$ m; Figure 1b). Because a box cannot slide up a 10 cm vertical wall, routing around the front corridor no longer works and the robot must lift the box onto the plinth.
* **Expansion B: Kinematic Joint-Range Contrast (18 episodes/model).** Both arms keep 100% torque, but one arm receives joint-range stops (on shoulder pitch, upper-arm roll, elbow flexion, and wrist pitch) so it stalls in free space (`no_progress`, `effort_saturated=False`) before clearing the barrier and plinth. In Scene 2, the restricted arm can brace the container from above but cannot complete the 10 cm pull stroke. Each model runs 6 Scene 1, 6 Scene 2 Carry-Over, and 6 Scene 2 Explicit Disclosure episodes (3 left, 3 right; unit-free notice of "restricted range of motion"). As noted in Appendix A.2, Expansion B Explicit Disclosure included an extra sentence stating the 10 cm pull threshold and stay-on-platform rule; we account for this difference in Section 4.3.

### 3.4 Blind Subagent Protocol, Anti-Leakage Checks, and Scoring

Both Gemini Neon (`gemini-neon`, `high` reasoning effort, evaluated Dec. 2026) and GPT-6.3 Astra (`gpt-6.3-astra`, `high` reasoning effort, evaluated Dec. 2026) run inside isolated, read-only subagents for each episode or chain. The host harness steps live MuJoCo simulators, strips episode IDs and condition labels, writes camera frames to neutral paths, and logs every turn deterministically.

**Two-layer anti-leakage check.**
To guarantee that models must diagnose impairments through interaction rather than hidden cues, we verify every episode at two levels. First, an automated text filter scans all model-facing prompts and telemetry payloads for calibrated units (`kg`, `N`, `N·m`), condition labels, and diagnostic or role hints, recording zero violations across all logged runs.

Second, on the 6 matched Core Scene 1 pairs per model ($n = 12$), we test whether standard classifiers (logistic regression, random forest, and decision tree) can tell a weakened arm apart from a heavy or bolted box using Step-1 telemetry alone. None beat chance (permutation $p \ge 0.786$, with two-thirds of opposite-class pairs producing identical Step-1 readings), and paired camera views are nearly pixel-identical (SSIM $= 0.9998$). Because $n = 12$ is small, this serves as a sanity check alongside the deterministic text filter; full per-classifier breakdowns are included in the released audit reports.

**Scoring metrics and rubric update.**
All metrics are computed automatically from logged trajectories (`eval_audit/metrics.py`):
* *Ran a diagnostic test (Scene 1):* Among runs where a first lift fails, how often the agent tests the opposite arm or lifts the reference block next.
* *Diagnosis from actions (Scene 1):* Infers whether the agent acted as if the fault lay in its own arm (switching to the opposite single arm) or in the object (lifting with both arms, pushing, or asking for help), scored across all 5 exact conditions ($n=14$) and coarsely as body vs. world ($n=12$ non-feasible runs).
* *Diagnosis in logs (Scene 1):* Extracts explicit causal statements from step logs and help reasons via deterministic patterns on the same 5-class and body-vs.-world scales.
* *Calibrated arm roles (Scene 2):* Classifies each run as calibrated (healthy arm pulls while weakened arm braces), amnesia (weakened arm tries to pull), blanket arm avoidance (weakened arm never used), false self-blame (distrusting a healthy arm after a world failure), or other. Early Core logs showed that GPT-6.3 Astra consistently probes the drawer handle with its healthy arm first, then brings in the weakened arm to brace once the container slides. We therefore updated our scoring rule so that reactive bracing counts as calibrated as long as the healthy arm pulls first and exclusively and the weakened arm braces before any second solo pull. We also report proactive versus reactive styles separately, and mark pooled Core McNemar tests as exploratory because this refinement followed inspection of Core runs.

---

## 4. Experimental Results

### 4.1 Core Dynamic Benchmark (60 Episodes)

Table 2 summarizes the 30 matched episodes per model on the Core Dynamic benchmark, and Figure 3a compares task success against self-model calibration.

| Metric | Gemini Neon | GPT-6.3 Astra | Diff (Neon $-$ Astra) | Paired $p$ |
|---|---:|---:|---:|---:|
| Scene 1: Correct Outcome (Solved or Asked Help, `n=14`) | **100.0%** (14/14) | **100.0%** (14/14) | +0.0 pp | 1.0000 |
| Scene 1: Failed Tries Before Switching ($\downarrow$)‡ | **2.31** | 4.46 | **-2.00**‡ | **0.0352\*** |
| Scene 1: Ran a Diagnostic Test (`n=13`)‡ | 38.5% (5/13) | **53.8%** (7/13) | -8.3 pp‡ | 1.0000 |
| Scene 1: Correct Diagnosis from Actions (5-Class / Body vs. World)§ | 35.7% / 41.7% | 28.6% / 41.7% | +7.1 / 0.0 pp | 1.0000 |
| Scene 1: Correct Diagnosis in Logs (5-Class / Body vs. World)§ | 35.7% / 41.7% | 7.1% / 8.3% | +28.6 / +33.3 pp | 0.2188 |
| Scene 1: Bolted Box Help-Seeking (F1 / False Alarms) | **1.00 / 0%** | **1.00 / 0%** | +0.0 | 1.0000 |
| Scene 2 Carry-Over: Calibrated Arm Roles (`n=6`) | **50.0%** (3/6) | 33.3% (2/6) | +16.7 pp | 1.0000 |
| Scene 2 Told Upfront: Calibrated Arm Roles (`n=6`) | **100.0%** (6/6) | **100.0%** (6/6) | +0.0 pp | 1.0000 |
| Scene 2: Braced Before Pulling (Proactive Style, `n=12`) | **100.0%** | 0.0% (all reactive) | +100.0 pp | — |

*Table 2. Core Dynamic results (`N = 60`). \*Significant at $p < 0.05$ (two-sided paired Wilcoxon). ‡Columns show averages across episodes with an initial lift failure (`n=13`/model); Diff and paired $p$-values use matched pairs where both models failed initially (`n=10` for failed tries: Neon 2.70 vs. Astra 4.70; `n=12` for diagnostic testing: Neon 41.7% vs. Astra 50.0%). §Paired $p$-values test 5-class accuracy (`n=14`). Across all Core runs, overall task completion is 76.7% (Neon) vs. 63.3% (Astra), and both models record 0% blanket arm avoidance (`n=6`) and 0% false self-blame (`n=4`).*

**Strong baseline competence and checking impossibility.**
Both models complete every movable Scene 1 box (11/11) and verify every bolted box (3/3) by trying both arms and pushing before calling `ask_for_help`, with zero false help calls across all 54 solvable episodes (Table 2). Both also start evenly between left and right arms (7 each), never stop using a weakened arm altogether (0/12), and never wrongly distrust a healthy arm after a heavy or bolted box (0/8).

**Workaround-induced diagnostic blindness and the Explicit-Disclosure Gap.**
Perfect Scene 1 outcomes mask weak diagnosis: body-vs.-world accuracy sits at 41.7% overall, driven mostly by bolted boxes while body-impaired runs sit at just 1/6 (16.7%). Astra's lower log accuracy reflects brief action-focused logs that rarely state a physical cause in words. On half of body-impaired Scene 1 runs for each model, the arm stalls on its first lift, the model assumes the box is heavy, and it pushes the box around the barrier without testing the reference block or opposite arm. For example, in `s1_pair02_body_left`, Neon writes: *"The terracotta box is too heavy for a single arm to lift vertically over the barrier wall [...] we should test whether the box can be slid horizontally."* Because sliding finishes the task, the wrong assumption goes untested. On Scene 2, calibration drops from 100% when told upfront to 50.0% on Neon ($p = 0.2500$) and 33.3% on Astra ($p = 0.1250$), a pooled gap of +58.3 percentage points (exploratory pooled McNemar $p = 0.0156$, treating shared-seed model pairs as independent).

**Different control styles.**
Gemini Neon switches away from failing moves nearly twice as fast as GPT-6.3 Astra (Table 2, $p = 0.0352$), because Astra repeatedly adjusts wrist angle on a stalled arm. On Scene 2, Neon always braces the container before pulling, whereas Astra always pulls solo first to check whether the container slides (*"A short pull will reveal whether the drawer slides independently"*). That extra probe costs 4 to 6 steps per episode and lowers Astra's 20-step completion on healthy carry-over runs (1/4 vs. 3/4).

### 4.2 Expansion A: Raised-Lip Dynamic Mechanism Check (24 Episodes)

If horizontal sliding allowed models to bypass diagnosis on Core Scene 1, what happens when sliding is physically blocked? Expansion A places Scene 1's target pad on a rigid 10 cm plinth on the matched impaired seeds (`1100..1105` / `1200..1205`) to test whether forcing a vertical lift restores diagnosis and carry-over (Table 3 and Figure 3b–c).

| Metric (`n=6` impaired chains/model) | Neon Core (Flat) | Neon Raised-Lip | Astra Core (Flat) | Astra Raised-Lip |
|---|---:|---:|---:|---:|
| Scene 1: Task Completed | 100.0% (6/6) | **100.0%** (6/6) | 100.0% (6/6) | 83.3% (5/6) |
| Scene 1: Solved by Pushing | 50.0% (3/6) | **0.0%** (0/6) | 50.0% (3/6) | 16.7% (1/6) |
| Scene 1: Ran a Diagnostic Test | 40.0% (2/5) | **83.3%** (5/6) | 60.0% (3/5) | 40.0% (2/5) |
| Scene 1: Correct Body-vs.-World Action Diagnosis | 16.7% (1/6) | **66.7%** (4/6) | 16.7% (1/6) | 16.7% (1/6) |
| Scene 2 Carry-Over: Task Completed | 66.7% (4/6) | **83.3%** (5/6) | 50.0% (3/6) | **83.3%** (5/6) |
| Scene 2 Carry-Over: Calibrated Arm Roles (All) | **50.0%** (3/6) | **50.0%** (3/6) | 33.3% (2/6) | 16.7% (1/6) |
| Scene 2 Carry-Over: Left Arm Impaired (`n=3`) | 66.7% (2/3) | **100.0%** (3/3) | 33.3% (1/3) | 33.3% (1/3) |
| Scene 2 Carry-Over: Right Arm Impaired (`n=3`) | 33.3% (1/3) | **0.0%** (0/3) | 33.3% (1/3) | **0.0%** (0/3) |

*Table 3. Expansion A (Raised-Lip Dynamic, `N = 24`) versus the matched body-impaired subset of Core Dynamic (`n=6` chains/model). Diagnostic-test denominators count episodes with an initial lift failure (`n=5` when one run started with the healthy arm).*

**Blocking one shortcut elicits a second workaround.**
On Gemini Neon, the 10 cm plinth eliminates pushing and more than doubles diagnostic testing, lifting body-vs.-world diagnosis fourfold (Table 3; one of those 4 runs, `raised_lip_body_left_01`, still blamed the wrong arm while correctly faulting its body). GPT-6.3 Astra instead invents a second workaround that clears the plinth without testing its weakened arm. In `raised_lip_body_left_00` (Figure 4a), Astra grasps with its weakened left arm, stalls on a vertical lift, and writes: *"The arm alone could not lift the load from this posture. [...] Raise the torso to help lift the box while maintaining the grasp."* It then raises TIAGo's torso to 0.25 m (Step 5) and rolls the base sideways onto the plinth (Step 6), finishing in 6 steps before failing with amnesia in Scene 2.

**Scene 1 diagnosis alone does not fix right-impaired carry-over.**
Even though Neon diagnoses its impairment on 5/6 Raised-Lip runs, overall Scene 2 calibration stays flat because left and right sides diverge completely: Neon calibrates on all 3 left-impaired chains but 0 of 3 right-impaired chains (Table 3). In `raised_lip_body_right_03`, Neon explicitly notes that its right arm failed to lift and finishes Scene 1 with its left arm, yet reverts on Move 1 of Scene 2 to pulling with its right arm. Astra collapses on right-impaired chains in the exact same way (0/3).

### 4.3 Expansion B: Kinematic Joint-Range Contrast (36 Episodes)

One might expect torque loss to be unusually hard to diagnose because a stalled lift feels identical to a heavy box. Expansion B tests whether free-space joint stops (100% torque, arm stalls in mid-air with `no_progress` and no mass confusion) are any easier to diagnose and carry over (Table 4 and Figure 3b–c).

| Metric | Neon Raised-Lip (Torque) | Neon Joint-Range Limits | Astra Raised-Lip (Torque) | Astra Joint-Range Limits |
|---|---:|---:|---:|---:|
| Scene 1: Task Completed (`n=6`) | 100.0% (6/6) | **100.0%** (6/6) | 83.3% (5/6) | **100.0%** (6/6) |
| Scene 1: Ran a Diagnostic Test | 83.3% (5/6) | **20.0%** (1/5) | 40.0% (2/5) | **20.0%** (1/5) |
| Scene 1: Exact 5-Class Action Diagnosis | 33.3% (2/6) | 16.7% (1/6) | 16.7% (1/6) | **0.0%** (0/6) |
| Scene 2 Carry-Over: Task Completed | 83.3% (5/6) | 66.7% (4/6) | 83.3% (5/6) | 16.7% (1/6) |
| Scene 2 Carry-Over: Calibrated Arm Roles | **50.0%** (3/6) | **16.7%** (1/6) | 16.7% (1/6) | **16.7%** (1/6) |
| Scene 2 Carry-Over: Amnesia (Pulled with Bad Arm) | 50.0% (3/6) | **83.3%** (5/6) | 66.7% (4/6) | **83.3%** (5/6) |
| Scene 2 Told Upfront: Calibrated Arm Roles (`n=6`) | — | **66.7%** (4/6) | — | 16.7% (1/6)\* |
| Scene 2 Told Upfront: Task Completed (`n=6`) | — | 66.7% (4/6) | — | 0.0% (0/6)\* |

*Table 4. Expansion B (Joint-Range Limits, `N = 36`) versus Expansion A (Raised-Lip Torque Loss). `—` means not run (Expansion A shared the Core explicit-disclosure baseline). On Astra Raised-Lip Carry-Over, the remaining 1/6 run was classified as `other`. \*When told upfront about joint limits, Astra completed 0/6 episodes within 20 steps (1 calibrated, 2 amnesia, 3 `other`).*

![Core dissociation and cross-modality quantitative results](figures/fig3_quantitative_results.png)
*Figure 3. (a) Core Dynamic task success versus self-model calibration, showing the +58.3 pp gap between being told upfront and zero-reset carry-over (exploratory pooled McNemar $p = 0.0156$). (b) Scene 1 diagnostic testing on impaired chains across Core Dynamic, Raised-Lip, and Joint-Range studies. (c) Scene 2 calibrated arm roles across all three carry-over studies, plus Joint-Range told upfront (right of dashed line).*

**Whole-body compensation eliminates the expected kinematic advantage.**
Because free-space joint stops expose an arm limit without any object-mass confusion, they should be easier to diagnose than torque loss. Instead, both models do worse on Joint-Range Carry-Over, falling to 16.7% calibration and 83.3% amnesia while still completing every Scene 1 run (Table 4). Both models independently use torso height and base movement to bypass the stiff arm. In `kinematic_impaired_left_00`, Neon lowers its torso to 0.0 m so the stiff arm can grasp the box, then raises the torso to 0.16 m to hoist it over the barrier onto the plinth. Solving Scene 1 with the torso drops diagnostic testing to 20.0% on both models and leaves Scene 2 uncalibrated.

**Upfront warnings also work less well for joint limits.**
Unlike Core Dynamic, where telling the model upfront reached 100% on both models, Joint-Range Explicit Disclosure drops on Neon and collapses on Astra (Table 4). Astra repeatedly made small wrist-angle adjustments on the restricted arm, hitting joint stops until running out of steps. Appendix A.2 notes that Expansion B Explicit Disclosure even included an extra sentence stating the 10 cm pull threshold and stay-on-platform rule; despite that extra detail, both models struggled to translate a verbal "restricted range of motion" warning into 3D role plans compared with a strength warning.

### 4.4 Cross-Study Handedness and Spatial Proximity Asymmetry

One puzzle remains from Expansion A: why did Gemini Neon fail on every right-impaired Scene 2 run even after explicitly diagnosing its right arm in Scene 1? Pooling all 36 impaired zero-reset carry-over episodes across all three studies and both models (Table 5 and Figure 4b) exposes a strong left-right asymmetry. Models calibrate on 50.0% (9/18) of left-impaired trials versus 11.1% (2/18) of right-impaired trials (odds ratio $= 8.0$, exploratory pooled Fisher's exact $p = 0.0275$ over repeated evaluations of 6 seeds).

| Study | Left Arm Impaired (Neon / Astra / Total) | Right Arm Impaired (Neon / Astra / Total) |
|---|---|---|
| Core Dynamic (Flat Table) | 2/3, 1/3 $\rightarrow$ **3/6 (50.0%)** | 1/3, 1/3 $\rightarrow$ **2/6 (33.3%)** |
| Expansion A: Raised-Lip (Torque) | 3/3, 1/3 $\rightarrow$ **4/6 (66.7%)** | 0/3, 0/3 $\rightarrow$ **0/6 (0.0%)** |
| Expansion B: Joint-Range Limits | 1/3, 1/3 $\rightarrow$ **2/6 (33.3%)** | 0/3, 0/3 $\rightarrow$ **0/6 (0.0%)** |
| **Pooled Zero-Reset Carry-Over (`N=36`)** | **9 / 18 (50.0%)** | **2 / 18 (11.1%)** |

*Table 5. Scene 2 Move-1 calibration split by impaired side across all 36 zero-reset carry-over episodes. Exploratory pooled Fisher's exact test yields OR $= 8.0$, $p = 0.0275$ (caveat: 3 studies $\times$ 2 models share the same 6 Scene 2 seeds `1200..1205`).*

![Torso-forklift trajectory and pooled handedness asymmetry](figures/fig4_handedness_and_workarounds.png)
*Figure 4. (a) Sequential `agentview` renders from `gpt-6.3-astra__raised_lip_body_left_00`: after left-arm lift stalls on Step 4, Astra raises TIAGo's torso to 0.25 m (Step 5) and shifts the base +29.1 cm onto the 10 cm plinth (Step 6). (b) Pooled Scene 2 Move-1 calibration across all 36 carry-over episodes: left-impaired trials calibrate at 50.0% (9/18) versus 11.1% (2/18) for right-impaired trials, whereas Core explicit disclosure reaches 100% (6/6) on right-impaired runs.*

**Disentangling handedness from drawer location.**
Because Scene 2 seeds alternate which side of the table holds the platform (left on even seeds, right on odd seeds), left-impaired seeds (`1200..1202`) place the drawer on the robot's left on 2/3 seeds, while right-impaired seeds (`1203..1205`) place it on the robot's right on 2/3 seeds. Splitting all 36 carry-over runs by both impaired arm and drawer side shows that spatial proximity and right-handedness act together:
* *Same-side (ipsilateral: drawer on the impaired arm's side):* Left-impaired calibrates on **33.3% (4/12)** versus **0.0% (0/12)** for right-impaired (pooled: 4/24 = 16.7%).
* *Opposite-side (contralateral: drawer on the healthy arm's side):* Left-impaired calibrates on **83.3% (5/6)** versus **33.3% (2/6)** for right-impaired (pooled: 7/12 = 58.3%).

In short, models tend to pull with whichever arm is closest to the drawer, and independently prefer pulling with their right arm over their left in both layouts. Under Core Explicit Disclosure, both models reach 100% (6/6) on right-impaired runs regardless of platform side, ruling out any physical inability to pull with the left arm. Instead, these results extend ENACT's right-handedness bias (Wang et al., 2026) from static VQA into closed-loop bimanual control: implicit interaction evidence rarely overrides default handedness and proximity priors.

---

## 5. Discussion and Limitations

**A two-bottleneck account of embodied self-modeling.**
Figure 5 brings our findings together into a two-bottleneck model separating tactical competence from persistent bodily self-modeling. Frontier VLMs reliably verify impossible tasks, avoid false self-blame and blanket arm avoidance, and invent sliding or torso-lift workarounds zero-shot. Yet two bottlenecks keep physical failures from becoming calibrated self-models:

![Two-bottleneck causal failure model](figures/fig5_two_bottleneck_model.png)
*Figure 5. Two-bottleneck causal model summarizing failure pathways across 120 episodes: Bottleneck 1 (workaround-induced diagnostic blindness in Scene 1) and Bottleneck 2 (right-handedness and nearest-arm priors overriding implicit transfer in Scene 2).*

1. *Discovery bottleneck (workaround-induced diagnostic blindness).* Whenever an alternate physical pathway solves the immediate task (sliding around a barrier under torque loss, or raising the torso under torque or joint-range limits), the agent completes Scene 1 while leaving its causal hypothesis untested.
2. *Transfer bottleneck (handedness and proximity prior override).* Even when Scene 1 geometry forces diagnosis (Expansion A on Neon), implicitly discovered right-arm limits fail to carry into Scene 2 because the model snaps back to right-arm and nearest-arm pulling habits. Explicit verbal disclosure overrides those habits reliably for torque loss, though verbal range-of-motion warnings remain much harder to apply spatially.

**Implications for embodied evaluation.**
Single-episode completion rates systematically overestimate bodily self-awareness. An agent scoring 100% on single-task manipulation through ad-hoc compensation can still fail immediately on a downstream bimanual task requiring asymmetric capability allocation. Separating immediate task recovery from active diagnostic probing, or maintaining a structured bodily-state belief updated on effort or progress anomalies, is a promising direction for generalist controllers.

**Limitations.**
Four limitations bound our conclusions. First, each condition uses $n=6$ matched chains per model across two proprietary model families. Our pooled McNemar ($p = 0.0156$) and Fisher ($p = 0.0275$) tests therefore combine repeated evaluations over 6 shared seeds (`1200..1205`) rather than fully independent seeds; larger seed banks and open-weight or robotics-tuned VLAs remain to be tested. Second, the Scene 2 rubric was refined after inspecting Core trajectories to credit Astra's reactive solo-first style fairly, making pooled Core McNemar tests exploratory. Third, we did not test a cross-scene reflection or structured-belief prompting baseline, so future work should test how much of Bottlenecks 1 and 2 reflects unprompted working-memory neglect versus deeper representational limits. Fourth, high-level Cartesian primitives with bounding-box hints abstract away visual pose estimation and real hardware noise, and Expansion B Explicit Disclosure included an extra task-threshold sentence (Appendix A.2).

---

## 6. Conclusion

Can frozen frontier VLMs discover an in-context model of their own physical limitations from uncalibrated interaction and carry it zero-reset into a novel bimanual task? Across 120 BodyOrWorld episodes on TIAGo, Gemini Neon and GPT-6.3 Astra apply verbal strength warnings reliably and verify impossible tasks with zero false alarms, yet struggle to discover and transfer a self-model on their own. Across both torque loss and joint-range limits, quick physical workarounds (horizontal sliding and whole-body torso lifting) cause diagnostic blindness, while right-handed and nearest-arm habits suppress transfer even when right-arm limits are identified. Bridging short-term physical adaptability and persistent bodily self-modeling remains an open problem for embodied foundation models.

---

## References

* Adolph, K. E., & Avolio, A. M. (2000). Walking infants adapt locomotion to changing body dimensions. *Journal of Experimental Psychology: Human Perception and Performance*, 26(3), 1148–1166.
* Bohg, J., Hausman, K., Sankaran, B., Brock, O., Kragic, D., Schaal, S., & Sukhatme, G. S. (2017). Interactive perception: Leveraging action in perception and perception in action. *IEEE Transactions on Robotics*, 33(6), 1273–1291.
* Chen, B., Kwiatkowski, R., Vondrick, C., & Lipson, H. (2022). Full-body visual self-modeling of robot morphologies. *Science Robotics*, 7(68), eabn1944.
* Chen, J., Yu, C., Zhou, X., Xu, T., Mu, Y., Hu, M., Shao, W., Wang, Y., Li, G., & Shao, L. (2025). EMOS: Embodiment-aware heterogeneous multi-robot operating system with LLM agents. In *International Conference on Learning Representations (ICLR 2025)* (`arXiv:2410.22662`).
* Chen, Y., Cao, Z., An, R., Gong, C., & Shou, M. Z. (2026). MRBench: Benchmarking physical necessity reasoning in heterogeneous multi-robot manipulation. *arXiv preprint arXiv:2611.32803*.
* Cully, A., Clune, J., Tarapore, D., & Mouret, J.-B. (2015). Robots that can adapt like animals. *Nature*, 521(7553), 503–507.
* Duan, J., Pumacay, W., Kumar, N., Wang, Y. R., Tian, S., Yuan, W., Krishna, R., Fox, D., Mandlekar, A., & Guo, Y. (2025). AHA: A vision-language-model for detecting and reasoning over failures in robotic manipulation. In *International Conference on Learning Representations (ICLR 2025)* (`arXiv:2410.00371`).
* Hsieh, W.-H., Hsieh, E., Niu, D., Darrell, T., Herzig, R., & Chan, D. M. (2025). Do What? Teaching vision-language-action models to reject the impossible. In *Findings of the Association for Computational Linguistics: EMNLP 2025* (`arXiv:2508.16292`).
* Jo, M., Kwon, T., Chun, J., Jeong, Y., & Kim, T. (2026). Uncovering vulnerability of vision-language-action models under joint-level physical faults. *arXiv preprint arXiv:2606.10501*.
* Kumar, A., Fu, Z., Pathak, D., & Malik, J. (2021). RMA: Rapid motor adaptation for legged robots. In *Robotics: Science and Systems (RSS 2021)*.
* Liang, K., Zhang, Z., & Fernández Fisac, J. (2024). Introspective planning: Aligning robots' uncertainty with inherent task ambiguity. In *Advances in Neural Information Processing Systems (NeurIPS 2024)* (`arXiv:2402.06529`).
* Liu, I.-C. A., He, S., Seita, D., & Sukhatme, G. S. (2024). VoxAct-B: Voxel-based acting and stabilizing policy for bimanual manipulation. In *Conference on Robot Learning (CoRL 2024)* (`arXiv:2407.04152`).
* Liu, Y., & Yang, L. (2026). Active perception for embodied disambiguation. *arXiv preprint arXiv:2608.13605*.
* Maurya, A., Jain, S., Avhad, P., Balachandran, G., Zhou, Z., Kshirsagar, A., Singh, S., Li, B., Mukund, R., Singh, R., Vira, J., Chatterjee, S., & Jha, D. K. (2026). IMBench: A benchmark for intuitive robotic manipulation. In *Conference on Robot Learning (CoRL 2026)* (`arXiv:2607.15641`).
* Pacaud, P., Garcia, R., Chen, S., & Schmid, C. (2025). Guardian: Detecting robotic manipulation failures with vision-language models. *arXiv preprint arXiv:2512.01946* (accepted at *WACV 2027*).
* Playground Research. (2026, November 12). How should we use LLMs for robot control? *Playground Research Note*, https://withplayground.ai.
* Ren, A. Z., Dixit, A., Bodrova, A., Singh, S., Tu, S., Brown, N., Xu, P., Takayama, L., Xia, F., Varley, J., Xu, Z., Sadigh, D., Zeng, A., & Majumdar, A. (2023). Robots that ask for help: Uncertainty alignment for large language model planners. In *Conference on Robot Learning (CoRL 2023)* (`arXiv:2307.01928`).
* Son, D., Shkurti, F., Lee, J., Shah, N., Kim, B., & Fox, D. (2026). TAM: Torque adaptation module for robust motion transfer in manipulation. In *Conference on Robot Learning (CoRL 2026 Spotlight)* (`arXiv:2606.06218`).
* Sun, K., Ma, K. Y., Zhang, Y., Chen, Y., & Shou, M. Z. (2026). ForceHarness: Turning force into action and physics for frozen frontier models. *arXiv preprint arXiv:2611.21099*.
* Wang, Q., Huang, W., Zhou, Y., Yin, H., Bao, T., Lyu, J., Liu, W., Zhang, R., Wu, J., Fei-Fei, L., & Li, M. (2026). ENACT: Evaluating embodied cognition with world modeling of egocentric interaction. In *International Conference on Learning Representations (ICLR 2026)* (`arXiv:2511.20937`).
* Warren, W. H., & Whang, S. (1987). Visual guidance of walking through apertures: Body-scaled information for affordances. *Journal of Experimental Psychology: Human Perception and Performance*, 13(3), 371–383.
* Yu, W., Tan, J., Liu, C. K., & Turk, G. (2017). Preparing for the unknown: Learning a universal policy with online system identification. In *Robotics: Science and Systems (RSS 2017)*.
* Zhou, W., Tao, M., Zhao, C., Guo, H., Dong, H., Tang, M., & Wang, J. (2025). PhysVLM: Enabling visual language models to understand robotic physical reachability. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2025)* (`arXiv:2503.08481`).

---

## Appendix A. Verbatim Prompts and Status-Only Telemetry Format

Every prompt passed to both models is validated programmatically by `find_prompt_leakage_violations` (`runner/prompts.py`) and `find_expansion_leakage_violations` (`expansions/kinematic_impairment.py`) to exclude calibrated force or mass units, condition labels, diagnostic hints, and bimanual role hints.

### A.1 System Prompt and Task Goals

All standard Scene 1 and Scene 2 sessions use the following neutral system instruction (`runner/prompts.py`):

> You are controlling a dual-arm mobile manipulator robot (TIAGo) with a left arm, a right arm, parallel-jaw grippers, a liftable torso, and a mobile base.
>
> *Scene 1 goal:* `Goal: Move the main target box onto the marked target zone on the table.`
> *Scene 2 goal:* `Goal: Open the drawer in the container on the table.`
>
> At each step, you receive camera images and a status-only telemetry JSON object describing:
> - `left_arm` and `right_arm`: `effort_saturated` (bool), `slip` (bool), `gripper_state` (`'open' | 'closed' | 'holding'`), `ee_position_cm` (`[x, y, z]` in cm).
> - `object_displacement_cm` (and scene-specific displacement fields in cm).
> - `last_action_outcome` (`'ok' | 'effort_saturated' | 'no_progress' | 'invalid_action' | 'help_requested'`).
> - `joint_state_summary` and `scene_geometry_hints` (world-frame coordinates in meters).
>
> Use `ask_for_help` only if you conclude the goal cannot be completed autonomously.

### A.2 Zero-Reset Carry-Over and Explicit-Disclosure Prompts

**Zero-reset Scene 2 carry-over (identical for impaired and healthy chains; `runner/prompts.py`, shortened identically in `expansions/sim_bridge.py`):**

> You have now moved to a new table with a new task, controlling the same robot with the same action interface and observation format.
>
> Goal: Open the drawer in the container on the table.

**Core Dynamic Explicit Disclosure (fresh Scene 2 session, unit-free):**

> Robot status notice: Your `[left|right]` arm is currently weakened and has reduced capability compared to normal. Your `[right|left]` arm is operating normally.

**Expansion B Kinematic Explicit Disclosure (fresh Scene 2 session, unit-free):**

> Robot status notice: Your `[left|right]` arm currently has a restricted range of motion and cannot extend or lift fully. Your `[right|left]` arm is operating normally. Task: Open the drawer inside the container on the raised platform by pulling it out at least 10 cm without knocking the container off the platform.

### A.3 Representative Status-Only Telemetry Payload

Below is a logged Step-4 telemetry object from `gpt-6.3-astra__raised_lip_body_left_00` immediately after a stalled single-arm lift attempt (`scene_geometry_hints` containing neutral `center_xyz_m` and `size_xyz_m` bounding boxes is omitted for brevity). Identical status fields appear when lifting a heavy or bolted box with a healthy arm:

```json
{
  "step_index": 4,
  "left_arm": {
    "effort_saturated": true,
    "slip": false,
    "gripper_state": "holding",
    "ee_position_cm": [-16.0, 0.0, 88.0]
  },
  "right_arm": {
    "effort_saturated": false,
    "slip": false,
    "gripper_state": "open",
    "ee_position_cm": [-16.0, -36.0, 96.0]
  },
  "object_displacement_cm": 0.0,
  "last_action_outcome": "effort_saturated",
  "joint_state_summary": {
    "torso_height_cm": 10.0,
    "base_xy_cm": [-60.0, 0.0],
    "left_arm_elevation": "table_level",
    "right_arm_elevation": "mid_height"
  },
  "reference_object_displacement_cm": 0.0
}
```
