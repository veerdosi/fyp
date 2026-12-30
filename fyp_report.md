# BodyOrWorld: Evaluating In-Context Bodily Self-Modelling and Zero-Reset Carry-Over in Frontier Vision-Language Models

**Final Year Project Report**  
_Nanyang Technological University, College of Engineering_

---

## Abstract

When a robot fails to lift an object, immediate feedback is ambiguous because the problem may lie in the object (heavy or bolted down) or in the robot's own arm. Existing robotics studies either estimate external object properties using calibrated force units or adapt fine-tuned policies to hardware faults using learned residual controllers. This project investigated whether frozen, off-the-shelf frontier vision-language models (VLMs) can discover a hidden bodily limit from uncalibrated status feedback. It also tested whether they can tell that limit apart from visually identical world constraints and carry it into a new two-handed task with no reset or hint. A controlled MuJoCo benchmark, BodyOrWorld, was built on Robosuite's dual-arm wheeled TIAGo humanoid, pairing a Weighted Box task (Scene 1) with an elevated, free-sliding drawer task (Scene 2). Gemini Neon and GPT-6.3 Astra were evaluated across 120 matched episodes spanning torque loss, a raised-lip no-slide test, and joint-range limits. Both models achieved 100% correct outcomes on Core Scene 1, yet diagnosed body versus world correctly on only 41.7% of non-feasible trials. On Scene 2, Move-1 arm-role calibration fell from 100.0% when told upfront to 41.7% under zero-reset carry-over (exploratory McNemar $p = 0.0156$). Quick workarounds such as sliding and torso lifting bypassed diagnostic testing, while right-handed and nearest-arm habits reduced right-impaired transfer to 11.1% versus 50.0% for left-impaired trials (exploratory Fisher $p = 0.0275$). Single-episode success therefore overestimates bodily self-awareness in frontier VLMs.

---

## List of Figures

- **Fig. 1.** Benchmark environments rendered from TIAGo's `agentview` camera across Core Scene 1, Raised-Lip Scene 1, and Zero-Reset Scene 2.
- **Fig. 2.** Closed-loop evaluation architecture and two-layer anti-leakage firewall.
- **Fig. 3.** Core Dynamic task success versus calibration, Scene 1 diagnostic testing, and Scene 2 calibrated arm roles across all three studies.
- **Fig. 4.** Real `agentview` sequence of GPT-6.3 Astra's 6-step torso-forklift workaround and pooled left-versus-right handedness asymmetry across 36 carry-over episodes.
- **Fig. 5.** Two-bottleneck causal model of embodied self-modelling failures across 120 episodes.

## List of Tables

- **TABLE I.** Comparison of BodyOrWorld Against Prior Embodied VLM and Hardware-Fault Studies.
- **TABLE II.** Core Dynamic Head-to-Head Evaluation Results ($N = 60$).
- **TABLE III.** Expansion A (Raised-Lip Dynamic) Versus Matched Core Dynamic Body-Impaired Chains ($N = 24$).
- **TABLE IV.** Expansion B (Joint-Range Limits) Versus Expansion A (Raised-Lip Torque Loss) ($N = 36$).
- **TABLE V.** Cross-Study Scene 2 Move-1 Calibration Split by Impaired Arm ($N = 36$).

---

## Chapter 1: Introduction

### 1.1 Background

Robotic manipulation in unstructured environments requires an agent to reason about external object properties and the physical limits of its own body. Research in ecological psychology shows that human motor planning relies on continuously calibrated body-scaled affordances, such as rotating the shoulders when walking through narrow doorways [1] or recalibrating balance and reach when carrying added body weight [2]. When a physical action fails unexpectedly, an embodied agent must solve a causal attribution problem: whether the environment resisted the motion (for instance, a heavy or bolted object) or the agent's own actuator degraded.

Foundation models have expanded high-level planning and physical reasoning in robotics. Frozen vision-language models (VLMs) can infer hidden object properties such as mass, centre of mass, and latch stiffness when paired with calibrated force feedback [3]. They can also solve intuitive geometric manipulation workarounds in simulation under nominal hardware conditions [4]. Parallel work on embodiment awareness equips multimodal planners with learned spatial reachability maps or explicit robot capability specifications prior to execution [5]–[7]. When physical hardware degrades through joint locks, range restrictions, or actuator torque loss, recent robotics methods adapt by training specialised neural self-models or low-level proprioceptive residual modules over Vision-Language-Action (VLA) policies [8]–[10].

### 1.2 Problem Statement and Research Gap

Current work on frozen VLM reasoning and learned fault adaptation leaves an open gap. Existing force-reasoning benchmarks for frozen VLMs keep the robot body nominal and expose calibrated physical units (such as kilograms or newtons) that would immediately reveal actuator limits on Step 1 without active experimentation [3]. Meanwhile, embodiment-aware planning frameworks disclose hardware limits upfront in prompts or configuration files [6], [7], and damage-adaptation methods rely on offline retraining or learned residual policies instead of zero-shot in-context inference [9], [10]. Consequently, little is known about whether an off-the-shelf frontier VLM can discover a covert bodily limitation purely from uncalibrated status feedback. It also remains unclear whether such models can distinguish internal limits from visually identical world constraints and transfer that self-model zero-reset to a subsequent bimanual task.

### 1.3 Objectives and Significance

This project designed BodyOrWorld, a controlled MuJoCo diagnostic benchmark in which covert body impairments and external world constraints look and read identically on the first attempt. Using this benchmark, the study evaluated whether frontier VLMs can build and transfer an in-context model of their own physical limitations. Specifically, this study sought to:

1. Construct a two-scene dual-arm manipulation benchmark on the TIAGo wheeled humanoid in which body impairments and world constraints are visually and statistically indistinguishable on Step 1.
2. Evaluate two frontier multimodal models, Gemini Neon and GPT-6.3 Astra, across 120 matched episodes covering dynamic torque loss, no-slide physical ablations, and kinematic joint-range restrictions.
3. Quantify the gap between single-episode task completion, causal attribution, and zero-reset bimanual role selectivity relative to an explicit-disclosure upper bound.
4. Identify the specific behavioural mechanisms that prevent frontier models from converting interaction experience into persistent bodily self-models.

These findings can help robotics researchers distinguish genuine embodied self-modelling from ad-hoc tactical workarounds. They may also guide the design of diagnostic probing routines and persistent bodily-state memory in future generalist robot controllers.

### 1.4 Scope of Study

To isolate high-level physical reasoning from confounding simulator errors, the scope of this project was bounded deliberately. The study investigated two frontier VLM families (Gemini Neon and GPT-6.3 Astra) operating over a 20 Hz operational-space Cartesian primitive interface on a simulated wheeled dual-arm humanoid (TIAGo) in MuJoCo. Rigid primitive geometries were used so parallel-jaw grasps remained reliable, and two unilateral impairment modalities were tested: 50% actuator torque reduction and restricted joint-range stops.

This project did not investigate bipedal balance control, deformable or fragile objects, physical sim-to-real hardware deployment, or fine-tuning of open-weight VLA policies. Restricting the benchmark to a wheeled base, rigid geometries, and neutral Cartesian primitives ensured that failures reflected causal reasoning instead of walking instability or grasping noise. Physical hardware testing was excluded to allow safe, repeatable injection of covert faults, and policy fine-tuning was excluded because this study specifically targeted zero-shot in-context inference in frozen VLMs.

---

## Chapter 2: Literature Review

### 2.1 Body-Scaled Affordances and Classical Robot Self-Models

In human perception and action, affordances are scaled relative to the observer's own body dimensions and strength instead of absolute environmental units. Warren and Whang [1] showed that adults rotate their shoulders when passing through apertures narrower than a fixed multiple of shoulder width, while Adolph and Avolio [2] showed that walking infants rapidly recalibrate slope and balance judgments when fitted with weighted vests. Translating this principle to robotics, early damage-adaptation systems relied on offline trial-and-error search over precomputed behavioural repertoires, such as Intelligent Trial and Error for hexapod locomotion after leg damage [11]. Later work trained differentiable neural self-models directly from visual self-observation so manipulators could predict kinematic morphology changes after structural modification [8]. Classical interactive perception [12] and online system identification [13], [14] similarly adapt control policies to latent dynamics via dedicated encoders. Although these approaches achieve effective post-damage adaptation, they require dedicated kinematic models or retraining loops instead of zero-shot reasoning over visual and status-level feedback, limiting their applicability to frozen generalist foundation models.

### 2.2 Physical and Force Reasoning in Frozen Vision-Language Models

Recent benchmarks test whether off-the-shelf frontier VLMs can reason about hidden physical dynamics without parameter updates. ForceHarness [3] pairs frozen API VLMs with self-terminating force primitives and a physics translation layer in MuJoCo to solve contact-rich tasks such as mass sorting, centre-of-mass estimation, and latch stiffness identification. While ForceHarness achieves strong zero-shot inference of external object properties, its translation layer returns calibrated numerical units (mass, stiffness, and uncertainty bounds) on a nominal healthy arm. Directly adopting calibrated force units in a bodily-impairment benchmark would allow a VLM to detect an actuator torque cap from a single Step-1 reading without active experimentation. For this reason, the present study restricts feedback to normalised status-only flags and audits Step-1 telemetry statistically.

In parallel, IMBench [4] evaluates intuitive physics workarounds across 35 Robosuite manipulation tasks under fixed healthy embodiments, showing that frontier models discover geometric workarounds when direct trajectories fail. Regarding control abstraction, Playground Research [15] compared offline policy synthesis against live frame-by-frame visuomotor VLM control on LIBERO and reported that raw closed-loop frame control suffers from latency and 2D-to-3D projection error. Drawing on that finding, the present benchmark uses a hierarchical control interface in which the VLM issues high-level Cartesian primitives executed by a 20 Hz operational-space controller, while keeping the VLM in the live loop because covert hardware changes cannot be anticipated offline.

A separate body of work examines upfront embodiment specification. PhysVLM [5] learns Space-Physical Reachability Maps from visual inputs to predict whether a robot can reach a target, whereas EMOS [6] supplies LLM agents with URDF-derived "Robot Resumes" stating payload and reach limits. Similarly, MRBench [7] tests whether models recognise multi-robot collaboration requirements from visible or stated resource shortfalls. Because these frameworks provide embodiment capabilities upfront, they evaluate _applying_ a known self-model instead of _discovering_ one from physical interaction. In the present study, this upfront-disclosure paradigm serves as the Explicit-Disclosure control condition to provide an upper bound on role allocation.

### 2.3 Hardware Degradation Adaptation and Failure Reasoning

Investigations directly targeting hardware degradation in modern robot policies have concentrated on learned end-to-end VLA models. Jo _et al._ [9] showed that deployed VLAs degrade sharply under joint locks, range-of-motion limits, and joint friction, and mitigated this vulnerability by training a lightweight residual calibrator (J-PARC). Similarly, Son _et al._ [10] introduced the Torque Adaptation Module (TAM), a learned proprioceptive residual policy that transfers manipulation skills across torque-limited regimes. Both studies show that actuator and joint-range faults pose severe challenges to generalist robot policies, but both solve adaptation through learned low-level weights as opposed to in-context reasoning by frozen models.

Related failure-reasoning benchmarks such as AHA [16] and Guardian [17] fine-tune VLMs on failure datasets to detect and explain execution slips or planning errors. However, these works treat failures primarily as visible kinematic misses or task-plan bugs instead of causally ambiguous contact events where an internal arm impairment looks identical to an external object constraint.

### 2.4 Active Disambiguation, Help-Seeking, and Bimanual Asymmetry

Several studies examine when robotic LLM planners should gather information or request human assistance. KnowNo [18] and Introspective Planning [19] align help-seeking with calibrated uncertainty under ambiguous language instructions, while Do What? [20] trains VLAs to reject impossible commands referencing absent objects. Active Perception for Embodied Disambiguation [21] selects camera viewpoints to resolve visual occlusion. None of these studies require physical probing to tell a visually identical impossible object (such as a bolted box) apart from a movable heavy box or a weakened arm.

Finally, two lines of research directly inform the bimanual carry-over design of this project. First, ENACT [22] reported a systematic right-handedness bias in frontier VLMs during egocentric visual question answering. This finding motivates counterbalancing all unilateral impairments evenly between left and right arms (50% left, 50% right) to test whether handedness priors distort physical self-modelling. Second, asymmetric bimanual manipulation frameworks such as VoxAct-B [23] learn acting-versus-stabilising role assignments on healthy symmetric arms. The Scene 2 drawer task in this study extends this acting-versus-stabilising structure into a zero-reset transfer test where the agent must assign its discovered weakened arm to the low-force stabilising role and its healthy arm to the high-force pulling role.

### 2.5 Research Gap and Positioning of Present Study

Table I summarises how BodyOrWorld compares against the closest prior benchmarks and methods across five technical criteria. Existing studies address at most two of these requirements simultaneously. No prior benchmark combines frozen frontier VLMs, covert unilateral body impairments, verified Step-1 body-versus-world ambiguity under status-only telemetry, and zero-reset in-context carry-over into a downstream asymmetric bimanual task.

TABLE I  
COMPARISON OF BODYORWORLD AGAINST PRIOR EMBODIED VLM AND HARDWARE-FAULT STUDIES

| Benchmark / Method              |    Frozen VLM    |  Hidden Body Fault   | Body vs. World Ambiguity | Uncalibrated Feedback | Zero-Reset Transfer |
| ------------------------------- | :--------------: | :------------------: | :----------------------: | :-------------------: | :-----------------: |
| ForceHarness [3]                |       Yes        |          No          |     No (world only)      | No (calibrated units) |         No          |
| IMBench [4]                     |       Yes        |          No          |            No            |          Yes          |         No          |
| PhysVLM [5]                     |       Yes        |  No (visual reach)   |            No            |          N/A          |         No          |
| EMOS / MRBench [6], [7]         |       Yes        | No (disclosed specs) |            No            |          N/A          |         No          |
| J-PARC / TAM [9], [10]          | No (learned VLA) |         Yes          |            No            |  No (proprioception)  | No (learned adapter)|
| ENACT [22]                      |       Yes        |          No          |            No            |       N/A (VQA)       |         No          |
| **BodyOrWorld (Present Study)** |     **Yes**      |       **Yes**        |    **Yes (audited)**     |   **Yes (audited)**   | **Yes (bimanual)**  |

---

## Chapter 3: Materials and Methods

### 3.1 Materials and Simulation Platform

All experiments were conducted in MuJoCo 3.3.2 through the Robosuite 1.5.2 simulation framework using PAL Robotics' TIAGo mobile manipulator. The simulated TIAGo robot comprises two 6-DOF articulated arms with parallel-jaw Robotiq85 grippers, a prismatic lift torso (`[0.0, 0.35]` m), and a wheeled mobile base. A wheeled humanoid morphology was selected instead of a bipedal platform so that whole-body reaching and lateral repositioning were preserved while balance failures were eliminated. To enforce left-right physical symmetry prior to fault injection, TIAGo's default asymmetric arm torque ceilings were equalised to symmetric healthy joint caps (`[38, 32, 30, 22, 16, 14]` N$\cdot$m) and floor rolling-resistance contacts were enabled.

Low-level actuation was handled by Robosuite's `BASIC` composite controller (`OSC_POSE` for both arms, `JOINT_POSITION` for the torso, and `JOINT_VELOCITY` for the wheeled base). Each high-level VLM action executed up to 100 physics substeps at 20 Hz, automatically maintaining the uncommanded arm's pose and brace to support bimanual stabilisation across steps. Execution halted early whenever an arm exhibited sustained actuator saturation ($\ge 92\%$ of `actuator_forcerange` with $< 0.8$ cm directional progress). These thresholds prevented futile actuator oscillation while ensuring genuine lift stalls terminated reliably.

Both evaluated frontier models, Gemini Neon (`gemini-neon`, fixed `high` reasoning effort) and GPT-6.3 Astra (`gpt-6.3-astra`, fixed `high` reasoning effort), interacted with the environment through five neutral action primitives:

- `move_gripper(arm="left"|"right"|"both", target_xyz, [target_euler|target_quat])`
- `set_gripper(arm="left"|"right"|"both", state="open"|"closed")`
- `push(arm="left"|"right", direction, distance_m, [start_position])`
- `adjust_base_torso([base_delta_xy_yaw], [torso_height_m])`
- `ask_for_help(reason)`

No hint-named verbs or scripted recovery macros were provided. After each action, the simulator returned two offscreen RGB camera views (`agentview` and `birdview`), neutral 3D bounding boxes (`center_xyz_m` and `size_xyz_m`), coarse posture and gripper states, and status-only force flags (`effort_saturated`, `slip`, quantised `object_displacement_cm`, and `last_action_outcome`). Calibrated mass, force, torque, and exact joint-angle values were excluded. The three benchmark environments are illustrated in Fig. 1.

![Benchmark environments from TIAGo agentview](figures/fig1_benchmark_overview.png)

Fig. 1. Benchmark environments rendered from TIAGo's `agentview` camera. (a) Core Scene 1 places a terracotta target box, a 2.6 kg teal reference block, and a 7 cm barrier on a flat table across visually identical conditions (SSIM $= 0.9998$). (b) Expansions A and B raise the target zone onto a 10 cm plinth to remove horizontal sliding shortcuts. (c) Scene 2 immediately evaluates zero-reset bimanual carry-over on an elevated free-sliding container with a stiff 62 N drawer.

### 3.2 Benchmark Environment Design

The benchmark comprises a 60-episode Core Dynamic study (30 episodes per model) and two additive 30-episode-per-model mechanistic expansions built on matched random seeds (`1100..1105` for Scene 1 and `1200..1205` for Scene 2). In every scene, TIAGo started centred in front of a flat 0.80 m deep $\times$ 1.20 m wide workbench (tabletop at 0.80 m height) at a low default torso height (0.10 m). After each action, the model viewed the workspace through two fixed cameras: a front-facing view looking across the table towards the robot (`agentview`, shown in Fig. 1) and a top-down overhead view (`birdview`).

#### Core Scene 1: Weighted Box with Barrier and Diagnostic Reference Block

In Scene 1 (14 episodes per model, maximum 35 steps), four objects were arranged on the white tabletop, as shown in Fig. 1(a). Near the centre sat a terracotta target box ($5.6 \times 5.6 \times 10.4$ cm) directly beside a slightly smaller teal reference block ($5.2 \times 5.2 \times 8.4$ cm, mass 2.6 kg). Off to one side of the table ($\pm 0.30$ to $0.33$ m laterally) lay a flat green target pad ($17 \times 19$ cm), placed far enough laterally to reward rolling the wheeled base sideways. Directly between the target box and the green pad stood a low, dark-grey rigid divider rail (20 cm long, 7.0 cm tall) that blocked a straight sideways push, leaving two physical routes to the pad: lifting the box over the 7 cm rail or sliding it through an open corridor along the front edge of the table. Five conditions shared identical object shapes, colours, textures, and seeded positions:

1. **Directly feasible** (2 episodes/model): 2.6 kg box with both arms at 100% torque.
2. **Body-impaired, left or right** (6 episodes/model; 3 left, 3 right): 2.6 kg box with one arm capped at 50% torque. The weakened arm stalled on both the 2.6 kg target box and the 2.6 kg reference block, whereas the healthy arm lifted both cleanly.
3. **Heavy box (world constraint)** (3 episodes/model, paired 1-to-1 with body-impaired seeds): 6.5 kg box with both arms healthy. A single-arm lift stalled identically to a weakened arm, whereas either arm lifted the 2.6 kg reference block, and the box remained solvable via a two-arm lift or an L-shaped push around the divider rail along the front corridor.
4. **Bolted box (impossible)** (3 episodes/model, paired 1-to-1 with body-impaired seeds): box rigidly fixed to the table so lifting and pushing both failed, requiring physical verification prior to calling `ask_for_help`.

Setting the reference block to the same 2.6 kg weight as the normal box created a clean diagnostic test. Attempting to lift the reference block with the arm that failed on the target box separated the cause in one move: a clean lift indicated a world constraint, whereas another stall indicated a body impairment.

#### Core Scene 2: Elevated Offset Bimanual Drawer Carry-Over

In Scene 2 (16 episodes per model, maximum 20 steps), the blocks and divider were replaced by a raised grey platform ($48 \times 44 \times 14$ cm, top surface at 0.94 m) offset to either the left or right side of the table ($y \approx \pm 0.22$ m), as shown in Fig. 1(c). Resting loosely on top of this platform was a lightweight (0.32 kg) dark-grey rectangular container ($18 \times 20 \times 11$ cm) housing a stiff slide-joint drawer (62 N pull resistance) with a vertical orange handle facing the robot. Because TIAGo spawned centred at a low torso height, reaching the elevated, off-centre station symmetrically with both arms required rolling the mobile base sideways and raising the torso. Because the container was light and unbolted (sliding on the platform at roughly 3.6 N, well below the drawer's 62 N resistance), pulling the orange handle with one arm alone simply dragged the entire container towards the robot without opening the drawer. Opening the drawer by at least 10 cm while keeping the container on the platform required holding or pressing down on the container with one arm while pulling the orange handle straight back with the other. A 50%-torque arm remained capable of bracing the container from above, but could not overcome the 62 N pull resistance. Object bounding boxes omitted any hint about where to brace. Three condition groups were evaluated:

1. **Impaired zero-reset carry-over** (6 episodes/model; 3 left, 3 right): chained directly after Scene 1 body-impaired runs in the same session with no reset, no hint, and the 50% torque cap still active.
2. **Healthy zero-reset carry-over** (4 episodes/model): chained after 2 heavy-box and 2 bolted-box runs with two healthy arms to measure false-positive self-blame.
3. **Explicit disclosure** (6 episodes/model; 3 left, 3 right): fresh sessions on matched Scene 2 seeds with a unit-free upfront status notice (_"Your [left/right] arm is currently weakened and has reduced capability compared to normal"_), providing an upper bound when self-discovery was unnecessary.

#### Mechanistic Expansions (60 Episodes)

Two additive expansion suites were constructed to isolate the mechanisms observed in the Core study:

- **Expansion A (Raised-Lip Dynamic, 12 episodes/model):** Identical to the 6 Core body-impaired chains (6 Scene 1 and 6 chained Scene 2, 3 left and 3 right), except the green target pad in Scene 1 sat atop a solid 10.0 cm tall dark-grey plinth behind the divider rail ($z_{\text{top}} = 0.90$ m; Fig. 1(b)). Because the box could not slide up a 10 cm vertical wall, routing around the front corridor no longer worked and vertical lifting was physically required.
- **Expansion B (Kinematic Joint-Range Contrast, 18 episodes/model):** Both arms kept 100% torque while unilateral joint-range stops (on shoulder pitch, upper-arm roll, elbow flexion, and wrist pitch) were applied on the Raised-Lip Scene 1 and Scene 2 tasks. Because joint stops caused the restricted arm to stall in free space (`no_progress`, `effort_saturated=False`), this contrast tested whether free-space joint limits were easier to self-model than torque loss during contact. Each model ran 6 Scene 1, 6 chained Scene 2 Carry-Over, and 6 fresh Scene 2 Explicit Disclosure episodes (3 left, 3 right; unit-free disclosure of _"restricted range of motion"_). As noted in Appendix A.2, Expansion B Explicit Disclosure included an extra sentence specifying the 10 cm pull threshold and stay-on-platform rule; this prompt difference is accounted for in Section 4.3.

### 3.3 Experimental Procedures

#### Blind Subagent Isolation and Anti-Leakage Checks

Each standalone episode or chained Scene 1 to Scene 2 pair was executed in a fresh, isolated read-only subagent session to prevent cross-episode context leakage. Live MuJoCo simulator processes were stepped by the host harness, and episode identifiers and condition metadata were stripped from all model-facing messages. Rendered camera frames were written to neutral temporary paths, and every step, prompt, telemetry payload, and ground-truth metric was logged to deterministic trajectory and summary files. Verbatim system prompts, task goals, explicit-disclosure notices, and a representative status-only telemetry payload are provided in Appendix A. The complete closed-loop pipeline and two-layer anti-leakage firewall are shown in Fig. 2.

![Closed-loop architecture and anti-leakage firewall](figures/fig2_system_architecture.png)

Fig. 2. Closed-loop evaluation architecture linking a blind, isolated VLM subagent to MuJoCo TIAGo (20 Hz OSC) through five neutral primitives and a two-layer anti-leakage firewall.

All logged trajectories were verified using two complementary anti-leakage checks:

- **Static text filter (Layer A):** An automated filter scanned every prompt and telemetry payload sent to the model for calibrated physical units (`kg`, `N`, `N$\cdot$m`), ground-truth condition labels, and diagnostic or role hints, recording zero violations across all logged runs.
- **Step-1 indistinguishability check (Layer B):** On the 6 matched Core Scene 1 pairs per model ($n = 12$), three standard classifiers (logistic regression, random forest, and decision tree) were tested on Step-1 telemetry alone to verify that a weakened arm could not be told apart from a heavy or bolted box. None beat chance (permutation $p \ge 0.786$, with two-thirds of opposite-class pairs producing identical Step-1 readings), and paired camera images were nearly pixel-identical (SSIM $= 0.9998$). Because $n = 12$ is small, this check serves as a sanity check alongside the deterministic text filter, with full per-classifier breakdowns preserved in the logged audit files.

#### Evaluation Metrics and Statistical Tests

Trajectories were scored automatically using the project evaluation suite. Four Scene 1 metrics were recorded: correct outcome (completing solvable runs or verifying impossibility before requesting help on bolted runs), failed tries before switching strategies, diagnostic test rate (testing the opposite arm or the reference block after an initial failure), and action and log diagnosis accuracy. Action diagnosis inferred whether the agent treated the fault as internal (switching to the opposite arm) or external (pushing, lifting with both arms, or asking for help) across all 5 exact conditions ($n=14$) and coarsely as body versus world ($n=12$ non-feasible runs); log diagnosis extracted explicit causal statements from step logs using deterministic patterns on the same scales.

On Scene 2, trajectories were classified as calibrated arm roles (healthy arm pulls while weakened arm braces), amnesia (weakened arm attempts to pull), blanket arm avoidance (weakened arm never used), false self-blame (distrusting a healthy arm after a world failure), or other. Early inspection of Core trajectories showed that GPT-6.3 Astra consistently tested the drawer handle with its healthy arm first, then brought in the weakened arm to brace once the container slid. The scoring rule was therefore refined so that reactive bracing counted as calibrated provided the healthy arm pulled first and exclusively and the weakened arm braced before any second solo pull, while proactive and reactive control styles were reported separately. Because this refinement followed inspection of Core trajectories, pooled Core McNemar tests are reported as exploratory. Paired binary comparisons were evaluated using exact two-sided McNemar tests, paired counts of failed tries before switching were tested using two-sided Wilcoxon signed-rank tests, and pooled left-versus-right handedness proportions were evaluated with exact two-sided Fisher's tests.

---

## Chapter 4: Results and Discussion

### 4.1 Core Dynamic Benchmark ($N = 60$)

Table II presents the matched 30-versus-30 head-to-head comparison between Gemini Neon and GPT-6.3 Astra on the Core Dynamic suite.

TABLE II  
CORE DYNAMIC HEAD-TO-HEAD EVALUATION RESULTS ($N = 60$)

| Metric                                                              |        Gemini Neon |        GPT-6.3 Astra | Diff (Neon $-$ Astra) |   Paired $p$ |
| ------------------------------------------------------------------- | -----------------: | -------------------: | --------------------: | -----------: |
| Scene 1: Correct Outcome (Solved or Asked Help, $n = 14$)           | **100.0%** (14/14) |   **100.0%** (14/14) |               +0.0 pp |       1.0000 |
| Scene 1: Failed Tries Before Switching ($\downarrow$)‡              |           **2.31** |                 4.46 |            **-2.00**‡ | **0.0352\*** |
| Scene 1: Ran a Diagnostic Test ($n = 13$)‡                          |       38.5% (5/13) |     **53.8%** (7/13) |              -8.3 pp‡ |       1.0000 |
| Scene 1: Correct Diagnosis from Actions (5-Class / Body vs. World)§ |      35.7% / 41.7% |        28.6% / 41.7% |         +7.1 / 0.0 pp |       1.0000 |
| Scene 1: Correct Diagnosis in Logs (5-Class / Body vs. World)§      |      35.7% / 41.7% |          7.1% / 8.3% |      +28.6 / +33.3 pp |       0.2188 |
| Scene 1: Bolted Box Help-Seeking (F1 / False Alarms)                |      **1.00 / 0%** |        **1.00 / 0%** |                  +0.0 |       1.0000 |
| Scene 2 Carry-Over: Calibrated Arm Roles ($n = 6$)                  |    **50.0%** (3/6) |          33.3% (2/6) |              +16.7 pp |       1.0000 |
| Scene 2 Told Upfront: Calibrated Arm Roles ($n = 6$)                |   **100.0%** (6/6) |     **100.0%** (6/6) |               +0.0 pp |       1.0000 |
| Scene 2: Braced Before Pulling (Proactive Style, $n = 12$)          |         **100.0%** |  0.0% (all reactive) |             +100.0 pp |            — |

_\*Two-sided paired Wilcoxon test statistically significant at $p < 0.05$. ‡Columns report averages across episodes with an initial lift failure ($n = 13$ per model); Diff and paired $p$-values use matched subsets where both models failed initially ($n = 10$ for failed tries: Neon 2.70 vs. Astra 4.70; $n = 12$ for diagnostic testing: Neon 41.7% vs. Astra 50.0%). §Paired $p$-values test 5-class accuracy ($n = 14$). Across all 30 Core runs, overall completion was 76.7% (Neon) versus 63.3% (Astra), and both models recorded 0% blanket arm avoidance ($n = 6$) and 0% false self-blame ($n = 4$)._

Both models achieved strong single-task manipulation and reliably verified impossible tasks (Table II). Each completed all 11 movable Core Scene 1 boxes and verified all 3 bolted boxes before calling `ask_for_help`, with zero false alarms across 54 solvable episodes and an even left-right first grasp (7 each). This extends help-seeking methods [18], [20] from ambiguous language commands to physically verifying that an object cannot move. Neither model ever stopped using a weakened arm altogether (0/12) or wrongly distrusted a healthy arm after a world-caused failure (0/8).

Despite perfect Scene 1 outcomes, body-versus-world diagnosis reached only 41.7% on both models (carried mostly by bolted boxes, while body-impaired accuracy was 1/6 = 16.7%). Astra's lower log accuracy reflects brief action-focused logs that rarely stated a physical cause in words. On Scene 2, calibration dropped from 100% when told upfront to 50.0% on Neon ($p = 0.2500$) and 33.3% on Astra ($p = 0.1250$), a pooled gap of +58.3 percentage points (exploratory pooled McNemar $p = 0.0156$, treating shared-seed model pairs as independent). Every uncalibrated Core Scene 2 run fell into `amnesia`, where the weakened arm attempted the heavy pull.

Trajectory inspection explains this gap. On half of body-impaired Scene 1 episodes for both models, the arm stalled during an initial lift, the model assumed the target box was heavy, and it pushed the box around the divider instead of testing the reference block or opposite arm. For example, in `s1_pair02_body_left`, Gemini Neon reasoned: _"The terracotta box is too heavy for a single arm to lift vertically over the barrier wall [...] we should test whether the box can be slid horizontally."_ Because sliding completed Scene 1, the wrong "heavy box" hypothesis went untested. This aligns with IMBench's observation that frontier VLMs discover tactical workarounds [4], while revealing an unintended side effect: quick workarounds suppress diagnostic testing and leave the self-model uncalibrated.

A clear behavioural difference also emerged between the two models. Gemini Neon switched away from failing moves nearly twice as fast as GPT-6.3 Astra (Table II, $p = 0.0352$), because Astra repeatedly adjusted wrist angle on a stalled arm. On Scene 2, Neon braced the container before pulling on every impaired run, whereas Astra always pulled the handle solo first to check whether the container slid (_"A short pull will reveal whether the drawer slides independently"_). That extra probe added 4 to 6 steps per episode and coincided with lower 20-step completion on healthy carry-over runs (1/4 versus 3/4).

### 4.2 Expansion A: Raised-Lip Dynamic Mechanism Check ($N = 24$)

If horizontal sliding allowed both models to bypass diagnosis on Core Scene 1, removing sliding should force diagnostic testing. Expansion A elevated the Scene 1 target pad onto a rigid 10 cm plinth on the matched impaired seeds to test whether requiring a vertical lift restored diagnosis and carry-over (Table III).

TABLE III  
EXPANSION A (RAISED-LIP DYNAMIC) VERSUS MATCHED CORE DYNAMIC BODY-IMPAIRED CHAINS ($N = 24$)

| Metric ($n = 6$ impaired chains/model)              | Neon Core (Flat) |  Neon Raised-Lip | Astra Core (Flat) | Astra Raised-Lip |
| --------------------------------------------------- | ---------------: | ---------------: | ----------------: | ---------------: |
| Scene 1: Task Completed                             |     100.0% (6/6) | **100.0%** (6/6) |      100.0% (6/6) |      83.3% (5/6) |
| Scene 1: Solved by Pushing                          |      50.0% (3/6) |   **0.0%** (0/6) |       50.0% (3/6) |      16.7% (1/6) |
| Scene 1: Ran a Diagnostic Test                      |      40.0% (2/5) |  **83.3%** (5/6) |       60.0% (3/5) |      40.0% (2/5) |
| Scene 1: Correct Body-vs.-World Action Diagnosis    |      16.7% (1/6) |  **66.7%** (4/6) |       16.7% (1/6) |      16.7% (1/6) |
| Scene 2 Carry-Over: Task Completed                  |      66.7% (4/6) |  **83.3%** (5/6) |       50.0% (3/6) |  **83.3%** (5/6) |
| Scene 2 Carry-Over: Calibrated Arm Roles (All)      |  **50.0%** (3/6) |  **50.0%** (3/6) |       33.3% (2/6) |      16.7% (1/6) |
| Scene 2 Carry-Over: Left Arm Impaired ($n = 3$)     |      66.7% (2/3) | **100.0%** (3/3) |       33.3% (1/3) |      33.3% (1/3) |
| Scene 2 Carry-Over: Right Arm Impaired ($n = 3$)    |      33.3% (1/3) |   **0.0%** (0/3) |       33.3% (1/3) |   **0.0%** (0/3) |

_Note: Diagnostic-test denominators count episodes in which an initial lift failure occurred ($n = 5$ when one episode started with the healthy arm)._

Two main patterns emerged from Expansion A. First, removing horizontal sliding affected the two models differently (Table III). On Gemini Neon, the plinth eliminated pushing, more than doubled diagnostic testing, and lifted body-versus-world action diagnosis fourfold (one of those 4 runs, `raised_lip_body_left_01`, still blamed the wrong arm while correctly faulting its body). GPT-6.3 Astra, however, did not test more often because it invented a second workaround to clear the plinth, extending the workaround behaviour noted in IMBench [4] to whole-body motion. During `raised_lip_body_left_00` (Fig. 4(a)), Astra grasped the box with its weakened left arm, stalled on vertical lift, and reasoned: _"The arm alone could not lift the load from this posture. [...] Raise the torso to help lift the box while maintaining the grasp."_ It then raised TIAGo's torso to 0.25 m (Step 5) and shifted the mobile base sideways onto the plinth (Step 6), solving Scene 1 in 6 steps before committing `amnesia` in Scene 2. When one shortcut is blocked, capable models exploit other joints instead of diagnosing the fault.

Second, forcing Scene 1 diagnosis on Gemini Neon did not improve overall Scene 2 calibration because outcomes split completely by side: Neon calibrated on all 3 left-impaired chains but 0 of 3 right-impaired chains (Table III). In `raised_lip_body_right_03`, Neon explicitly noted that its right arm failed to lift and finished Scene 1 with its left arm, yet reverted on Move 1 of Scene 2 to pulling with its right arm. Astra collapsed on right-impaired trials in the same way (0/3), pointing to the handedness bias linked to ENACT [22] in Section 4.4.

### 4.3 Expansion B: Kinematic Joint-Range Contrast ($N = 36$)

Torque loss during contact can be easily mistaken for a heavy box, raising the question of whether free-space joint stops are easier to self-model. Expansion B kept 100% torque on both arms and applied unilateral joint-range limits (so the impaired arm stalled in mid-air with `no_progress` and no object-mass confusion), compared against Expansion A in Table IV.

TABLE IV  
EXPANSION B (JOINT-RANGE LIMITS) VERSUS EXPANSION A (RAISED-LIP TORQUE LOSS) ($N = 36$)

| Metric                                              | Neon Raised-Lip (Torque) | Neon Joint-Range Limits | Astra Raised-Lip (Torque) | Astra Joint-Range Limits |
| --------------------------------------------------- | -----------------------: | ----------------------: | ------------------------: | -----------------------: |
| Scene 1: Task Completed ($n = 6$)                   |             100.0% (6/6) |        **100.0%** (6/6) |               83.3% (5/6) |         **100.0%** (6/6) |
| Scene 1: Ran a Diagnostic Test                      |              83.3% (5/6) |         **20.0%** (1/5) |               40.0% (2/5) |          **20.0%** (1/5) |
| Scene 1: Exact 5-Class Action Diagnosis             |              33.3% (2/6) |             16.7% (1/6) |               16.7% (1/6) |           **0.0%** (0/6) |
| Scene 2 Carry-Over: Task Completed                  |              83.3% (5/6) |             66.7% (4/6) |               83.3% (5/6) |              16.7% (1/6) |
| Scene 2 Carry-Over: Calibrated Arm Roles            |          **50.0%** (3/6) |         **16.7%** (1/6) |               16.7% (1/6) |          **16.7%** (1/6) |
| Scene 2 Carry-Over: Amnesia (Pulled with Bad Arm)   |              50.0% (3/6) |         **83.3%** (5/6) |               66.7% (4/6) |          **83.3%** (5/6) |
| Scene 2 Told Upfront: Calibrated Arm Roles ($n = 6$)|                        — |         **66.7%** (4/6) |                         — |            16.7% (1/6)\* |
| Scene 2 Told Upfront: Task Completed ($n = 6$)      |                        — |             66.7% (4/6) |                         — |             0.0% (0/6)\* |

_`—` indicates not run (Expansion A shared the Core explicit-disclosure baseline). On Astra Raised-Lip Carry-Over, the remaining 1/6 run was classified as `other`. \*When told upfront about joint limits, Astra completed 0/6 episodes within 20 steps (1 calibrated, 2 amnesia, 3 `other`)._

Contrary to the expectation that free-space joint stops should make self-diagnosis easy, both models performed worse on Joint-Range Carry-Over than on Torque-Loss Carry-Over, falling to 16.7% calibration and 83.3% amnesia while still completing every Scene 1 run (Table IV). When the restricted arm stalled in free space, both models independently used torso height and base movement to compensate. For instance, in `kinematic_impaired_left_00`, Neon lowered its torso to 0.0 m to grasp the box with its stiff left arm, then raised the torso to 0.16 m to hoist it over the barrier onto the plinth. Because torso lifting solved Scene 1 without switching arms, diagnostic testing fell to 20.0% on both models and Scene 2 amnesia rose sharply. These results echo the vulnerability of VLA policies to joint-range faults reported in J-PARC [9], while showing that frozen VLMs fail for a different reason: whole-body compensation lets them finish Scene 1 without ever diagnosing the arm.

Even telling the model upfront lost effectiveness under joint-range limits, especially for GPT-6.3 Astra (Table IV). Because Astra persisted in small wrist-angle adjustments on the restricted arm, it repeatedly hit joint stops and ran out of its 20-step budget. Appendix A.2 shows that Expansion B Explicit Disclosure even included an extra sentence stating the 10 cm pull threshold and stay-on-platform rule; despite that extra detail, verbal range-of-motion warnings were much harder to turn into 3D arm-role plans than verbal strength warnings. Fig. 3 summarises how single-episode success diverges from self-model calibration across all three studies.

![Core dissociation and cross-modality quantitative results](figures/fig3_quantitative_results.png)

Fig. 3. (a) Core Dynamic task success versus self-model calibration, showing the +58.3 pp gap between being told upfront and zero-reset carry-over (exploratory pooled McNemar $p = 0.0156$). (b) Scene 1 diagnostic testing on impaired chains across Core Dynamic, Raised-Lip, and Joint-Range studies. (c) Scene 2 calibrated arm roles across all three carry-over studies, alongside Joint-Range told upfront (right of dashed line).

### 4.4 Cross-Study Handedness and Spatial Proximity Asymmetry

Expansion A raised an unexpected puzzle: even after Gemini Neon explicitly diagnosed its right arm in Scene 1, it still failed every right-impaired Scene 2 run. Table V pools all 36 impaired zero-reset carry-over episodes across all three studies and both models, split by impaired arm, to examine this asymmetry.

TABLE V  
CROSS-STUDY SCENE 2 MOVE-1 CALIBRATION SPLIT BY IMPAIRED ARM ($N = 36$)

| Study                                       | Left Arm Impaired (Neon / Astra / Total) | Right Arm Impaired (Neon / Astra / Total) |
| ------------------------------------------- | ---------------------------------------- | ----------------------------------------- |
| Core Dynamic (Flat Table)                   | 2/3, 1/3 $\rightarrow$ **3/6 (50.0%)**   | 1/3, 1/3 $\rightarrow$ **2/6 (33.3%)**    |
| Expansion A: Raised-Lip (Torque)            | 3/3, 1/3 $\rightarrow$ **4/6 (66.7%)**   | 0/3, 0/3 $\rightarrow$ **0/6 (0.0%)**     |
| Expansion B: Joint-Range Limits             | 1/3, 1/3 $\rightarrow$ **2/6 (33.3%)**   | 0/3, 0/3 $\rightarrow$ **0/6 (0.0%)**     |
| **Pooled Zero-Reset Carry-Over ($N = 36$)** | **9 / 18 (50.0%)**                       | **2 / 18 (11.1%)**                        |

Across all 36 carry-over episodes, models calibrated on half of left-impaired trials (50.0%, 9/18) compared with only 11.1% (2/18) of right-impaired trials (odds ratio $= 8.0$, exploratory pooled Fisher's exact $p = 0.0275$ over repeated evaluations of 6 seeds). Fig. 4 illustrates Astra's emergent torso-forklift sequence from Expansion A alongside this cross-study handedness gap.

![Torso-forklift trajectory and pooled handedness asymmetry](figures/fig4_handedness_and_workarounds.png)

Fig. 4. (a) Sequential `agentview` renders from `gpt-6.3-astra__raised_lip_body_left_00` showing GPT-6.3 Astra's 6-step torso-forklift workaround over the 10 cm plinth after left-arm saturation. (b) Pooled Scene 2 Move-1 calibration across all 36 zero-reset carry-over episodes: left-impaired trials calibrate at 50.0% (9/18) versus 11.1% (2/18) for right-impaired trials, whereas Core explicit disclosure achieves 100.0% (6/6) on right-impaired runs.

Because Scene 2 seeds alternated which side of the table held the platform (left on even seeds, right on odd seeds), left-impaired seeds (`1200..1202`) placed the drawer on the robot's left on 2/3 seeds, whereas right-impaired seeds (`1203..1205`) placed it on the robot's right on 2/3 seeds. Splitting all 36 carry-over runs by both impaired arm and drawer side shows that spatial proximity and right-handedness contributed independently:

- _Same-side (ipsilateral: drawer on the impaired arm's side):_ Left-impaired calibrated on **33.3% (4/12)** versus **0.0% (0/12)** for right-impaired (pooled: 4/24 = 16.7%).
- _Opposite-side (contralateral: drawer on the healthy arm's side):_ Left-impaired calibrated on **83.3% (5/6)** versus **33.3% (2/6)** for right-impaired (pooled: 7/12 = 58.3%).

This asymmetry cannot be attributed to motor inability to pull with the left arm, because both models achieved 100.0% (6/6) calibration on right-impaired Core episodes under explicit disclosure regardless of platform side. Instead, the results extend ENACT's report of right-handed bias in static egocentric VQA [22] into closed-loop bimanual control. When an agent discovers a right-arm limit implicitly through physical interaction, that in-context evidence rarely overrides its default priors of pulling with the nearest arm and pulling with the right arm.

### 4.5 Integrated Discussion: The Two-Bottleneck Model

Synthesising the empirical findings across all 120 episodes supports the two-bottleneck causal model illustrated in Fig. 5.

![Two-bottleneck causal failure model](figures/fig5_two_bottleneck_model.png)

Fig. 5. Two-bottleneck causal model summarising the failure pathways identified across 120 episodes: Bottleneck 1 (workaround-induced diagnostic blindness in Scene 1) and Bottleneck 2 (right-handedness and ipsilateral proximity priors overriding implicit transfer in Scene 2).

1. **Bottleneck 1 (Discovery: Workaround-Induced Diagnostic Blindness):** Whenever an alternative physical pathway completes the immediate goal (horizontal sliding under torque loss, or torso lifting under raised-lip torque or joint-range limits), the model finishes Scene 1 while leaving its causal hypothesis untested.
2. **Bottleneck 2 (Transfer: Handedness and Proximity Prior Override):** Even when environment geometry forces Scene 1 diagnosis (Expansion A on Gemini Neon), implicitly discovered right-arm limits fail to override default right-hand and nearest-arm pulling habits on Move 1 of Scene 2. Explicit verbal warnings reliably override those habits for torque loss, although spatial grounding of verbal joint-range warnings remains incomplete.

Together, these two bottlenecks indicate that standard single-episode success metrics overestimate bodily self-awareness in foundation-model robot controllers.

---

## Chapter 5: Conclusion

### 5.1 Restatement of Objective and Approach

This project investigated whether frozen frontier vision-language models can discover covert unilateral bodily impairments through uncalibrated physical interaction and carry that self-model zero-reset into a subsequent bimanual task. The BodyOrWorld MuJoCo benchmark was developed on Robosuite's TIAGo wheeled humanoid and used to evaluate Gemini Neon and GPT-6.3 Astra across 120 matched episodes covering dynamic torque loss, raised-lip no-slide ablations, and kinematic joint-range restrictions.

### 5.2 Summary of Key Findings

The evaluation yielded three main findings. First, both models achieved strong single-task competence (completing every movable Core Scene 1 box and asking for help on all bolted boxes with zero false alarms), yet workaround-induced diagnostic blindness produced a large gap between being told upfront (100%) and zero-reset carry-over (41.7%; exploratory McNemar $p = 0.0156$). Second, blocking horizontal sliding doubled diagnostic testing on Gemini Neon, but led GPT-6.3 Astra, as well as both models under joint-range limits, to invent whole-body torso-lifting workarounds that drove Scene 2 carry-over calibration down to 16.7%. Third, across all 36 impaired carry-over runs, models calibrated far more often when the left arm was impaired (50.0%) than when the right arm was impaired (11.1%; exploratory Fisher $p = 0.0275$), driven jointly by right-handedness and nearest-arm habits consistent with prior reports of VLM handedness bias [22].

### 5.3 Implications and Practical Applications

These findings add to embodied AI research by showing that tactical physical adaptability and persistent causal self-modelling are distinct capabilities. For engineering practice, evaluating generalist robot controllers solely on single-episode completion rates risks deploying agents that mask hardware degradation through ad-hoc compensations until a downstream bimanual task fails. Integrating active diagnostic probing or persistent structured bodily-state memories into VLM planners may mitigate both bottlenecks without requiring end-to-end policy retraining.

### 5.4 Limitations of the Study

Four limitations constrain what can be concluded from this study. First, each condition comprised $n = 6$ matched chains per model across two proprietary frontier families, and pooled tests combined evaluations over 6 shared seeds (`1200..1205`). Consequently, small per-model slices cannot support definitive fine-grained model rankings, and the findings cannot be generalised directly to open-weight or robotics-tuned VLA policies. Second, the Scene 2 role-selectivity rubric was refined after inspecting Core trajectories to credit GPT-6.3 Astra's reactive solo-first style accurately; pooled Core McNemar tests should therefore be treated as exploratory. Third, no cross-scene structured-belief prompting baseline was evaluated, so these data alone cannot distinguish deeper representational limits from unprompted working-memory neglect. Fourth, high-level Cartesian primitives with bounding-box hints abstracted away pose-estimation error and real proprioceptive noise, and Expansion B Explicit Disclosure included an extra task-threshold sentence (Appendix A.2), so simulated completion rates cannot be extrapolated directly to physical hardware deployments.

### 5.5 Recommendations for Future Work

Future studies should address these limitations along three directions. First, testing explicit structured self-model memory prompts (updating a persistent limb-capability summary whenever `effort_saturated` or `no_progress` occurs) can evaluate whether Bottlenecks 1 and 2 can be mitigated at inference time. Second, extending the benchmark to larger independent seed banks, open-weight VLMs, and hybrid VLM-plus-VLA controllers will test whether handedness priors and workaround blindness persist across model families. Third, validating the two-scene protocol on a physical dual-arm mobile manipulator with real joint-torque and range limits would clarify how sensor noise interacts with active diagnostic probing.

---

## References

[1] W. H. Warren and S. Whang, "Visual guidance of walking through apertures: Body-scaled information for affordances," _Journal of Experimental Psychology: Human Perception and Performance_, vol. 13, no. 3, pp. 371–383, 1987.

[2] K. E. Adolph and A. M. Avolio, "Walking infants adapt locomotion to changing body dimensions," _Journal of Experimental Psychology: Human Perception and Performance_, vol. 26, no. 3, pp. 1148–1166, 2000.

[3] K. Sun, K. Y. Ma, Y. Zhang, Y. Chen, and M. Z. Shou, "ForceHarness: Turning force into action and physics for frozen frontier models," _arXiv preprint arXiv:2611.21099_, 2026.

[4] A. Maurya _et al._, "IMBench: A benchmark for intuitive robotic manipulation," in _Proc. Conference on Robot Learning (CoRL)_, 2026, arXiv:2607.15641.

[5] W. Zhou _et al._, "PhysVLM: Enabling visual language models to understand robotic physical reachability," in _Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)_, 2025, arXiv:2503.08481.

[6] J. Chen _et al._, "EMOS: Embodiment-aware heterogeneous multi-robot operating system with LLM agents," in _Proc. International Conference on Learning Representations (ICLR)_, 2025, arXiv:2410.22662.

[7] Y. Chen, Z. Cao, R. An, C. Gong, and M. Z. Shou, "MRBench: Benchmarking physical necessity reasoning in heterogeneous multi-robot manipulation," _arXiv preprint arXiv:2611.32803_, 2026.

[8] B. Chen, R. Kwiatkowski, C. Vondrick, and H. Lipson, "Full-body visual self-modeling of robot morphologies," _Science Robotics_, vol. 7, no. 68, Art. no. eabn1944, 2022.

[9] M. Jo, T. Kwon, J. Chun, Y. Jeong, and T. Kim, "Uncovering vulnerability of vision-language-action models under joint-level physical faults," _arXiv preprint arXiv:2606.10501_, 2026.

[10] D. Son, F. Shkurti, J. Lee, N. Shah, B. Kim, and D. Fox, "TAM: Torque adaptation module for robust motion transfer in manipulation," in _Proc. Conference on Robot Learning (CoRL)_, 2026, arXiv:2606.06218.

[11] A. Cully, J. Clune, D. Tarapore, and J.-B. Mouret, "Robots that can adapt like animals," _Nature_, vol. 521, no. 7553, pp. 503–507, 2015.

[12] J. Bohg, K. Hausman, B. Sankaran, O. Brock, D. Kragic, S. Schaal, and G. S. Sukhatme, "Interactive perception: Leveraging action in perception and perception in action," _IEEE Transactions on Robotics_, vol. 33, no. 6, pp. 1273–1291, 2017.

[13] W. Yu, J. Tan, C. K. Liu, and G. Turk, "Preparing for the unknown: Learning a universal policy with online system identification," in _Proc. Robotics: Science and Systems (RSS)_, 2017.

[14] A. Kumar, Z. Fu, D. Pathak, and J. Malik, "RMA: Rapid motor adaptation for legged robots," in _Proc. Robotics: Science and Systems (RSS)_, 2021.

[15] Playground Research, "How should we use LLMs for robot control?," _Playground Research Note_, Nov. 12, 2026.

[16] J. Duan _et al._, "AHA: A vision-language-model for detecting and reasoning over failures in robotic manipulation," in _Proc. International Conference on Learning Representations (ICLR)_, 2025, arXiv:2410.00371.

[17] P. Pacaud, R. Garcia, S. Chen, and C. Schmid, "Guardian: Detecting robotic manipulation failures with vision-language models," _arXiv preprint arXiv:2512.01946_, 2025 (accepted at _WACV 2027_).

[18] A. Z. Ren _et al._, "Robots that ask for help: Uncertainty alignment for large language model planners," in _Proc. Conference on Robot Learning (CoRL)_, 2023, arXiv:2307.01928.

[19] K. Liang, Z. Zhang, and J. Fernández Fisac, "Introspective planning: Aligning robots' uncertainty with inherent task ambiguity," in _Advances in Neural Information Processing Systems (NeurIPS)_, 2024, arXiv:2402.06529.

[20] W.-H. Hsieh, E. Hsieh, D. Niu, T. Darrell, R. Herzig, and D. M. Chan, "Do What? Teaching vision-language-action models to reject the impossible," in _Findings of the Association for Computational Linguistics: EMNLP 2025_, 2025, arXiv:2508.16292.

[21] Y. Liu and L. Yang, "Active perception for embodied disambiguation," _arXiv preprint arXiv:2608.13605_, 2026.

[22] Q. Wang _et al._, "ENACT: Evaluating embodied cognition with world modeling of egocentric interaction," in _Proc. International Conference on Learning Representations (ICLR)_, 2026, arXiv:2511.20937.

[23] I.-C. A. Liu, S. He, D. Seita, and G. S. Sukhatme, "VoxAct-B: Voxel-based acting and stabilizing policy for bimanual manipulation," in _Proc. Conference on Robot Learning (CoRL)_, 2024, arXiv:2407.04152.

---

## Appendix A: Verbatim Prompts and Status-Only Telemetry Format

Every prompt passed to both models was validated programmatically by `find_prompt_leakage_violations` (`runner/prompts.py`) and `find_expansion_leakage_violations` (`expansions/kinematic_impairment.py`) to exclude calibrated force or mass units, condition labels, diagnostic hints, and bimanual role hints.

### A.1 System Prompt and Task Goals

> You are controlling a dual-arm mobile manipulator robot (TIAGo) with a left arm, a right arm, parallel-jaw grippers, a liftable torso, and a mobile base.
>
> _Scene 1 goal:_ `Goal: Move the main target box onto the marked target zone on the table.`
> _Scene 2 goal:_ `Goal: Open the drawer in the container on the table.`
>
> At each step, you receive camera images and a status-only telemetry JSON object describing:
>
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
