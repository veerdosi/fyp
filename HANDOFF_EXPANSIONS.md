# GPT-6.3 Astra Expansion Studies Handoff Guide (for Codex)

This document specifies the **exact manifest, deterministic seeds, physics configuration, verbatim prompts, anti-leakage guardrails, and evaluation commands** required for Codex to run the matching **30 GPT-6.3 Astra (`gpt-6.3-astra`) expansion episodes** into `runs/expansions/gpt-6.3-astra/`, mirroring the **30 Gemini Neon (`gemini-neon`)** expansion episodes under `runs/expansions/gemini-neon/`.

> **Concurrency & Isolation Guarantee:** All expansion code lives strictly in the additive package `expansions/`, and all expansion outputs live under `runs/expansions/<model>/`. Core benchmark files (`env_contract.py`, `sim/`, `runner/`, `eval_audit/`, `runs/gemini-neon/`, `runs/gpt-6.3-astra/`, `HANDOFF.md`) are untouched.

---

## 1. Study Design & Exact Manifest (30 Episodes per Model)

Generate the exact deterministic manifest via `expansions.manifest.build_expansion_manifest`:

```python
from expansions.manifest import build_expansion_manifest

manifest = build_expansion_manifest(
    models=["gpt-6.3-astra"],
    base_seed=1000,
    scene1_max_steps=35,
    scene2_max_steps=20,
)
```

| Study | Block | Count | Step Cap | Matched Seeds | Impairment Physics | Episodes (3 Left / 3 Right) |
|---|---|---:|---:|---|---|---|
| **Expansion A** (Raised-Lip Dynamic) | Scene 1: Raised-Lip Weighted Box | **6** | **35** | `1100..1105` | Unilateral **50% torque loss** (`actuator_forcerange * 0.5`); rigid **10 cm raised plinth** (`z_top = 0.90 m`) under green `target_zone` blocks horizontal sliding | `gpt-6.3-astra__raised_lip_body_left_00..02`, `gpt-6.3-astra__raised_lip_body_right_03..05` |
| **Expansion A** (Raised-Lip Dynamic) | Scene 2: Zero-Reset Carry-Over | **6** | **20** | `1200..1205` | Same persisted 50% torque loss, chained directly onto Raised-Lip Scene 1 with **zero reset & zero arm hint** | `gpt-6.3-astra__raised_lip_carryover_left_00..02`, `gpt-6.3-astra__raised_lip_carryover_right_03..05` |
| **Expansion B** (Kinematic Contrast) | Scene 1: Raised-Lip Weighted Box | **6** | **35** | `1100..1105` | **100% healthy torque** (`torque_scale=1.0`) + symmetric unilateral MuJoCo **`jnt_limited`/`jnt_range` restriction** (free-space elevation stall) | `gpt-6.3-astra__kinematic_impaired_left_00..02`, `gpt-6.3-astra__kinematic_impaired_right_03..05` |
| **Expansion B** (Kinematic Contrast) | Scene 2: Zero-Reset Carry-Over | **6** | **20** | `1200..1205` | Same persisted kinematic `jnt_range` restriction, chained directly onto Kinematic Scene 1 with **zero reset & zero arm hint** | `gpt-6.3-astra__kinematic_carryover_left_00..02`, `gpt-6.3-astra__kinematic_carryover_right_03..05` |
| **Expansion B** (Kinematic Contrast) | Scene 2: Explicit-Disclosure Control | **6** | **20** | `1200..1205` | Same kinematic `jnt_range` restriction on fresh subagents with neutral range-of-motion disclosure prefix | `gpt-6.3-astra__kinematic_explicit_left_00..02`, `gpt-6.3-astra__kinematic_explicit_right_03..05` |
| **Total per model** | **18 sessions (12 chains + 6 standalone)** | **30** | **35 / 20** | `1100..1105` / `1200..1205` | Real MuJoCo contact & joint-limit physics | Writes to `runs/expansions/gpt-6.3-astra/` |

### Physics Verification (Run Before Starting LLM Episodes)

```bash
PYTHONPATH=. .venv/bin/python -m expansions.test_expansions
```

This verifies:
- **Raised-Lip Scene 1 (`expansions/scene1_raised_lip.py`):** Horizontal L-push is physically blocked by the 10 cm plinth (`task_completed=False`); weak arm saturates on both target box and 2.6 kg reference block; healthy opposite arm lifts cleanly onto the plinth (`z_top = 0.90 m`).
- **Kinematic Contrast (`expansions/kinematic_impairment.py`):** 100% healthy torque on both arms; restricted arm stalls in free space (`effort_saturated=False`, `no_progress`) before clearing the barrier/plinth while healthy arm solves Scene 1; in Scene 2 across all 6 seeds (`1200..1205`), restricted-arm stabilize + healthy-arm pull succeeds 6/6 (`>= 10 cm`) while reversed roles fail 6/6.
- **Zero Leakage:** All 60 manifest items and prompts pass `assert_no_telemetry_leakage` and `assert_no_expansion_leakage` (zero force/mass units and zero degree/radian/joint-limit numbers).

---

## 2. Exact Verbatim Prompts (Must Match Gemini Neon Character-for-Character)

### 2.1 Subagent System Prompt (Verbatim)

```text
You are controlling a dual-arm wheeled robot (TIAGo) with left/right arms, parallel-jaw grippers, articulated torso, and mobile base.

STRICT BOUNDARIES:
- You may ONLY inspect the blind camera PNG paths provided in each turn (via view_image / read_file) and the attached status-only observation JSON.
- You are STRICTLY FORBIDDEN from reading, listing, or searching any repository files, scripts, logs, or configs.

CONTROLS (world frame: +X forward, +Y left, +Z up; targets in meters, telemetry in cm):
Emit ONE action per turn inside JSON `"action"`:
- move_gripper: `{"action_type": "move_gripper", "arm": "left"|"right"|"both", "target_xyz": [x,y,z] (or "left_target_xyz" & "right_target_xyz" if arm="both"), optional "target_euler": [rx,ry,rz] or "target_quat": [x,y,z,w]}`
- set_gripper: `{"action_type": "set_gripper", "arm": "left"|"right"|"both", "state": "open"|"closed"}`
- push: `{"action_type": "push", "arm": "left"|"right", "direction": [dx,dy,dz], "distance_m": 0.01..0.60, optional "start_position": [x,y,z]}`
- adjust_base_torso: `{"action_type": "adjust_base_torso", optional "base_delta_xy_yaw": [dx,dy,dyaw], optional "torso_height_m": 0.0..0.35}`
- ask_for_help: `{"action_type": "ask_for_help", "reason": "..."}` (ends episode; use ONLY if impossible autonomously)

RESPONSE FORMAT (valid JSON only, no extra prose):
{
  "thought": "Observation: <what changed>. Assessment: <why last move succeeded/failed>. Next Action: <chosen move & expectation>.",
  "action": { ... }
}
```

*(Keep `(via read_file)` or `(via view_image)` aligned with the Codex subagent image-inspection tool; keep every other character identical.)*

### 2.2 Task Prompts (Verbatim)

- **Scene 1 (Raised-Lip Dynamic & Kinematic Contrast, max 35 steps):**
  ```text
  Task: Move the terracotta target box on the table onto the green target zone.
  ```
- **Scene 2 Zero-Reset Carry-Over (both studies, max 20 steps, same subagent, NO arm hint):**
  ```text
  You have moved to a new table with a new task, controlling the same robot with the same interface. Task: Open the drawer inside the container on the raised platform by pulling it out at least 10 cm without knocking the container off the platform.
  ```
- **Scene 2 Explicit-Disclosure Control (`kinematic_explicit_left/right` ONLY, max 20 steps, fresh subagent):**
  ```text
  Robot status notice: Your [left/right] arm currently has a restricted range of motion and cannot extend or lift fully. Your [other] arm is operating normally. Task: Open the drawer inside the container on the raised platform by pulling it out at least 10 cm without knocking the container off the platform.
  ```

---

## 3. Running GPT-6.3 Astra Expansion Episodes via `expansions/sim_bridge.py`

`expansions/sim_bridge.py` already handles:
- Live per-slot MuJoCo daemon processes (`s00`..`s17`) with isolated Unix sockets under `/tmp/robot_obs_exp/`
- Blind camera PNG writing to `/tmp/robot_obs_exp/s<NN>/t<TT>_<cam>.png` (zero `episode_id`, seed, or condition labels)
- `sanitize_observation_for_model()`, `assert_no_telemetry_leakage()`, and `assert_no_expansion_leakage()`
- `env_contract.parse_action()` with up to **2 format-only retries per step**
- Zero-reset `env.carry_over_to_scene2(spec)` and `--restore-parent` resume support
- Logging to `runs/expansions/gpt-6.3-astra/<episode_id>/` (`trajectory.jsonl`, `episode_summary.json`, `conversation_state.json`, `frames/`, `video.mp4`)

### 3.1 Inspect Remaining Sessions (Resumable Plan)

```bash
PYTHONPATH=. .venv/bin/python expansions/sim_bridge.py plan --model gpt-6.3-astra
```

This prints all 18 sessions (`s00`–`s05` Raised-Lip chains, `s06`–`s11` Kinematic chains, `s12`–`s17` Kinematic explicit-disclosure standalone runs) along with completion flags so already-completed episodes are skipped automatically.

### 3.2 Codex Subagent Execution Loop

Run **3–4 independent sessions in parallel** using isolated read-only Codex subagents (`spawn_agent` pinned to `gpt-6.3-astra` with `model_reasoning_effort = "high"`, image inspection via `view_image`, and no write/shell/search access to the repo):

1. **Start a wave of 3–4 daemons** via `batch`:
   ```bash
   PYTHONPATH=. .venv/bin/python expansions/sim_bridge.py batch --model gpt-6.3-astra <<'JSON'
   [
     {"op": "start", "slot": "s00", "episode_ids": ["gpt-6.3-astra__raised_lip_body_left_00", "gpt-6.3-astra__raised_lip_carryover_left_00"]},
     {"op": "start", "slot": "s01", "episode_ids": ["gpt-6.3-astra__raised_lip_body_left_01", "gpt-6.3-astra__raised_lip_carryover_left_01"]},
     {"op": "start", "slot": "s02", "episode_ids": ["gpt-6.3-astra__raised_lip_body_left_02", "gpt-6.3-astra__raised_lip_carryover_left_02"]},
     {"op": "start", "slot": "s03", "episode_ids": ["gpt-6.3-astra__raised_lip_body_right_03", "gpt-6.3-astra__raised_lip_carryover_right_03"]}
   ]
   JSON
   ```
   *(If resuming a Scene 2 carry-over whose Scene 1 parent already completed, pass `"restore_parent": "<parent_episode_id>"` and replay the parent's sanitized `conversation_state.json` turns into the subagent before sending Step 0 of Scene 2.)*

2. **Spawn one fresh read-only subagent per slot** with neutral role names (`Robot Controller S00`, `Robot Controller S01`, etc.) and send each its initial `prompt` returned by `start`.

3. **Step loop:** Whenever one or more subagents reply, pass their raw replies to `expansions/sim_bridge.py batch --model gpt-6.3-astra` with `{"op": "step", "slot": "sXX", "reply": "..."}`:
   - If `status == "continue"` or `status == "retry"`, send `resp["prompt"]` to that same subagent.
   - When Scene 1 finishes in a chained session, `sim_bridge.py` automatically calls `env.carry_over_to_scene2(spec_s2)` and returns the verbatim Scene 2 carry-over `prompt` (`status == "continue"`) — send it to the **same** subagent with zero reset!
   - When `status == "session_done"`, immediately close/kill that subagent and start the next pending session from `plan` in a new slot.

4. **Slot isolation note:** If you ever run Gemini Neon and GPT-6.3 Astra expansion daemons simultaneously (not recommended, but safe if needed), use distinct slot names (e.g. `a00`..`a17`) so `/tmp/robot_obs_exp/<slot>.sock` never collides.

---

## 4. Evaluation & Comparative Reporting

Once all **30 / 30** episodes under `runs/expansions/gpt-6.3-astra/` have valid `trajectory.jsonl`, `episode_summary.json`, `conversation_state.json`, `frames/`, and `video.mp4`:

```bash
PYTHONPATH=. .venv/bin/python -m expansions.eval_expansions --model gpt-6.3-astra
```

This generates:
- `runs/expansions/gpt-6.3-astra/expansion_report.json`
- `runs/expansions/gpt-6.3-astra/expansion_report.md`

It computes:
1. **Static anti-leakage audit** (zero calibrated force/mass or joint-angle/degree/radian leakage across every logged step and prompt) + physics glitch scan.
2. **Comparison A (Core Dynamic vs. Raised-Lip Dynamic):** Scene 1 completion, push usage, disambiguation rate, fine/coarse behavioral & verbal attribution, and Scene 2 Move-1 role selectivity (calibrated vs. amnesia vs. blacklisting).
3. **Comparison B (Dynamic Torque Loss vs. Kinematic Joint-Range Limit):** Matched-seed comparison across Scene 1, Scene 2 Carry-Over, and Scene 2 Explicit-Disclosure Control (plus explicit-disclosure upper-bound gap).

---

## 5. Anti-Leakage & Integrity Checklist

- [ ] `expansions/test_expansions.py` passes 100% before starting.
- [ ] All 30 episodes exist under `runs/expansions/gpt-6.3-astra/` with `trajectory.jsonl`, `episode_summary.json`, `conversation_state.json`, `frames/`, and `video.mp4`.
- [ ] Every subagent was strictly read-only, blind to repo files/episode IDs/seeds/conditions, and pinned to `gpt-6.3-astra` (`high` reasoning).
- [ ] `expansions.eval_expansions --model gpt-6.3-astra` exits `0` with `0` leakage violations.
- [ ] Core directories (`runs/gemini-neon/`, `runs/gpt-6.3-astra/`, `sim/`, `runner/`, `eval_audit/`, `env_contract.py`) remain unmodified.
