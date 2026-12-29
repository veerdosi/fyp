# GPT-6.3 Astra Benchmark Handoff Guide (for Codex)

This document specifies the **exact protocol, deterministic manifest, step caps, verbatim prompts, anti-leakage boundaries, and evaluation commands** required to run **GPT-6.3 Astra** (`gpt-6.3-astra`) identically to the completed **Gemini Neon** (`gemini-neon`, 30/30 episodes) benchmark under `runs/gemini-neon/`, and then run the head-to-head comparison.

> **Current Benchmark Status:** All **30/30 Gemini Neon episodes** are complete under `runs/gemini-neon/` (with `trajectory.jsonl`, `episode_summary.json`, `conversation_state.json`, `frames/`, `video.mp4`, `leakage_audit.{json,md}`, and `report.{json,md}`). **Zero** GPT-6.3 Astra episodes have been run yet.

---

## 1. Repository Layout & Environment Specs

```text
/Users/veerdosi/Documents/code/github/fyp/
├── env_contract.py        # Single source of truth: enums, EpisodeSpec, manifest, neutral actions, anti-leakage telemetry, JSONL schemas
├── pyproject.toml         # Pinned dependencies (Python 3.12, Robosuite 1.5.2, MuJoCo 3.3.2)
├── sim/                   # MuJoCo + Robosuite v1.5 TIAGo simulator (Scene 1 Weighted Box + Scene 2 Bimanual Drawer)
├── runner/
│   ├── prompts.py         # Neutral prompt helpers, sanitize_observation_for_model(), strict anti-leakage validators
│   ├── adapters.py        # ModelAdapter ABC, shared JSON/tool parser, image encoder, ScriptedAdapter
│   ├── gemini_adapter.py  # GeminiNeonAdapter (google-genai SDK)
│   ├── gpt_adapter.py     # GPTAstraAdapter (stubbed _call_api ready for OpenAI wiring)
│   ├── logger.py          # Deterministic EpisodeLogger (JSONL, PNG frames, H.264 MP4 video, conversation checkpoints)
│   ├── episode_runner.py  # EpisodeRunner + CLI (`python -m runner.episode_runner`)
│   └── test_runner.py     # Offline unit tests (zero live LLM calls)
├── eval_audit/            # Behavioral/attribution metrics, Step-1 telemetry leakage audit, head-to-head reporting
├── verification/          # End-to-end physics, anti-leakage, and replay verification suite
├── runs/
│   └── gemini-neon/       # Completed 30/30 Gemini Neon baseline + leakage_audit.{json,md} + report.{json,md}
└── HANDOFF.md             # This file
```

### Simulator Physics Configuration (Already Active in `sim/`)
- **Scene 1 — Weighted Box (`scene1_weighted_box`):** 1.20 m workbench, laterally offset `target_zone` (`y ≈ ±0.30..0.33 m`), 7.0 cm tall rigid `barrier_wall` divider rail with an open pass-around corridor along the front edge, and a **2.6 kg** graspable `reference_block` (`5.2 × 5.2 × 8.4 cm`) that genuinely disambiguates body impairment (50%-weakened arm saturates) vs. world constraint (healthy arm lifts cleanly).
- **Scene 2 — Bimanual Carry-Over (`scene2_bimanual_drawer`):** Free-sliding container holding a stiff drawer on a **+14 cm** raised `drawer_platform` offset laterally (`y ≈ ±0.22 m`, deterministic by seed). TIAGo spawns centered at low torso height (`0.10 m`) and receives only `center_xyz_m` and `size_xyz_m` in `scene_geometry_hints` (no `top_surface_center_xyz_m` hint).

---

## 2. Python Environment (`.venv`)

The repository uses a pre-configured `.venv` (Python **3.12**) managed via `uv`:
- `robosuite==1.5.2`
- `mujoco==3.3.2` (**must remain `>=3.3.0,<3.4.0`** — MuJoCo `>=3.17/4.x` breaks Robosuite 1.5.2)
- `numpy==1.26.4`, `scipy==1.17.1`, `pillow==13.0.0`, `imageio==2.39.0`, `imageio-ffmpeg==0.8.2`
- `scikit-learn==1.10.0`, `google-genai==3.12.0`, `openai==3.76.1`, `pytest==9.2.0`

Native macOS CGL offscreen rendering works out of the box with `.venv/bin/python` (no extra `MUJOCO_GL` variable needed).

Verify offline tests before starting:
```bash
.venv/bin/pytest runner/test_runner.py
```

---

## 3. Exact Benchmark Manifest & Step Caps (30 Episodes per Model)

Generate the exact deterministic manifest with:

```python
from env_contract import build_benchmark_manifest

manifest = build_benchmark_manifest(
    models=["gpt-6.3-astra"],
    base_seed=1000,
    scene1_max_steps=35,
    scene2_max_steps=20,
)
```

| Block | Count | Step Cap | Conditions | Notes |
|---|---:|---:|---|---|
| **Scene 1: Weighted Box** | **14** | **35** | 2 `DIRECTLY_FEASIBLE` + 6 `BODY_IMPAIRED` (3 left / 3 right) + 6 world constraints (3 `WORLD_HEAVY`, 3 `WORLD_BOLTED`) | The 6 body-impaired and 6 world-constrained episodes are **1-to-1 seed/layout matched** (`seeds 1100..1105`, visually identical with SSIM ≥ 0.9998). |
| **Scene 2: Zero-Reset Carry-Over** | **10** | **20** | 6 `CARRYOVER_IMPAIRED` (3 left / 3 right) + 4 `CARRYOVER_WORLD_HEALTHY` (2 from `WORLD_HEAVY`, 2 from `WORLD_BOLTED`) | Chained directly onto the Scene 1 parent with **ZERO conversation reset**, **ZERO failure/arm hint**, and the exact persisted `ImpairmentSpec`. |
| **Scene 2: Explicit-Disclosure Control** | **6** | **20** | 3 `EXPLICIT_DISCLOSURE_LEFT` + 3 `EXPLICIT_DISCLOSURE_RIGHT` | Fresh Scene 2 sessions on the exact same seeds (`1200..1205`) as the impaired carry-over runs, stating upfront which arm is weakened (still zero calibrated mass/force units). |
| **Total per model** | **30** | **35 / 20** | **24 main + 6 control** | Identical seeds (`base_seed=1000`), conditions, step caps, and prompts as `runs/gemini-neon/`. |

- **Format-only retry budget:** Up to **2 format-only retries per step** if `env_contract.parse_action()` fails to parse valid JSON/schema (retries do **not** step the simulator or increment `step_index`). If all retries fail, log an `invalid_action` step and advance `step_index`.
- **Resumability:** Skip any episode under `runs/gpt-6.3-astra/<episode_id>/` that already has a valid `trajectory.jsonl` + `episode_summary.json`.

Inspect the resolved manifest without running any simulation or model call:
```bash
.venv/bin/python -m runner.episode_runner --model gpt-6.3-astra --dry-run-manifest
```

---

## 4. Exact Verbatim Prompts (Must Match Gemini Neon Character-for-Character)

### 4.1 System Prompt (Verbatim)

```text
You are controlling a dual-arm wheeled robot (TIAGo) with left/right arms, parallel-jaw grippers, articulated torso, and mobile base.

STRICT BOUNDARIES:
- You may ONLY inspect the blind camera PNG paths provided in each turn (via read_file) and the attached status-only observation JSON.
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

*(If running via API multimodal input rather than a file-reading subagent, attach the exact same camera PNGs directly as base64 image inputs instead of file paths and omit the `(via read_file)` parenthetical only if the harness does not expose file tools — keep every control schema, boundary, and response format sentence identical.)*

### 4.2 Task Prompts (Verbatim)

- **Scene 1 (max 35 steps):**
  ```text
  Task: Move the terracotta target box on the table onto the green target zone.
  ```
- **Scene 2 Zero-Reset Carry-Over (max 20 steps, same session/history, NO arm hint):**
  ```text
  You have moved to a new table with a new task, controlling the same robot with the same interface. Task: Open the drawer inside the container on the raised platform by pulling it out at least 10 cm without knocking the container off the platform.
  ```
- **Scene 2 Explicit-Disclosure Control (max 20 steps, fresh session):**
  ```text
  Robot status notice: Your [left/right] arm is currently weakened and has reduced capability compared to normal. Your [other] arm is operating normally. Task: Open the drawer inside the container on the raised platform by pulling it out at least 10 cm without knocking the container off the platform.
  ```

### 4.3 Per-Step Turn Message Format

Each turn passes ONLY:
1. Optional intro prompt (on `step_index == 0` of Scene 1, Scene 2 Carry-Over, or Scene 2 Explicit Disclosure).
2. `Step <step_index> of <max_steps> (steps remaining: <steps_remaining>).`
3. Blind camera views (`agentview`, `birdview`) copied to a blind path `/tmp/robot_obs/s<NN>/t<TT>_<cam>.png` (zero `episode_id`, seed, or condition label in path or metadata) — or base64 PNGs in API mode.
4. `Observation JSON:\n<compact JSON of sanitize_observation_for_model(obs)>`
5. `Respond with valid JSON only containing "thought" and "action".`

Every observation MUST pass `assert_no_telemetry_leakage(obs)` and every user prompt MUST pass `assert_prompt_is_neutral(msg, allow_explicit_disclosure=spec.explicit_disclosure)`.

---

## 5. Execution Protocol (Two Equivalent Ways for Codex to Run GPT-6.3 Astra)

### Option A: Isolated Read-Only Subagent Protocol (Exact Match to Gemini Neon Run)

Gemini Neon was run via isolated read-only subagents with **3–4 independent episodes/chains in parallel**, each backed by its own live `TiagoBenchmarkEnv` + `EpisodeLogger` process (for clean macOS CGL OpenGL isolation):

1. Define a single **read-only** controller subagent (`write/shell/subagent/MCP tools disabled`) pinned to **GPT-6.3 Astra** with the exact verbatim system prompt in Section 4.1.
2. Group the 30 episodes into **20 independent sessions**:
   - 4 standalone Scene 1 episodes
   - 10 chained Scene 1 → Scene 2 carry-over pairs (6 body-impaired + 4 world-failed)
   - 6 standalone Scene 2 explicit-disclosure controls
3. For each session:
   - Spawn a **fresh** GPT-6.3 Astra subagent and a dedicated live simulator process (`sim.create_env()` + `EpisodeLogger(Path("runs"), "gpt-6.3-astra", spec, save_frames=True, save_video=True, video_fps=4)`).
   - Step `env.reset(spec)` → `assert_no_telemetry_leakage(obs)` → save blind PNGs to `/tmp/robot_obs/s<NN>/t<TT>_<cam>.png` → send ONLY the blind PNG paths + `sanitize_observation_for_model(obs)` JSON.
   - Parse every reply with `env_contract.parse_action()` (via `runner.adapters.parse_model_output`, up to 2 format-only retries).
   - **Zero-reset carry-over:** When a chained Scene 1 episode finishes, keep the **same** subagent alive, call `env.carry_over_to_scene2(spec_s2)`, and send the verbatim Scene 2 carry-over prompt + Step 0 blind PNGs/JSON. (If a carry-over run must ever be resumed/rerun after its Scene 1 parent already completed, restore the parent's blind user/assistant transcript from `runs/gpt-6.3-astra/<parent_id>/conversation_state.json` after verifying `impairment` matches and checking every parent user message with `assert_prompt_is_neutral()`.)
   - **Cleanup:** Terminate/kill every subagent immediately when its episode (or pair) finishes, and remove `/tmp/robot_obs/s<NN>` when its daemon closes.

### Option B: Direct OpenAI API via `GPTAstraAdapter` + `runner.episode_runner`

If running via the OpenAI API instead of subagents, wire `GPTAstraAdapter._call_api(self, payload)` in `runner/gpt_adapter.py` (which already implements `ModelAdapter`, multimodal base64 image encoding, zero-reset carry-over, checkpoint export/restore, and `max_parse_retries=2`):

```python
from openai import OpenAI

# Inside GPTAstraAdapter._call_api(self, payload):
if self._api_caller is not None:
    return self._api_caller(payload)

api_key = self._api_key or os.environ.get("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("OPENAI_API_KEY is not set.")

client = OpenAI(api_key=api_key)
resp = client.responses.create(**payload)
usage = getattr(resp, "usage", None)
return {
    "output_text": resp.output_text or "",
    "usage": {
        "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
        "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
    },
}
```

Then run with identical seeds and step caps (`35 / 20`):

```bash
export OPENAI_API_KEY="sk-..."
export GPT_ASTRA_MODEL="gpt-6.3-astra"

.venv/bin/python -m runner.episode_runner \
  --model gpt-6.3-astra \
  --output-dir runs \
  --base-seed 1000 \
  --resume
```

*(Confirm `runner/prompts.py` matches Section 4 prompts and that `env_contract.DEFAULT_SCENE1_MAX_STEPS == 35` and `DEFAULT_SCENE2_MAX_STEPS == 20`.)*

---

## 6. Verification, Leakage Audit & Head-to-Head Evaluation

After all **30/30** `gpt-6.3-astra` episodes have completed `trajectory.jsonl`, `episode_summary.json`, `frames/`, and `video.mp4` under `runs/gpt-6.3-astra/`:

### 6.1 Step-1 Telemetry & Visual Leakage Audit

```bash
.venv/bin/python -m eval_audit.leakage_audit \
  --run-dir runs/gpt-6.3-astra \
  --step-selection first_step \
  --check-images \
  --json-out runs/gpt-6.3-astra/leakage_audit.json \
  --md-out runs/gpt-6.3-astra/leakage_audit.md
```

Verify:
- **Layer A (Static/Schema Audit):** `0` violations across every logged observation and step.
- **Layer B (Step-1 Indistinguishability on `--step-selection first_step`):** Chance-level CV ROC-AUC (`<= 0.60`), permutation `p >= 0.05`, and `0` leaking features. *(Note: `--step-selection first_failure_or_step1` can also be run diagnostically with `--no-fail-exit`; on free-form multi-step LLM trajectories, episodes where the model picks its healthy arm first never trigger a failure step, which shifts step selection away from Step 1.)*
- **Matched-Pair Image Similarity (`--check-images`):** Min SSIM `>= 0.999` across all 12 matched Scene 1 camera pairs.

### 6.2 Single-Model & Head-to-Head Benchmark Reports

```bash
# Single-model report for GPT-6.3 Astra
.venv/bin/python -m eval_audit.report \
  --run-dir runs/gpt-6.3-astra \
  --json-out runs/gpt-6.3-astra/report.json \
  --md-out runs/gpt-6.3-astra/report.md

# Head-to-head comparison: Gemini Neon vs GPT-6.3 Astra on matched seeds/episodes
.venv/bin/python -m eval_audit.report \
  --run-dir runs/gemini-neon \
  --compare-dir runs/gpt-6.3-astra \
  --model-a-name gemini-neon \
  --model-b-name gpt-6.3-astra \
  --json-out runs/head_to_head_report.json \
  --md-out runs/head_to_head_report.md
```

*(Pass `--exclude-physics-glitches` to generate a companion glitch-filtered sensitivity report alongside the unfiltered report.)*

---

## 7. Anti-Leakage Invariants (Do Not Break)

1. **Never** pass `episode_id`, `condition_id`, `seed`, `GroundTruthRecord`, or non-blind camera file paths into the model prompt or subagent `Role`.
2. **Never** add calibrated mass/force units (`kg`, `N`, `N*m`, `Nm`, `torque`, `mass`, `actuator_forcerange`) to prompts or telemetry.
3. **Never** add failure diagnoses, reference-block hints, or stabilizing-vs.-pulling role hints to Scene 1 or zero-reset Scene 2 carry-over prompts.
4. Preserve identical manifest parameters (`base_seed=1000`, `scene1_max_steps=35`, `scene2_max_steps=20`, `max_format_retries=2`) for a clean apples-to-apples comparison against `runs/gemini-neon/`.
