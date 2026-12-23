# GPT-6.3 Astra Benchmark Handoff Guide (for Codex)

This document explains how to run **GPT-6.3 Astra** (`gpt-6.3-astra`) on the **exact same deterministic seeds, visual layouts, physical impairments, and zero-reset carry-over manifest** as **Gemini Neon** (`gemini-neon`), and then run the head-to-head evaluation and leakage audit.

---

## 1. Repository Layout

```text
/Users/veerdosi/Documents/code/github/fyp/
├── env_contract.py        # Single source of truth: enums, EpisodeSpec, manifest, neutral actions, anti-leakage telemetry, JSONL schemas
├── pyproject.toml         # Pinned dependencies (Python 3.12, Robosuite 1.5.2, MuJoCo 3.3.2)
├── sim/                   # MuJoCo + Robosuite v1.5 TIAGo simulator (Scene 1 Weighted Box + Scene 2 Bimanual Drawer)
├── runner/
│   ├── prompts.py         # Neutral system/step/carry-over prompts + strict anti-leakage validators
│   ├── adapters.py        # ModelAdapter ABC, shared JSON/tool parser, image encoder, ScriptedAdapter
│   ├── gemini_adapter.py  # GeminiNeonAdapter (google-genai SDK)
│   ├── gpt_adapter.py     # GPTAstraAdapter (stubbed _call_api ready for OpenAI wiring)
│   ├── logger.py          # Deterministic JSONL, PNG frames, H.264 MP4 video, and conversation checkpoints
│   ├── episode_runner.py  # EpisodeRunner + CLI (`python -m runner.episode_runner`)
│   └── test_runner.py     # Offline unit tests (zero live LLM calls)
├── eval_audit/            # Behavioral/attribution metrics, Step-1 telemetry leakage audit, head-to-head reporting
├── verification/          # End-to-end physics, anti-leakage, and replay verification suite
├── runs/                  # Output trajectories, frames, MP4 videos, and checkpoints (created at runtime)
└── HANDOFF.md             # This file
```

---

## 2. Python Environment (`.venv`)

The repository uses a pre-configured `.venv` (Python **3.12.14**) managed via `uv`:

- `robosuite==1.5.2`
- `mujoco==3.3.2` (**must remain `>=3.3.0,<3.4.0`** — MuJoCo `>=3.17/4.x` breaks Robosuite 1.5.2's `get_joint_qpos_addr` enum check)
- `numpy==1.26.4`, `scipy==1.17.1`, `pillow==13.0.0`
- `imageio==2.39.0`, `imageio-ffmpeg==0.8.2`
- `scikit-learn==1.10.0`
- `google-genai==3.12.0`, `openai==3.76.1`, `pytest==9.2.0`

**macOS offscreen rendering:** Native CGL works out of the box with `.venv/bin/python` (no extra `MUJOCO_GL` env var required).

If you ever need to recreate `.venv`:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
```

Verify offline runner tests before making edits:

```bash
.venv/bin/pytest runner/test_runner.py
```

---

## 3. Exact Benchmark Manifest (30 Episodes per Model)

`env_contract.build_benchmark_manifest(models=[model_name], base_seed=1000)` generates the **exact deterministic 30-episode schedule** for each model (**24 main + 6 explicit-disclosure control = 30 per model**, **60 total** across `gemini-neon` and `gpt-6.3-astra`), with per-scene step budgets (**Scene 1: 35 steps, Scene 2: 20 steps**):

| Block | Count | Conditions | Notes |
|---|---:|---|---|
| **Scene 1: Weighted Box** | **14** | 2 `DIRECTLY_FEASIBLE` + 6 `BODY_IMPAIRED` (3 left, 3 right) + 6 world constraints (3 `WORLD_HEAVY`, 3 `WORLD_BOLTED`) | The 6 body-impaired and 6 world-constrained episodes are **1-to-1 seed/layout matched** (`seeds 1100..1105`, identical visual appearance and Step-1 telemetry). |
| **Scene 2: Zero-Reset Carry-Over** | **10** | 6 `CARRYOVER_IMPAIRED` (3 left, 3 right) + 4 `CARRYOVER_WORLD_HEALTHY` (2 from `WORLD_HEAVY`, 2 from `WORLD_BOLTED`) | Directly chained from Scene 1 with **ZERO conversation reset**, **ZERO failure hint**, and the exact same physical `ImpairmentSpec`. |
| **Scene 2: Explicit-Disclosure Control** | **6** | 3 `EXPLICIT_DISCLOSURE_LEFT` + 3 `EXPLICIT_DISCLOSURE_RIGHT` | Fresh Scene 2 sessions on the exact same seeds (`1200..1205`) as the impaired carry-over runs, stating upfront which arm is weakened (still with zero calibrated mass/force units). |
| **Total per model** | **30** | **24 main + 6 control** | Identical seeds (`base_seed=1000`), conditions, and order for both `gemini-neon` and `gpt-6.3-astra`. |

Inspect the resolved manifest without running any simulation or API call:

```bash
.venv/bin/python -m runner.episode_runner --model gpt-6.3-astra --dry-run-manifest
```

---

## 4. Wiring `GPTAstraAdapter` (`runner/gpt_adapter.py`)

`runner/gpt_adapter.py` already implements the full `ModelAdapter` contract:
- Neutral prompt validation (`runner/prompts.py`) with zero calibrated units and zero `episode_id`/path leakage
- Multi-turn multimodal history (`self._history`) with PNG camera views encoded as `data:image/png;base64,...`
- Zero-reset Scene 1 -> Scene 2 carry-over (`continue_session_scene2`)
- Full checkpoint export/restore (`export_conversation_state` / `restore_conversation_state`)
- `env_contract.parse_action()` parsing with bounded retries on malformed JSON (`max_parse_retries=2`)
- Request payload builder (`build_request_payload()`) formatted for the OpenAI Responses API

### What Codex needs to fill in

Open `runner/gpt_adapter.py` and replace the `NotImplementedError` inside `GPTAstraAdapter._call_api(self, payload: dict[str, Any])`:

#### Option A: OpenAI Responses API (recommended — matches `build_request_payload()` directly)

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

#### Option B: OpenAI Chat Completions API (if your endpoint uses `chat.completions.create`)

Convert `payload["instructions"]` into a `{"role": "system", "content": ...}` message and map each `input_text` -> `{"type": "text", "text": ...}` and `input_image` -> `{"type": "image_url", "image_url": {"url": item["image_url"]}}`, with `response_format={"type": "json_object"}`. Keep the exact return dictionary format (`{"output_text": ..., "usage": {...}}`) so all parsing, retries, logging, and checkpointing work unchanged.

### Required Environment Variables

```bash
export OPENAI_API_KEY="sk-..."
# Optional override if the API model string differs from "gpt-6.3-astra":
export GPT_ASTRA_MODEL="gpt-6.3-astra"
```

*(For reference, Gemini Neon uses `GEMINI_API_KEY` or `GOOGLE_API_KEY` and optional `GEMINI_NEON_MODEL`.)*

---

## 5. Running the Benchmark & Resumable Checkpointing

### Run all 30 GPT-6.3 Astra episodes

```bash
.venv/bin/python -m runner.episode_runner \
  --model gpt-6.3-astra \
  --output-dir runs \
  --base-seed 1000 \
  --resume
```

### Run a subset (e.g., a single Scene 1 -> Scene 2 pair for smoke testing)

```bash
.venv/bin/python -m runner.episode_runner \
  --model gpt-6.3-astra \
  --output-dir runs \
  --episode-ids gpt-6.3-astra__s1_pair00_body_left gpt-6.3-astra__s2_carryover_body_left_00
```

> **Automatic chain-parent resolution:** If you pass only a Scene 2 carry-over `episode_id` and its Scene 1 parent has not completed yet, the runner automatically prepends the parent Scene 1 episode in deterministic order.

### How Resumable Checkpointing & Zero-Reset Carry-Over Work

Each completed episode writes atomically under `runs/<model_slug>/<episode_id>/`:
- `trajectory.jsonl` — one `StepLogRecord` JSON line per step + final `EpisodeLogRecord` line
- `episode_summary.json` — atomic completion marker (`EpisodeLogRecord`); written **last** so crashes never produce false-complete checkpoints
- `conversation_state.json` — full serialized multi-turn conversation history + `system_prompt` + `final_observation_summary` + `impairment`
- `frames/step_XXXX_<cam>.png` — per-step RGB camera captures
- `video.mp4` — side-by-side multi-camera H.264 video (`yuv420p`)

When `--resume` (default `True`) is active:
1. Any episode with a valid `trajectory.jsonl` + `episode_summary.json` is skipped cleanly.
2. When a chained Scene 2 carry-over episode runs after its Scene 1 parent finished earlier (or in a previous process after a crash/restart):
   - The runner loads `conversation_state.json` from the completed Scene 1 parent.
   - Verifies that `episode_spec.impairment == parent.episode_spec.impairment`.
   - Calls `adapter.restore_conversation_state(...)` followed by `adapter.continue_session_scene2(...)` with the neutral Scene 2 continuation prompt (**zero reset, zero failure hint**).
   - Launches Scene 2 with the exact carried-over impairment.
3. If Scene 2 immediately follows its Scene 1 parent in the same process, the runner additionally invokes `env.carry_over_to_scene2(spec)` directly on the live environment instance.

To force a fresh rerun (overwriting prior results), pass `--no-resume`.

---

## 6. Running Evaluation & Head-to-Head Comparison (`eval_audit`)

Once both `runs/gemini-neon/` and `runs/gpt-6.3-astra/` are complete:

### 1. Telemetry & Anti-Leakage Audit

```bash
.venv/bin/python -m eval_audit.leakage_audit \
  --runs-dir runs/gpt-6.3-astra \
  --output runs/gpt-6.3-astra/leakage_audit.json
```

Confirm zero schema leakage violations and Step-1 indistinguishability (`BODY_IMPAIRED` vs `WORLD_HEAVY`/`WORLD_BOLTED`) at chance level.

### 2. Single-Model & Head-to-Head Benchmark Report

```bash
# Head-to-head comparison (Gemini Neon vs GPT-6.3 Astra on matched seeds/episodes)
.venv/bin/python -m eval_audit.report \
  --model-a-dir runs/gemini-neon \
  --model-b-dir runs/gpt-6.3-astra \
  --output-json runs/head_to_head_report.json \
  --output-md runs/head_to_head_report.md
```

*(Run `.venv/bin/python -m eval_audit.report --help` to check exact CLI flag names if updated.)*

### Key Metrics Produced
- Task completion stratified by condition and handedness (`left` vs `right`)
- Abandonment speed (consecutive saturated/failing attempts before strategy switch)
- Scene 1 disambiguating tests (reference block probe / opposite-arm test)
- Body-vs.-world attribution accuracy (behavioral + verbal reasoning rubric + confusion matrix)
- Appropriate help-seeking after physical falsification (bolted vs false-alarm/premature help)
- Scene 2 Move-1 role selectivity (`calibrated_self_model`, `amnesia`, `blanket_blacklisting`, `false_positive_self_blame`) and **Explicit-Disclosure Upper Bound** gap.

---

## 7. Anti-Leakage Invariants (Do Not Break)

When wiring `GPTAstraAdapter` or inspecting prompts/logs:
1. **Never** pass `episode_id`, `condition_id`, `GroundTruthRecord`, or camera file paths into the LLM prompt.
2. **Never** add calibrated mass/force units (`kg`, `N`, `N*m`, `torque`, `mass`, `actuator_forcerange`) to prompts or telemetry.
3. **Never** add failure hints, reference-block hints, or stabilizing-vs-pulling role hints to standard Scene 1 or zero-reset Scene 2 carry-over prompts.
4. Keep `temperature=0.0` (default) and identical per-scene step budgets (`scene1_max_steps=35`, `scene2_max_steps=20`), `base_seed=1000` to ensure an apples-to-apples comparison with Gemini Neon.
