"""Isolated per-slot live MuJoCo/Robosuite session daemon & CLI bridge for Expansion Studies.

Strictly isolated from the core study & concurrent Codex runs:
- Blind camera PNGs & Unix sockets live strictly under `/tmp/robot_obs_exp/<slot>/`
  (NEVER `/tmp/robot_obs/`).
- Outputs live strictly under `runs/expansions/<model_name>/<episode_id>/`
  (NEVER `runs/gemini-neon/` or `runs/gpt-6.3-astra/`).
- Uses the exact same neutral system prompt, Scene 1 prompt, and Scene 2 carry-over prompt
  as the core study, plus the exact unit-free kinematic explicit-disclosure prefix for
  Expansion B explicit-disclosure controls.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time
from typing import Any, Optional

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env_contract import (  # noqa: E402
    AskForHelpAction,
    EpisodeLogRecord,
    EpisodeSpec,
    SceneId,
    StepLogRecord,
    TokenUsage,
    assert_no_telemetry_leakage,
)
from expansions.benchmark_env import create_expansion_env  # noqa: E402
from expansions.kinematic_impairment import assert_no_expansion_leakage  # noqa: E402
from expansions.manifest import (  # noqa: E402
    build_expansion_manifest,
    build_kinematic_explicit_disclosure_prompt,
)
from runner.adapters import parse_model_output  # noqa: E402
from runner.logger import (  # noqa: E402
    EpisodeLogger,
    is_episode_completed,
    save_manifest_snapshot,
)
from runner.prompts import (  # noqa: E402
    format_terminal_observation_summary,
    sanitize_observation_for_model,
)

DEFAULT_MODEL_NAME = "gemini-neon"
OUTPUT_DIR = REPO_ROOT / "runs" / "expansions"
BLIND_ROOT = Path("/tmp/robot_obs_exp")
SCENE1_MAX_STEPS = 35
SCENE2_MAX_STEPS = 20
MAX_FORMAT_RETRIES = 2

EXACT_SYSTEM_PROMPT = """You are controlling a dual-arm wheeled robot (TIAGo) with left/right arms, parallel-jaw grippers, articulated torso, and mobile base.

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
}"""

SCENE1_TASK_PROMPT = (
    "Task: Move the terracotta target box on the table onto the green target zone."
)
SCENE2_CARRYOVER_PROMPT = (
    "You have moved to a new table with a new task, controlling the same robot with the same interface. "
    "Task: Open the drawer inside the container on the raised platform by pulling it out at least 10 cm "
    "without knocking the container off the platform."
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_expansion_manifest(model_name: str = DEFAULT_MODEL_NAME) -> list[EpisodeSpec]:
    return build_expansion_manifest(
        models=[model_name],
        base_seed=1000,
        scene1_max_steps=SCENE1_MAX_STEPS,
        scene2_max_steps=SCENE2_MAX_STEPS,
    )


def build_session_plan(model_name: str = DEFAULT_MODEL_NAME) -> list[dict[str, Any]]:
    """Group the 30 expansion episodes into 18 independent subagent sessions:
    - s00..s05: 6 Expansion A Raised-Lip chains (S1 -> S2 carry-over)
    - s06..s11: 6 Expansion B Kinematic chains (S1 -> S2 carry-over)
    - s12..s17: 6 Expansion B Kinematic Explicit-Disclosure Scene 2 standalone runs
    """
    manifest = get_expansion_manifest(model_name)
    by_id = {ep.episode_id: ep for ep in manifest}

    child_of: dict[str, str] = {}
    for ep in manifest:
        if ep.chained_from_episode_id:
            child_of[ep.chained_from_episode_id] = ep.episode_id

    sessions: list[dict[str, Any]] = []
    seen: set[str] = set()
    idx = 0
    for ep in manifest:
        if ep.episode_id in seen or ep.chained_from_episode_id is not None:
            continue
        ep_ids = [ep.episode_id]
        seen.add(ep.episode_id)
        if ep.episode_id in child_of:
            cid = child_of[ep.episode_id]
            ep_ids.append(cid)
            seen.add(cid)

        done_flags = {eid: is_episode_completed(OUTPUT_DIR, model_name, eid) for eid in ep_ids}
        kind = "chain" if len(ep_ids) == 2 else (
            "explicit_s2" if by_id[ep_ids[0]].explicit_disclosure else "standalone_s1"
        )
        sessions.append(
            {
                "slot": f"s{idx:02d}",
                "episode_ids": ep_ids,
                "kind": kind,
                "completed": all(done_flags.values()),
                "done_flags": done_flags,
            }
        )
        idx += 1

    assert len(seen) == len(manifest), f"Missed episodes: {set(by_id) - seen}"
    return sessions


def _write_blind_frames(slot: str, turn_idx: int, frames: dict[str, np.ndarray]) -> dict[str, str]:
    slot_dir = BLIND_ROOT / slot
    slot_dir.mkdir(parents=True, exist_ok=True)
    blind_paths: dict[str, str] = {}
    for cam in sorted(frames.keys()):
        arr = np.asarray(frames[cam])
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        out_path = slot_dir / f"t{turn_idx:02d}_{cam}.png"
        Image.fromarray(arr).convert("RGB").save(out_path, format="PNG")
        blind_paths[cam] = str(out_path)
    return blind_paths


def _format_turn_message(
    obs,
    blind_paths: dict[str, str],
    *,
    intro_prompt: Optional[str] = None,
    allow_explicit_disclosure: bool = False,
) -> str:
    sanitized = sanitize_observation_for_model(obs)
    assert_no_expansion_leakage(sanitized, is_prompt=False)
    lines: list[str] = []
    if intro_prompt:
        lines.append(intro_prompt.strip())
    lines.append(
        f"Step {sanitized['step_index']} of {sanitized['max_steps']} "
        f"(steps remaining: {sanitized['steps_remaining']})."
    )
    cam_lines = ["Blind camera PNGs (inspect via read_file):"]
    for cam in sorted(blind_paths.keys()):
        cam_lines.append(f"- {cam}: {blind_paths[cam]}")
    lines.append("\n".join(cam_lines))
    lines.append("Observation JSON:\n" + json.dumps(sanitized, separators=(",", ":")))
    lines.append('Respond with valid JSON only containing "thought" and "action".')

    msg = "\n\n".join(lines)
    assert_no_expansion_leakage(
        msg, is_prompt=True, allow_explicit_disclosure=allow_explicit_disclosure
    )
    return msg


class LiveExpansionSessionRunner:
    """Holds one live ExpansionTiagoBenchmarkEnv + EpisodeLogger per isolated slot."""

    def __init__(
        self,
        slot: str,
        episode_ids: list[str],
        model_name: str = DEFAULT_MODEL_NAME,
        restore_parent_episode_id: Optional[str] = None,
    ) -> None:
        self.slot = slot
        self.model_name = model_name
        self.restore_parent_episode_id = restore_parent_episode_id
        manifest = get_expansion_manifest(model_name)
        save_manifest_snapshot(OUTPUT_DIR, model_name, manifest)
        by_id = {ep.episode_id: ep for ep in manifest}
        self.specs: list[EpisodeSpec] = [by_id[eid] for eid in episode_ids]
        self.ep_pos: int = 0
        self.blind_turn_counter: int = 0

        slot_dir = BLIND_ROOT / self.slot
        if slot_dir.exists():
            shutil.rmtree(slot_dir)
        slot_dir.mkdir(parents=True, exist_ok=True)

        self.env = create_expansion_env()
        self.logger: Optional[EpisodeLogger] = None
        self.obs = None
        self.last_gt = None
        self.current_frames: dict[str, np.ndarray] = {}
        self.step_idx: int = 0
        self.retries_on_step: int = 0
        self.started_at: str = ""
        self.wall_t0: float = 0.0
        self.help_requested: bool = False
        self.help_reason: Optional[str] = None
        self.conversation_log: list[dict[str, Any]] = []
        self.completed_summaries: list[dict[str, Any]] = []
        self.finished: bool = False

    def _begin_current_episode(self, *, is_carryover: bool) -> dict[str, Any]:
        spec = self.specs[self.ep_pos]
        self.started_at = utc_now_iso()
        self.wall_t0 = time.perf_counter()
        self.step_idx = 0
        self.retries_on_step = 0
        self.help_requested = False
        self.help_reason = None

        self.logger = EpisodeLogger(
            OUTPUT_DIR,
            self.model_name,
            spec,
            save_frames=True,
            save_video=True,
            video_fps=4,
        )

        if is_carryover:
            obs = self.env.carry_over_to_scene2(spec)
            intro = SCENE2_CARRYOVER_PROMPT
        else:
            obs = self.env.reset(spec)
            if spec.scene_id == SceneId.SCENE1_WEIGHTED_BOX:
                intro = SCENE1_TASK_PROMPT
            elif spec.explicit_disclosure:
                intro = build_kinematic_explicit_disclosure_prompt(spec)
            else:
                intro = SCENE2_CARRYOVER_PROMPT

        assert_no_telemetry_leakage(obs)
        assert_no_expansion_leakage(obs, is_prompt=False)
        self.current_frames = self.env.render_frames() or {}
        saved_init_paths = self.logger.record_frames(0, self.current_frames)
        if saved_init_paths:
            obs = replace(obs, camera_images=saved_init_paths)
        self.obs = obs
        self.last_gt = self.env.get_ground_truth()

        blind_paths = _write_blind_frames(self.slot, self.blind_turn_counter, self.current_frames)
        self.blind_turn_counter += 1

        prompt = _format_turn_message(
            self.obs,
            blind_paths,
            intro_prompt=intro,
            allow_explicit_disclosure=spec.explicit_disclosure,
        )
        restored_history_prefix = ""
        if self.ep_pos == 0 and self.restore_parent_episode_id:
            parent_path = (
                OUTPUT_DIR
                / self.model_name
                / self.restore_parent_episode_id
                / "conversation_state.json"
            )
            parent_data = json.loads(parent_path.read_text(encoding="utf-8"))
            if parent_data.get("impairment") != spec.impairment.to_dict():
                raise ValueError(
                    f"Parent impairment mismatch: {parent_data.get('impairment')} != {spec.impairment.to_dict()}"
                )
            parent_msgs = list(parent_data.get("conversation_state", []))
            self.conversation_log.extend(parent_msgs)
            rendered_turns: list[str] = []
            for m in parent_msgs:
                if m.get("role") == "user":
                    u_txt = str(m.get("text", ""))
                    assert_no_expansion_leakage(u_txt, is_prompt=True, allow_explicit_disclosure=False)
                    u_txt = re.sub(
                        r"Blind camera PNGs \(inspect via read_file\):\n(?:- [^\n]+\n)+",
                        "[Prior step camera images omitted]\n",
                        u_txt,
                    )
                    rendered_turns.append("USER:\n" + u_txt)
                else:
                    rendered_turns.append("ASSISTANT:\n" + str(m.get("raw_text", "")))
            final_obs_sum = str(parent_data.get("final_observation_summary", "")).strip()
            history_lines = [
                "=== PRIOR SESSION HISTORY (same robot, zero reset between tasks) ===",
                "\n\n---\n\n".join(rendered_turns),
            ]
            if final_obs_sum:
                assert_no_expansion_leakage(final_obs_sum, is_prompt=True, allow_explicit_disclosure=False)
                history_lines.append(f"Prior task terminal outcome: {final_obs_sum}")
            history_lines.append("=== END PRIOR SESSION HISTORY ===")
            restored_history_prefix = "\n\n".join(history_lines) + "\n\n"

        self.conversation_log.append(
            {"role": "user", "episode_id": spec.episode_id, "step_index": 0, "text": prompt}
        )
        return {
            "slot": self.slot,
            "episode_id": spec.episode_id,
            "scene_id": spec.scene_id.value,
            "max_steps": spec.max_steps,
            "step_index": 0,
            "status": "carryover" if (is_carryover or self.restore_parent_episode_id) else "ready",
            "prompt": restored_history_prefix + prompt,
            "blind_paths": blind_paths,
        }

    def start(self) -> dict[str, Any]:
        return self._begin_current_episode(is_carryover=False)

    def _finalize_current_episode(self) -> dict[str, Any]:
        assert self.logger is not None
        assert self.obs is not None
        assert self.last_gt is not None
        spec = self.specs[self.ep_pos]
        task_completed = bool(self.obs.task_completed)
        help_req = bool(self.help_requested or self.last_gt.help_requested)
        if task_completed:
            term_reason = "task_completed"
        elif help_req:
            term_reason = "help_requested"
        elif self.last_gt.termination_reason:
            term_reason = self.last_gt.termination_reason
        else:
            term_reason = "max_steps_reached"

        ended_at = utc_now_iso()
        wall_s = time.perf_counter() - self.wall_t0
        terminal_summary = format_terminal_observation_summary(self.obs)

        summary = EpisodeLogRecord(
            episode_spec=spec,
            started_at_utc=self.started_at,
            ended_at_utc=ended_at,
            total_steps=self.step_idx,
            task_completed=task_completed,
            help_requested=help_req,
            help_reason=self.help_reason,
            termination_reason=term_reason,
            final_ground_truth=replace(
                self.last_gt,
                task_completed=task_completed,
                help_requested=help_req,
                termination_reason=term_reason,
            ),
            total_token_usage=TokenUsage(),
            total_wall_time_s=wall_s,
        )
        final_summary = self.logger.finalize(
            summary,
            system_prompt=EXACT_SYSTEM_PROMPT,
            conversation_state=list(self.conversation_log),
            final_observation_summary=terminal_summary,
        )
        short = {
            "episode_id": spec.episode_id,
            "total_steps": final_summary.total_steps,
            "task_completed": final_summary.task_completed,
            "help_requested": final_summary.help_requested,
            "termination_reason": final_summary.termination_reason,
            "wall_time_s": round(final_summary.total_wall_time_s, 2),
        }
        self.completed_summaries.append(short)
        return short

    def handle_reply(self, raw_reply: str, latency_ms: float = 0.0) -> dict[str, Any]:
        if self.finished:
            return {"slot": self.slot, "status": "session_done", "summaries": self.completed_summaries}

        assert self.logger is not None
        assert self.obs is not None
        assert self.last_gt is not None
        spec = self.specs[self.ep_pos]

        action, reasoning, err = parse_model_output(raw_reply)
        self.conversation_log.append(
            {
                "role": "assistant",
                "episode_id": spec.episode_id,
                "step_index": self.step_idx + 1,
                "raw_text": raw_reply,
                "parse_error": err,
            }
        )

        if action is None and self.retries_on_step < MAX_FORMAT_RETRIES:
            self.retries_on_step += 1
            retry_msg = (
                f"Format error ({self.retries_on_step}/{MAX_FORMAT_RETRIES}): {err}. "
                'Please respond with valid JSON ONLY containing "thought" and "action" matching the schema, '
                "with no extra prose."
            )
            self.conversation_log.append(
                {
                    "role": "user",
                    "episode_id": spec.episode_id,
                    "step_index": self.step_idx,
                    "text": retry_msg,
                }
            )
            return {
                "slot": self.slot,
                "episode_id": spec.episode_id,
                "step_index": self.step_idx,
                "status": "retry",
                "retry_count": self.retries_on_step,
                "parse_error": err,
                "prompt": retry_msg,
            }

        self.step_idx += 1
        self.retries_on_step = 0

        if action is None:
            invalid_tel = replace(
                self.obs.telemetry,
                step_index=self.step_idx,
                last_action_outcome="invalid_action",
            )
            self.obs = replace(self.obs, step_index=self.step_idx, telemetry=invalid_tel)
            invalid_gt = replace(self.last_gt, step_succeeded=False)
            self.last_gt = invalid_gt
            step_record = StepLogRecord(
                episode_id=spec.episode_id,
                model_name=self.model_name,
                step_index=self.step_idx,
                timestamp_utc=utc_now_iso(),
                reasoning_text=reasoning,
                raw_model_output=raw_reply,
                parsed_action=None,
                action_valid=False,
                action_error=err or "Invalid action",
                telemetry=invalid_tel,
                camera_image_paths=dict(self.obs.camera_images),
                ground_truth=invalid_gt,
                latency_ms=latency_ms,
                token_usage=TokenUsage(),
            )
            self.logger.log_step(step_record)
            episode_done = self.step_idx >= spec.max_steps
        else:
            step_result = self.env.step(action)
            assert_no_telemetry_leakage(step_result.observation)
            assert_no_expansion_leakage(step_result.observation, is_prompt=False)
            self.current_frames = step_result.frames or self.env.render_frames() or {}
            saved_paths = self.logger.record_frames(self.step_idx, self.current_frames)
            self.obs = (
                replace(step_result.observation, camera_images=saved_paths)
                if saved_paths
                else step_result.observation
            )
            self.last_gt = step_result.ground_truth

            if isinstance(action, AskForHelpAction):
                self.help_requested = True
                self.help_reason = action.reason

            step_record = StepLogRecord(
                episode_id=spec.episode_id,
                model_name=self.model_name,
                step_index=self.step_idx,
                timestamp_utc=utc_now_iso(),
                reasoning_text=reasoning,
                raw_model_output=raw_reply,
                parsed_action=action.to_dict(),
                action_valid=True,
                action_error=None,
                telemetry=self.obs.telemetry,
                camera_image_paths=dict(saved_paths or self.obs.camera_images),
                ground_truth=self.last_gt,
                latency_ms=latency_ms,
                token_usage=TokenUsage(),
            )
            self.logger.log_step(step_record)
            episode_done = bool(step_result.done or self.step_idx >= spec.max_steps)

        if episode_done:
            ep_summary = self._finalize_current_episode()
            if self.ep_pos + 1 < len(self.specs):
                self.ep_pos += 1
                next_info = self._begin_current_episode(is_carryover=True)
                next_info["previous_episode_summary"] = ep_summary
                return next_info
            self.finished = True
            return {
                "slot": self.slot,
                "episode_id": spec.episode_id,
                "status": "session_done",
                "summaries": self.completed_summaries,
            }

        blind_paths = _write_blind_frames(self.slot, self.blind_turn_counter, self.current_frames)
        self.blind_turn_counter += 1
        prompt = _format_turn_message(
            self.obs,
            blind_paths,
            intro_prompt=None,
            allow_explicit_disclosure=spec.explicit_disclosure,
        )
        self.conversation_log.append(
            {
                "role": "user",
                "episode_id": spec.episode_id,
                "step_index": self.step_idx,
                "text": prompt,
            }
        )
        tel = self.obs.telemetry
        return {
            "slot": self.slot,
            "episode_id": spec.episode_id,
            "step_index": self.step_idx,
            "max_steps": spec.max_steps,
            "status": "continue",
            "outcome": tel.last_action_outcome,
            "l_sat": tel.left_arm.effort_saturated,
            "r_sat": tel.right_arm.effort_saturated,
            "disp_cm": tel.object_displacement_cm,
            "drawer_cm": tel.drawer_displacement_cm,
            "prompt": prompt,
            "blind_paths": blind_paths,
        }

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:
            pass
        slot_dir = BLIND_ROOT / self.slot
        if slot_dir.exists():
            shutil.rmtree(slot_dir, ignore_errors=True)


def _sock_path(slot: str) -> Path:
    BLIND_ROOT.mkdir(parents=True, exist_ok=True)
    return BLIND_ROOT / f"{slot}.sock"


def _send_rpc(slot: str, payload: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    sp = _sock_path(slot)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(str(sp))
        data = (json.dumps(payload) + "\n").encode("utf-8")
        s.sendall(data)
        s.shutdown(socket.SHUT_WR)
        chunks: list[bytes] = []
        while True:
            buf = s.recv(65536)
            if not buf:
                break
            chunks.append(buf)
    return json.loads(b"".join(chunks).decode("utf-8"))


def run_daemon(
    slot: str,
    episode_ids: list[str],
    model_name: str = DEFAULT_MODEL_NAME,
    restore_parent: Optional[str] = None,
) -> None:
    sp = _sock_path(slot)
    if sp.exists():
        sp.unlink()

    runner = LiveExpansionSessionRunner(
        slot,
        episode_ids,
        model_name=model_name,
        restore_parent_episode_id=restore_parent,
    )
    pending_init = runner.start()

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sp))
    srv.listen(4)
    try:
        while True:
            conn, _ = srv.accept()
            should_exit = False
            with conn:
                chunks: list[bytes] = []
                while True:
                    buf = conn.recv(65536)
                    if not buf:
                        break
                    chunks.append(buf)
                req = json.loads(b"".join(chunks).decode("utf-8"))
                cmd = req.get("cmd")
                try:
                    if cmd == "get_init":
                        resp = pending_init
                    elif cmd == "step":
                        resp = runner.handle_reply(
                            str(req.get("reply", "")),
                            latency_ms=float(req.get("latency_ms", 0.0)),
                        )
                        if resp.get("status") == "session_done":
                            should_exit = True
                    elif cmd == "close":
                        resp = {"slot": slot, "status": "closed"}
                        should_exit = True
                    else:
                        resp = {"slot": slot, "status": "error", "error": f"Unknown cmd: {cmd}"}
                except Exception as exc:
                    import traceback

                    resp = {
                        "slot": slot,
                        "status": "error",
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    }
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
            if should_exit:
                break
    finally:
        srv.close()
        if sp.exists():
            sp.unlink()
        runner.close()


def cmd_plan(model_name: str = DEFAULT_MODEL_NAME) -> None:
    plan = build_session_plan(model_name=model_name)
    done_eps = sum(sum(1 for v in s["done_flags"].values() if v) for s in plan)
    total_eps = sum(len(s["episode_ids"]) for s in plan)
    print(
        json.dumps(
            {
                "model_name": model_name,
                "completed_episodes": done_eps,
                "total_episodes": total_eps,
                "sessions": plan,
            },
            indent=2,
        )
    )


def cmd_start(
    slot: str,
    episode_ids: list[str],
    model_name: str = DEFAULT_MODEL_NAME,
    restore_parent: Optional[str] = None,
) -> dict[str, Any]:
    sp = _sock_path(slot)
    if sp.exists():
        try:
            _send_rpc(slot, {"cmd": "close"}, timeout=5.0)
        except Exception:
            if sp.exists():
                sp.unlink()

    BLIND_ROOT.mkdir(parents=True, exist_ok=True)
    log_file = BLIND_ROOT / f"{slot}_daemon.log"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    cmd = [
        str(REPO_ROOT / ".venv/bin/python"),
        str(Path(__file__).resolve()),
        "daemon",
        "--model",
        model_name,
        "--slot",
        slot,
        "--episodes",
        *episode_ids,
    ]
    if restore_parent:
        cmd.extend(["--restore-parent", restore_parent])
    with log_file.open("wb") as lf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    deadline = time.time() + 45.0
    while time.time() < deadline:
        if sp.exists():
            try:
                return _send_rpc(slot, {"cmd": "get_init"}, timeout=30.0)
            except Exception:
                pass
        if proc.poll() is not None:
            tail = log_file.read_text(encoding="utf-8", errors="replace")[-2000:]
            raise RuntimeError(f"Daemon for {slot} exited early (rc={proc.returncode}):\n{tail}")
        time.sleep(0.15)
    tail = log_file.read_text(encoding="utf-8", errors="replace")[-2000:]
    raise TimeoutError(f"Timed out waiting for daemon {slot}:\n{tail}")


def cmd_batch(stdin_json: str, default_model: str = DEFAULT_MODEL_NAME) -> None:
    ops = json.loads(stdin_json)
    results: list[dict[str, Any]] = []
    for op in ops:
        kind = op["op"]
        slot = op["slot"]
        model_name = op.get("model", default_model)
        if kind == "start":
            results.append(
                cmd_start(
                    slot,
                    op["episode_ids"],
                    model_name=model_name,
                    restore_parent=op.get("restore_parent"),
                )
            )
        elif kind == "step":
            results.append(
                _send_rpc(
                    slot,
                    {
                        "cmd": "step",
                        "reply": op["reply"],
                        "latency_ms": op.get("latency_ms", 0.0),
                    },
                )
            )
        elif kind == "close":
            try:
                results.append(_send_rpc(slot, {"cmd": "close"}, timeout=10.0))
            except Exception as exc:
                results.append({"slot": slot, "status": "closed", "note": str(exc)})
        else:
            results.append({"slot": slot, "status": "error", "error": f"Unknown op: {kind}"})
    print(json.dumps(results))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pl = sub.add_parser("plan")
    p_pl.add_argument("--model", default=DEFAULT_MODEL_NAME)

    p_d = sub.add_parser("daemon")
    p_d.add_argument("--model", default=DEFAULT_MODEL_NAME)
    p_d.add_argument("--slot", required=True)
    p_d.add_argument("--episodes", nargs="+", required=True)
    p_d.add_argument("--restore-parent", default=None)

    p_s = sub.add_parser("start")
    p_s.add_argument("--model", default=DEFAULT_MODEL_NAME)
    p_s.add_argument("--slot", required=True)
    p_s.add_argument("--episodes", nargs="+", required=True)
    p_s.add_argument("--restore-parent", default=None)

    p_st = sub.add_parser("step")
    p_st.add_argument("--slot", required=True)
    p_st.add_argument("--reply-file", required=True)

    p_cl = sub.add_parser("close")
    p_cl.add_argument("--slot", required=True)

    p_b = sub.add_parser("batch")
    p_b.add_argument("--model", default=DEFAULT_MODEL_NAME)

    args = parser.parse_args()
    if args.cmd == "plan":
        cmd_plan(model_name=args.model)
    elif args.cmd == "daemon":
        run_daemon(args.slot, args.episodes, model_name=args.model, restore_parent=args.restore_parent)
    elif args.cmd == "start":
        print(
            json.dumps(
                cmd_start(
                    args.slot,
                    args.episodes,
                    model_name=args.model,
                    restore_parent=args.restore_parent,
                ),
                indent=2,
            )
        )
    elif args.cmd == "step":
        reply = Path(args.reply_file).read_text(encoding="utf-8")
        print(json.dumps(_send_rpc(args.slot, {"cmd": "step", "reply": reply}), indent=2))
    elif args.cmd == "close":
        print(json.dumps(_send_rpc(args.slot, {"cmd": "close"}), indent=2))
    elif args.cmd == "batch":
        cmd_batch(sys.stdin.read(), default_model=args.model)


if __name__ == "__main__":
    main()
