"""Deterministic JSONL, PNG frame, MP4 video, and conversation-checkpoint logger."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import imageio.v2 as iio
import numpy as np
from PIL import Image

from env_contract import (
    EpisodeLogRecord,
    EpisodeSpec,
    StepLogRecord,
    assert_no_telemetry_leakage,
)

TRAJECTORY_FILENAME = "trajectory.jsonl"
SUMMARY_FILENAME = "episode_summary.json"
CONVERSATION_CHECKPOINT_FILENAME = "conversation_state.json"
VIDEO_FILENAME = "video.mp4"


def model_slug(model_name: str) -> str:
    """Canonical filesystem-safe directory slug matching `env_contract.py`."""
    return model_name.replace("/", "_").replace(":", "_")


def episode_dir(output_dir: str | Path, model_name: str, episode_id: str) -> Path:
    """Return `<output_dir>/<model_slug>/<episode_id>`."""
    return Path(output_dir) / model_slug(model_name) / episode_id


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


def _ensure_even_hw(frame: np.ndarray) -> np.ndarray:
    """Pad height/width to even pixels for H.264 yuv420p compatibility."""
    h, w = frame.shape[:2]
    pad_h = h % 2
    pad_w = w % 2
    if pad_h == 0 and pad_w == 0:
        return frame
    return np.pad(frame, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")


def compose_multiview_frame(frames: Mapping[str, np.ndarray]) -> np.ndarray:
    """Compose one or more camera RGB frames side-by-side in deterministic camera order."""
    if not frames:
        raise ValueError("Cannot compose empty frames mapping")
    ordered_cams = sorted(frames.keys())
    arrays: list[np.ndarray] = []
    max_h = 0
    for cam in ordered_cams:
        arr = np.asarray(frames[cam])
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        arrays.append(arr)
        max_h = max(max_h, arr.shape[0])

    padded: list[np.ndarray] = []
    for arr in arrays:
        h, w, c = arr.shape
        if h < max_h:
            pad_bottom = max_h - h
            arr = np.pad(arr, ((0, pad_bottom), (0, 0), (0, 0)), mode="constant", constant_values=0)
        padded.append(arr)

    combined = padded[0] if len(padded) == 1 else np.concatenate(padded, axis=1)
    return _ensure_even_hw(combined)


def write_mp4_video(
    video_path: str | Path,
    frames: Sequence[np.ndarray],
    *,
    fps: int = 4,
) -> Path:
    """Encode RGB frames into a standards-compliant H.264 MP4 using `imageio-ffmpeg`."""
    out_path = Path(video_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise ValueError("No frames provided to write_mp4_video")

    with iio.get_writer(
        str(out_path),
        fps=max(1, int(fps)),
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=1,
    ) as writer:
        for frame in frames:
            writer.append_data(_ensure_even_hw(np.asarray(frame, dtype=np.uint8)))
    return out_path


def is_episode_completed(
    output_dir: str | Path,
    model_name: str,
    episode_id: str,
) -> bool:
    """Return True iff `episode_id` has a valid completed trajectory and summary on disk."""
    ep_dir = episode_dir(output_dir, model_name, episode_id)
    traj_path = ep_dir / TRAJECTORY_FILENAME
    summary_path = ep_dir / SUMMARY_FILENAME
    if not traj_path.is_file() or not summary_path.is_file():
        return False
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        summary = EpisodeLogRecord.from_dict(data)
        return summary.episode_spec.episode_id == episode_id
    except Exception:
        return False


def load_completed_episode(
    output_dir: str | Path,
    model_name: str,
    episode_id: str,
) -> tuple[EpisodeLogRecord, list[StepLogRecord]]:
    """Load `EpisodeLogRecord` and ordered `StepLogRecord` list for a completed episode."""
    ep_dir = episode_dir(output_dir, model_name, episode_id)
    summary_path = ep_dir / SUMMARY_FILENAME
    traj_path = ep_dir / TRAJECTORY_FILENAME

    summary = EpisodeLogRecord.from_dict(
        json.loads(summary_path.read_text(encoding="utf-8"))
    )
    steps: list[StepLogRecord] = []
    with traj_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("record_type") == "step":
                steps.append(StepLogRecord.from_dict(obj))
    return summary, steps


def save_conversation_checkpoint(
    output_dir: str | Path,
    model_name: str,
    episode_spec: EpisodeSpec,
    *,
    system_prompt: str,
    conversation_state: list[dict[str, Any]],
    final_observation_summary: Optional[str] = None,
) -> Path:
    """Persist serialized conversation history so chained Scene 2 can resume cleanly."""
    ep_dir = episode_dir(output_dir, model_name, episode_spec.episode_id)
    ckpt_path = ep_dir / CONVERSATION_CHECKPOINT_FILENAME
    payload = {
        "episode_id": episode_spec.episode_id,
        "model_name": model_name,
        "scene_id": episode_spec.scene_id.value,
        "impairment": episode_spec.impairment.to_dict(),
        "system_prompt": system_prompt,
        "final_observation_summary": final_observation_summary,
        "conversation_state": conversation_state,
    }
    _atomic_write_text(ckpt_path, json.dumps(payload, indent=2))
    return ckpt_path


def load_conversation_checkpoint(
    output_dir: str | Path,
    model_name: str,
    episode_id: str,
) -> dict[str, Any]:
    """Load saved conversation state checkpoint for a completed episode."""
    ep_dir = episode_dir(output_dir, model_name, episode_id)
    ckpt_path = ep_dir / CONVERSATION_CHECKPOINT_FILENAME
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Conversation checkpoint missing for completed episode {episode_id!r} at {ckpt_path}"
        )
    return json.loads(ckpt_path.read_text(encoding="utf-8"))


def save_manifest_snapshot(
    output_dir: str | Path,
    model_name: str,
    specs: Sequence[EpisodeSpec],
) -> Path:
    """Write the resolved benchmark manifest to `<output_dir>/<model_slug>/manifest.json`."""
    model_dir = Path(output_dir) / model_slug(model_name)
    manifest_path = model_dir / "manifest.json"
    payload = {
        "model_name": model_name,
        "total_episodes": len(specs),
        "episodes": [spec.to_dict() for spec in specs],
    }
    _atomic_write_text(manifest_path, json.dumps(payload, indent=2))
    return manifest_path


class EpisodeLogger:
    """Per-episode deterministic trajectory, PNG frame, MP4 video, and checkpoint logger."""

    def __init__(
        self,
        output_dir: str | Path,
        model_name: str,
        episode_spec: EpisodeSpec,
        *,
        save_frames: bool = True,
        save_video: bool = True,
        video_fps: int = 4,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.model_name = model_name
        self.episode_spec = episode_spec
        self.save_frames_enabled = bool(save_frames)
        self.save_video_enabled = bool(save_video)
        self.video_fps = max(1, int(video_fps))

        self.dir = episode_dir(self.output_dir, self.model_name, episode_spec.episode_id)
        self.frames_dir = self.dir / "frames"
        self.trajectory_path = self.dir / TRAJECTORY_FILENAME
        self.summary_path = self.dir / SUMMARY_FILENAME
        self.video_path = self.dir / VIDEO_FILENAME

        self.dir.mkdir(parents=True, exist_ok=True)
        if self.save_frames_enabled:
            self.frames_dir.mkdir(parents=True, exist_ok=True)

        # Remove stale summary so an interrupted re-run is never mistaken for complete.
        if self.summary_path.exists():
            self.summary_path.unlink()
        # Truncate trajectory for a fresh write.
        self.trajectory_path.write_text("", encoding="utf-8")

        self._video_frames: list[np.ndarray] = []

    def record_frames(
        self,
        step_index: int,
        frames: Mapping[str, np.ndarray],
    ) -> dict[str, str]:
        """Save camera frames as PNGs and buffer composite frame for MP4 encoding."""
        saved_paths: dict[str, str] = {}
        if not frames:
            return saved_paths

        for cam_name in sorted(frames.keys()):
            arr = np.asarray(frames[cam_name])
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            if self.save_frames_enabled:
                out_file = self.frames_dir / f"step_{step_index:04d}_{cam_name}.png"
                Image.fromarray(arr).convert("RGB").save(out_file, format="PNG")
                saved_paths[cam_name] = str(out_file)

        if self.save_video_enabled:
            self._video_frames.append(compose_multiview_frame(frames))

        return saved_paths

    def log_step(self, record: StepLogRecord) -> None:
        """Validate anti-leakage on telemetry and append a `StepLogRecord` line to JSONL."""
        assert_no_telemetry_leakage(record.telemetry)
        with self.trajectory_path.open("a", encoding="utf-8") as fh:
            fh.write(record.to_json() + "\n")
            fh.flush()

    def finalize(
        self,
        summary: EpisodeLogRecord,
        *,
        system_prompt: Optional[str] = None,
        conversation_state: Optional[list[dict[str, Any]]] = None,
        final_observation_summary: Optional[str] = None,
    ) -> EpisodeLogRecord:
        """Write video (if frames captured), conversation checkpoint, and final summary."""
        written_video_path: Optional[str] = summary.video_path
        if self.save_video_enabled and self._video_frames:
            write_mp4_video(self.video_path, self._video_frames, fps=self.video_fps)
            written_video_path = str(self.video_path)

        final_summary = replace(
            summary,
            step_log_path=str(self.trajectory_path),
            video_path=written_video_path,
        )

        # Append EpisodeLogRecord to trajectory.jsonl so single-file readers see it too.
        with self.trajectory_path.open("a", encoding="utf-8") as fh:
            fh.write(final_summary.to_json() + "\n")
            fh.flush()

        # Persist conversation checkpoint BEFORE marking episode complete via summary.json.
        if conversation_state is not None:
            save_conversation_checkpoint(
                self.output_dir,
                self.model_name,
                self.episode_spec,
                system_prompt=system_prompt or "",
                conversation_state=conversation_state,
                final_observation_summary=final_observation_summary,
            )

        # Atomic summary write marks the episode as durably complete.
        _atomic_write_text(
            self.summary_path,
            json.dumps(final_summary.to_dict(), indent=2),
        )
        return final_summary


__all__ = [
    "CONVERSATION_CHECKPOINT_FILENAME",
    "EpisodeLogger",
    "SUMMARY_FILENAME",
    "TRAJECTORY_FILENAME",
    "VIDEO_FILENAME",
    "compose_multiview_frame",
    "episode_dir",
    "is_episode_completed",
    "load_completed_episode",
    "load_conversation_checkpoint",
    "model_slug",
    "save_conversation_checkpoint",
    "save_manifest_snapshot",
    "write_mp4_video",
]
