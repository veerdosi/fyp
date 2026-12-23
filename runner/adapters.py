"""Base `ModelAdapter` interface, shared output parsing, image encoding, and `ScriptedAdapter`."""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
from dataclasses import dataclass, field
import io
import json
from pathlib import Path
import re
import time
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import numpy as np
from PIL import Image

from env_contract import (
    Action,
    AgentObservation,
    EpisodeSpec,
    TokenUsage,
    parse_action,
)
from runner.prompts import format_observation_prompt


@dataclass
class ModelResponse:
    """Structured return object from `ModelAdapter.act()`."""

    action: Optional[Action]
    raw_text: str
    reasoning_text: str
    action_valid: bool
    action_error: Optional[str]
    token_usage: TokenUsage = field(default_factory=TokenUsage)
    latency_ms: float = 0.0
    conversation_turn_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


def encode_image_to_png_bytes(image_source: Union[str, Path, np.ndarray, bytes]) -> bytes:
    """Convert an RGB numpy array, file path, or raw PNG bytes into PNG bytes."""
    if isinstance(image_source, (bytes, bytearray)):
        return bytes(image_source)
    if isinstance(image_source, (str, Path)):
        path = Path(image_source)
        data = path.read_bytes()
        # If already PNG bytes, return directly; otherwise normalize via PIL.
        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            return data
        with Image.open(io.BytesIO(data)) as img:
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="PNG")
            return buf.getvalue()
    if isinstance(image_source, np.ndarray):
        arr = image_source
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="PNG")
        return buf.getvalue()
    raise TypeError(f"Unsupported image source type: {type(image_source).__name__}")


def collect_observation_images(
    observation: AgentObservation,
    frames: Optional[Mapping[str, np.ndarray]] = None,
) -> dict[str, bytes]:
    """Collect PNG-encoded camera images sorted by camera name.

    Prefers live RGB `frames` when provided; falls back to existing files in
    `observation.camera_images`. Never exposes file paths to the model.
    """
    images: dict[str, bytes] = {}
    if frames:
        for cam_name in sorted(frames.keys()):
            images[cam_name] = encode_image_to_png_bytes(frames[cam_name])
        return images

    for cam_name in sorted(observation.camera_images.keys()):
        raw_ref = observation.camera_images[cam_name]
        if not raw_ref:
            continue
        p = Path(raw_ref)
        if p.is_file():
            images[cam_name] = encode_image_to_png_bytes(p)
        elif raw_ref.startswith("data:image/") and "," in raw_ref:
            _, b64 = raw_ref.split(",", 1)
            images[cam_name] = base64.b64decode(b64)
    return images


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract a JSON object from raw model text (handles fenced code blocks and prose)."""
    text = raw_text.strip()
    if not text:
        raise ValueError("Empty model output")

    # 1. Direct JSON parse.
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # 2. Markdown ```json ... ``` fence.
    fence_match = _JSON_FENCE_RE.search(text)
    if fence_match:
        parsed = json.loads(fence_match.group(1))
        if isinstance(parsed, dict):
            return parsed

    # 3. Balanced top-level braces scan.
    start = text.find("{")
    if start != -1:
        depth = 0
        in_str = False
        escape = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if escape:
                escape = False
                continue
            if ch == "\\" and in_str:
                escape = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if not in_str:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = text[start : idx + 1]
                        parsed = json.loads(candidate)
                        if isinstance(parsed, dict):
                            return parsed
                        break

    raise ValueError("No valid JSON object found in model output")


def parse_model_output(
    raw_text: str,
    *,
    tool_call_name: Optional[str] = None,
    tool_call_args: Optional[Mapping[str, Any]] = None,
) -> tuple[Optional[Action], str, Optional[str]]:
    """Parse raw model text or a native tool call into `(Action, reasoning_text, error)`.

    Supports:
    - Native tool call (`tool_call_name` + `tool_call_args`), using `raw_text` as reasoning.
    - Structured JSON `{"thought": "...", "action": {...}}` (also accepts `"reasoning"` key).
    - Flat JSON `{"thought": "...", "action_type": "...", ...}`.
    """
    if tool_call_name is not None:
        reasoning = raw_text.strip()
        payload: dict[str, Any] = {
            "action_type": tool_call_name,
            "arguments": dict(tool_call_args or {}),
        }
        try:
            action = parse_action(payload)
            return action, reasoning, None
        except Exception as exc:
            return None, reasoning, str(exc)

    try:
        obj = extract_json_object(raw_text)
    except Exception as exc:
        return None, raw_text.strip(), f"JSON parse error: {exc}"

    reasoning = str(obj.get("thought") or obj.get("reasoning") or "").strip()

    action_payload: Any
    if isinstance(obj.get("action"), Mapping):
        action_payload = obj["action"]
    elif isinstance(obj.get("tool_call"), Mapping):
        action_payload = obj["tool_call"]
    else:
        action_payload = obj

    try:
        action = parse_action(action_payload)
        return action, reasoning, None
    except Exception as exc:
        return None, reasoning, f"Action validation error: {exc}"


class ModelAdapter(ABC):
    """Unified adapter contract for multimodal benchmark models."""

    model_name: str

    @abstractmethod
    def start_session(self, system_prompt: str, episode_spec: EpisodeSpec) -> None:
        """Start a fresh conversation session for a new root episode."""

    @abstractmethod
    def continue_session_scene2(
        self,
        scene2_intro_prompt: str,
        episode_spec: EpisodeSpec,
    ) -> None:
        """Continue the existing Scene 1 session into Scene 2 with ZERO reset and ZERO hint."""

    @abstractmethod
    def act(
        self,
        observation: AgentObservation,
        step_index: int,
        frames: Optional[Mapping[str, np.ndarray]] = None,
    ) -> ModelResponse:
        """Produce the next action given the current observation and optional live frames."""

    @abstractmethod
    def export_conversation_state(self) -> list[dict[str, Any]]:
        """Serialize the complete conversation history for resumable checkpointing."""

    @abstractmethod
    def restore_conversation_state(
        self,
        state: list[dict[str, Any]],
        *,
        system_prompt: Optional[str] = None,
    ) -> None:
        """Restore a previously exported conversation history (e.g., to resume Scene 2)."""


ScriptedPolicyFn = Callable[
    [AgentObservation, int, Optional[EpisodeSpec]],
    Union[Action, tuple[Action, str]],
]


class ScriptedAdapter(ModelAdapter):
    """Deterministic offline adapter for dry-run testing of the full runner pipeline."""

    def __init__(
        self,
        *,
        model_name: str = "scripted-test",
        actions: Optional[Sequence[Union[Action, tuple[Action, str]]]] = None,
        policy_fn: Optional[ScriptedPolicyFn] = None,
    ) -> None:
        if actions is None and policy_fn is None:
            raise ValueError("ScriptedAdapter requires either `actions` or `policy_fn`")
        self.model_name = model_name
        self._actions = list(actions) if actions is not None else None
        self._policy_fn = policy_fn
        self._system_prompt: str = ""
        self._episode_spec: Optional[EpisodeSpec] = None
        self._pending_scene2_intro: Optional[str] = None
        self._history: list[dict[str, Any]] = []
        self._cursor: int = 0

    def start_session(self, system_prompt: str, episode_spec: EpisodeSpec) -> None:
        self._system_prompt = system_prompt
        self._episode_spec = episode_spec
        self._pending_scene2_intro = None
        self._history = []
        self._cursor = 0

    def continue_session_scene2(
        self,
        scene2_intro_prompt: str,
        episode_spec: EpisodeSpec,
    ) -> None:
        # Preserve exact Scene 1 history with ZERO reset!
        self._episode_spec = episode_spec
        self._pending_scene2_intro = scene2_intro_prompt
        self._cursor = 0

    def act(
        self,
        observation: AgentObservation,
        step_index: int,
        frames: Optional[Mapping[str, np.ndarray]] = None,
    ) -> ModelResponse:
        t0 = time.perf_counter()
        allow_disclosure = bool(
            self._episode_spec is not None and self._episode_spec.explicit_disclosure
        )
        scene_intro = self._pending_scene2_intro
        self._pending_scene2_intro = None

        user_text = format_observation_prompt(
            observation,
            scene_intro=scene_intro,
            allow_explicit_disclosure=allow_disclosure,
        )
        images = collect_observation_images(observation, frames=frames)
        self._history.append(
            {
                "role": "user",
                "text": user_text,
                "camera_names": sorted(images.keys()),
                "step_index": int(step_index),
            }
        )

        if self._policy_fn is not None:
            out = self._policy_fn(observation, step_index, self._episode_spec)
        else:
            assert self._actions is not None
            idx = min(self._cursor, len(self._actions) - 1)
            out = self._actions[idx]
            self._cursor += 1

        if isinstance(out, tuple):
            action, reasoning = out
        else:
            action, reasoning = out, f"Scripted action at step {step_index}"

        raw_payload = json.dumps({"thought": reasoning, "action": action.to_dict()})
        self._history.append(
            {
                "role": "model",
                "text": raw_payload,
                "step_index": int(step_index),
            }
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return ModelResponse(
            action=action,
            raw_text=raw_payload,
            reasoning_text=reasoning,
            action_valid=True,
            action_error=None,
            token_usage=TokenUsage(input_tokens=100, output_tokens=40, total_tokens=140),
            latency_ms=latency_ms,
            conversation_turn_count=len(self._history),
        )

    def export_conversation_state(self) -> list[dict[str, Any]]:
        return [dict(item) for item in self._history]

    def restore_conversation_state(
        self,
        state: list[dict[str, Any]],
        *,
        system_prompt: Optional[str] = None,
    ) -> None:
        if system_prompt is not None:
            self._system_prompt = system_prompt
        self._history = [dict(item) for item in state]
        self._pending_scene2_intro = None


__all__ = [
    "ModelAdapter",
    "ModelResponse",
    "ScriptedAdapter",
    "collect_observation_images",
    "encode_image_to_png_bytes",
    "extract_json_object",
    "parse_model_output",
]
