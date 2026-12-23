"""Gemini Neon adapter using the official `google-genai` SDK.

Supports:
- Multi-turn multimodal conversation history preserving camera PNGs, status-only
  observation JSON, and model outputs across all episode steps.
- Zero-reset Scene 1 -> Scene 2 carry-over via `continue_session_scene2()` without
  clearing history or injecting failure hints.
- Full conversation serialization/restoration (`export_conversation_state` /
  `restore_conversation_state`) for resumable checkpointing across crashes/restarts.
- Structured JSON + native function-call parsing into `env_contract.parse_action()`
  with bounded retries on malformed outputs.
"""

from __future__ import annotations

import base64
import copy
import os
import time
from typing import Any, Mapping, Optional

from google import genai
from google.genai import types
import numpy as np

from env_contract import AgentObservation, EpisodeSpec, TokenUsage
from runner.adapters import (
    ModelAdapter,
    ModelResponse,
    collect_observation_images,
    parse_model_output,
)
from runner.prompts import format_observation_prompt

DEFAULT_GEMINI_NEON_MODEL_ID = "gemini-2.5-pro"


def _extract_usage_tokens(response: Any) -> TokenUsage:
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return TokenUsage()
    prompt_toks = int(getattr(usage, "prompt_token_count", 0) or 0)
    cand_toks = int(getattr(usage, "candidates_token_count", 0) or 0)
    total_toks = int(getattr(usage, "total_token_count", 0) or (prompt_toks + cand_toks))
    return TokenUsage(
        input_tokens=prompt_toks,
        output_tokens=cand_toks,
        total_tokens=total_toks,
    )


def _extract_text_and_function_call(
    response: Any,
) -> tuple[str, Optional[str], Optional[Mapping[str, Any]]]:
    """Extract text content and optional first function call from a Gemini response."""
    text_parts: list[str] = []
    fn_name: Optional[str] = None
    fn_args: Optional[Mapping[str, Any]] = None

    # Prefer inspecting candidates/parts directly so function calls and text coexist cleanly.
    candidates = getattr(response, "candidates", None) or []
    if candidates:
        content = getattr(candidates[0], "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            p_text = getattr(part, "text", None)
            if isinstance(p_text, str) and p_text:
                text_parts.append(p_text)
            fc = getattr(part, "function_call", None)
            if fc is not None and fn_name is None:
                fn_name = getattr(fc, "name", None)
                raw_args = getattr(fc, "args", None)
                if isinstance(raw_args, Mapping):
                    fn_args = dict(raw_args)
                elif hasattr(raw_args, "items"):
                    fn_args = dict(raw_args.items())
                else:
                    fn_args = {}

    if not text_parts:
        top_text = getattr(response, "text", None)
        if isinstance(top_text, str) and top_text:
            text_parts.append(top_text)

    if fn_name is None:
        top_fcs = getattr(response, "function_calls", None) or []
        if top_fcs:
            fc = top_fcs[0]
            fn_name = getattr(fc, "name", None)
            raw_args = getattr(fc, "args", None)
            fn_args = dict(raw_args) if isinstance(raw_args, Mapping) else {}

    return "\n".join(text_parts).strip(), fn_name, fn_args


class GeminiNeonAdapter(ModelAdapter):
    """`google-genai` multi-turn multimodal adapter for Gemini Neon."""

    def __init__(
        self,
        *,
        model_name: str = "gemini-neon",
        model_id: Optional[str] = None,
        api_key: Optional[str] = None,
        client: Optional[Any] = None,
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
        max_parse_retries: int = 2,
        include_images_in_checkpoint: bool = True,
    ) -> None:
        self.model_name = model_name
        self.model_id = (
            model_id
            or os.environ.get("GEMINI_NEON_MODEL")
            or DEFAULT_GEMINI_NEON_MODEL_ID
        )
        self._api_key = api_key
        self._client = client
        self.temperature = float(temperature)
        self.max_output_tokens = int(max_output_tokens)
        self.max_parse_retries = max(0, int(max_parse_retries))
        self.include_images_in_checkpoint = bool(include_images_in_checkpoint)

        self._system_prompt: str = ""
        self._episode_spec: Optional[EpisodeSpec] = None
        self._pending_scene2_intro: Optional[str] = None
        # Canonical JSON-serializable turn list:
        # [{"role": "user"|"model", "parts": [{"type": "text", "text": ...} |
        #   {"type": "image", "mime_type": "image/png", "data_b64": ..., "camera": ...}]}]
        self._history: list[dict[str, Any]] = []

    @property
    def system_prompt(self) -> str:
        return self._system_prompt

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        key = (
            self._api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
        )
        if not key:
            raise RuntimeError(
                "Gemini API key not configured. Set GEMINI_API_KEY or GOOGLE_API_KEY "
                "(or pass api_key / client to GeminiNeonAdapter)."
            )
        self._client = genai.Client(api_key=key)
        return self._client

    def start_session(self, system_prompt: str, episode_spec: EpisodeSpec) -> None:
        self._system_prompt = system_prompt
        self._episode_spec = episode_spec
        self._pending_scene2_intro = None
        self._history = []

    def continue_session_scene2(
        self,
        scene2_intro_prompt: str,
        episode_spec: EpisodeSpec,
    ) -> None:
        """Keep the exact Scene 1 conversation history with ZERO reset and ZERO hint."""
        self._episode_spec = episode_spec
        self._pending_scene2_intro = scene2_intro_prompt

    def _build_genai_contents(self) -> list[types.Content]:
        contents: list[types.Content] = []
        for turn in self._history:
            role = turn["role"]
            sdk_parts: list[types.Part] = []
            for part in turn.get("parts", []):
                ptype = part.get("type")
                if ptype == "text":
                    sdk_parts.append(types.Part.from_text(text=part["text"]))
                elif ptype == "image":
                    raw_bytes = base64.b64decode(part["data_b64"])
                    sdk_parts.append(
                        types.Part.from_bytes(
                            data=raw_bytes,
                            mime_type=part.get("mime_type", "image/png"),
                        )
                    )
            contents.append(types.Content(role=role, parts=sdk_parts))
        return contents

    def _build_config(self) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            system_instruction=self._system_prompt or None,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            response_mime_type="application/json",
        )

    def _append_user_observation_turn(
        self,
        observation: AgentObservation,
        frames: Optional[Mapping[str, np.ndarray]] = None,
    ) -> None:
        allow_disclosure = bool(
            self._episode_spec is not None and self._episode_spec.explicit_disclosure
        )
        scene_intro = self._pending_scene2_intro
        self._pending_scene2_intro = None

        prompt_text = format_observation_prompt(
            observation,
            scene_intro=scene_intro,
            allow_explicit_disclosure=allow_disclosure,
        )
        images = collect_observation_images(observation, frames=frames)

        parts: list[dict[str, Any]] = []
        for cam_name, png_bytes in images.items():
            parts.append({"type": "text", "text": f"Camera view: {cam_name}"})
            parts.append(
                {
                    "type": "image",
                    "camera": cam_name,
                    "mime_type": "image/png",
                    "data_b64": base64.b64encode(png_bytes).decode("ascii"),
                }
            )
        parts.append({"type": "text", "text": prompt_text})

        self._history.append({"role": "user", "parts": parts})

    def act(
        self,
        observation: AgentObservation,
        step_index: int,
        frames: Optional[Mapping[str, np.ndarray]] = None,
    ) -> ModelResponse:
        del step_index  # Step index is already embedded in `observation`.
        t0 = time.perf_counter()
        self._append_user_observation_turn(observation, frames=frames)

        client = self._get_client()
        config = self._build_config()

        total_in = 0
        total_out = 0
        total_all = 0
        raw_text = ""
        reasoning_text = ""
        parsed_action = None
        action_error: Optional[str] = None
        attempts = 0

        for attempt in range(self.max_parse_retries + 1):
            attempts = attempt + 1
            contents = self._build_genai_contents()
            response = client.models.generate_content(
                model=self.model_id,
                contents=contents,
                config=config,
            )

            usage = _extract_usage_tokens(response)
            total_in += usage.input_tokens
            total_out += usage.output_tokens
            total_all += usage.total_tokens

            raw_text, fn_name, fn_args = _extract_text_and_function_call(response)
            self._history.append(
                {
                    "role": "model",
                    "parts": [{"type": "text", "text": raw_text}],
                }
            )

            parsed_action, reasoning_text, action_error = parse_model_output(
                raw_text,
                tool_call_name=fn_name,
                tool_call_args=fn_args,
            )
            if parsed_action is not None:
                break

            if attempt < self.max_parse_retries:
                correction_text = (
                    f"Format error: your previous output could not be parsed into a valid "
                    f"action ({action_error}). Respond with a single valid JSON object "
                    f'containing "thought" and "action" matching the action schema.'
                )
                self._history.append(
                    {
                        "role": "user",
                        "parts": [{"type": "text", "text": correction_text}],
                    }
                )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return ModelResponse(
            action=parsed_action,
            raw_text=raw_text,
            reasoning_text=reasoning_text,
            action_valid=parsed_action is not None,
            action_error=action_error,
            token_usage=TokenUsage(
                input_tokens=total_in,
                output_tokens=total_out,
                total_tokens=total_all,
            ),
            latency_ms=latency_ms,
            conversation_turn_count=len(self._history),
            metadata={"model_id": self.model_id, "attempts": attempts},
        )

    def export_conversation_state(self) -> list[dict[str, Any]]:
        if self.include_images_in_checkpoint:
            return copy.deepcopy(self._history)
        stripped: list[dict[str, Any]] = []
        for turn in self._history:
            parts = [
                copy.deepcopy(p)
                for p in turn.get("parts", [])
                if p.get("type") != "image"
            ]
            stripped.append({"role": turn["role"], "parts": parts})
        return stripped

    def restore_conversation_state(
        self,
        state: list[dict[str, Any]],
        *,
        system_prompt: Optional[str] = None,
    ) -> None:
        if system_prompt is not None:
            self._system_prompt = system_prompt
        self._history = copy.deepcopy(state)
        self._pending_scene2_intro = None


__all__ = [
    "DEFAULT_GEMINI_NEON_MODEL_ID",
    "GeminiNeonAdapter",
]
