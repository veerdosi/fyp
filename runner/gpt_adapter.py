"""GPT-6.3 Astra adapter stub ready for Codex handoff.

Implements the exact `ModelAdapter` contract, multimodal conversation state
serialization, Scene 1 -> Scene 2 zero-reset carry-over, image data-URL formatting,
and `env_contract.parse_action()` parsing/retry flow.

To enable live execution in Codex, wire `_call_api(payload)` to the exact OpenAI
GPT-6.3 Astra Responses API (or Chat Completions API) endpoint as documented in
`HANDOFF.md`.
"""

from __future__ import annotations

import base64
import copy
import os
import time
from typing import Any, Callable, Mapping, Optional

import numpy as np

from env_contract import AgentObservation, EpisodeSpec, TokenUsage
from runner.adapters import (
    ModelAdapter,
    ModelResponse,
    collect_observation_images,
    parse_model_output,
)
from runner.prompts import format_observation_prompt

DEFAULT_GPT_ASTRA_MODEL_ID = "gpt-6.3-astra"


class GPTAstraAdapter(ModelAdapter):
    """Structured stub adapter for GPT-6.3 Astra (OpenAI Responses/Chat API)."""

    def __init__(
        self,
        *,
        model_name: str = "gpt-6.3-astra",
        model_id: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
        max_parse_retries: int = 2,
        include_images_in_checkpoint: bool = True,
        api_caller: Optional[Callable[[dict[str, Any]], Mapping[str, Any]]] = None,
    ) -> None:
        self.model_name = model_name
        self.model_id = (
            model_id
            or os.environ.get("GPT_ASTRA_MODEL")
            or DEFAULT_GPT_ASTRA_MODEL_ID
        )
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.temperature = float(temperature)
        self.max_output_tokens = int(max_output_tokens)
        self.max_parse_retries = max(0, int(max_parse_retries))
        self.include_images_in_checkpoint = bool(include_images_in_checkpoint)
        # Optional injectable callable for offline testing or custom client wiring.
        self._api_caller = api_caller

        self._system_prompt: str = ""
        self._episode_spec: Optional[EpisodeSpec] = None
        self._pending_scene2_intro: Optional[str] = None
        # Canonical OpenAI-compatible multimodal message history:
        # [{"role": "user"|"assistant", "content": [{"type": "input_text"|"output_text"|"input_image", ...}]}]
        self._history: list[dict[str, Any]] = []

    @property
    def system_prompt(self) -> str:
        return self._system_prompt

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

        content: list[dict[str, Any]] = []
        for cam_name, png_bytes in images.items():
            b64 = base64.b64encode(png_bytes).decode("ascii")
            content.append({"type": "input_text", "text": f"Camera view: {cam_name}"})
            content.append(
                {
                    "type": "input_image",
                    "camera": cam_name,
                    "image_url": f"data:image/png;base64,{b64}",
                }
            )
        content.append({"type": "input_text", "text": prompt_text})

        self._history.append({"role": "user", "content": content})

    def build_request_payload(self) -> dict[str, Any]:
        """Build the OpenAI Responses API multimodal request payload from current history."""
        input_messages: list[dict[str, Any]] = []
        for turn in self._history:
            cleaned_content: list[dict[str, Any]] = []
            for item in turn.get("content", []):
                if item.get("type") == "input_image":
                    cleaned_content.append(
                        {
                            "type": "input_image",
                            "image_url": item["image_url"],
                        }
                    )
                else:
                    cleaned_content.append(dict(item))
            input_messages.append({"role": turn["role"], "content": cleaned_content})

        return {
            "model": self.model_id,
            "instructions": self._system_prompt,
            "input": input_messages,
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
            "text": {"format": {"type": "json_object"}},
        }

    def _call_api(self, payload: dict[str, Any]) -> Mapping[str, Any]:
        """Execute a single API call against GPT-6.3 Astra.

        Codex handoff point: replace the NotImplementedError below with:
            from openai import OpenAI
            client = OpenAI(api_key=self._api_key)
            resp = client.responses.create(**payload)
            return {
                "output_text": resp.output_text,
                "usage": {
                    "input_tokens": getattr(resp.usage, "input_tokens", 0),
                    "output_tokens": getattr(resp.usage, "output_tokens", 0),
                    "total_tokens": getattr(resp.usage, "total_tokens", 0),
                },
            }
        See HANDOFF.md for complete instructions.
        """
        if self._api_caller is not None:
            return self._api_caller(payload)
        raise NotImplementedError(
            "GPTAstraAdapter._call_api is intentionally stubbed for Codex handoff. "
            "Set OPENAI_API_KEY and wire OpenAI client.responses.create(**payload) "
            "(or Chat Completions API) in runner/gpt_adapter.py as documented in HANDOFF.md."
        )

    def act(
        self,
        observation: AgentObservation,
        step_index: int,
        frames: Optional[Mapping[str, np.ndarray]] = None,
    ) -> ModelResponse:
        del step_index
        t0 = time.perf_counter()
        self._append_user_observation_turn(observation, frames=frames)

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
            payload = self.build_request_payload()
            response = self._call_api(payload)

            usage_dict = response.get("usage") or {}
            in_tok = int(usage_dict.get("input_tokens", 0) or 0)
            out_tok = int(usage_dict.get("output_tokens", 0) or 0)
            tot_tok = int(usage_dict.get("total_tokens", 0) or (in_tok + out_tok))
            total_in += in_tok
            total_out += out_tok
            total_all += tot_tok

            raw_text = str(response.get("output_text") or "").strip()
            fn_name = response.get("tool_call_name")
            fn_args = response.get("tool_call_args")

            self._history.append(
                {
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": raw_text}],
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
                        "content": [{"type": "input_text", "text": correction_text}],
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
            content = [
                copy.deepcopy(item)
                for item in turn.get("content", [])
                if item.get("type") != "input_image"
            ]
            stripped.append({"role": turn["role"], "content": content})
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
    "DEFAULT_GPT_ASTRA_MODEL_ID",
    "GPTAstraAdapter",
]
