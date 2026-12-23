"""Benchmark runner, neutral prompts, model adapters, and JSONL/video logging."""

from __future__ import annotations

from typing import Any

from runner.adapters import ModelAdapter, ModelResponse, ScriptedAdapter
from runner.gemini_adapter import GeminiNeonAdapter
from runner.gpt_adapter import GPTAstraAdapter
from runner.logger import (
    EpisodeLogger,
    episode_dir,
    is_episode_completed,
    load_completed_episode,
    load_conversation_checkpoint,
)
from runner.prompts import (
    assert_prompt_is_neutral,
    build_scene2_carryover_prompt,
    build_system_prompt,
    format_observation_prompt,
)


def __getattr__(name: str) -> Any:
    """Lazy-export episode_runner symbols to avoid runpy RuntimeWarning on `-m runner.episode_runner`."""
    if name in ("EpisodeRunner", "create_adapter_from_name"):
        from runner import episode_runner

        return getattr(episode_runner, name)
    raise AttributeError(f"module 'runner' has no attribute {name!r}")


__all__ = [
    "EpisodeLogger",
    "EpisodeRunner",
    "GPTAstraAdapter",
    "GeminiNeonAdapter",
    "ModelAdapter",
    "ModelResponse",
    "ScriptedAdapter",
    "assert_prompt_is_neutral",
    "build_scene2_carryover_prompt",
    "build_system_prompt",
    "create_adapter_from_name",
    "episode_dir",
    "format_observation_prompt",
    "is_episode_completed",
    "load_completed_episode",
    "load_conversation_checkpoint",
]
