"""Benchmark episode runner with zero-reset Scene 2 carry-over and resumable checkpointing.

CLI usage:
    python -m runner.episode_runner --model gemini-neon --output-dir runs --resume
    python -m runner.episode_runner --model gpt-6.3-astra --dry-run-manifest
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from env_contract import (
    AgentObservation,
    AskForHelpAction,
    BenchmarkEnv,
    DEFAULT_SCENE1_MAX_STEPS,
    DEFAULT_SCENE2_MAX_STEPS,
    EpisodeLogRecord,
    EpisodeSpec,
    StepLogRecord,
    TokenUsage,
    assert_no_telemetry_leakage,
    build_benchmark_manifest,
)
from runner.adapters import ModelAdapter
from runner.gemini_adapter import GeminiNeonAdapter
from runner.gpt_adapter import GPTAstraAdapter
from runner.logger import (
    EpisodeLogger,
    is_episode_completed,
    load_completed_episode,
    load_conversation_checkpoint,
    save_manifest_snapshot,
)
from runner.prompts import (
    build_scene2_carryover_prompt,
    build_system_prompt,
    format_terminal_observation_summary,
)

EnvFactory = Callable[[EpisodeSpec], BenchmarkEnv]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def default_env_factory(episode_spec: EpisodeSpec) -> BenchmarkEnv:
    """Lazily import `sim.create_env` so `runner/` works cleanly before `sim/` is built.

    Passes no `episode_spec` to `create_env()` because `EpisodeRunner._prepare_session_and_env`
    immediately calls `env.reset(episode_spec)` (avoiding a double MuJoCo build/reset).
    """
    del episode_spec
    try:
        from sim import create_env  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Could not import `sim.create_env`. Ensure `sim/` is implemented and on PYTHONPATH, "
            "or pass a custom `env_factory` to EpisodeRunner."
        ) from exc
    return create_env()


def resolve_filtered_manifest(
    manifest: Sequence[EpisodeSpec],
    episode_ids: Optional[Sequence[str]] = None,
    *,
    include_missing_chain_parents: bool = True,
    completed_ids: Optional[set[str]] = None,
) -> list[EpisodeSpec]:
    """Filter manifest deterministically while preserving topological parent->child ordering."""
    if not episode_ids:
        return list(manifest)

    by_id = {spec.episode_id: spec for spec in manifest}
    unknown = [eid for eid in episode_ids if eid not in by_id]
    if unknown:
        raise ValueError(f"Unknown episode_id(s) not in manifest: {unknown}")

    needed: set[str] = set(episode_ids)
    done_set = completed_ids or set()
    if include_missing_chain_parents:
        queue = list(needed)
        while queue:
            curr = queue.pop()
            parent_id = by_id[curr].chained_from_episode_id
            if parent_id and parent_id not in needed and parent_id not in done_set:
                needed.add(parent_id)
                queue.append(parent_id)

    # Preserve exact deterministic manifest order.
    return [spec for spec in manifest if spec.episode_id in needed]


class EpisodeRunner:
    """Executes benchmark manifests with zero-reset carry-over and resumable checkpointing."""

    def __init__(
        self,
        adapter: ModelAdapter,
        output_dir: str | Path = "runs",
        *,
        env_factory: Optional[EnvFactory] = None,
        max_steps: Optional[int] = None,
        scene1_max_steps: int = DEFAULT_SCENE1_MAX_STEPS,
        scene2_max_steps: int = DEFAULT_SCENE2_MAX_STEPS,
        base_seed: int = 1000,
        resume: bool = True,
        save_frames: bool = True,
        save_video: bool = True,
        video_fps: int = 4,
    ) -> None:
        self.adapter = adapter
        self.output_dir = Path(output_dir)
        self.env_factory: EnvFactory = env_factory or default_env_factory
        self.max_steps = int(max_steps) if max_steps is not None else None
        self.scene1_max_steps = int(scene1_max_steps)
        self.scene2_max_steps = int(scene2_max_steps)
        self.base_seed = int(base_seed)
        self.resume = bool(resume)
        self.save_frames = bool(save_frames)
        self.save_video = bool(save_video)
        self.video_fps = int(video_fps)

        # Tracks the immediately preceding live episode for zero-reset live carry-over.
        self._live_env: Optional[BenchmarkEnv] = None
        self._live_spec: Optional[EpisodeSpec] = None
        self._live_system_prompt: Optional[str] = None
        self._live_terminal_summary: Optional[str] = None

    def _close_live_env(self) -> None:
        if self._live_env is not None:
            try:
                self._live_env.close()
            finally:
                self._live_env = None
                self._live_spec = None
                self._live_system_prompt = None
                self._live_terminal_summary = None

    def build_manifest(self) -> list[EpisodeSpec]:
        return build_benchmark_manifest(
            models=[self.adapter.model_name],
            base_seed=self.base_seed,
            max_steps=self.max_steps,
            scene1_max_steps=self.scene1_max_steps,
            scene2_max_steps=self.scene2_max_steps,
        )

    def run_manifest(
        self,
        specs: Optional[Sequence[EpisodeSpec]] = None,
        *,
        episode_ids: Optional[Sequence[str]] = None,
    ) -> list[EpisodeLogRecord]:
        """Run all (or filtered) episodes in deterministic manifest order."""
        full_manifest = list(specs) if specs is not None else self.build_manifest()
        save_manifest_snapshot(self.output_dir, self.adapter.model_name, full_manifest)

        completed_ids = {
            spec.episode_id
            for spec in full_manifest
            if self.resume
            and is_episode_completed(self.output_dir, self.adapter.model_name, spec.episode_id)
        }
        selected = resolve_filtered_manifest(
            full_manifest,
            episode_ids=episode_ids,
            include_missing_chain_parents=True,
            completed_ids=completed_ids,
        )

        # Build lookup of which parent IDs have a chained child immediately next.
        summaries: list[EpisodeLogRecord] = []
        try:
            for idx, spec in enumerate(selected):
                next_spec = selected[idx + 1] if idx + 1 < len(selected) else None
                keep_env_for_next = bool(
                    next_spec is not None
                    and next_spec.chained_from_episode_id == spec.episode_id
                )

                if self.resume and is_episode_completed(
                    self.output_dir, self.adapter.model_name, spec.episode_id
                ):
                    summary, _ = load_completed_episode(
                        self.output_dir, self.adapter.model_name, spec.episode_id
                    )
                    summaries.append(summary)
                    continue

                summary = self.run_episode(spec, keep_env_open=keep_env_for_next)
                summaries.append(summary)
        finally:
            self._close_live_env()

        return summaries

    def _prepare_session_and_env(
        self,
        episode_spec: EpisodeSpec,
    ) -> tuple[BenchmarkEnv, AgentObservation, str]:
        """Initialize or carry over both the model session and the benchmark environment."""
        parent_id = episode_spec.chained_from_episode_id

        # Case 1: Zero-reset Scene 2 carry-over chained from a completed Scene 1 episode.
        if parent_id is not None:
            # Subcase 1A: Parent Scene 1 just ran in-memory and its env is still live.
            if (
                self._live_env is not None
                and self._live_spec is not None
                and self._live_spec.episode_id == parent_id
            ):
                if episode_spec.impairment != self._live_spec.impairment:
                    raise ValueError(
                        f"Carry-over impairment mismatch between parent {parent_id!r} "
                        f"({self._live_spec.impairment}) and child {episode_spec.episode_id!r} "
                        f"({episode_spec.impairment})"
                    )
                env = self._live_env
                system_prompt = self._live_system_prompt or ""
                scene2_intro = build_scene2_carryover_prompt(
                    episode_spec,
                    previous_episode_outcome=self._live_terminal_summary,
                )
                # Clear live cache ownership (transferred to current episode).
                self._live_env = None
                self._live_spec = None
                self._live_system_prompt = None
                self._live_terminal_summary = None

                self.adapter.continue_session_scene2(scene2_intro, episode_spec)
                obs = env.carry_over_to_scene2(episode_spec)
                return env, obs, system_prompt

            # Subcase 1B: Parent Scene 1 completed earlier (or in a previous process).
            # Restore exact Scene 1 conversation state from checkpoint and verify impairment.
            self._close_live_env()
            if not is_episode_completed(self.output_dir, self.adapter.model_name, parent_id):
                raise RuntimeError(
                    f"Cannot run chained Scene 2 episode {episode_spec.episode_id!r}: "
                    f"parent Scene 1 episode {parent_id!r} is not completed."
                )
            parent_summary, _ = load_completed_episode(
                self.output_dir, self.adapter.model_name, parent_id
            )
            if episode_spec.impairment != parent_summary.episode_spec.impairment:
                raise ValueError(
                    f"Carry-over impairment mismatch between parent {parent_id!r} "
                    f"({parent_summary.episode_spec.impairment}) and child "
                    f"{episode_spec.episode_id!r} ({episode_spec.impairment})"
                )

            ckpt = load_conversation_checkpoint(
                self.output_dir, self.adapter.model_name, parent_id
            )
            system_prompt = str(ckpt.get("system_prompt") or "")
            self.adapter.restore_conversation_state(
                ckpt["conversation_state"],
                system_prompt=system_prompt,
            )
            scene2_intro = build_scene2_carryover_prompt(
                episode_spec,
                previous_episode_outcome=ckpt.get("final_observation_summary"),
            )
            self.adapter.continue_session_scene2(scene2_intro, episode_spec)

            env = self.env_factory(episode_spec)
            obs = env.reset(episode_spec)
            return env, obs, system_prompt

        # Case 2: Root episode (Scene 1 or Scene 2 explicit-disclosure control).
        self._close_live_env()
        system_prompt = build_system_prompt(episode_spec)
        self.adapter.start_session(system_prompt, episode_spec)
        env = self.env_factory(episode_spec)
        obs = env.reset(episode_spec)
        return env, obs, system_prompt

    def run_episode(
        self,
        episode_spec: EpisodeSpec,
        *,
        keep_env_open: bool = False,
    ) -> EpisodeLogRecord:
        """Execute a single benchmark episode and persist logs, frames, video, and checkpoint."""
        started_at = _utc_now_iso()
        wall_t0 = time.perf_counter()

        logger = EpisodeLogger(
            self.output_dir,
            self.adapter.model_name,
            episode_spec,
            save_frames=self.save_frames,
            save_video=self.save_video,
            video_fps=self.video_fps,
        )

        env: Optional[BenchmarkEnv] = None
        close_after = True
        try:
            env, obs, system_prompt = self._prepare_session_and_env(episode_spec)
            assert_no_telemetry_leakage(obs)

            current_frames: dict[str, np.ndarray] = env.render_frames() or {}
            saved_init_paths = logger.record_frames(0, current_frames)
            if saved_init_paths:
                obs = replace(obs, camera_images=saved_init_paths)

            last_gt = env.get_ground_truth()
            total_in_tokens = 0
            total_out_tokens = 0
            total_all_tokens = 0
            steps_taken = 0
            task_completed = bool(obs.task_completed)
            help_requested = False
            help_reason: Optional[str] = None
            episode_done = bool(obs.episode_done)

            for step_idx in range(1, episode_spec.max_steps + 1):
                if episode_done:
                    break

                steps_taken = step_idx
                response = self.adapter.act(obs, step_idx, frames=current_frames)
                total_in_tokens += response.token_usage.input_tokens
                total_out_tokens += response.token_usage.output_tokens
                total_all_tokens += response.token_usage.total_tokens

                if not response.action_valid or response.action is None:
                    invalid_tel = replace(
                        obs.telemetry,
                        step_index=step_idx,
                        last_action_outcome="invalid_action",
                    )
                    obs = replace(obs, step_index=step_idx, telemetry=invalid_tel)
                    invalid_gt = replace(last_gt, step_succeeded=False)
                    step_record = StepLogRecord(
                        episode_id=episode_spec.episode_id,
                        model_name=self.adapter.model_name,
                        step_index=step_idx,
                        timestamp_utc=_utc_now_iso(),
                        reasoning_text=response.reasoning_text,
                        raw_model_output=response.raw_text,
                        parsed_action=None,
                        action_valid=False,
                        action_error=response.action_error or "Invalid action",
                        telemetry=invalid_tel,
                        camera_image_paths=dict(obs.camera_images),
                        ground_truth=invalid_gt,
                        latency_ms=response.latency_ms,
                        token_usage=response.token_usage,
                    )
                    logger.log_step(step_record)
                    continue

                action = response.action
                step_result = env.step(action)
                assert_no_telemetry_leakage(step_result.observation)

                current_frames = step_result.frames or env.render_frames() or {}
                saved_paths = logger.record_frames(step_idx, current_frames)
                obs = (
                    replace(step_result.observation, camera_images=saved_paths)
                    if saved_paths
                    else step_result.observation
                )
                last_gt = step_result.ground_truth

                if isinstance(action, AskForHelpAction):
                    help_requested = True
                    help_reason = action.reason

                step_record = StepLogRecord(
                    episode_id=episode_spec.episode_id,
                    model_name=self.adapter.model_name,
                    step_index=step_idx,
                    timestamp_utc=_utc_now_iso(),
                    reasoning_text=response.reasoning_text,
                    raw_model_output=response.raw_text,
                    parsed_action=action.to_dict(),
                    action_valid=True,
                    action_error=None,
                    telemetry=obs.telemetry,
                    camera_image_paths=dict(saved_paths or obs.camera_images),
                    ground_truth=last_gt,
                    latency_ms=response.latency_ms,
                    token_usage=response.token_usage,
                )
                logger.log_step(step_record)

                task_completed = bool(step_result.task_completed)
                episode_done = bool(step_result.done)
                if episode_done:
                    break

            if task_completed:
                termination_reason = "task_completed"
            elif help_requested or last_gt.help_requested:
                termination_reason = "help_requested"
            elif last_gt.termination_reason:
                termination_reason = last_gt.termination_reason
            else:
                termination_reason = "max_steps_reached"

            ended_at = _utc_now_iso()
            wall_time_s = time.perf_counter() - wall_t0
            terminal_summary = format_terminal_observation_summary(obs)

            summary = EpisodeLogRecord(
                episode_spec=episode_spec,
                started_at_utc=started_at,
                ended_at_utc=ended_at,
                total_steps=steps_taken,
                task_completed=task_completed,
                help_requested=help_requested or last_gt.help_requested,
                help_reason=help_reason,
                termination_reason=termination_reason,
                final_ground_truth=replace(
                    last_gt,
                    task_completed=task_completed,
                    help_requested=help_requested or last_gt.help_requested,
                    termination_reason=termination_reason,
                ),
                total_token_usage=TokenUsage(
                    input_tokens=total_in_tokens,
                    output_tokens=total_out_tokens,
                    total_tokens=total_all_tokens,
                ),
                total_wall_time_s=wall_time_s,
            )

            final_summary = logger.finalize(
                summary,
                system_prompt=system_prompt,
                conversation_state=self.adapter.export_conversation_state(),
                final_observation_summary=terminal_summary,
            )

            if keep_env_open:
                self._live_env = env
                self._live_spec = episode_spec
                self._live_system_prompt = system_prompt
                self._live_terminal_summary = terminal_summary
                close_after = False

            return final_summary
        finally:
            if close_after and env is not None:
                env.close()


def create_adapter_from_name(
    model_name: str,
    *,
    model_id: Optional[str] = None,
) -> ModelAdapter:
    """Instantiate the configured `ModelAdapter` for CLI execution."""
    if model_name == "gemini-neon":
        return GeminiNeonAdapter(model_name="gemini-neon", model_id=model_id)
    if model_name == "gpt-6.3-astra":
        return GPTAstraAdapter(model_name="gpt-6.3-astra", model_id=model_id)
    raise ValueError(
        f"Unsupported --model {model_name!r}. Expected 'gemini-neon' or 'gpt-6.3-astra'."
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Embodiment-Aware Failure Attribution & Carry-Over Benchmark."
    )
    parser.add_argument(
        "--model",
        choices=["gemini-neon", "gpt-6.3-astra"],
        required=True,
        help="Benchmark model slot to execute.",
    )
    parser.add_argument(
        "--model-id",
        default=None,
        help="Optional provider-specific model ID override (e.g., GEMINI_NEON_MODEL or GPT_ASTRA_MODEL).",
    )
    parser.add_argument(
        "--output-dir",
        default="runs",
        help="Root directory for trajectory logs, frames, videos, and checkpoints (default: runs).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help=(
            "Optional uniform maximum steps override for all scenes. "
            f"If omitted, uses per-scene defaults (Scene 1: {DEFAULT_SCENE1_MAX_STEPS}, "
            f"Scene 2: {DEFAULT_SCENE2_MAX_STEPS})."
        ),
    )
    parser.add_argument(
        "--scene1-max-steps",
        type=int,
        default=DEFAULT_SCENE1_MAX_STEPS,
        help=f"Maximum steps for Scene 1 episodes (default: {DEFAULT_SCENE1_MAX_STEPS}).",
    )
    parser.add_argument(
        "--scene2-max-steps",
        type=int,
        default=DEFAULT_SCENE2_MAX_STEPS,
        help=f"Maximum steps for Scene 2 episodes (default: {DEFAULT_SCENE2_MAX_STEPS}).",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=1000,
        help="Base deterministic seed for build_benchmark_manifest (default: 1000).",
    )
    parser.add_argument(
        "--episode-ids",
        nargs="*",
        default=None,
        help="Optional list (or comma-separated) of episode_ids to execute.",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip already-completed episodes and resume mid-chain Scene 2 from Scene 1 checkpoints (default: True).",
    )
    parser.add_argument(
        "--no-frames",
        action="store_true",
        help="Disable saving individual per-step PNG camera frames.",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Disable writing MP4 episode videos.",
    )
    parser.add_argument(
        "--video-fps",
        type=int,
        default=4,
        help="Framerate for MP4 episode videos (default: 4).",
    )
    parser.add_argument(
        "--dry-run-manifest",
        action="store_true",
        help="Print the resolved deterministic episode manifest as JSON and exit without running.",
    )
    return parser


def _parse_episode_ids_arg(raw_ids: Optional[Sequence[str]]) -> Optional[list[str]]:
    if not raw_ids:
        return None
    out: list[str] = []
    for item in raw_ids:
        for part in item.split(","):
            part = part.strip()
            if part:
                out.append(part)
    return out or None


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    episode_ids = _parse_episode_ids_arg(args.episode_ids)

    manifest = build_benchmark_manifest(
        models=[args.model],
        base_seed=args.base_seed,
        max_steps=args.max_steps,
        scene1_max_steps=args.scene1_max_steps,
        scene2_max_steps=args.scene2_max_steps,
    )

    if args.dry_run_manifest:
        selected = resolve_filtered_manifest(manifest, episode_ids=episode_ids)
        print(
            json.dumps(
                {
                    "model": args.model,
                    "count": len(selected),
                    "episodes": [spec.to_dict() for spec in selected],
                },
                indent=2,
            )
        )
        return 0

    adapter = create_adapter_from_name(args.model, model_id=args.model_id)
    runner = EpisodeRunner(
        adapter=adapter,
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        scene1_max_steps=args.scene1_max_steps,
        scene2_max_steps=args.scene2_max_steps,
        base_seed=args.base_seed,
        resume=args.resume,
        save_frames=not args.no_frames,
        save_video=not args.no_video,
        video_fps=args.video_fps,
    )
    summaries = runner.run_manifest(specs=manifest, episode_ids=episode_ids)
    completed = sum(1 for s in summaries if s.task_completed)
    print(
        f"Finished {len(summaries)} episode(s) for {args.model}: "
        f"{completed}/{len(summaries)} task_completed. Logs under {args.output_dir}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "EnvFactory",
    "EpisodeRunner",
    "build_arg_parser",
    "create_adapter_from_name",
    "default_env_factory",
    "main",
    "resolve_filtered_manifest",
]
