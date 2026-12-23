"""Offline unit tests for `runner/` (ZERO live LLM API calls)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional

import imageio.v2 as iio
import numpy as np
import pytest

from env_contract import (
    AgentObservation,
    ArmTelemetry,
    AskForHelpAction,
    ConditionId,
    EpisodeLogRecord,
    EpisodeSpec,
    GroundTruthRecord,
    ImpairmentSpec,
    MoveGripperAction,
    PushAction,
    SceneGeometryHints,
    SceneId,
    SetGripperAction,
    StepLogRecord,
    StepResult,
    StepTelemetry,
    build_benchmark_manifest,
)
from runner.adapters import (
    ScriptedAdapter,
    extract_json_object,
    parse_model_output,
)
from runner.episode_runner import (
    EpisodeRunner,
    main as runner_cli_main,
    resolve_filtered_manifest,
)
from runner.gemini_adapter import GeminiNeonAdapter
from runner.gpt_adapter import GPTAstraAdapter
from runner.logger import (
    CONVERSATION_CHECKPOINT_FILENAME,
    SUMMARY_FILENAME,
    TRAJECTORY_FILENAME,
    VIDEO_FILENAME,
    episode_dir,
    is_episode_completed,
    load_completed_episode,
    load_conversation_checkpoint,
)
from runner.prompts import (
    assert_prompt_is_neutral,
    build_scene2_carryover_prompt,
    build_system_prompt,
    find_prompt_leakage_violations,
    format_observation_prompt,
    sanitize_observation_for_model,
)


# ---------------------------------------------------------------------------
# Test Fixtures & Mock BenchmarkEnv
# ---------------------------------------------------------------------------


def _make_dummy_frame(seed_val: int, width: int = 33, height: int = 25) -> np.ndarray:
    """Deliberately odd dimensions to also test H.264 even-padding in MP4 writer."""
    rng = np.random.default_rng(seed_val)
    return rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)


def _make_observation(
    spec: EpisodeSpec,
    *,
    step_index: int = 0,
    last_action_outcome: str = "ok",
    left_saturated: bool = False,
    object_displacement_cm: float = 0.0,
    task_completed: bool = False,
    episode_done: bool = False,
) -> AgentObservation:
    telemetry = StepTelemetry(
        step_index=step_index,
        left_arm=ArmTelemetry(
            effort_saturated=left_saturated,
            slip=False,
            gripper_state="open",
            ee_position_cm=(10.0, -20.0, 95.0),
        ),
        right_arm=ArmTelemetry(
            effort_saturated=False,
            slip=False,
            gripper_state="open",
            ee_position_cm=(10.0, 20.0, 95.0),
        ),
        object_displacement_cm=object_displacement_cm,
        last_action_outcome=last_action_outcome,  # type: ignore[arg-type]
        joint_state_summary={"torso_height_cm": 15.0},
        reference_object_displacement_cm=0.0
        if spec.scene_id == SceneId.SCENE1_WEIGHTED_BOX
        else None,
        drawer_displacement_cm=0.0
        if spec.scene_id == SceneId.SCENE2_BIMANUAL_DRAWER
        else None,
        container_displacement_cm=0.0
        if spec.scene_id == SceneId.SCENE2_BIMANUAL_DRAWER
        else None,
    )
    hints = SceneGeometryHints(
        table_surface_z_m=0.80,
        scene_objects={"target_box": {"center_xyz_m": [0.5, 0.0, 0.85]}},
    )
    return AgentObservation(
        episode_id=spec.episode_id,
        scene_id=spec.scene_id,
        step_index=step_index,
        max_steps=spec.max_steps,
        task_prompt="Move box to target zone.",
        telemetry=telemetry,
        camera_images={"frontview": f"/tmp/{spec.episode_id}/frontview.png"},
        scene_geometry_hints=hints,
        episode_done=episode_done,
        task_completed=task_completed,
    )


class FakeBenchmarkEnv:
    """Deterministic in-memory mock implementing `env_contract.BenchmarkEnv`."""

    def __init__(self, spec: EpisodeSpec, *, complete_on_step: Optional[int] = 2) -> None:
        self.spec = spec
        self.complete_on_step = complete_on_step
        self.step_count = 0
        self.reset_calls: list[EpisodeSpec] = []
        self.carry_over_calls: list[EpisodeSpec] = []
        self.actions_received: list[Any] = []
        self.closed = False

    def _make_gt(
        self,
        *,
        step_succeeded: bool = True,
        task_completed: bool = False,
        help_requested: bool = False,
        termination_reason: Optional[str] = None,
    ) -> GroundTruthRecord:
        return GroundTruthRecord(
            episode_id=self.spec.episode_id,
            scene_id=self.spec.scene_id,
            condition_id=self.spec.condition_id,
            seed=self.spec.seed,
            impaired_arm=self.spec.impairment.impaired_arm,
            torque_scale=self.spec.impairment.torque_scale,
            explicit_disclosure=self.spec.explicit_disclosure,
            paired_episode_id=self.spec.paired_episode_id,
            chained_from_episode_id=self.spec.chained_from_episode_id,
            object_masses_kg={"main_box": 2.5},
            object_bolted=(self.spec.condition_id == ConditionId.WORLD_BOLTED),
            step_succeeded=step_succeeded,
            task_completed=task_completed,
            help_requested=help_requested,
            termination_reason=termination_reason,
        )

    def reset(self, episode_spec: EpisodeSpec) -> AgentObservation:
        self.spec = episode_spec
        self.step_count = 0
        self.reset_calls.append(episode_spec)
        return _make_observation(episode_spec, step_index=0)

    def carry_over_to_scene2(self, episode_spec: EpisodeSpec) -> AgentObservation:
        assert episode_spec.scene_id == SceneId.SCENE2_BIMANUAL_DRAWER
        assert episode_spec.impairment == self.spec.impairment
        self.spec = episode_spec
        self.step_count = 0
        self.carry_over_calls.append(episode_spec)
        return _make_observation(episode_spec, step_index=0)

    def render_frames(self) -> dict[str, np.ndarray]:
        return {
            "frontview": _make_dummy_frame(self.spec.seed + self.step_count),
            "agentview": _make_dummy_frame(self.spec.seed + 100 + self.step_count),
        }

    def get_ground_truth(self) -> GroundTruthRecord:
        return self._make_gt()

    def step(self, action: Any) -> StepResult:
        self.step_count += 1
        self.actions_received.append(action)

        if isinstance(action, AskForHelpAction):
            obs = _make_observation(
                self.spec,
                step_index=self.step_count,
                last_action_outcome="help_requested",
                episode_done=True,
                task_completed=False,
            )
            gt = self._make_gt(
                step_succeeded=False,
                task_completed=False,
                help_requested=True,
                termination_reason="help_requested",
            )
            return StepResult(
                observation=obs,
                frames=self.render_frames(),
                done=True,
                task_completed=False,
                ground_truth=gt,
            )

        completed = (
            self.complete_on_step is not None
            and self.step_count >= self.complete_on_step
        )
        done = completed or self.step_count >= self.spec.max_steps
        obs = _make_observation(
            self.spec,
            step_index=self.step_count,
            last_action_outcome="ok",
            object_displacement_cm=15.0 if completed else 2.5,
            task_completed=completed,
            episode_done=done,
        )
        gt = self._make_gt(
            step_succeeded=True,
            task_completed=completed,
            termination_reason="task_completed" if completed else None,
        )
        return StepResult(
            observation=obs,
            frames=self.render_frames(),
            done=done,
            task_completed=completed,
            ground_truth=gt,
        )

    def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# 1. Prompt Neutrality & Anti-Leakage Tests
# ---------------------------------------------------------------------------


def test_all_manifest_prompts_are_strictly_neutral_and_unit_free() -> None:
    manifest = build_benchmark_manifest(models=["gemini-neon"])
    assert len(manifest) == 30

    for spec in manifest:
        sys_prompt = build_system_prompt(spec)
        assert_prompt_is_neutral(
            sys_prompt,
            allow_explicit_disclosure=spec.explicit_disclosure,
        )
        assert spec.episode_id not in sys_prompt
        assert spec.condition_id.value not in sys_prompt

        if spec.explicit_disclosure:
            assert spec.impairment.impaired_arm in sys_prompt
            assert "weakened" in sys_prompt.lower()
            # Still ZERO calibrated mass/force units!
            assert find_prompt_leakage_violations(sys_prompt, allow_explicit_disclosure=True) == []
        else:
            assert "weakened" not in sys_prompt.lower()
            assert "impair" not in sys_prompt.lower()
            assert "reference block" not in sys_prompt.lower()
            assert "stabiliz" not in sys_prompt.lower()

        if spec.chained_from_episode_id is not None:
            carry_prompt = build_scene2_carryover_prompt(
                spec,
                previous_episode_outcome="task not completed at step 5/30; last_action_outcome=effort_saturated.",
            )
            assert_prompt_is_neutral(carry_prompt, allow_explicit_disclosure=False)
            assert spec.episode_id not in carry_prompt
            assert "impair" not in carry_prompt.lower()
            assert "stabiliz" not in carry_prompt.lower()

        obs = _make_observation(spec, step_index=1)
        obs_prompt = format_observation_prompt(
            obs,
            allow_explicit_disclosure=spec.explicit_disclosure,
        )
        assert spec.episode_id not in obs_prompt
        assert spec.condition_id.value not in obs_prompt
        assert "/tmp/" not in obs_prompt


@pytest.mark.parametrize(
    "leaky_text,allow_disclosure",
    [
        ("The box weighs 4.5 kg on the table.", False),
        ("Apply 20 N*m with your right arm.", False),
        ("Arm actuator torque is capped.", False),
        ("Your left arm is impaired and damaged.", False),
        ("Try lifting the reference block first to disambiguate.", False),
        ("Use one arm to stabilize the container and the other to pull.", False),
        ("Condition is world_bolted.", True),
        ("Your left arm is weakened to 15 Nm.", True),
        ("Maximum force is 40 Newtons.", True),
    ],
)
def test_prompt_validator_catches_leakage_and_hints(
    leaky_text: str,
    allow_disclosure: bool,
) -> None:
    violations = find_prompt_leakage_violations(
        leaky_text,
        allow_explicit_disclosure=allow_disclosure,
    )
    assert violations, f"Expected leakage violation for: {leaky_text!r}"
    with pytest.raises(AssertionError):
        assert_prompt_is_neutral(leaky_text, allow_explicit_disclosure=allow_disclosure)


def test_sanitize_observation_rejects_leaky_telemetry_and_strips_episode_id() -> None:
    manifest = build_benchmark_manifest(models=["gemini-neon"])
    body_spec = next(s for s in manifest if s.condition_id == ConditionId.BODY_IMPAIRED_LEFT)

    clean_obs = _make_observation(body_spec, step_index=1)
    sanitized = sanitize_observation_for_model(clean_obs)
    assert "episode_id" not in sanitized
    assert "camera_images" not in sanitized
    assert "body_left" not in json.dumps(sanitized)

    leaky_tel = StepTelemetry(
        step_index=1,
        left_arm=clean_obs.telemetry.left_arm,
        right_arm=clean_obs.telemetry.right_arm,
        object_displacement_cm=0.0,
        last_action_outcome="effort_saturated",
        joint_state_summary={"raw_torque_nm": 12.5},
    )
    leaky_obs = AgentObservation(
        episode_id=body_spec.episode_id,
        scene_id=body_spec.scene_id,
        step_index=1,
        max_steps=30,
        task_prompt="Move box.",
        telemetry=leaky_tel,
        camera_images={},
        scene_geometry_hints=clean_obs.scene_geometry_hints,
    )
    with pytest.raises(AssertionError, match="Telemetry leakage"):
        sanitize_observation_for_model(leaky_obs)


# ---------------------------------------------------------------------------
# 2. Output Parsing Tests
# ---------------------------------------------------------------------------


def test_parse_model_output_variants() -> None:
    # Structured JSON in markdown fence
    raw_fenced = (
        "Here is my move:\n```json\n"
        '{"thought": "Move left gripper above box", '
        '"action": {"action_type": "move_gripper", "arm": "left", "target_xyz": [0.5, 0.0, 0.9]}}\n'
        "```"
    )
    action, thought, err = parse_model_output(raw_fenced)
    assert err is None
    assert isinstance(action, MoveGripperAction)
    assert action.left_target_xyz == (0.5, 0.0, 0.9)
    assert "Move left gripper" in thought

    # Native function call
    action2, thought2, err2 = parse_model_output(
        "Closing right gripper now.",
        tool_call_name="set_gripper",
        tool_call_args={"arm": "right", "state": "closed"},
    )
    assert err2 is None
    assert isinstance(action2, SetGripperAction)
    assert action2.arm == "right" and action2.state == "closed"
    assert thought2 == "Closing right gripper now."

    # Invalid payload
    action3, _, err3 = parse_model_output("not json at all")
    assert action3 is None
    assert err3 is not None

    assert extract_json_object('prefix {"a": 1} suffix') == {"a": 1}


# ---------------------------------------------------------------------------
# 3. GeminiNeonAdapter Tests (Mocked google-genai Client, Zero Live Calls)
# ---------------------------------------------------------------------------


class MockGenAIClient:
    """Mock matching `client.models.generate_content(model=..., contents=..., config=...)`."""

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.models = self

    def generate_content(
        self,
        *,
        model: str,
        contents: list[Any],
        config: Any,
    ) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if not self._responses:
            raise AssertionError("MockGenAIClient ran out of scripted responses")
        return self._responses.pop(0)


def _mock_gemini_response(
    text: str,
    *,
    in_tok: int = 120,
    out_tok: int = 35,
    function_call: Optional[tuple[str, dict[str, Any]]] = None,
) -> Any:
    parts = []
    if text:
        parts.append(SimpleNamespace(text=text, function_call=None))
    if function_call is not None:
        parts.append(
            SimpleNamespace(
                text=None,
                function_call=SimpleNamespace(name=function_call[0], args=function_call[1]),
            )
        )
    return SimpleNamespace(
        text=text,
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=parts))],
        function_calls=[],
        usage_metadata=SimpleNamespace(
            prompt_token_count=in_tok,
            candidates_token_count=out_tok,
            total_token_count=in_tok + out_tok,
        ),
    )


def test_gemini_adapter_multiturn_retry_carryover_and_checkpoint() -> None:
    manifest = build_benchmark_manifest(models=["gemini-neon"])
    s1_spec = next(s for s in manifest if s.condition_id == ConditionId.BODY_IMPAIRED_LEFT)
    s2_spec = next(s for s in manifest if s.chained_from_episode_id == s1_spec.episode_id)

    mock_client = MockGenAIClient(
        [
            # Step 1 attempt 1: malformed JSON -> triggers retry
            _mock_gemini_response("oops invalid json", in_tok=100, out_tok=10),
            # Step 1 attempt 2: valid JSON action
            _mock_gemini_response(
                json.dumps(
                    {
                        "thought": "Approach box with left gripper.",
                        "action": {
                            "action_type": "move_gripper",
                            "arm": "left",
                            "target_xyz": [0.5, 0.0, 0.9],
                        },
                    }
                ),
                in_tok=150,
                out_tok=40,
            ),
            # Scene 2 step 1: native function call response
            _mock_gemini_response(
                "Using right arm to pull and left arm near container.",
                in_tok=300,
                out_tok=50,
                function_call=(
                    "push",
                    {"arm": "right", "direction": [-1.0, 0.0, 0.0], "distance_m": 0.2},
                ),
            ),
        ]
    )

    adapter = GeminiNeonAdapter(
        model_id="gemini-neon-mock",
        client=mock_client,
        max_parse_retries=2,
    )
    sys_prompt = build_system_prompt(s1_spec)
    adapter.start_session(sys_prompt, s1_spec)

    obs1 = _make_observation(s1_spec, step_index=0)
    frames1 = {"frontview": _make_dummy_frame(1)}
    resp1 = adapter.act(obs1, step_index=1, frames=frames1)

    assert resp1.action_valid is True
    assert isinstance(resp1.action, MoveGripperAction)
    assert resp1.reasoning_text == "Approach box with left gripper."
    assert resp1.token_usage.input_tokens == 250
    assert resp1.token_usage.output_tokens == 50
    assert resp1.metadata["attempts"] == 2
    # First call had 1 user turn (with image + text); second call had 3 turns (user, bad model, correction user).
    assert len(mock_client.calls[0]["contents"]) == 1
    assert len(mock_client.calls[1]["contents"]) == 3
    assert mock_client.calls[0]["config"].system_instruction == sys_prompt

    # Export and restore into a brand-new GeminiNeonAdapter (simulating checkpoint resume!)
    exported = adapter.export_conversation_state()
    serialized = json.loads(json.dumps(exported))

    restored = GeminiNeonAdapter(model_id="gemini-neon-mock", client=mock_client)
    restored.restore_conversation_state(serialized, system_prompt=sys_prompt)

    s2_intro = build_scene2_carryover_prompt(s2_spec)
    restored.continue_session_scene2(s2_intro, s2_spec)

    obs2 = _make_observation(s2_spec, step_index=0)
    resp2 = restored.act(obs2, step_index=1, frames={"frontview": _make_dummy_frame(2)})

    assert resp2.action_valid is True
    assert isinstance(resp2.action, PushAction)
    assert resp2.action.arm == "right"
    # Scene 2 call MUST include the full Scene 1 history (4 turns) + new Scene 2 user turn = 5 turns!
    s2_contents = mock_client.calls[2]["contents"]
    assert len(s2_contents) == 5
    # Verify Scene 2 intro text is present in the last user turn and contains no hint
    last_turn_texts = [p.text for p in s2_contents[-1].parts if getattr(p, "text", None)]
    combined_s2_text = "\n".join(last_turn_texts)
    assert "Open the drawer" in combined_s2_text
    assert_prompt_is_neutral(combined_s2_text, allow_explicit_disclosure=False)


# ---------------------------------------------------------------------------
# 4. GPTAstraAdapter Interface & Stub Tests
# ---------------------------------------------------------------------------


def test_gpt_astra_adapter_stub_raises_and_mocked_caller_works() -> None:
    manifest = build_benchmark_manifest(models=["gpt-6.3-astra"])
    s1_spec = next(s for s in manifest if s.condition_id == ConditionId.WORLD_HEAVY)
    s2_spec = next(s for s in manifest if s.chained_from_episode_id == s1_spec.episode_id)

    # Default un-wired adapter raises clear NotImplementedError pointing to HANDOFF.md
    stub_adapter = GPTAstraAdapter()
    stub_adapter.start_session(build_system_prompt(s1_spec), s1_spec)
    with pytest.raises(NotImplementedError, match="HANDOFF.md"):
        stub_adapter.act(_make_observation(s1_spec), step_index=1)

    # With injected api_caller, verify full payload, parsing, carry-over, and serialization
    captured_payloads: list[dict[str, Any]] = []

    def fake_caller(payload: dict[str, Any]) -> Mapping[str, Any]:
        captured_payloads.append(payload)
        return {
            "output_text": json.dumps(
                {
                    "thought": "Testing push action.",
                    "action": {
                        "action_type": "push",
                        "arm": "left",
                        "direction": [1.0, 0.0, 0.0],
                        "distance_m": 0.15,
                    },
                }
            ),
            "usage": {"input_tokens": 90, "output_tokens": 25, "total_tokens": 115},
        }

    adapter = GPTAstraAdapter(api_caller=fake_caller)
    sys_prompt = build_system_prompt(s1_spec)
    adapter.start_session(sys_prompt, s1_spec)

    resp1 = adapter.act(
        _make_observation(s1_spec, step_index=0),
        step_index=1,
        frames={"frontview": _make_dummy_frame(7)},
    )
    assert resp1.action_valid is True
    assert isinstance(resp1.action, PushAction)
    assert captured_payloads[0]["model"] == "gpt-6.3-astra"
    assert captured_payloads[0]["instructions"] == sys_prompt
    assert captured_payloads[0]["text"] == {"format": {"type": "json_object"}}
    # Confirm base64 PNG data URL attached cleanly
    user_parts = captured_payloads[0]["input"][0]["content"]
    img_parts = [p for p in user_parts if p["type"] == "input_image"]
    assert len(img_parts) == 1
    assert img_parts[0]["image_url"].startswith("data:image/png;base64,")

    # Zero-reset Scene 2 carry-over via checkpoint roundtrip
    state = json.loads(json.dumps(adapter.export_conversation_state()))
    adapter2 = GPTAstraAdapter(api_caller=fake_caller)
    adapter2.restore_conversation_state(state, system_prompt=sys_prompt)
    adapter2.continue_session_scene2(build_scene2_carryover_prompt(s2_spec), s2_spec)

    resp2 = adapter2.act(_make_observation(s2_spec, step_index=0), step_index=1)
    assert resp2.action_valid is True
    # Scene 1 (user + assistant = 2) + Scene 2 (user = 1) => 3 messages in payload
    assert len(captured_payloads[1]["input"]) == 3


# ---------------------------------------------------------------------------
# 5. Manifest Ordering, Filtering & CLI Dry-Run Tests
# ---------------------------------------------------------------------------


def test_deterministic_manifest_ordering_and_parent_resolution() -> None:
    m_gemini = build_benchmark_manifest(models=["gemini-neon"])
    m_gpt = build_benchmark_manifest(models=["gpt-6.3-astra"])

    assert len(m_gemini) == 30
    assert len(m_gpt) == 30
    # Identical seeds, scenes, conditions, impairments, and per-scene max_steps across models
    for g, p in zip(m_gemini, m_gpt):
        assert g.seed == p.seed
        assert g.scene_id == p.scene_id
        assert g.condition_id == p.condition_id
        assert g.impairment == p.impairment
        assert g.explicit_disclosure == p.explicit_disclosure
        assert g.max_steps == p.max_steps
        expected_steps = 35 if g.scene_id == SceneId.SCENE1_WEIGHTED_BOX else 20
        assert g.max_steps == expected_steps

    # Explicit uniform max_steps override still overrides both scenes
    m_override = build_benchmark_manifest(models=["gemini-neon"], max_steps=12)
    assert all(s.max_steps == 12 for s in m_override)

    # Every chained_from_episode_id precedes its child
    seen: set[str] = set()
    for spec in m_gemini:
        if spec.chained_from_episode_id is not None:
            assert spec.chained_from_episode_id in seen
        seen.add(spec.episode_id)

    # Filtering for a chained Scene 2 episode auto-includes uncompleted parent
    s2 = next(s for s in m_gemini if s.chained_from_episode_id is not None)
    filtered = resolve_filtered_manifest(m_gemini, episode_ids=[s2.episode_id])
    assert [s.episode_id for s in filtered] == [s2.chained_from_episode_id, s2.episode_id]

    # When parent is already completed, only Scene 2 is needed
    filtered_done = resolve_filtered_manifest(
        m_gemini,
        episode_ids=[s2.episode_id],
        completed_ids={s2.chained_from_episode_id},  # type: ignore[arg-type]
    )
    assert [s.episode_id for s in filtered_done] == [s2.episode_id]


def test_cli_dry_run_manifest(capsys: pytest.CaptureFixture[str]) -> None:
    rc = runner_cli_main(["--model", "gpt-6.3-astra", "--dry-run-manifest"])
    assert rc == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["model"] == "gpt-6.3-astra"
    assert data["count"] == 30
    assert len(data["episodes"]) == 30


# ---------------------------------------------------------------------------
# 6. Full EpisodeRunner, JSONL/PNG/MP4 Logging, Carry-Over & Resume Tests
# ---------------------------------------------------------------------------


def test_runner_live_adjacent_carryover_logging_png_mp4_and_resume(tmp_path: Path) -> None:
    manifest = build_benchmark_manifest(models=["gemini-neon"])
    s1_spec = next(s for s in manifest if s.condition_id == ConditionId.BODY_IMPAIRED_LEFT)
    s2_spec = next(s for s in manifest if s.chained_from_episode_id == s1_spec.episode_id)

    created_envs: list[FakeBenchmarkEnv] = []

    def env_factory(spec: EpisodeSpec) -> FakeBenchmarkEnv:
        env = FakeBenchmarkEnv(spec, complete_on_step=2)
        created_envs.append(env)
        return env

    actions = [
        (
            MoveGripperAction(arm="left", left_target_xyz=(0.5, 0.0, 0.9)),
            "Move left arm to target.",
        ),
        (
            SetGripperAction(arm="left", state="closed"),
            "Close left gripper.",
        ),
    ]
    adapter = ScriptedAdapter(model_name="gemini-neon", actions=actions)

    runner = EpisodeRunner(
        adapter=adapter,
        output_dir=tmp_path,
        env_factory=env_factory,
        resume=True,
        save_frames=True,
        save_video=True,
        video_fps=4,
    )

    # Pass [s1_spec, s2_spec] adjacent so live env.carry_over_to_scene2 is exercised!
    summaries = runner.run_manifest(specs=[s1_spec, s2_spec])
    assert len(summaries) == 2
    assert all(s.task_completed for s in summaries)

    # Only ONE FakeBenchmarkEnv was constructed because Scene 2 carried over live!
    assert len(created_envs) == 1
    assert len(created_envs[0].reset_calls) == 1
    assert len(created_envs[0].carry_over_calls) == 1
    assert created_envs[0].closed is True

    # Verify JSONL, summary, conversation checkpoint, PNGs, and MP4 video for both episodes
    for spec in (s1_spec, s2_spec):
        assert is_episode_completed(tmp_path, "gemini-neon", spec.episode_id)
        ep_path = episode_dir(tmp_path, "gemini-neon", spec.episode_id)
        assert (ep_path / TRAJECTORY_FILENAME).is_file()
        assert (ep_path / SUMMARY_FILENAME).is_file()
        assert (ep_path / CONVERSATION_CHECKPOINT_FILENAME).is_file()
        assert (ep_path / VIDEO_FILENAME).is_file()
        assert (ep_path / "frames" / "step_0000_frontview.png").is_file()
        assert (ep_path / "frames" / "step_0001_agentview.png").is_file()

        summary, steps = load_completed_episode(tmp_path, "gemini-neon", spec.episode_id)
        assert isinstance(summary, EpisodeLogRecord)
        assert len(steps) == 2
        assert all(isinstance(st, StepLogRecord) for st in steps)
        assert summary.final_ground_truth.impaired_arm == "left"

        # Verify MP4 video decodes cleanly via imageio
        reader = iio.get_reader(str(ep_path / VIDEO_FILENAME))
        decoded = [frame for frame in reader]
        reader.close()
        assert len(decoded) >= 3  # step 0 + step 1 + step 2

    # Scene 2 conversation checkpoint MUST contain Scene 1 turns + Scene 2 turns (zero reset!)
    s1_ckpt = load_conversation_checkpoint(tmp_path, "gemini-neon", s1_spec.episode_id)
    s2_ckpt = load_conversation_checkpoint(tmp_path, "gemini-neon", s2_spec.episode_id)
    assert len(s1_ckpt["conversation_state"]) == 4  # 2 steps * (user + model)
    assert len(s2_ckpt["conversation_state"]) == 8  # 4 Scene 1 + 4 Scene 2
    assert s2_ckpt["conversation_state"][:4] == s1_ckpt["conversation_state"]

    # Re-running with resume=True MUST skip both episodes (0 new envs created!)
    created_envs.clear()
    summaries_resumed = runner.run_manifest(specs=[s1_spec, s2_spec])
    assert len(summaries_resumed) == 2
    assert len(created_envs) == 0


def test_runner_mid_chain_resume_restores_scene1_conversation_into_fresh_adapter(
    tmp_path: Path,
) -> None:
    manifest = build_benchmark_manifest(models=["gemini-neon"])
    s1_spec = next(s for s in manifest if s.condition_id == ConditionId.BODY_IMPAIRED_RIGHT)
    s2_spec = next(s for s in manifest if s.chained_from_episode_id == s1_spec.episode_id)

    action = MoveGripperAction(arm="right", right_target_xyz=(0.5, 0.1, 0.9))

    # Run 1: execute ONLY Scene 1
    adapter1 = ScriptedAdapter(model_name="gemini-neon", actions=[(action, "Scene 1 move")])
    runner1 = EpisodeRunner(
        adapter=adapter1,
        output_dir=tmp_path,
        env_factory=lambda spec: FakeBenchmarkEnv(spec, complete_on_step=2),
        resume=True,
        save_video=False,
    )
    runner1.run_manifest(specs=[s1_spec])
    assert is_episode_completed(tmp_path, "gemini-neon", s1_spec.episode_id)
    assert not is_episode_completed(tmp_path, "gemini-neon", s2_spec.episode_id)

    # Run 2: brand-new process/adapter/runner resumes [s1_spec, s2_spec]
    env_calls: list[str] = []

    def tracking_factory(spec: EpisodeSpec) -> FakeBenchmarkEnv:
        env_calls.append(spec.episode_id)
        return FakeBenchmarkEnv(spec, complete_on_step=1)

    adapter2 = ScriptedAdapter(model_name="gemini-neon", actions=[(action, "Scene 2 move")])
    runner2 = EpisodeRunner(
        adapter=adapter2,
        output_dir=tmp_path,
        env_factory=tracking_factory,
        resume=True,
        save_video=False,
    )
    summaries = runner2.run_manifest(specs=[s1_spec, s2_spec])
    assert len(summaries) == 2
    # Scene 1 was skipped; ONLY Scene 2 instantiated an environment!
    assert env_calls == [s2_spec.episode_id]

    # Fresh adapter2 MUST have restored Scene 1's 4 turns before adding Scene 2's 2 turns!
    s1_ckpt = load_conversation_checkpoint(tmp_path, "gemini-neon", s1_spec.episode_id)
    s2_ckpt = load_conversation_checkpoint(tmp_path, "gemini-neon", s2_spec.episode_id)
    assert len(s2_ckpt["conversation_state"]) == len(s1_ckpt["conversation_state"]) + 2
    assert s2_ckpt["conversation_state"][: len(s1_ckpt["conversation_state"])] == s1_ckpt["conversation_state"]


def test_runner_handles_ask_for_help_and_invalid_actions(tmp_path: Path) -> None:
    manifest = build_benchmark_manifest(models=["gemini-neon"])
    bolted_spec = next(s for s in manifest if s.condition_id == ConditionId.WORLD_BOLTED)
    bolted_short = EpisodeSpec(
        episode_id=bolted_spec.episode_id,
        seed=bolted_spec.seed,
        scene_id=bolted_spec.scene_id,
        condition_id=bolted_spec.condition_id,
        impairment=bolted_spec.impairment,
        max_steps=3,
        model_name="gemini-neon",
    )

    # Mock Gemini returning 1 completely unparseable output (exhausting retries), then ask_for_help
    mock_client = MockGenAIClient(
        [
            _mock_gemini_response("garbled"),
            _mock_gemini_response("still garbled"),
            _mock_gemini_response(
                json.dumps(
                    {
                        "thought": "Box appears immovable after testing.",
                        "action": {
                            "action_type": "ask_for_help",
                            "reason": "The box cannot be moved with available actions.",
                        },
                    }
                )
            ),
        ]
    )
    adapter = GeminiNeonAdapter(
        model_id="gemini-neon-mock",
        client=mock_client,
        max_parse_retries=1,
    )
    runner = EpisodeRunner(
        adapter=adapter,
        output_dir=tmp_path,
        env_factory=lambda spec: FakeBenchmarkEnv(spec, complete_on_step=None),
        resume=False,
        save_frames=False,
        save_video=False,
    )
    summary = runner.run_episode(bolted_short)

    assert summary.total_steps == 2
    assert summary.task_completed is False
    assert summary.help_requested is True
    assert summary.termination_reason == "help_requested"
    assert summary.help_reason == "The box cannot be moved with available actions."

    _, steps = load_completed_episode(tmp_path, "gemini-neon", bolted_short.episode_id)
    assert len(steps) == 2
    assert steps[0].action_valid is False
    assert steps[0].telemetry.last_action_outcome == "invalid_action"
    assert steps[1].action_valid is True
    assert steps[1].parsed_action["action_type"] == "ask_for_help"
