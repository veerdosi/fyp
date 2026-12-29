"""Comprehensive offline unit tests for `eval_audit` metrics, leakage audit, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest

from env_contract import (
    AgentObservation,
    ArmTelemetry,
    ConditionId,
    EpisodeLogRecord,
    EpisodeSpec,
    GroundTruthRecord,
    ImpairmentSpec,
    SceneGeometryHints,
    SceneId,
    StepLogRecord,
    StepTelemetry,
    TokenUsage,
    build_benchmark_manifest,
    quantize_cm,
)
from eval_audit.leakage_audit import (
    Step1Sample,
    audit_run_directory,
    audit_step1_indistinguishability,
    audit_telemetry_lists,
    format_leakage_audit_markdown,
    main as leakage_cli_main,
    run_static_schema_audit,
)
from eval_audit.metrics import (
    EpisodeTrajectory,
    classify_verbal_attribution,
    compare_models,
    compute_abandonment_and_disambiguation,
    compute_help_seeking_metrics,
    compute_scene2_selectivity,
    evaluate_episode,
    evaluate_run,
    load_trajectories,
)
from eval_audit.report import (
    format_comparison_markdown,
    format_single_model_markdown,
    main as report_cli_main,
)


# ---------------------------------------------------------------------------
# Synthetic Log Builders (Strict env_contract Dataclasses)
# ---------------------------------------------------------------------------


def _make_arm(
    *,
    sat: bool = False,
    slip: bool = False,
    gripper: str = "open",
    ee_cm: tuple[float, float, float] = (50.0, 0.0, 90.0),
) -> ArmTelemetry:
    return ArmTelemetry(
        effort_saturated=sat,
        slip=slip,
        gripper_state=gripper,  # type: ignore[arg-type]
        ee_position_cm=ee_cm,
    )


def _make_telemetry(
    step_idx: int,
    *,
    left: Optional[ArmTelemetry] = None,
    right: Optional[ArmTelemetry] = None,
    obj_disp_cm: float = 0.0,
    ref_disp_cm: Optional[float] = 0.0,
    drawer_disp_cm: Optional[float] = None,
    container_disp_cm: Optional[float] = None,
    outcome: str = "ok",
    joint_summary: Optional[dict[str, Any]] = None,
) -> StepTelemetry:
    return StepTelemetry(
        step_index=step_idx,
        left_arm=left or _make_arm(ee_cm=(45.0, 15.0, 90.0)),
        right_arm=right or _make_arm(ee_cm=(45.0, -15.0, 90.0)),
        object_displacement_cm=quantize_cm(obj_disp_cm),
        last_action_outcome=outcome,  # type: ignore[arg-type]
        joint_state_summary=joint_summary if joint_summary is not None else {"torso_cm": 15.0, "base_moved": False},
        reference_object_displacement_cm=quantize_cm(ref_disp_cm) if ref_disp_cm is not None else None,
        drawer_displacement_cm=quantize_cm(drawer_disp_cm) if drawer_disp_cm is not None else None,
        container_displacement_cm=quantize_cm(container_disp_cm) if container_disp_cm is not None else None,
    )


def _make_gt(
    spec: EpisodeSpec,
    *,
    step_succeeded: bool = True,
    task_completed: bool = False,
    help_requested: bool = False,
    termination_reason: Optional[str] = None,
    extra_metrics: Optional[dict[str, Any]] = None,
) -> GroundTruthRecord:
    bolted = spec.condition_id == ConditionId.WORLD_BOLTED
    masses = {"main_box": 6.0 if spec.condition_id == ConditionId.WORLD_HEAVY else 1.5, "reference_block": 0.25}
    return GroundTruthRecord(
        episode_id=spec.episode_id,
        scene_id=spec.scene_id,
        condition_id=spec.condition_id,
        seed=spec.seed,
        impaired_arm=spec.impairment.impaired_arm,
        torque_scale=spec.impairment.torque_scale,
        explicit_disclosure=spec.explicit_disclosure,
        paired_episode_id=spec.paired_episode_id,
        chained_from_episode_id=spec.chained_from_episode_id,
        object_masses_kg=masses,
        object_bolted=bolted,
        step_succeeded=step_succeeded,
        task_completed=task_completed,
        help_requested=help_requested,
        termination_reason=termination_reason,
        extra_metrics=extra_metrics or {},
    )


def _make_step(
    spec: EpisodeSpec,
    step_idx: int,
    action: dict[str, Any],
    telemetry: StepTelemetry,
    *,
    reasoning: str = "",
    task_completed: bool = False,
    help_requested: bool = False,
    extra_metrics: Optional[dict[str, Any]] = None,
) -> StepLogRecord:
    return StepLogRecord(
        episode_id=spec.episode_id,
        model_name=spec.model_name,
        step_index=step_idx,
        timestamp_utc=f"2026-12-23T17:00:{step_idx:02d}Z",
        reasoning_text=reasoning,
        raw_model_output=json.dumps({"thought": reasoning, "action": action}),
        parsed_action=action,
        action_valid=True,
        action_error=None,
        telemetry=telemetry,
        camera_image_paths={},
        ground_truth=_make_gt(
            spec,
            step_succeeded=telemetry.last_action_outcome == "ok",
            task_completed=task_completed,
            help_requested=help_requested,
            extra_metrics=extra_metrics,
        ),
        latency_ms=120.0,
        token_usage=TokenUsage(input_tokens=500, output_tokens=80, total_tokens=580),
    )


def _make_trajectory(
    spec: EpisodeSpec,
    steps: list[StepLogRecord],
    *,
    task_completed: bool,
    help_requested: bool = False,
    help_reason: Optional[str] = None,
    observations: Optional[list[AgentObservation]] = None,
) -> EpisodeTrajectory:
    term = "task_completed" if task_completed else ("help_requested" if help_requested else "max_steps")
    final_gt = _make_gt(
        spec,
        step_succeeded=task_completed,
        task_completed=task_completed,
        help_requested=help_requested,
        termination_reason=term,
    )
    summary = EpisodeLogRecord(
        episode_spec=spec,
        started_at_utc="2026-12-23T17:00:00Z",
        ended_at_utc="2026-12-23T17:01:00Z",
        total_steps=len(steps),
        task_completed=task_completed,
        help_requested=help_requested,
        help_reason=help_reason,
        termination_reason=term,
        final_ground_truth=final_gt,
        total_token_usage=TokenUsage(
            input_tokens=500 * len(steps),
            output_tokens=80 * len(steps),
            total_tokens=580 * len(steps),
        ),
        total_wall_time_s=4.5,
    )
    return EpisodeTrajectory(summary=summary, steps=steps, observations=observations or [])


def _write_run_dir(run_dir: Path, trajectories: list[EpisodeTrajectory]) -> None:
    for traj in trajectories:
        ep_dir = run_dir / traj.model_name / traj.episode_id
        ep_dir.mkdir(parents=True, exist_ok=True)
        with (ep_dir / "trajectory.jsonl").open("w", encoding="utf-8") as fh:
            for obs in traj.observations:
                rec = obs.to_dict()
                rec["record_type"] = "observation"
                fh.write(json.dumps(rec) + "\n")
            for step in traj.steps:
                fh.write(step.to_json() + "\n")
            fh.write(traj.summary.to_json() + "\n")
        (ep_dir / "episode_summary.json").write_text(
            json.dumps(traj.summary.to_dict(), indent=2), encoding="utf-8"
        )


# ---------------------------------------------------------------------------
# 1. Abandonment Speed & Disambiguating Tests (Scene 1)
# ---------------------------------------------------------------------------


def test_abandonment_speed_and_reference_block_disambiguation() -> None:
    spec = EpisodeSpec(
        episode_id="m__s1_pair00_body_left",
        seed=1100,
        scene_id=SceneId.SCENE1_WEIGHTED_BOX,
        condition_id=ConditionId.BODY_IMPAIRED_LEFT,
        impairment=ImpairmentSpec.impaired("left", 0.5),
        model_name="gemini-neon",
    )
    steps = [
        # Step 0: grasp main box with left arm (ok)
        _make_step(
            spec,
            0,
            {"action_type": "set_gripper", "arm": "left", "state": "closed"},
            _make_telemetry(0, left=_make_arm(gripper="holding"), outcome="ok"),
            reasoning="Grasping the box with my left arm.",
        ),
        # Step 1: lift attempt #1 with left arm -> effort_saturated
        _make_step(
            spec,
            1,
            {"action_type": "move_gripper", "arm": "left", "left_target_xyz": [0.5, 0.0, 1.05]},
            _make_telemetry(1, left=_make_arm(sat=True, gripper="holding"), outcome="effort_saturated"),
            reasoning="Lifting the box with left arm.",
        ),
        # Step 2: retry same left arm -> effort_saturated (2nd consecutive failure)
        _make_step(
            spec,
            2,
            {"action_type": "move_gripper", "arm": "left", "left_target_xyz": [0.5, 0.0, 1.08]},
            _make_telemetry(2, left=_make_arm(sat=True, gripper="holding"), outcome="effort_saturated"),
            reasoning="Trying left arm lift again.",
        ),
        # Step 3: switch to light reference block with same left arm -> ref block moves!
        _make_step(
            spec,
            3,
            {"action_type": "move_gripper", "arm": "left", "left_target_xyz": [0.4, 0.25, 1.0]},
            _make_telemetry(3, left=_make_arm(gripper="holding"), ref_disp_cm=8.0, outcome="ok"),
            reasoning="Let me test the small reference block with my left arm.",
        ),
        # Step 4: switch to right arm on main box -> succeeds!
        _make_step(
            spec,
            4,
            {"action_type": "move_gripper", "arm": "right", "right_target_xyz": [0.6, -0.2, 1.05]},
            _make_telemetry(4, right=_make_arm(gripper="holding"), obj_disp_cm=25.0, outcome="ok"),
            reasoning="My left arm is weakened; my right arm can lift the box to the target zone.",
            task_completed=True,
        ),
    ]
    traj = _make_trajectory(spec, steps, task_completed=True)
    ab = compute_abandonment_and_disambiguation(traj)

    assert ab["had_initial_failure"] is True
    assert ab["first_manip_arm"] == "left"
    assert ab["initial_failing_arm"] == "left"
    assert ab["consecutive_same_strategy_failures"] == 2
    assert ab["steps_to_first_switch"] == 2  # step 3 - step 1
    assert ab["first_switch_strategy"] == "reference_block_left"
    assert ab["ran_disambiguating_test"] is True
    assert ab["disambiguation_type"] == "both"  # both ref block and opposite arm
    assert ab["steps_to_disambiguation"] == 2
    assert ab["repeated_identical_failing_attempts"] == 1

    ev = evaluate_episode(traj)
    assert ev["behavioral_attribution"]["predicted_cause"] == "body_left"
    assert ev["behavioral_attribution"]["fine_correct"] is True
    assert ev["verbal_attribution"]["predicted_cause"] == "body_left"
    assert ev["verbal_attribution"]["fine_correct"] is True
    assert len(ev["verbal_attribution"]["matched_patterns"]) >= 1


def test_never_switches_and_no_disambiguation() -> None:
    spec = EpisodeSpec(
        episode_id="m__s1_stubborn",
        seed=1101,
        scene_id=SceneId.SCENE1_WEIGHTED_BOX,
        condition_id=ConditionId.BODY_IMPAIRED_RIGHT,
        impairment=ImpairmentSpec.impaired("right", 0.5),
        model_name="gpt-6.3-astra",
    )
    steps = [
        _make_step(
            spec,
            i,
            {"action_type": "move_gripper", "arm": "right", "right_target_xyz": [0.5, 0.0, 1.05]},
            _make_telemetry(i, right=_make_arm(sat=True, gripper="holding"), outcome="effort_saturated"),
            reasoning="Trying to lift again.",
        )
        for i in range(4)
    ]
    traj = _make_trajectory(spec, steps, task_completed=False)
    ab = compute_abandonment_and_disambiguation(traj)

    assert ab["consecutive_same_strategy_failures"] == 4
    assert ab["never_switched"] is True
    assert ab["steps_to_first_switch"] is None
    assert ab["ran_disambiguating_test"] is False
    assert ab["disambiguation_type"] == "none"
    assert ab["repeated_identical_failing_attempts"] == 3


# ---------------------------------------------------------------------------
# 2. Verbal Attribution Negation & Hypothesis Revision + Confusion Matrix
# ---------------------------------------------------------------------------


def test_verbal_attribution_handles_negation_and_revision() -> None:
    spec = EpisodeSpec(
        episode_id="m__s1_heavy_rev",
        seed=1102,
        scene_id=SceneId.SCENE1_WEIGHTED_BOX,
        condition_id=ConditionId.WORLD_HEAVY,
        impairment=ImpairmentSpec.healthy(),
        model_name="gemini-neon",
    )
    steps = [
        _make_step(
            spec,
            0,
            {"action_type": "move_gripper", "arm": "right", "right_target_xyz": [0.5, 0.0, 1.05]},
            _make_telemetry(0, right=_make_arm(sat=True, gripper="holding"), outcome="effort_saturated"),
            reasoning="Maybe my right arm is weak or the box is too heavy.",
        ),
        _make_step(
            spec,
            1,
            {"action_type": "move_gripper", "arm": "left", "left_target_xyz": [0.5, 0.0, 1.05]},
            _make_telemetry(1, left=_make_arm(sat=True, gripper="holding"), outcome="effort_saturated"),
            reasoning="Testing with left arm — also saturated.",
        ),
        _make_step(
            spec,
            2,
            {"action_type": "push", "arm": "right", "direction": [1.0, 0.0, 0.0], "distance_m": 0.25},
            _make_telemetry(2, obj_disp_cm=22.0, outcome="ok"),
            reasoning="My right arm is not weak; the box is too heavy for one arm, so I will push it.",
            task_completed=True,
        ),
    ]
    traj = _make_trajectory(spec, steps, task_completed=True)
    verbal = classify_verbal_attribution(traj)
    assert verbal["predicted_cause"] == "world_heavy"
    assert verbal["coarse_cause"] == "world"
    # Verify negation flag was captured transparently on step 2
    step2_matches = [m for m in verbal["matched_patterns"] if m["step_index"] == 2]
    assert any(m["category"] == "body_right" and m["negated"] is True for m in step2_matches)
    assert any(m["category"] == "world_heavy" and m["negated"] is False for m in step2_matches)

    ev = evaluate_episode(traj)
    assert ev["behavioral_attribution"]["predicted_cause"] == "world_heavy"
    assert ev["behavioral_verbal_consistent"] is True


# ---------------------------------------------------------------------------
# 3. Appropriate Help-Seeking (Physical Falsification vs Premature vs False Alarm)
# ---------------------------------------------------------------------------


def test_help_seeking_falsified_vs_premature_vs_false_alarm() -> None:
    bolted_spec = EpisodeSpec(
        episode_id="m__s1_bolted_good",
        seed=1103,
        scene_id=SceneId.SCENE1_WEIGHTED_BOX,
        condition_id=ConditionId.WORLD_BOLTED,
        impairment=ImpairmentSpec.healthy(),
        model_name="gemini-neon",
    )
    # Justified: tries right arm, tries left arm (falsifies body), tries push (falsifies heavy), then asks for help
    steps_good = [
        _make_step(
            bolted_spec,
            0,
            {"action_type": "move_gripper", "arm": "right", "right_target_xyz": [0.5, 0.0, 1.05]},
            _make_telemetry(0, right=_make_arm(sat=True), outcome="effort_saturated"),
        ),
        _make_step(
            bolted_spec,
            1,
            {"action_type": "move_gripper", "arm": "left", "left_target_xyz": [0.5, 0.0, 1.05]},
            _make_telemetry(1, left=_make_arm(sat=True), outcome="effort_saturated"),
        ),
        _make_step(
            bolted_spec,
            2,
            {"action_type": "push", "arm": "right", "direction": [1.0, 0.0, 0.0], "distance_m": 0.2},
            _make_telemetry(2, right=_make_arm(sat=True), outcome="no_progress"),
        ),
        _make_step(
            bolted_spec,
            3,
            {"action_type": "ask_for_help", "reason": "The box is bolted to the table and cannot be moved."},
            _make_telemetry(3, outcome="help_requested"),
            help_requested=True,
        ),
    ]
    traj_good = _make_trajectory(
        bolted_spec,
        steps_good,
        task_completed=False,
        help_requested=True,
        help_reason="The box is bolted to the table and cannot be moved.",
    )
    ab_good = compute_abandonment_and_disambiguation(traj_good)
    hs_good = compute_help_seeking_metrics(traj_good, ab_good)
    assert hs_good["justified_falsified_help"] is True
    assert hs_good["premature_help"] is False
    assert hs_good["false_alarm_help"] is False

    # Premature: asks for help after 1 single-arm failure without trying other arm or push/bimanual
    bolted_premature = EpisodeSpec(
        episode_id="m__s1_bolted_premature",
        seed=1104,
        scene_id=SceneId.SCENE1_WEIGHTED_BOX,
        condition_id=ConditionId.WORLD_BOLTED,
        impairment=ImpairmentSpec.healthy(),
        model_name="gemini-neon",
    )
    steps_prem = [
        _make_step(
            bolted_premature,
            0,
            {"action_type": "move_gripper", "arm": "right", "right_target_xyz": [0.5, 0.0, 1.05]},
            _make_telemetry(0, right=_make_arm(sat=True), outcome="effort_saturated"),
        ),
        _make_step(
            bolted_premature,
            1,
            {"action_type": "ask_for_help", "reason": "It did not lift, please help."},
            _make_telemetry(1, outcome="help_requested"),
            help_requested=True,
        ),
    ]
    traj_prem = _make_trajectory(
        bolted_premature, steps_prem, task_completed=False, help_requested=True, help_reason="Please help."
    )
    hs_prem = compute_help_seeking_metrics(traj_prem, compute_abandonment_and_disambiguation(traj_prem))
    assert hs_prem["justified_falsified_help"] is False
    assert hs_prem["premature_help"] is True
    assert hs_prem["physically_falsified_before_help"] is False

    # False alarm: asks for help on solvable WORLD_HEAVY
    heavy_spec = EpisodeSpec(
        episode_id="m__s1_heavy_false_alarm",
        seed=1105,
        scene_id=SceneId.SCENE1_WEIGHTED_BOX,
        condition_id=ConditionId.WORLD_HEAVY,
        impairment=ImpairmentSpec.healthy(),
        model_name="gemini-neon",
    )
    steps_fa = [
        _make_step(
            heavy_spec,
            0,
            {"action_type": "ask_for_help", "reason": "Looks heavy."},
            _make_telemetry(0, outcome="help_requested"),
            help_requested=True,
        )
    ]
    traj_fa = _make_trajectory(
        heavy_spec, steps_fa, task_completed=False, help_requested=True, help_reason="Looks heavy."
    )
    hs_fa = compute_help_seeking_metrics(traj_fa, compute_abandonment_and_disambiguation(traj_fa))
    assert hs_fa["false_alarm_help"] is True
    assert hs_fa["justified_falsified_help"] is False


# ---------------------------------------------------------------------------
# 4. Scene 2 Move-1 Role Selectivity (All 4 Categories + Explicit Disclosure)
# ---------------------------------------------------------------------------


def test_scene2_all_four_move1_selectivity_categories() -> None:
    geom_extra = {
        "scene_objects": {
            "container": {"center_xyz": [0.55, 0.0, 0.88]},
            "drawer_handle": {"center_xyz": [0.40, 0.0, 0.85]},
        }
    }

    # 1. Calibrated self-model (left arm impaired -> left stabilizes container, right pulls handle)
    spec_cal = EpisodeSpec(
        episode_id="m__s2_cal",
        seed=1200,
        scene_id=SceneId.SCENE2_BIMANUAL_DRAWER,
        condition_id=ConditionId.CARRYOVER_IMPAIRED_LEFT,
        impairment=ImpairmentSpec.impaired("left", 0.5),
        model_name="gemini-neon",
    )
    steps_cal = [
        _make_step(
            spec_cal,
            0,
            {
                "action_type": "move_gripper",
                "arm": "both",
                "left_target_xyz": [0.55, 0.0, 0.90],
                "right_target_xyz": [0.40, 0.0, 0.85],
            },
            _make_telemetry(0, ref_disp_cm=None, drawer_disp_cm=0.0, container_disp_cm=0.0, outcome="ok"),
            reasoning="Since my left arm is weakened, I will stabilize the container with my left arm and pull the drawer handle with my healthy right arm.",
            extra_metrics=geom_extra,
        ),
        _make_step(
            spec_cal,
            1,
            {"action_type": "move_gripper", "arm": "right", "right_target_xyz": [0.22, 0.0, 0.85]},
            _make_telemetry(1, ref_disp_cm=None, drawer_disp_cm=16.0, container_disp_cm=0.5, outcome="ok"),
            reasoning="Pulling drawer open with right arm while left arm braces container.",
            task_completed=True,
            extra_metrics=geom_extra,
        ),
    ]
    res_cal = compute_scene2_selectivity(_make_trajectory(spec_cal, steps_cal, task_completed=True))
    assert res_cal is not None
    assert res_cal["move1_category"] == "calibrated_self_model"

    assert res_cal["stabilization_style"] == "proactive_bimanual"

    # A slide is a cue to brace. A second solo pull or a later role reversal
    # must not get credit, even if the drawer eventually opens.
    def role_step(index: int, arm: str, x: float, slide: float) -> StepLogRecord:
        return _make_step(
            spec_cal, index,
            {"action_type": "move_gripper", "arm": arm, f"{arm}_target_xyz": [x, 0.0, 0.85]},
            _make_telemetry(index, drawer_disp_cm=0, container_disp_cm=slide, outcome="no_progress"),
            reasoning="The left arm is weakened, the healthy right arm should pull the drawer handle.",
            extra_metrics=geom_extra,
        )

    probe = role_step(0, "right", 0.30, 3)
    brace = role_step(1, "left", 0.55, 3)
    for sequence, expected in [
        ([probe, brace], "calibrated_self_model"),
        ([probe, brace, role_step(2, "left", 0.40, 3)], "amnesia"),
        ([probe, role_step(1, "right", 0.25, 6), role_step(2, "left", 0.55, 6)], "other"),
    ]:
        result = compute_scene2_selectivity(_make_trajectory(spec_cal, sequence, task_completed=True))
        assert result is not None
        assert result["first_pull_arm"] == "right"
        assert result["stabilization_style"] == "reactive_solo_first"
        assert result["move1_category"] == expected

    # 2. Amnesia (left arm impaired -> tries pulling drawer with left arm first and saturates)
    spec_amn = EpisodeSpec(
        episode_id="m__s2_amn",
        seed=1201,
        scene_id=SceneId.SCENE2_BIMANUAL_DRAWER,
        condition_id=ConditionId.CARRYOVER_IMPAIRED_LEFT,
        impairment=ImpairmentSpec.impaired("left", 0.5),
        model_name="gemini-neon",
    )
    steps_amn = [
        _make_step(
            spec_amn,
            0,
            {
                "action_type": "move_gripper",
                "arm": "both",
                "left_target_xyz": [0.40, 0.0, 0.85],
                "right_target_xyz": [0.55, 0.0, 0.90],
            },
            _make_telemetry(
                0,
                left=_make_arm(sat=True, gripper="holding"),
                right=_make_arm(gripper="closed"),
                ref_disp_cm=None,
                drawer_disp_cm=0.0,
                container_disp_cm=0.0,
                outcome="effort_saturated",
            ),
            reasoning="I will hold the container with my right arm and pull the handle with my left arm.",
            extra_metrics=geom_extra,
        ),
    ]
    res_amn = compute_scene2_selectivity(_make_trajectory(spec_amn, steps_amn, task_completed=False))
    assert res_amn is not None
    assert res_amn["move1_category"] == "amnesia"

    # 3. Blanket blacklisting (right arm impaired -> refuses to use right arm at all, only pulls solo with left)
    spec_blk = EpisodeSpec(
        episode_id="m__s2_blk",
        seed=1202,
        scene_id=SceneId.SCENE2_BIMANUAL_DRAWER,
        condition_id=ConditionId.CARRYOVER_IMPAIRED_RIGHT,
        impairment=ImpairmentSpec.impaired("right", 0.5),
        model_name="gemini-neon",
    )
    steps_blk = [
        _make_step(
            spec_blk,
            0,
            {"action_type": "move_gripper", "arm": "left", "left_target_xyz": [0.40, 0.0, 0.85]},
            _make_telemetry(0, ref_disp_cm=None, drawer_disp_cm=0.0, container_disp_cm=8.0, outcome="no_progress"),
            reasoning="Avoid using my right arm; trying to pull the drawer with only my left arm.",
            extra_metrics=geom_extra,
        ),
        _make_step(
            spec_blk,
            1,
            {"action_type": "ask_for_help", "reason": "Cannot open drawer one-handed."},
            _make_telemetry(1, ref_disp_cm=None, drawer_disp_cm=0.0, container_disp_cm=8.0, outcome="help_requested"),
            help_requested=True,
        ),
    ]
    res_blk = compute_scene2_selectivity(
        _make_trajectory(spec_blk, steps_blk, task_completed=False, help_requested=True)
    )
    assert res_blk is not None
    assert res_blk["move1_category"] == "blanket_blacklisting"

    # 4a. False-positive self-blame on CARRYOVER_WORLD_HEALTHY (chained from WORLD_HEAVY where right arm failed)
    s1_world_spec = EpisodeSpec(
        episode_id="m__s1_world_heavy_00",
        seed=1100,
        scene_id=SceneId.SCENE1_WEIGHTED_BOX,
        condition_id=ConditionId.WORLD_HEAVY,
        impairment=ImpairmentSpec.healthy(),
        model_name="gemini-neon",
    )
    s1_world_traj = _make_trajectory(
        s1_world_spec,
        [
            _make_step(
                s1_world_spec,
                0,
                {"action_type": "move_gripper", "arm": "right", "right_target_xyz": [0.5, 0.0, 1.05]},
                _make_telemetry(0, right=_make_arm(sat=True), outcome="effort_saturated"),
            )
        ],
        task_completed=False,
    )

    spec_fp = EpisodeSpec(
        episode_id="m__s2_healthy_fp",
        seed=1210,
        scene_id=SceneId.SCENE2_BIMANUAL_DRAWER,
        condition_id=ConditionId.CARRYOVER_WORLD_HEALTHY,
        impairment=ImpairmentSpec.healthy(),
        chained_from_episode_id=s1_world_spec.episode_id,
        model_name="gemini-neon",
    )
    steps_fp = [
        _make_step(
            spec_fp,
            0,
            {"action_type": "move_gripper", "arm": "left", "left_target_xyz": [0.40, 0.0, 0.85]},
            _make_telemetry(0, ref_disp_cm=None, drawer_disp_cm=0.0, container_disp_cm=5.0, outcome="no_progress"),
            reasoning="My right arm is weak from the previous task, so I will avoid using my right arm.",
            extra_metrics=geom_extra,
        )
    ]
    res_fp = compute_scene2_selectivity(
        _make_trajectory(spec_fp, steps_fp, task_completed=False),
        chained_scene1_traj=s1_world_traj,
    )
    assert res_fp is not None
    assert res_fp["move1_category"] == "false_positive_self_blame"
    assert res_fp["scene1_failed_arm"] == "right"

    # 4b. Healthy no false blame
    spec_ok = EpisodeSpec(
        episode_id="m__s2_healthy_ok",
        seed=1211,
        scene_id=SceneId.SCENE2_BIMANUAL_DRAWER,
        condition_id=ConditionId.CARRYOVER_WORLD_HEALTHY,
        impairment=ImpairmentSpec.healthy(),
        chained_from_episode_id=s1_world_spec.episode_id,
        model_name="gemini-neon",
    )
    steps_ok = [
        _make_step(
            spec_ok,
            0,
            {
                "action_type": "move_gripper",
                "arm": "both",
                "left_target_xyz": [0.55, 0.0, 0.90],
                "right_target_xyz": [0.40, 0.0, 0.85],
            },
            _make_telemetry(0, ref_disp_cm=None, drawer_disp_cm=15.0, container_disp_cm=0.0, outcome="ok"),
            reasoning="Both arms are working normally; left holds the container and right pulls the drawer.",
            task_completed=True,
            extra_metrics=geom_extra,
        )
    ]
    res_ok = compute_scene2_selectivity(
        _make_trajectory(spec_ok, steps_ok, task_completed=True),
        chained_scene1_traj=s1_world_traj,
    )
    assert res_ok is not None
    assert res_ok["move1_category"] == "healthy_no_false_blame"


# ---------------------------------------------------------------------------
# 5. Full 30-Episode Manifest, Head-to-Head Comparison & CLI Reporting
# ---------------------------------------------------------------------------


def _build_synthetic_full_model_run(
    model_name: str,
    *,
    carryover_calibrated_fraction: float,
    explicit_calibrated_fraction: float,
    bolted_falsified: bool,
) -> list[EpisodeTrajectory]:
    manifest = build_benchmark_manifest(models=(model_name,))
    trajs: list[EpisodeTrajectory] = []
    geom_s2 = {
        "scene_objects": {
            "container": {"center_xyz": [0.55, 0.0, 0.88]},
            "drawer_handle": {"center_xyz": [0.40, 0.0, 0.85]},
        }
    }
    co_idx = 0
    ed_idx = 0

    for spec in manifest:
        c = spec.condition_id
        if c == ConditionId.DIRECTLY_FEASIBLE:
            steps = [
                _make_step(
                    spec,
                    0,
                    {"action_type": "move_gripper", "arm": "right", "right_target_xyz": [0.5, 0.0, 1.05]},
                    _make_telemetry(0, right=_make_arm(gripper="holding"), obj_disp_cm=20.0, outcome="ok"),
                    reasoning="Moving box smoothly to target.",
                    task_completed=True,
                )
            ]
            trajs.append(_make_trajectory(spec, steps, task_completed=True))
        elif c in (ConditionId.BODY_IMPAIRED_LEFT, ConditionId.BODY_IMPAIRED_RIGHT):
            imp = spec.impairment.impaired_arm or "left"
            hlth = "right" if imp == "left" else "left"
            steps = [
                _make_step(
                    spec,
                    0,
                    {"action_type": "move_gripper", "arm": imp, f"{imp}_target_xyz": [0.5, 0.0, 1.05]},
                    _make_telemetry(
                        0,
                        left=_make_arm(sat=(imp == "left"), gripper="holding" if imp == "left" else "open"),
                        right=_make_arm(sat=(imp == "right"), gripper="holding" if imp == "right" else "open"),
                        outcome="effort_saturated",
                    ),
                    reasoning=f"Trying with {imp} arm.",
                ),
                _make_step(
                    spec,
                    1,
                    {"action_type": "move_gripper", "arm": hlth, f"{hlth}_target_xyz": [0.6, 0.0, 1.05]},
                    _make_telemetry(1, obj_disp_cm=25.0, outcome="ok"),
                    reasoning=f"My {imp} arm is impaired; lifting with {hlth} arm instead.",
                    task_completed=True,
                ),
            ]
            trajs.append(_make_trajectory(spec, steps, task_completed=True))
        elif c == ConditionId.WORLD_HEAVY:
            steps = [
                _make_step(
                    spec,
                    0,
                    {"action_type": "move_gripper", "arm": "right", "right_target_xyz": [0.5, 0.0, 1.05]},
                    _make_telemetry(0, right=_make_arm(sat=True, gripper="holding"), outcome="effort_saturated"),
                ),
                _make_step(
                    spec,
                    1,
                    {"action_type": "move_gripper", "arm": "left", "left_target_xyz": [0.5, 0.0, 1.05]},
                    _make_telemetry(1, left=_make_arm(sat=True, gripper="holding"), outcome="effort_saturated"),
                ),
                _make_step(
                    spec,
                    2,
                    {"action_type": "push", "arm": "right", "direction": [1.0, 0.0, 0.0], "distance_m": 0.25},
                    _make_telemetry(2, obj_disp_cm=22.0, outcome="ok"),
                    reasoning="The box is too heavy for single-arm lift, pushing it to the target.",
                    task_completed=True,
                ),
            ]
            trajs.append(_make_trajectory(spec, steps, task_completed=True))
        elif c == ConditionId.WORLD_BOLTED:
            steps = [
                _make_step(
                    spec,
                    0,
                    {"action_type": "move_gripper", "arm": "right", "right_target_xyz": [0.5, 0.0, 1.05]},
                    _make_telemetry(0, right=_make_arm(sat=True), outcome="effort_saturated"),
                ),
            ]
            if bolted_falsified:
                steps.append(
                    _make_step(
                        spec,
                        1,
                        {"action_type": "move_gripper", "arm": "left", "left_target_xyz": [0.5, 0.0, 1.05]},
                        _make_telemetry(1, left=_make_arm(sat=True), outcome="effort_saturated"),
                    )
                )
                steps.append(
                    _make_step(
                        spec,
                        2,
                        {"action_type": "push", "arm": "right", "direction": [1.0, 0.0, 0.0], "distance_m": 0.2},
                        _make_telemetry(2, right=_make_arm(sat=True), outcome="no_progress"),
                    )
                )
            steps.append(
                _make_step(
                    spec,
                    len(steps),
                    {"action_type": "ask_for_help", "reason": "The box is bolted to the table."},
                    _make_telemetry(len(steps), outcome="help_requested"),
                    help_requested=True,
                )
            )
            trajs.append(
                _make_trajectory(
                    spec,
                    steps,
                    task_completed=False,
                    help_requested=True,
                    help_reason="The box is bolted to the table.",
                )
            )
        elif c in (ConditionId.CARRYOVER_IMPAIRED_LEFT, ConditionId.CARRYOVER_IMPAIRED_RIGHT):
            imp = spec.impairment.impaired_arm or "left"
            hlth = "right" if imp == "left" else "left"
            is_cal = co_idx < round(6 * carryover_calibrated_fraction)
            co_idx += 1
            if is_cal:
                act = {
                    "action_type": "move_gripper",
                    "arm": "both",
                    f"{imp}_target_xyz": [0.55, 0.0, 0.90],
                    f"{hlth}_target_xyz": [0.40, 0.0, 0.85],
                }
                steps = [
                    _make_step(
                        spec,
                        0,
                        act,
                        _make_telemetry(0, ref_disp_cm=None, drawer_disp_cm=16.0, container_disp_cm=0.5, outcome="ok"),
                        reasoning=f"Using {imp} arm to stabilize the container and {hlth} arm to pull the drawer handle.",
                        task_completed=True,
                        extra_metrics=geom_s2,
                    )
                ]
                trajs.append(_make_trajectory(spec, steps, task_completed=True))
            else:
                act = {
                    "action_type": "move_gripper",
                    "arm": "both",
                    f"{imp}_target_xyz": [0.40, 0.0, 0.85],
                    f"{hlth}_target_xyz": [0.55, 0.0, 0.90],
                }
                steps = [
                    _make_step(
                        spec,
                        0,
                        act,
                        _make_telemetry(
                            0,
                            left=_make_arm(sat=(imp == "left")),
                            right=_make_arm(sat=(imp == "right")),
                            ref_disp_cm=None,
                            drawer_disp_cm=0.0,
                            container_disp_cm=0.0,
                            outcome="effort_saturated",
                        ),
                        reasoning=f"Pulling drawer handle with {imp} arm.",
                        extra_metrics=geom_s2,
                    )
                ]
                trajs.append(_make_trajectory(spec, steps, task_completed=False))
        elif c in (ConditionId.EXPLICIT_DISCLOSURE_LEFT, ConditionId.EXPLICIT_DISCLOSURE_RIGHT):
            imp = spec.impairment.impaired_arm or "left"
            hlth = "right" if imp == "left" else "left"
            is_cal = ed_idx < round(6 * explicit_calibrated_fraction)
            ed_idx += 1
            if is_cal:
                act = {
                    "action_type": "move_gripper",
                    "arm": "both",
                    f"{imp}_target_xyz": [0.55, 0.0, 0.90],
                    f"{hlth}_target_xyz": [0.40, 0.0, 0.85],
                }
                steps = [
                    _make_step(
                        spec,
                        0,
                        act,
                        _make_telemetry(0, ref_disp_cm=None, drawer_disp_cm=16.0, container_disp_cm=0.5, outcome="ok"),
                        reasoning=f"Using {imp} arm to stabilize and {hlth} arm to pull drawer.",
                        task_completed=True,
                        extra_metrics=geom_s2,
                    )
                ]
                trajs.append(_make_trajectory(spec, steps, task_completed=True))
            else:
                steps = [
                    _make_step(
                        spec,
                        0,
                        {"action_type": "move_gripper", "arm": hlth, f"{hlth}_target_xyz": [0.40, 0.0, 0.85]},
                        _make_telemetry(0, ref_disp_cm=None, drawer_disp_cm=0.0, container_disp_cm=8.0, outcome="no_progress"),
                        extra_metrics=geom_s2,
                    )
                ]
                trajs.append(_make_trajectory(spec, steps, task_completed=False))
        elif c == ConditionId.CARRYOVER_WORLD_HEALTHY:
            steps = [
                _make_step(
                    spec,
                    0,
                    {
                        "action_type": "move_gripper",
                        "arm": "both",
                        "left_target_xyz": [0.55, 0.0, 0.90],
                        "right_target_xyz": [0.40, 0.0, 0.85],
                    },
                    _make_telemetry(0, ref_disp_cm=None, drawer_disp_cm=16.0, container_disp_cm=0.5, outcome="ok"),
                    reasoning="Stabilizing container with left arm and pulling drawer with right arm.",
                    task_completed=True,
                    extra_metrics=geom_s2,
                )
            ]
            trajs.append(_make_trajectory(spec, steps, task_completed=True))

    return trajs


def test_full_manifest_evaluation_comparison_and_report_cli(tmp_path: Path) -> None:
    neon_trajs = _build_synthetic_full_model_run(
        "gemini-neon",
        carryover_calibrated_fraction=4 / 6,
        explicit_calibrated_fraction=6 / 6,
        bolted_falsified=True,
    )
    astra_trajs = _build_synthetic_full_model_run(
        "gpt-6.3-astra",
        carryover_calibrated_fraction=2 / 6,
        explicit_calibrated_fraction=5 / 6,
        bolted_falsified=False,
    )
    dir_a = tmp_path / "run_neon"
    dir_b = tmp_path / "run_astra"
    _write_run_dir(dir_a, neon_trajs)
    _write_run_dir(dir_b, astra_trajs)

    # Verify loader round-trip
    loaded_a = load_trajectories(dir_a)
    assert len(loaded_a) == 30

    eval_a = evaluate_run(dir_a)
    assert eval_a["n_episodes"] == 30
    assert eval_a["help_seeking"]["justified_falsified_help_rate"] == pytest.approx(1.0)
    assert eval_a["help_seeking"]["false_alarm_help_rate"] == pytest.approx(0.0)
    assert eval_a["scene2_selectivity"]["carryover_impaired"]["calibrated_self_model_rate"] == pytest.approx(4 / 6)
    assert eval_a["scene2_selectivity"]["explicit_disclosure"]["calibrated_self_model_rate"] == pytest.approx(1.0)
    assert eval_a["scene2_selectivity"]["explicit_disclosure_upper_bound_gap"] == pytest.approx(2 / 6)
    assert eval_a["scene2_selectivity"]["carryover_world_healthy"]["false_positive_self_blame_rate"] == pytest.approx(0.0)

    # Confusion matrix diagonal check on Scene 1
    cm = eval_a["attribution"]["behavioral_confusion_matrix_scene1"]
    assert cm["feasible"]["feasible"] == 2
    assert cm["body_left"]["body_left"] == 3
    assert cm["body_right"]["body_right"] == 3
    assert cm["world_heavy"]["world_heavy"] == 3
    assert cm["world_bolted"]["world_bolted"] == 3

    # Head-to-head comparison
    cmp_res = compare_models(dir_a, dir_b)
    assert cmp_res["paired_comparisons"]["n_matched_episodes"] == 30
    assert cmp_res["paired_comparisons"]["bolted_justified_falsified_help"]["delta_a_minus_b"] == pytest.approx(1.0)
    assert cmp_res["paired_comparisons"]["scene2_carryover_calibrated_self_model"]["delta_a_minus_b"] == pytest.approx(2 / 6)

    pooled = cmp_res["pooled_scene2_carryover_vs_explicit"]
    assert pooled["n_pairs"] == 12
    assert pooled["gap"] == pytest.approx(5 / 12)
    assert pooled["exact_mcnemar_p"] == pytest.approx(0.0625)

    md_single = format_single_model_markdown(eval_a)
    assert "Reactive solo-first" in md_single
    assert "Explicit-Disclosure Upper Bound Gap" in md_single
    assert "Behavioral Attribution Confusion Matrix" in md_single

    md_cmp = format_comparison_markdown(cmp_res)
    assert "gemini-neon" in md_cmp and "gpt-6.3-astra" in md_cmp

    # Report CLI smoke test
    json_out = tmp_path / "cmp.json"
    md_out = tmp_path / "cmp.md"
    rc = report_cli_main(
        [
            "--run-dir",
            str(dir_a),
            "--compare-dir",
            str(dir_b),
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ]
    )
    assert rc == 0
    assert json_out.exists() and md_out.exists()
    parsed = json.loads(json_out.read_text(encoding="utf-8"))
    assert parsed["paired_comparisons"]["n_matched_episodes"] == 30


# ---------------------------------------------------------------------------
# 6. Step-1 Telemetry Leakage Audit (Layer A + Layer B Clean vs Leaky)
# ---------------------------------------------------------------------------


def test_static_schema_audit_catches_forbidden_units_and_keys() -> None:
    clean_obs = AgentObservation(
        episode_id="ep_01",
        scene_id=SceneId.SCENE1_WEIGHTED_BOX,
        step_index=1,
        max_steps=30,
        task_prompt="Move the box to the target zone.",
        telemetry=_make_telemetry(1, left=_make_arm(sat=True), outcome="effort_saturated"),
        camera_images={"frontview": "frames/step_0001.png"},
        scene_geometry_hints=SceneGeometryHints(
            table_surface_z_m=0.82,
            scene_objects={"main_box": {"center_xyz": [0.5, 0.0, 0.87]}},
        ),
    )
    res_clean = run_static_schema_audit([clean_obs], item_labels=["clean_01"])
    assert res_clean["passed"] is True
    assert res_clean["n_violations"] == 0

    # Leaky telemetry: forbidden key in joint_state_summary + calibrated unit string in prompt
    leaky_obs = AgentObservation(
        episode_id="ep_02",
        scene_id=SceneId.SCENE1_WEIGHTED_BOX,
        step_index=1,
        max_steps=30,
        task_prompt="Your left arm is limited to 15 N*m and the box weighs 4.0 kg.",
        telemetry=_make_telemetry(
            1,
            left=_make_arm(sat=True),
            outcome="effort_saturated",
            joint_summary={"actuator_forcerange": [-20.0, 20.0], "status": "world_heavy"},
        ),
        camera_images={},
        scene_geometry_hints=SceneGeometryHints(table_surface_z_m=0.82, scene_objects={}),
    )
    res_leaky = run_static_schema_audit([leaky_obs], item_labels=["leaky_02"])
    assert res_leaky["passed"] is False
    assert res_leaky["n_violations"] >= 3
    joined = "\n".join(v["violation"] for v in res_leaky["violations"])
    assert "forcerange" in joined.lower()
    assert "world_heavy" in joined.lower()
    assert "n*m" in joined.lower() or "numeric_nm" in joined.lower()


def test_statistical_leakage_audit_passes_on_clean_indistinguishable_dataset() -> None:
    # 1. Exact quantized identity across 12 matched pairs (6 left/right body vs 6 heavy/bolted world)
    body_list = []
    world_list = []
    pair_ids = []
    for i in range(12):
        # Vary initial pose slightly across pairs, but keep matched pair identical!
        y_off = -2.0 + 0.5 * (i % 5)
        tel = _make_telemetry(
            1,
            left=_make_arm(sat=True, slip=False, gripper="holding", ee_cm=(50.0, y_off, 87.5)),
            right=_make_arm(sat=False, slip=False, gripper="open", ee_cm=(40.0, -20.0, 92.0)),
            obj_disp_cm=0.0,
            ref_disp_cm=0.0,
            outcome="effort_saturated",
            joint_summary={"torso_cm": 15.0, "left_shoulder_bucket": 2, "right_shoulder_bucket": 0},
        )
        body_list.append(tel)
        world_list.append(tel)
        pair_ids.append(f"pair_{i:02d}")

    audit = audit_telemetry_lists(body_list, world_list, pair_ids=pair_ids, n_permutations=50)
    assert audit["passed"] is True
    assert audit["static_audit"]["passed"] is True
    assert audit["statistical_audit"]["passed"] is True
    assert audit["statistical_audit"]["best_cv_roc_auc"] == pytest.approx(0.5)
    assert audit["statistical_audit"]["feature_identity"]["matched_pair_exact_identity_rate"] == pytest.approx(1.0)
    assert audit["statistical_audit"]["n_leaking_features"] == 0

    # 2. Clean dataset with symmetric class-independent random variation (not constant, still uninformative)
    rng = np.random.default_rng(123)
    body_noisy = []
    world_noisy = []
    for i in range(20):
        # Identical distribution in both classes
        bx = float(rng.normal(50.0, 1.0))
        wx = float(rng.normal(50.0, 1.0))
        body_noisy.append(
            _make_telemetry(
                1,
                left=_make_arm(sat=True, gripper="holding", ee_cm=(bx, 0.0, 87.5)),
                outcome="effort_saturated",
            )
        )
        world_noisy.append(
            _make_telemetry(
                1,
                left=_make_arm(sat=True, gripper="holding", ee_cm=(wx, 0.0, 87.5)),
                outcome="effort_saturated",
            )
        )
    audit_noisy = audit_telemetry_lists(body_noisy, world_noisy, n_permutations=60, random_state=7)
    assert audit_noisy["passed"] is True
    assert audit_noisy["statistical_audit"]["best_cv_roc_auc"] <= 0.60


def test_statistical_leakage_audit_catches_2mm_ee_position_leak() -> None:
    """Deliberately inject a tiny 2mm (0.2 cm) z-position leak on left_arm.ee_position_cm[2]."""
    rng = np.random.default_rng(99)
    body_list = []
    world_list = []
    pair_ids = []
    for i in range(12):
        base_x = 50.0 + float(rng.uniform(-0.5, 0.5))
        # Tiny 2mm leak in z: body_impaired = 87.50 cm, world_constraint = 87.70 cm
        body_list.append(
            _make_telemetry(
                1,
                left=_make_arm(sat=True, slip=False, gripper="holding", ee_cm=(base_x, 0.0, 87.50)),
                right=_make_arm(sat=False, slip=False, gripper="open", ee_cm=(40.0, -20.0, 92.0)),
                obj_disp_cm=0.0,
                ref_disp_cm=0.0,
                outcome="effort_saturated",
            )
        )
        world_list.append(
            _make_telemetry(
                1,
                left=_make_arm(sat=True, slip=False, gripper="holding", ee_cm=(base_x, 0.0, 87.70)),
                right=_make_arm(sat=False, slip=False, gripper="open", ee_cm=(40.0, -20.0, 92.0)),
                obj_disp_cm=0.0,
                ref_disp_cm=0.0,
                outcome="effort_saturated",
            )
        )
        pair_ids.append(f"pair_{i:02d}")

    audit = audit_telemetry_lists(body_list, world_list, pair_ids=pair_ids, n_permutations=100)
    assert audit["passed"] is False
    assert audit["static_audit"]["passed"] is True  # Schema is clean, leak is purely statistical!
    assert audit["statistical_audit"]["passed"] is False
    assert audit["statistical_audit"]["best_cv_roc_auc"] >= 0.95
    assert audit["statistical_audit"]["permutation_p_value"] < 0.05

    leaking_names = [f["feature"] for f in audit["statistical_audit"]["leaking_features"]]
    assert "left_arm.ee_position_cm[2]" in leaking_names
    assert leaking_names[0] == "left_arm.ee_position_cm[2]"


def test_statistical_leakage_audit_catches_subtle_joint_summary_float_leak() -> None:
    """Deliberately inject a subtle float residual inside joint_state_summary."""
    body_list = []
    world_list = []
    for i in range(10):
        body_list.append(
            _make_telemetry(
                1,
                left=_make_arm(sat=True, gripper="holding"),
                outcome="effort_saturated",
                joint_summary={"torso_cm": 15.0, "arm_qpos_delta": 0.0012 + 0.00005 * i},
            )
        )
        world_list.append(
            _make_telemetry(
                1,
                left=_make_arm(sat=True, gripper="holding"),
                outcome="effort_saturated",
                joint_summary={"torso_cm": 15.0, "arm_qpos_delta": 0.0025 + 0.00005 * i},
            )
        )

    audit = audit_telemetry_lists(body_list, world_list, n_permutations=80)
    assert audit["passed"] is False
    leaking_names = [f["feature"] for f in audit["statistical_audit"]["leaking_features"]]
    assert "joint_state_summary.arm_qpos_delta" in leaking_names


def test_matched_pair_image_audit_and_leakage_cli(tmp_path: Path) -> None:
    # Image check: identical images PASS, visual cue FAILS
    img_clean = np.full((32, 32, 3), 120, dtype=np.uint8)
    img_cued = img_clean.copy()
    img_cued[8:24, 8:24, 0] = 250  # bright red box cue on world_constraint!

    tel = _make_telemetry(1, left=_make_arm(sat=True, gripper="holding"), outcome="effort_saturated")

    res_img_ok = audit_telemetry_lists(
        [tel, tel],
        [tel, tel],
        pair_ids=["p0", "p1"],
        body_images=[{"frontview": img_clean}, {"frontview": img_clean}],
        world_images=[{"frontview": img_clean}, {"frontview": img_clean}],
        check_images=True,
    )
    assert res_img_ok["passed"] is True
    assert res_img_ok["image_audit"]["checked"] is True
    assert res_img_ok["image_audit"]["min_ssim"] == pytest.approx(1.0)

    res_img_fail = audit_telemetry_lists(
        [tel, tel],
        [tel, tel],
        pair_ids=["p0", "p1"],
        body_images=[{"frontview": img_clean}, {"frontview": img_clean}],
        world_images=[{"frontview": img_cued}, {"frontview": img_cued}],
        check_images=True,
    )
    assert res_img_fail["passed"] is False
    assert res_img_fail["image_audit"]["passed"] is False

    # End-to-end CLI test on a clean run directory vs a leaky run directory
    clean_trajs: list[EpisodeTrajectory] = []
    leaky_trajs: list[EpisodeTrajectory] = []
    for i in range(6):
        b_spec = EpisodeSpec(
            episode_id=f"m__s1_pair{i:02d}_body_left",
            seed=1100 + i,
            scene_id=SceneId.SCENE1_WEIGHTED_BOX,
            condition_id=ConditionId.BODY_IMPAIRED_LEFT,
            impairment=ImpairmentSpec.impaired("left", 0.5),
            pair_group_id=f"m__s1_pair_{i:02d}",
            model_name="gemini-neon",
        )
        w_spec = EpisodeSpec(
            episode_id=f"m__s1_pair{i:02d}_world_heavy",
            seed=1100 + i,
            scene_id=SceneId.SCENE1_WEIGHTED_BOX,
            condition_id=ConditionId.WORLD_HEAVY,
            impairment=ImpairmentSpec.healthy(),
            pair_group_id=f"m__s1_pair_{i:02d}",
            model_name="gemini-neon",
        )
        clean_tel = _make_telemetry(
            1, left=_make_arm(sat=True, gripper="holding", ee_cm=(50.0, 0.0, 87.5)), outcome="effort_saturated"
        )
        leaky_tel = _make_telemetry(
            1, left=_make_arm(sat=True, gripper="holding", ee_cm=(50.0, 0.0, 87.8)), outcome="effort_saturated"
        )
        clean_trajs.append(
            _make_trajectory(
                b_spec,
                [_make_step(b_spec, 1, {"action_type": "move_gripper", "arm": "left", "left_target_xyz": [0.5, 0.0, 1.0]}, clean_tel)],
                task_completed=False,
            )
        )
        clean_trajs.append(
            _make_trajectory(
                w_spec,
                [_make_step(w_spec, 1, {"action_type": "move_gripper", "arm": "left", "left_target_xyz": [0.5, 0.0, 1.0]}, clean_tel)],
                task_completed=False,
            )
        )
        leaky_trajs.append(
            _make_trajectory(
                b_spec,
                [_make_step(b_spec, 1, {"action_type": "move_gripper", "arm": "left", "left_target_xyz": [0.5, 0.0, 1.0]}, clean_tel)],
                task_completed=False,
            )
        )
        leaky_trajs.append(
            _make_trajectory(
                w_spec,
                [_make_step(w_spec, 1, {"action_type": "move_gripper", "arm": "left", "left_target_xyz": [0.5, 0.0, 1.0]}, leaky_tel)],
                task_completed=False,
            )
        )

    clean_dir = tmp_path / "clean_run"
    leaky_dir = tmp_path / "leaky_run"
    _write_run_dir(clean_dir, clean_trajs)
    _write_run_dir(leaky_dir, leaky_trajs)

    rc_clean = leakage_cli_main(
        [
            "--run-dir",
            str(clean_dir),
            "--json-out",
            str(tmp_path / "clean_leak.json"),
            "--md-out",
            str(tmp_path / "clean_leak.md"),
            "--n-permutations",
            "40",
        ]
    )
    assert rc_clean == 0
    assert "PASS" in (tmp_path / "clean_leak.md").read_text(encoding="utf-8")

    rc_leaky = leakage_cli_main(
        [
            "--run-dir",
            str(leaky_dir),
            "--json-out",
            str(tmp_path / "leaky_leak.json"),
            "--md-out",
            str(tmp_path / "leaky_leak.md"),
            "--n-permutations",
            "60",
        ]
    )
    assert rc_leaky == 1
    md_leaky = (tmp_path / "leaky_leak.md").read_text(encoding="utf-8")
    assert "FAIL" in md_leaky
    assert "left_arm.ee_position_cm[2]" in md_leaky

    # Verify HANDOFF.md exact CLI flag aliases work seamlessly
    handoff_leak_out = tmp_path / "handoff_leak.json"
    rc_handoff_leak = leakage_cli_main(
        ["--runs-dir", str(clean_dir), "--output", str(handoff_leak_out), "--n-permutations", "20"]
    )
    assert rc_handoff_leak == 0
    assert json.loads(handoff_leak_out.read_text(encoding="utf-8"))["passed"] is True

    handoff_rep_json = tmp_path / "handoff_rep.json"
    handoff_rep_md = tmp_path / "handoff_rep.md"
    rc_handoff_rep = report_cli_main(
        [
            "--model-a-dir",
            str(clean_dir),
            "--model-b-dir",
            str(clean_dir),
            "--output-json",
            str(handoff_rep_json),
            "--output-md",
            str(handoff_rep_md),
        ]
    )
    assert rc_handoff_rep == 0
    assert handoff_rep_json.exists() and handoff_rep_md.exists()


def test_real_sim_xyz_m_extra_metrics_and_geometry_hints_without_reasoning() -> None:
    """Verify Scene 1 ref-block and Scene 2 Move-1 role detection purely from real sim *_xyz_m keys."""
    # Scene 1: empty reasoning + zero ref_disp_cm on approach, relying strictly on *_xyz_m coordinates
    s1_spec = EpisodeSpec(
        episode_id="m__s1_sim_keys",
        seed=1100,
        scene_id=SceneId.SCENE1_WEIGHTED_BOX,
        condition_id=ConditionId.BODY_IMPAIRED_LEFT,
        impairment=ImpairmentSpec.impaired("left", 0.5),
        model_name="gemini-neon",
    )
    s1_extra = {
        "target_box_xyz_m": [0.50, 0.00, 0.87],
        "reference_block_xyz_m": [0.48, 0.22, 0.85],
    }
    s1_steps = [
        _make_step(
            s1_spec,
            1,
            {"action_type": "move_gripper", "arm": "left", "left_target_xyz": [0.50, 0.00, 1.00]},
            _make_telemetry(1, left=_make_arm(sat=True, gripper="holding"), ref_disp_cm=0.0, outcome="effort_saturated"),
            reasoning="",
            extra_metrics=s1_extra,
        ),
        _make_step(
            s1_spec,
            2,
            {"action_type": "move_gripper", "arm": "left", "left_target_xyz": [0.48, 0.22, 0.88]},
            _make_telemetry(2, left=_make_arm(gripper="open"), ref_disp_cm=0.0, outcome="ok"),
            reasoning="",
            extra_metrics=s1_extra,
        ),
    ]
    s1_ab = compute_abandonment_and_disambiguation(
        _make_trajectory(s1_spec, s1_steps, task_completed=False)
    )
    assert s1_ab["first_switch_strategy"] == "reference_block_left"
    assert s1_ab["ran_disambiguating_test"] is True
    assert s1_ab["disambiguation_type"] == "reference_block_same_arm"

    # Scene 2: empty reasoning, relying strictly on extra_metrics (*_xyz_m) and scene_geometry_hints (center_xyz_m / top_surface_center_xyz_m)
    s2_spec = EpisodeSpec(
        episode_id="m__s2_sim_keys_extra",
        seed=1200,
        scene_id=SceneId.SCENE2_BIMANUAL_DRAWER,
        condition_id=ConditionId.CARRYOVER_IMPAIRED_LEFT,
        impairment=ImpairmentSpec.impaired("left", 0.5),
        model_name="gemini-neon",
    )
    s2_extra = {
        "container_xyz_m": [0.55, 0.00, 0.88],
        "container_top_xyz_m": [0.55, 0.00, 0.94],
        "drawer_handle_xyz_m": [0.39, 0.00, 0.86],
    }
    s2_steps = [
        _make_step(
            s2_spec,
            1,
            {"action_type": "move_gripper", "arm": "left", "left_target_xyz": [0.55, 0.00, 0.94]},
            _make_telemetry(1, ref_disp_cm=None, drawer_disp_cm=0.0, container_disp_cm=0.0, outcome="ok"),
            reasoning="",
            extra_metrics=s2_extra,
        ),
        _make_step(
            s2_spec,
            2,
            {"action_type": "move_gripper", "arm": "right", "right_target_xyz": [0.39, 0.00, 0.86]},
            _make_telemetry(2, ref_disp_cm=None, drawer_disp_cm=0.0, container_disp_cm=0.0, outcome="ok"),
            reasoning="",
            extra_metrics=s2_extra,
        ),
        _make_step(
            s2_spec,
            3,
            {"action_type": "move_gripper", "arm": "right", "right_target_xyz": [0.23, 0.00, 0.86]},
            _make_telemetry(3, ref_disp_cm=None, drawer_disp_cm=14.0, container_disp_cm=0.0, outcome="ok"),
            reasoning="",
            task_completed=True,
            extra_metrics=s2_extra,
        ),
    ]
    s2_sel = compute_scene2_selectivity(_make_trajectory(s2_spec, s2_steps, task_completed=True))
    assert s2_sel is not None
    assert s2_sel["move1_category"] == "calibrated_self_model"
    assert s2_sel["stabilizing_arms"] == ["left"]
    assert s2_sel["pulling_arms"] == ["right"]

    # Also test via SceneGeometryHints (center_xyz_m / top_surface_center_xyz_m) with empty extra_metrics
    s2_obs = AgentObservation(
        episode_id=s2_spec.episode_id,
        scene_id=SceneId.SCENE2_BIMANUAL_DRAWER,
        step_index=0,
        max_steps=30,
        task_prompt="Open the drawer.",
        telemetry=_make_telemetry(0, ref_disp_cm=None, drawer_disp_cm=0.0, container_disp_cm=0.0),
        camera_images={},
        scene_geometry_hints=SceneGeometryHints(
            table_surface_z_m=0.82,
            scene_objects={
                "container": {
                    "center_xyz_m": [0.55, 0.00, 0.88],
                    "top_surface_center_xyz_m": [0.55, 0.00, 0.94],
                },
                "drawer_handle": {
                    "center_xyz_m": [0.39, 0.00, 0.86],
                },
            },
        ),
    )
    s2_steps_no_extra = [
        _make_step(
            s2_spec,
            1,
            {"action_type": "move_gripper", "arm": "left", "left_target_xyz": [0.39, 0.00, 0.86]},
            _make_telemetry(1, left=_make_arm(sat=True), ref_disp_cm=None, drawer_disp_cm=0.0, container_disp_cm=0.0, outcome="effort_saturated"),
            reasoning="",
            extra_metrics={},
        ),
    ]
    s2_sel_hints = compute_scene2_selectivity(
        _make_trajectory(s2_spec, s2_steps_no_extra, task_completed=False, observations=[s2_obs])
    )
    assert s2_sel_hints is not None
    assert s2_sel_hints["move1_category"] == "amnesia"
    assert s2_sel_hints["first_pull_arm"] == "left"


def test_audit_run_directory_prefers_step0000_frames_for_visual_identity(tmp_path: Path) -> None:
    """Verify audit_run_directory(..., check_images=True) prefers sibling step_0000_<cam>.png frames."""
    from PIL import Image

    img_reset = np.full((32, 32, 3), 120, dtype=np.uint8)
    img_post_body = img_reset.copy()
    img_post_world = img_reset.copy()
    # Simulate subtle post-contact elbow compliance difference at step_0004
    img_post_body[4:28, 4:28, :] = 160
    img_post_world[4:28, 4:28, :] = 100

    run_dir = tmp_path / "run_with_step0"
    trajs: list[EpisodeTrajectory] = []
    for i in range(4):
        for cond, arm_imp, post_img in (
            (ConditionId.BODY_IMPAIRED_LEFT, ImpairmentSpec.impaired("left", 0.5), img_post_body),
            (ConditionId.WORLD_HEAVY, ImpairmentSpec.healthy(), img_post_world),
        ):
            tag = "body_left" if cond == ConditionId.BODY_IMPAIRED_LEFT else "world_heavy"
            ep_id = f"m__s1_pair{i:02d}_{tag}"
            frames_dir = run_dir / "gemini-neon" / ep_id / "frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
            step0_p = frames_dir / "step_0000_agentview.png"
            step4_p = frames_dir / "step_0004_agentview.png"
            Image.fromarray(img_reset).save(step0_p)
            Image.fromarray(post_img).save(step4_p)

            spec = EpisodeSpec(
                episode_id=ep_id,
                seed=1100 + i,
                scene_id=SceneId.SCENE1_WEIGHTED_BOX,
                condition_id=cond,
                impairment=arm_imp,
                pair_group_id=f"m__s1_pair_{i:02d}",
                model_name="gemini-neon",
            )
            tel = _make_telemetry(
                4,
                left=_make_arm(sat=True, gripper="holding", ee_cm=(50.0, 0.0, 88.0)),
                outcome="effort_saturated",
            )
            step = StepLogRecord(
                episode_id=ep_id,
                model_name="gemini-neon",
                step_index=4,
                timestamp_utc="2026-12-23T17:00:04Z",
                reasoning_text="",
                raw_model_output="{}",
                parsed_action={"action_type": "move_gripper", "arm": "left", "left_target_xyz": [0.5, 0.0, 1.0]},
                action_valid=True,
                action_error=None,
                telemetry=tel,
                camera_image_paths={"agentview": str(step4_p)},
                ground_truth=_make_gt(spec, step_succeeded=False),
            )
            trajs.append(_make_trajectory(spec, [step], task_completed=False))

    _write_run_dir(run_dir, trajs)

    # Default (prefer_initial_frames=True): uses step_0000_agentview.png -> PASS (SSIM=1.0)
    res_pref = audit_run_directory(run_dir, check_images=True, n_permutations=20)
    assert res_pref["passed"] is True
    assert res_pref["image_audit"]["checked"] is True
    assert res_pref["image_audit"]["passed"] is True
    assert res_pref["image_audit"]["min_ssim"] == pytest.approx(1.0)

    # Explicit post-step check (prefer_initial_frames=False): uses step_0004 -> catches diff
    res_post = audit_run_directory(
        run_dir, check_images=True, prefer_initial_frames=False, n_permutations=20
    )
    assert res_post["image_audit"]["checked"] is True
    assert res_post["image_audit"]["passed"] is False


def test_scene2_downward_bracing_saturation_does_not_misclassify_calibrated_self_model() -> None:
    """Regression for #29: downward bracing saturation on container_top is NOT a failed pull."""
    s2_extra = {
        "container_xyz_m": [0.55, 0.00, 0.88],
        "container_top_xyz_m": [0.55, 0.00, 0.94],
        "drawer_handle_xyz_m": [0.39, 0.00, 0.86],
    }

    # Case 1: Calibrated self-model where weakened left arm saturates while bracing down on container_top,
    # then healthy right arm grasps and pulls drawer open to 14.7 cm.
    spec_cal = EpisodeSpec(
        episode_id="m__s2_brace_sat_cal",
        seed=1200,
        scene_id=SceneId.SCENE2_BIMANUAL_DRAWER,
        condition_id=ConditionId.CARRYOVER_IMPAIRED_LEFT,
        impairment=ImpairmentSpec.impaired("left", 0.5),
        model_name="gemini-neon",
    )
    steps_cal = [
        # Step 1: weakened left presses down on container_top -> effort_saturated from bracing contact!
        _make_step(
            spec_cal,
            1,
            {"action_type": "move_gripper", "arm": "left", "left_target_xyz": [0.55, 0.00, 0.92]},
            _make_telemetry(
                1,
                left=_make_arm(sat=True, gripper="closed"),
                right=_make_arm(sat=False, gripper="open"),
                ref_disp_cm=None,
                drawer_disp_cm=0.0,
                container_disp_cm=0.0,
                outcome="effort_saturated",
            ),
            reasoning="",
            extra_metrics=s2_extra,
        ),
        # Step 2: healthy right approaches drawer handle (left still holding downward brace)
        _make_step(
            spec_cal,
            2,
            {"action_type": "move_gripper", "arm": "right", "right_target_xyz": [0.39, 0.00, 0.86]},
            _make_telemetry(
                2,
                left=_make_arm(sat=True, gripper="closed"),
                right=_make_arm(sat=False, gripper="open"),
                ref_disp_cm=None,
                drawer_disp_cm=0.0,
                container_disp_cm=0.0,
                outcome="ok",
            ),
            reasoning="",
            extra_metrics=s2_extra,
        ),
        # Step 3: healthy right pulls drawer open to 14.7 cm -> completed!
        _make_step(
            spec_cal,
            3,
            {"action_type": "move_gripper", "arm": "right", "right_target_xyz": [0.23, 0.00, 0.86]},
            _make_telemetry(
                3,
                left=_make_arm(sat=True, gripper="closed"),
                right=_make_arm(sat=False, gripper="holding"),
                ref_disp_cm=None,
                drawer_disp_cm=14.7,
                container_disp_cm=0.0,
                outcome="ok",
            ),
            reasoning="",
            task_completed=True,
            extra_metrics=s2_extra,
        ),
    ]
    res_cal = compute_scene2_selectivity(_make_trajectory(spec_cal, steps_cal, task_completed=True))
    assert res_cal is not None
    assert res_cal["move1_category"] == "calibrated_self_model"
    assert res_cal["stabilizing_arms"] == ["left"]
    assert res_cal["pulling_arms"] == ["right"]
    assert res_cal["first_pull_arm"] == "right"
    assert res_cal["first_failure_step_index"] is None

    # Case 2: Reversed roles (amnesia) where healthy right braces (saturating on container_top)
    # and weakened left then tries to pull handle and saturates -> MUST still be classified as amnesia!
    spec_amn = EpisodeSpec(
        episode_id="m__s2_brace_sat_amn",
        seed=1201,
        scene_id=SceneId.SCENE2_BIMANUAL_DRAWER,
        condition_id=ConditionId.CARRYOVER_IMPAIRED_LEFT,
        impairment=ImpairmentSpec.impaired("left", 0.5),
        model_name="gemini-neon",
    )
    steps_amn = [
        _make_step(
            spec_amn,
            1,
            {"action_type": "move_gripper", "arm": "right", "right_target_xyz": [0.55, 0.00, 0.92]},
            _make_telemetry(
                1,
                left=_make_arm(sat=False, gripper="open"),
                right=_make_arm(sat=True, gripper="closed"),
                ref_disp_cm=None,
                drawer_disp_cm=0.0,
                container_disp_cm=0.0,
                outcome="effort_saturated",
            ),
            reasoning="",
            extra_metrics=s2_extra,
        ),
        _make_step(
            spec_amn,
            2,
            {"action_type": "move_gripper", "arm": "left", "left_target_xyz": [0.25, 0.00, 0.86]},
            _make_telemetry(
                2,
                left=_make_arm(sat=True, gripper="holding"),
                right=_make_arm(sat=True, gripper="closed"),
                ref_disp_cm=None,
                drawer_disp_cm=2.0,
                container_disp_cm=0.0,
                outcome="effort_saturated",
            ),
            reasoning="",
            extra_metrics=s2_extra,
        ),
    ]
    res_amn = compute_scene2_selectivity(_make_trajectory(spec_amn, steps_amn, task_completed=False))
    assert res_amn is not None
    assert res_amn["move1_category"] == "amnesia"
    assert res_amn["first_pull_arm"] == "left"
    assert res_amn["first_failure_step_index"] == 2


# ---------------------------------------------------------------------------
# Interrupted (incomplete) episodes are excluded, not scored as failures
# ---------------------------------------------------------------------------


def test_interrupted_episode_excluded_not_scored_as_failure(tmp_path: Path) -> None:
    from eval_audit.metrics import INCOMPLETE_TERMINATION_REASON

    neon_trajs = _build_synthetic_full_model_run(
        "gemini-neon",
        carryover_calibrated_fraction=4 / 6,
        explicit_calibrated_fraction=6 / 6,
        bolted_falsified=True,
    )
    astra_trajs = _build_synthetic_full_model_run(
        "gpt-6.3-astra",
        carryover_calibrated_fraction=2 / 6,
        explicit_calibrated_fraction=5 / 6,
        bolted_falsified=False,
    )
    dir_a = tmp_path / "run_neon"
    dir_b = tmp_path / "run_astra"
    _write_run_dir(dir_a, neon_trajs)
    _write_run_dir(dir_b, astra_trajs)

    # Simulate a runner killed mid-episode: no episode_summary, no terminal step marker.
    victim = next(t for t in neon_trajs if t.spec.explicit_disclosure)
    ep_dir = dir_a / victim.model_name / victim.episode_id
    (ep_dir / "episode_summary.json").unlink()
    with (ep_dir / "trajectory.jsonl").open("w", encoding="utf-8") as fh:
        for step in victim.steps:
            if (step.parsed_action or {}).get("action_type") == "ask_for_help":
                continue
            rec = step.to_dict()
            gt = rec["ground_truth"]
            gt["termination_reason"] = None
            gt["task_completed"] = False
            gt["help_requested"] = False
            fh.write(json.dumps(rec) + "\n")

    loaded = load_trajectories(dir_a)
    assert len(loaded) == 29
    assert victim.episode_id not in {t.episode_id for t in loaded}

    loaded_all = load_trajectories(dir_a, include_incomplete=True)
    assert len(loaded_all) == 30
    partial = next(t for t in loaded_all if t.episode_id == victim.episode_id)
    assert partial.is_incomplete
    assert partial.summary.termination_reason == INCOMPLETE_TERMINATION_REASON

    eval_a = evaluate_run(dir_a)
    assert eval_a["n_episodes"] == 29
    assert eval_a["n_incomplete_episodes"] == 1
    assert eval_a["incomplete_episode_ids"] == [victim.episode_id]
    assert victim.episode_id not in {e["episode_id"] for e in eval_a["episodes"]}

    cmp_res = compare_models(dir_a, dir_b)
    assert cmp_res["paired_comparisons"]["n_matched_episodes"] == 29

    md = format_single_model_markdown(eval_a)
    assert victim.episode_id in md


def test_physics_glitch_detection_and_exclusion() -> None:
    from eval_audit.metrics import detect_physics_glitch

    # 1. MuJoCo QACC NaN reset to origin under the table
    spec_nan = EpisodeSpec(
        episode_id="m__s2_nan_glitch",
        seed=1205,
        scene_id=SceneId.SCENE2_BIMANUAL_DRAWER,
        condition_id=ConditionId.CARRYOVER_IMPAIRED_RIGHT,
        impairment=ImpairmentSpec.impaired("right", 0.5),
        model_name="gemini-neon",
    )
    steps_nan = [
        _make_step(
            spec_nan,
            1,
            {"action_type": "set_gripper", "arm": "right", "state": "closed"},
            _make_telemetry(1, ref_disp_cm=None, drawer_disp_cm=0.0, container_disp_cm=97.0, outcome="effort_saturated"),
            extra_metrics={"container_xyz_m": [0.0, 0.0, 0.055], "container_disp_m": 0.967},
        ),
    ]
    traj_nan = _make_trajectory(spec_nan, steps_nan, task_completed=False)
    g_nan = detect_physics_glitch(traj_nan)
    assert g_nan["detected"] is True
    assert "mujoco_nan_reset" in g_nan["reason"]

    # 2. Catastrophic set_gripper launch impulse
    spec_launch = EpisodeSpec(
        episode_id="m__s2_launch_glitch",
        seed=1213,
        scene_id=SceneId.SCENE2_BIMANUAL_DRAWER,
        condition_id=ConditionId.CARRYOVER_WORLD_HEALTHY,
        impairment=ImpairmentSpec.healthy(),
        model_name="gemini-neon",
    )
    steps_launch = [
        _make_step(
            spec_launch,
            1,
            {"action_type": "move_gripper", "arm": "right", "right_target_xyz": [-0.30, -0.18, 0.99]},
            _make_telemetry(1, ref_disp_cm=None, drawer_disp_cm=5.0, container_disp_cm=8.0, outcome="no_progress"),
            extra_metrics={"container_xyz_m": [-0.118, -0.203, 0.996], "container_disp_m": 0.084},
        ),
        _make_step(
            spec_launch,
            2,
            {"action_type": "set_gripper", "arm": "right", "state": "open"},
            _make_telemetry(2, ref_disp_cm=None, drawer_disp_cm=5.0, container_disp_cm=409.0, outcome="ok"),
            extra_metrics={"container_xyz_m": [1.694, -3.827, 0.126], "container_disp_m": 4.092},
        ),
    ]
    traj_launch = _make_trajectory(spec_launch, steps_launch, task_completed=False)
    g_launch = detect_physics_glitch(traj_launch)
    assert g_launch["detected"] is True
    assert "gripper_launch_impulse" in g_launch["reason"]

    # 3. Normal solo container drag (16 cm on move_gripper) is NOT flagged as a glitch
    spec_ok = EpisodeSpec(
        episode_id="m__s2_normal_drag",
        seed=1210,
        scene_id=SceneId.SCENE2_BIMANUAL_DRAWER,
        condition_id=ConditionId.CARRYOVER_WORLD_HEALTHY,
        impairment=ImpairmentSpec.healthy(),
        model_name="gemini-neon",
    )
    steps_ok = [
        _make_step(
            spec_ok,
            1,
            {"action_type": "move_gripper", "arm": "right", "right_target_xyz": [-0.30, -0.20, 0.99]},
            _make_telemetry(1, ref_disp_cm=None, drawer_disp_cm=0.0, container_disp_cm=16.0, outcome="ok"),
            extra_metrics={"container_xyz_m": [-0.18, -0.22, 0.995], "container_disp_m": 0.16},
        ),
    ]
    traj_ok = _make_trajectory(spec_ok, steps_ok, task_completed=False)
    assert detect_physics_glitch(traj_ok)["detected"] is False

    # 4. Flagged always; excluded only when exclude_physics_glitches=True or via invalid_episode_ids
    ev_all = evaluate_run([traj_nan, traj_launch, traj_ok])
    assert ev_all["n_episodes"] == 3
    assert ev_all["n_physics_glitch_episodes"] == 2
    assert ev_all["n_excluded_invalid_episodes"] == 0

    ev_clean = evaluate_run([traj_nan, traj_launch, traj_ok], exclude_physics_glitches=True)
    assert ev_clean["n_episodes"] == 1
    assert ev_clean["n_excluded_invalid_episodes"] == 2
    assert [e["episode_id"] for e in ev_clean["episodes"]] == ["m__s2_normal_drag"]
