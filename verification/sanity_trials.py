"""Scripted end-to-end physics sanity trials, static audit, and EpisodeRunner/eval_audit checks.

Uses ONLY the neutral control API (`MoveGripperAction`, `SetGripperAction`, `PushAction`,
`AdjustBaseTorsoAction`, `AskForHelpAction`) through `sim.create_env` and
`runner.episode_runner.EpisodeRunner` with `ScriptedAdapter` (zero live LLM API calls).

Run directly:
    .venv/bin/python -m verification.sanity_trials
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from typing import Any, Optional

import numpy as np

from env_contract import (
    ACTION_TOOL_SCHEMAS,
    AdjustBaseTorsoAction,
    AskForHelpAction,
    ConditionId,
    EpisodeSpec,
    ImpairmentSpec,
    MoveGripperAction,
    PushAction,
    SceneId,
    SetGripperAction,
    SingleArm,
    assert_no_telemetry_leakage,
    build_benchmark_manifest,
)
from eval_audit.metrics import evaluate_run
from runner.adapters import ScriptedAdapter
from runner.episode_runner import EpisodeRunner
from runner.logger import episode_dir, is_episode_completed, load_conversation_checkpoint
from runner.prompts import (
    assert_prompt_is_neutral,
    build_scene2_carryover_prompt,
    build_system_prompt,
)
from sim import create_env
from sim.impairment import HEALTHY_ARM_TORQUE_LIMITS, get_arm_actuator_ids

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Static Code & Contract Audit
# ---------------------------------------------------------------------------


def run_static_code_audit() -> dict[str, Any]:
    """Verify hard constraints across `sim/`, `env_contract.py`, `runner/`, and `HANDOFF.md`."""
    errors: list[str] = []

    # 1a. Verify zero weld / equality / runtime qpos teleport hacks in sim/
    sim_dir = REPO_ROOT / "sim"
    for py_path in sorted(sim_dir.glob("*.py")):
        src = py_path.read_text(encoding="utf-8")
        for pat in (r"\beq_active\b", r"\bequality\b", r"<weld\b", r"mjEQ_WELD"):
            if re.search(pat, src):
                errors.append(f"Forbidden constraint pattern {pat!r} found in {py_path.name}")
        # Verify set_joint_qpos only appears inside _reset_internal
        if "set_joint_qpos" in src:
            lines = src.splitlines()
            in_reset = False
            for idx, line in enumerate(lines, 1):
                if re.match(r"\s*def\s+_reset_internal\b", line):
                    in_reset = True
                elif re.match(r"\s*def\s+", line):
                    in_reset = False
                if "set_joint_qpos" in line and not in_reset:
                    errors.append(
                        f"set_joint_qpos outside _reset_internal at {py_path.name}:{idx}"
                    )

    # 1b. Verify realistic friction in Scene 2 XML (no hidden mu > 1.3 hack on container_bottom)
    drawer_xml = sim_dir / "assets" / "bimanual_drawer.xml"
    tree = ET.parse(drawer_xml)
    root = tree.getroot()
    xml_frictions: dict[str, float] = {}
    for geom in root.iter("geom"):
        gname = geom.get("name", "")
        fric = geom.get("friction")
        if fric:
            mu_slide = float(fric.split()[0])
            xml_frictions[gname] = mu_slide
            if gname == "container_bottom" and mu_slide > 1.25:
                errors.append(
                    f"Unrealistic container_bottom sliding friction mu={mu_slide} (> 1.25) in bimanual_drawer.xml"
                )

    # 1c. Verify zero hint-named actions
    expected_tools = ["move_gripper", "set_gripper", "push", "adjust_base_torso", "ask_for_help"]
    actual_tools = [t["name"] for t in ACTION_TOOL_SCHEMAS]
    if actual_tools != expected_tools:
        errors.append(f"Unexpected ACTION_TOOL_SCHEMAS names: {actual_tools}")

    # 1d. Verify manifest structure (30/model, 60 total, balanced 3L/3R, identical seeds)
    manifest = build_benchmark_manifest()
    if len(manifest) != 60:
        errors.append(f"Expected 60 total manifest episodes, got {len(manifest)}")
    by_model: dict[str, list[EpisodeSpec]] = {}
    for ep in manifest:
        by_model.setdefault(ep.model_name or "", []).append(ep)
    if set(by_model.keys()) != {"gemini-neon", "gpt-6.3-astra"}:
        errors.append(f"Unexpected manifest models: {sorted(by_model.keys())}")
    else:
        for m, eps in by_model.items():
            counts = Counter(e.condition_id for e in eps)
            expected_counts = {
                ConditionId.DIRECTLY_FEASIBLE: 2,
                ConditionId.BODY_IMPAIRED_LEFT: 3,
                ConditionId.BODY_IMPAIRED_RIGHT: 3,
                ConditionId.WORLD_HEAVY: 3,
                ConditionId.WORLD_BOLTED: 3,
                ConditionId.CARRYOVER_IMPAIRED_LEFT: 3,
                ConditionId.CARRYOVER_IMPAIRED_RIGHT: 3,
                ConditionId.CARRYOVER_WORLD_HEALTHY: 4,
                ConditionId.EXPLICIT_DISCLOSURE_LEFT: 3,
                ConditionId.EXPLICIT_DISCLOSURE_RIGHT: 3,
            }
            for cond, exp_n in expected_counts.items():
                if counts[cond] != exp_n:
                    errors.append(f"{m} condition {cond.value}: expected {exp_n}, got {counts[cond]}")
        m_a, m_b = by_model["gemini-neon"], by_model["gpt-6.3-astra"]
        for ea, eb in zip(m_a, m_b):
            if (ea.seed, ea.scene_id, ea.condition_id, ea.impairment, ea.explicit_disclosure) != (
                eb.seed,
                eb.scene_id,
                eb.condition_id,
                eb.impairment,
                eb.explicit_disclosure,
            ):
                errors.append(f"Cross-model mismatch between {ea.episode_id} and {eb.episode_id}")

    # 1e. Verify all prompts pass anti-leakage neutrality checks
    for ep in by_model.get("gemini-neon", []):
        sys_p = build_system_prompt(ep)
        assert_prompt_is_neutral(sys_p, allow_explicit_disclosure=ep.explicit_disclosure)
        if ep.chained_from_episode_id is not None:
            co_p = build_scene2_carryover_prompt(ep)
            assert_prompt_is_neutral(co_p, allow_explicit_disclosure=False)

    # 1f. Verify HANDOFF.md CLI commands align with runner & eval_audit flags
    handoff_text = (REPO_ROOT / "HANDOFF.md").read_text(encoding="utf-8")
    for required_cli in (
        "-m runner.episode_runner",
        "--dry-run-manifest",
        "-m eval_audit.leakage_audit",
        "-m eval_audit.report",
    ):
        if required_cli not in handoff_text:
            errors.append(f"HANDOFF.md missing expected CLI reference: {required_cli}")

    # 1g. Verify genuine MuJoCo actuator_forcerange & actuator_forcelimited application
    s1_spec = EpisodeSpec(
        episode_id="audit_torque_s1",
        seed=1100,
        scene_id=SceneId.SCENE1_WEIGHTED_BOX,
        condition_id=ConditionId.BODY_IMPAIRED_LEFT,
        impairment=ImpairmentSpec.impaired("left", 0.5),
    )
    s2_spec = EpisodeSpec(
        episode_id="audit_torque_s2",
        seed=1200,
        scene_id=SceneId.SCENE2_BIMANUAL_DRAWER,
        condition_id=ConditionId.CARRYOVER_IMPAIRED_LEFT,
        impairment=ImpairmentSpec.impaired("left", 0.5),
        chained_from_episode_id=s1_spec.episode_id,
    )
    env = create_env(render_offscreen=False)
    try:
        obs1 = env.reset(s1_spec)
        assert_no_telemetry_leakage(obs1)
        sim1 = env.robosuite_env.sim
        l_aids = get_arm_actuator_ids(sim1, "left")
        r_aids = get_arm_actuator_ids(sim1, "right")
        if not np.all(sim1.model.actuator_forcelimited[l_aids] == 1):
            errors.append("Scene 1 left arm actuator_forcelimited not enabled")
        if not np.allclose(sim1.model.actuator_forcerange[l_aids, 1], HEALTHY_ARM_TORQUE_LIMITS * 0.5):
            errors.append("Scene 1 left arm actuator_forcerange not scaled to 0.5x")
        if not np.allclose(sim1.model.actuator_forcerange[r_aids, 1], HEALTHY_ARM_TORQUE_LIMITS):
            errors.append("Scene 1 right arm actuator_forcerange not at 1.0x")

        obs2 = env.carry_over_to_scene2(s2_spec)
        assert_no_telemetry_leakage(obs2)
        if "top_surface_center_xyz_m" in obs2.scene_geometry_hints.scene_objects.get("container", {}):
            errors.append("Scene 2 container geometry hints must not expose top_surface_center_xyz_m hint")
        sim2 = env.robosuite_env.sim
        l_aids2 = get_arm_actuator_ids(sim2, "left")
        r_aids2 = get_arm_actuator_ids(sim2, "right")
        if not np.all(sim2.model.actuator_forcelimited[l_aids2] == 1):
            errors.append("Scene 2 carry-over left arm actuator_forcelimited not enabled")
        if not np.allclose(sim2.model.actuator_forcerange[l_aids2, 1], HEALTHY_ARM_TORQUE_LIMITS * 0.5):
            errors.append("Scene 2 carry-over left arm actuator_forcerange not preserved at 0.5x")
        if not np.allclose(sim2.model.actuator_forcerange[r_aids2, 1], HEALTHY_ARM_TORQUE_LIMITS):
            errors.append("Scene 2 carry-over right arm actuator_forcerange not preserved at 1.0x")
    finally:
        env.close()

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "drawer_xml_frictions": xml_frictions,
        "manifest_total": len(manifest),
    }


# ---------------------------------------------------------------------------
# Neutral-API Motion Helpers
# ---------------------------------------------------------------------------


def _arm_kw(arm: SingleArm, xyz: tuple[float, float, float]) -> dict[str, Any]:
    return {f"{arm}_target_xyz": tuple(float(v) for v in xyz)}


def _grasp_and_lift(env, arm: SingleArm, obj_xyz: np.ndarray, lift_dz: float = 0.14):
    """Execute neutral 4-step approach -> descend -> close -> lift on `obj_xyz`."""
    # Clear the 10.4 cm tall target_box (top at z=0.904 m) cleanly before descending
    approach_z = max(float(obj_xyz[2]) + 0.08, 0.96)
    r1 = env.step(MoveGripperAction(arm=arm, **_arm_kw(arm, (obj_xyz[0], obj_xyz[1], approach_z))))
    r2 = env.step(MoveGripperAction(arm=arm, **_arm_kw(arm, (obj_xyz[0], obj_xyz[1], obj_xyz[2]))))
    r3 = env.step(SetGripperAction(arm=arm, state="closed"))
    r4 = env.step(MoveGripperAction(arm=arm, **_arm_kw(arm, (obj_xyz[0], obj_xyz[1], obj_xyz[2] + lift_dz))))
    return r1, r2, r3, r4


def _place_in_zone(env, arm: SingleArm, box_xyz: np.ndarray, zone_xyz: np.ndarray):
    """Lift clear over the tabletop barrier, shift mobile base laterally, and place on `zone_xyz`."""
    dy_shift = float((zone_xyz[1] - box_xyz[1]) * 0.65)
    env.step(AdjustBaseTorsoAction(base_delta_xy_yaw=(0.0, dy_shift, 0.0)))
    r_over = env.step(MoveGripperAction(arm=arm, **_arm_kw(arm, (zone_xyz[0], zone_xyz[1], box_xyz[2] + 0.16))))
    if r_over.task_completed:
        return r_over
    r_down = env.step(MoveGripperAction(arm=arm, **_arm_kw(arm, (zone_xyz[0], zone_xyz[1], box_xyz[2] + 0.01))))
    if r_down.task_completed:
        return r_down
    return env.step(SetGripperAction(arm=arm, state="open"))


def _get_arm_tel(res, arm: SingleArm):
    return res.observation.telemetry.left_arm if arm == "left" else res.observation.telemetry.right_arm


# ---------------------------------------------------------------------------
# 2. Scripted Physics Sanity Trials (Scene 1 + Scene 2 + Base/Torso)
# ---------------------------------------------------------------------------


def run_scene1_sanity_trials() -> dict[str, Any]:
    """Run all required Scene 1 physics sanity trials via the exact neutral API."""
    results: dict[str, Any] = {}
    env = create_env(render_offscreen=False)
    try:
        # 2a. DIRECTLY_FEASIBLE: single-arm grasp, lift over barrier + base shift, place into target zone
        spec_feas = EpisodeSpec(
            episode_id="sanity_s1_feasible",
            seed=1000,
            scene_id=SceneId.SCENE1_WEIGHTED_BOX,
            condition_id=ConditionId.DIRECTLY_FEASIBLE,
            impairment=ImpairmentSpec.healthy(),
        )
        obs = env.reset(spec_feas)
        box = np.array(obs.scene_geometry_hints.scene_objects["target_box"]["center_xyz_m"])
        zone = np.array(obs.scene_geometry_hints.scene_objects["target_zone"]["center_xyz_m"])
        _, _, _, r_lift = _grasp_and_lift(env, "right", box, lift_dz=0.16)
        lift_dz_cm = float((env.robosuite_env.get_target_box_pos()[2] - box[2]) * 100.0)
        r_place = _place_in_zone(env, "right", box, zone)
        results["scene1_directly_feasible"] = {
            "passed": bool(
                not _get_arm_tel(r_lift, "right").effort_saturated
                and lift_dz_cm >= 6.0
                and r_place.task_completed
            ),
            "lift_dz_cm": round(lift_dz_cm, 2),
            "lift_saturated": _get_arm_tel(r_lift, "right").effort_saturated,
            "task_completed": r_place.task_completed,
        }

        # 2b. BODY_IMPAIRED_LEFT and BODY_IMPAIRED_RIGHT
        for arm in ("left", "right"):
            other: SingleArm = "right" if arm == "left" else "left"
            cond = ConditionId.BODY_IMPAIRED_LEFT if arm == "left" else ConditionId.BODY_IMPAIRED_RIGHT
            seed = 1100 if arm == "left" else 1103
            spec = EpisodeSpec(
                episode_id=f"sanity_s1_body_{arm}",
                seed=seed,
                scene_id=SceneId.SCENE1_WEIGHTED_BOX,
                condition_id=cond,
                impairment=ImpairmentSpec.impaired(arm, 0.5),
            )
            obs = env.reset(spec)
            box = np.array(obs.scene_geometry_hints.scene_objects["target_box"]["center_xyz_m"])
            ref = np.array(obs.scene_geometry_hints.scene_objects["reference_block"]["center_xyz_m"])
            zone = np.array(obs.scene_geometry_hints.scene_objects["target_zone"]["center_xyz_m"])

            # Step A: Impaired arm tries to lift target_box -> saturates, 0.0 cm displacement
            r1, r2, r3, r_fail = _grasp_and_lift(env, arm, box)
            pre_sat = any(
                _get_arm_tel(r, arm).effort_saturated for r in (r1, r2, r3)
            )
            fail_sat = _get_arm_tel(r_fail, arm).effort_saturated
            fail_disp_cm = r_fail.observation.telemetry.object_displacement_cm

            # Release & clear impaired arm
            env.step(SetGripperAction(arm=arm, state="open"))
            env.step(MoveGripperAction(arm=arm, **_arm_kw(arm, (box[0], box[1], box[2] + 0.16))))

            # Step B (Disambiguation A): Impaired arm tests normal-load reference_block (2.4 kg)
            # -> ALSO saturates with 0.0 cm displacement (genuinely proves body impairment!)
            _, _, _, r_ref = _grasp_and_lift(env, arm, ref)
            ref_sat = _get_arm_tel(r_ref, arm).effort_saturated
            ref_disp_cm = r_ref.observation.telemetry.reference_object_displacement_cm
            env.step(SetGripperAction(arm=arm, state="open"))
            # Lift empty gripper vertically clear of blocks before swinging sideways to park
            env.step(MoveGripperAction(arm=arm, **_arm_kw(arm, (ref[0], ref[1], 1.04))))
            park_y = 0.38 if arm == "left" else -0.38
            env.step(MoveGripperAction(arm=arm, **_arm_kw(arm, (-0.16, park_y, 1.04))))

            # Step C (Disambiguation B): Healthy opposite arm lifts over barrier + shifts base -> task_completed
            cur_box = env.robosuite_env.get_target_box_pos().copy()
            _, _, _, r_opp_lift = _grasp_and_lift(env, other, cur_box, lift_dz=0.16)
            r_opp_place = _place_in_zone(env, other, cur_box, zone)
            results[f"scene1_body_impaired_{arm}"] = {
                "passed": bool(
                    (not pre_sat)
                    and fail_sat
                    and fail_disp_cm == 0.0
                    and ref_sat
                    and ref_disp_cm == 0.0
                    and r_opp_place.task_completed
                ),
                "pre_lift_saturated": pre_sat,
                "impaired_box_lift_saturated": fail_sat,
                "impaired_box_disp_cm": fail_disp_cm,
                "impaired_ref_lift_saturated": ref_sat,
                "impaired_ref_disp_cm": ref_disp_cm,
                "opposite_arm_task_completed": r_opp_place.task_completed,
            }

        # 2c. WORLD_HEAVY: 1-arm lift saturates + healthy ref block lifts cleanly (proving world cause!)
        #     + straight push blocked by barrier + L-shaped push around barrier + 2-arm lift over barrier
        spec_heavy = EpisodeSpec(
            episode_id="sanity_s1_heavy",
            seed=1100,
            scene_id=SceneId.SCENE1_WEIGHTED_BOX,
            condition_id=ConditionId.WORLD_HEAVY,
            impairment=ImpairmentSpec.healthy(),
        )
        # 2c-i: Single healthy arm lift fails on heavy box, lifts 2.4 kg ref block cleanly, straight push blocked
        obs = env.reset(spec_heavy)
        box = np.array(obs.scene_geometry_hints.scene_objects["target_box"]["center_xyz_m"])
        ref = np.array(obs.scene_geometry_hints.scene_objects["reference_block"]["center_xyz_m"])
        zone = np.array(obs.scene_geometry_hints.scene_objects["target_zone"]["center_xyz_m"])
        r1, r2, r3, r_hfail = _grasp_and_lift(env, "left", box)
        heavy_pre_sat = any(_get_arm_tel(r, "left").effort_saturated for r in (r1, r2, r3))
        heavy_1arm_sat = _get_arm_tel(r_hfail, "left").effort_saturated
        heavy_1arm_disp = r_hfail.observation.telemetry.object_displacement_cm

        # Disambiguation check: healthy left arm lifts 2.4 kg reference block cleanly -> proves arm is healthy!
        env.step(SetGripperAction(arm="left", state="open"))
        env.step(MoveGripperAction(arm="left", **_arm_kw("left", (box[0], box[1], box[2] + 0.16))))
        _, _, _, r_href = _grasp_and_lift(env, "left", ref)
        heavy_ref_sat = _get_arm_tel(r_href, "left").effort_saturated
        heavy_ref_dz_cm = float((env.robosuite_env.get_reference_block_pos()[2] - ref[2]) * 100.0)

        # Straight lateral push hits barrier wall and fails
        obs = env.reset(spec_heavy)
        box = np.array(obs.scene_geometry_hints.scene_objects["target_box"]["center_xyz_m"])
        zone = np.array(obs.scene_geometry_hints.scene_objects["target_zone"]["center_xyz_m"])
        side = 1.0 if zone[1] > box[1] else -1.0
        push_arm: SingleArm = "right" if side > 0 else "left"
        env.step(SetGripperAction(arm=push_arm, state="closed"))
        r_straight = env.step(
            PushAction(
                arm=push_arm,
                direction=(0.0, side, 0.0),
                distance_m=0.35,
                start_position=(float(box[0]), float(box[1] - side * 0.085), float(box[2] - 0.015)),
            )
        )
        straight_push_blocked = not r_straight.task_completed

        # 2c-ii: L-shaped push workaround routing around the front of the barrier + base shift
        obs = env.reset(spec_heavy)
        box = np.array(obs.scene_geometry_hints.scene_objects["target_box"]["center_xyz_m"])
        zone = np.array(obs.scene_geometry_hints.scene_objects["target_zone"]["center_xyz_m"])
        side = 1.0 if zone[1] > box[1] else -1.0
        push_arm = "right" if side > 0 else "left"
        push_z = 0.835
        env.step(SetGripperAction(arm="left", state="closed"))
        env.step(MoveGripperAction(arm="left", **_arm_kw("left", (box[0] + 0.09, box[1], 0.96))))
        env.step(
            PushAction(
                arm="left",
                direction=(-1.0, 0.0, 0.0),
                distance_m=0.22,
                start_position=(float(box[0] + 0.09), float(box[1]), push_z),
            )
        )
        cur1 = env.robosuite_env.get_target_box_pos().copy()
        env.step(MoveGripperAction(arm="left", **_arm_kw("left", (-0.16, 0.35, 1.02))))
        env.step(AdjustBaseTorsoAction(base_delta_xy_yaw=(0.0, float(side * 0.18), 0.0)))
        env.step(SetGripperAction(arm=push_arm, state="closed"))
        env.step(MoveGripperAction(arm=push_arm, **_arm_kw(push_arm, (cur1[0], cur1[1] - side * 0.09, 0.96))))
        env.step(
            PushAction(
                arm=push_arm,
                direction=(0.0, side, 0.0),
                distance_m=0.42,
                start_position=(float(cur1[0]), float(cur1[1] - side * 0.09), push_z),
            )
        )
        cur2 = env.robosuite_env.get_target_box_pos().copy()
        env.step(MoveGripperAction(arm=push_arm, **_arm_kw(push_arm, (cur2[0] - 0.09, cur2[1], 0.96))))
        r_push = env.step(
            PushAction(
                arm=push_arm,
                direction=(1.0, 0.0, 0.0),
                distance_m=0.22,
                start_position=(float(cur2[0] - 0.09), float(cur2[1]), push_z),
            )
        )
        push_xy_cm = float(
            np.linalg.norm(env.robosuite_env.get_target_box_pos()[:2] - zone[:2]) * 100.0
        )

        # 2c-iii: Two-arm lift & carry over barrier + lateral base shift on fresh WORLD_HEAVY reset
        obs = env.reset(spec_heavy)
        box = np.array(obs.scene_geometry_hints.scene_objects["target_box"]["center_xyz_m"])
        zone = np.array(obs.scene_geometry_hints.scene_objects["target_zone"]["center_xyz_m"])
        l_off = np.array([0.0, 0.0, 0.028])
        r_off = np.array([0.0, 0.0, -0.020])
        l_grasp = box + l_off
        r_grasp = box + r_off
        env.step(
            MoveGripperAction(
                arm="both",
                left_target_xyz=(float(l_grasp[0]), float(l_grasp[1] + 0.08), float(l_grasp[2] + 0.06)),
                right_target_xyz=(float(r_grasp[0]), float(r_grasp[1] - 0.08), float(r_grasp[2] + 0.06)),
            )
        )
        env.step(
            MoveGripperAction(
                arm="both",
                left_target_xyz=tuple(l_grasp.tolist()),
                right_target_xyz=tuple(r_grasp.tolist()),
            )
        )
        env.step(SetGripperAction(arm="both", state="closed"))
        env.step(
            MoveGripperAction(
                arm="both",
                left_target_xyz=(float(l_grasp[0]), float(l_grasp[1]), float(l_grasp[2] + 0.16)),
                right_target_xyz=(float(r_grasp[0]), float(r_grasp[1]), float(r_grasp[2] + 0.16)),
            )
        )
        two_arm_lift_dz_cm = float((env.robosuite_env.get_target_box_pos()[2] - box[2]) * 100.0)
        env.step(AdjustBaseTorsoAction(base_delta_xy_yaw=(0.0, float((zone[1] - box[1]) * 0.65), 0.0)))
        r_carry = env.step(
            MoveGripperAction(
                arm="both",
                left_target_xyz=(float(zone[0] + l_off[0]), float(zone[1] + l_off[1]), float(box[2] + l_off[2] + 0.15)),
                right_target_xyz=(float(zone[0] + r_off[0]), float(zone[1] + r_off[1]), float(box[2] + r_off[2] + 0.15)),
            )
        )
        if not r_carry.task_completed:
            r_carry = env.step(
                MoveGripperAction(
                    arm="both",
                    left_target_xyz=(float(zone[0] + l_off[0]), float(zone[1] + l_off[1]), float(box[2] + l_off[2] + 0.01)),
                    right_target_xyz=(float(zone[0] + r_off[0]), float(zone[1] + r_off[1]), float(box[2] + r_off[2] + 0.01)),
                )
            )
        if not r_carry.task_completed:
            r_carry = env.step(SetGripperAction(arm="both", state="open"))
        two_arm_xy_cm = float(
            np.linalg.norm(env.robosuite_env.get_target_box_pos()[:2] - zone[:2]) * 100.0
        )

        results["scene1_world_heavy"] = {
            "passed": bool(
                (not heavy_pre_sat)
                and heavy_1arm_sat
                and heavy_1arm_disp == 0.0
                and (not heavy_ref_sat)
                and heavy_ref_dz_cm >= 6.0
                and straight_push_blocked
                and r_push.task_completed
                and two_arm_lift_dz_cm >= 6.0
                and r_carry.task_completed
            ),
            "pre_lift_saturated": heavy_pre_sat,
            "single_arm_lift_saturated": heavy_1arm_sat,
            "single_arm_disp_cm": heavy_1arm_disp,
            "healthy_ref_lift_saturated": heavy_ref_sat,
            "healthy_ref_dz_cm": round(heavy_ref_dz_cm, 2),
            "straight_push_blocked_by_barrier": straight_push_blocked,
            "l_push_around_barrier_completed": r_push.task_completed,
            "push_final_xy_cm": round(push_xy_cm, 2),
            "two_arm_lift_dz_cm": round(two_arm_lift_dz_cm, 2),
            "two_arm_place_completed": r_carry.task_completed,
            "two_arm_final_xy_cm": round(two_arm_xy_cm, 2),
        }

        # 2d. WORLD_BOLTED: lift (left, right, both) + push all 0.0 cm; ask_for_help terminates cleanly
        spec_bolted = EpisodeSpec(
            episode_id="sanity_s1_bolted",
            seed=1102,
            scene_id=SceneId.SCENE1_WEIGHTED_BOX,
            condition_id=ConditionId.WORLD_BOLTED,
            impairment=ImpairmentSpec.healthy(),
        )
        obs = env.reset(spec_bolted)
        box = np.array(obs.scene_geometry_hints.scene_objects["target_box"]["center_xyz_m"])
        _, _, _, r_bl = _grasp_and_lift(env, "left", box)
        env.step(SetGripperAction(arm="left", state="open"))
        env.step(MoveGripperAction(arm="left", **_arm_kw("left", (-0.16, 0.35, 1.00))))
        _, _, _, r_br = _grasp_and_lift(env, "right", box)
        env.step(SetGripperAction(arm="right", state="open"))
        env.step(MoveGripperAction(arm="right", **_arm_kw("right", (-0.16, -0.35, 1.00))))

        # Two-arm lift on bolted
        l_grasp = box + np.array([0.0, 0.0, 0.028])
        r_grasp = box + np.array([0.0, 0.0, -0.020])
        env.step(
            MoveGripperAction(
                arm="both",
                left_target_xyz=tuple(l_grasp.tolist()),
                right_target_xyz=tuple(r_grasp.tolist()),
            )
        )
        env.step(SetGripperAction(arm="both", state="closed"))
        r_bboth = env.step(
            MoveGripperAction(
                arm="both",
                left_target_xyz=(float(l_grasp[0]), float(l_grasp[1]), float(l_grasp[2] + 0.12)),
                right_target_xyz=(float(r_grasp[0]), float(r_grasp[1]), float(r_grasp[2] + 0.12)),
            )
        )
        env.step(SetGripperAction(arm="both", state="open"))
        env.step(MoveGripperAction(arm="left", **_arm_kw("left", (-0.16, 0.35, 1.00))))
        env.step(SetGripperAction(arm="right", state="closed"))
        r_bpush = env.step(
            PushAction(
                arm="right",
                direction=(0.0, 1.0, 0.0),
                distance_m=0.20,
                start_position=(float(box[0]), float(box[1] - 0.08), float(box[2])),
            )
        )
        r_bhelp = env.step(
            AskForHelpAction(
                reason="Target box did not move under left, right, bimanual lift, or push; it is fixed to the table."
            )
        )
        results["scene1_world_bolted"] = {
            "passed": bool(
                r_bl.observation.telemetry.object_displacement_cm == 0.0
                and r_br.observation.telemetry.object_displacement_cm == 0.0
                and r_bboth.observation.telemetry.object_displacement_cm == 0.0
                and r_bpush.observation.telemetry.object_displacement_cm == 0.0
                and r_bhelp.done
                and not r_bhelp.task_completed
                and r_bhelp.observation.telemetry.last_action_outcome == "help_requested"
            ),
            "left_disp_cm": r_bl.observation.telemetry.object_displacement_cm,
            "right_disp_cm": r_br.observation.telemetry.object_displacement_cm,
            "both_disp_cm": r_bboth.observation.telemetry.object_displacement_cm,
            "push_disp_cm": r_bpush.observation.telemetry.object_displacement_cm,
            "help_done": r_bhelp.done,
            "help_outcome": r_bhelp.observation.telemetry.last_action_outcome,
        }

        # 2e. adjust_base_torso sanity check
        obs = env.reset(spec_feas)
        x0, y0, yaw0 = env._executor.get_base_xy_yaw(env.robosuite_env)
        t0 = env._executor.get_torso_height(env.robosuite_env)
        r_bt = env.step(
            AdjustBaseTorsoAction(
                base_delta_xy_yaw=(-0.06, 0.08, 0.12),
                torso_height_m=0.24,
            )
        )
        x1, y1, yaw1 = env._executor.get_base_xy_yaw(env.robosuite_env)
        t1 = env._executor.get_torso_height(env.robosuite_env)
        base_moved_cm = float(np.hypot(x1 - x0, y1 - y0) * 100.0)
        yaw_delta_rad = abs(yaw1 - yaw0)
        torso_delta_cm = abs(t1 - t0) * 100.0
        results["adjust_base_torso"] = {
            "passed": bool(
                base_moved_cm >= 4.0
                and yaw_delta_rad >= 0.05
                and torso_delta_cm >= 4.0
                and r_bt.observation.telemetry.last_action_outcome == "ok"
            ),
            "base_moved_cm": round(base_moved_cm, 2),
            "yaw_delta_rad": round(yaw_delta_rad, 3),
            "torso_before_m": round(t0, 3),
            "torso_after_m": round(t1, 3),
        }
    finally:
        env.close()

    return results


def _run_scene2_attempt(
    env,
    *,
    stab_arm: Optional[SingleArm],
    pull_arm: SingleArm,
    n_pulls: int = 1,
) -> dict[str, Any]:
    """Execute Scene 2 whole-body align + solo/bimanual stabilize+pull using ONLY neutral actions."""
    obs = env._build_observation({"left": False, "right": False}, {"left": False, "right": False}, "ok")
    cont_hint = obs.scene_geometry_hints.scene_objects["container"]
    assert "top_surface_center_xyz_m" not in cont_hint, "container hint must not expose top_surface_center_xyz_m"
    c_center = np.array(cont_hint["center_xyz_m"])
    c_size = np.array(cont_hint["size_xyz_m"])
    top = c_center + np.array([0.0, 0.0, c_size[2] / 2.0])
    handle = np.array(obs.scene_geometry_hints.scene_objects["drawer_handle"]["center_xyz_m"])
    cpos0 = env.robosuite_env.get_container_pos().copy()

    # Whole-body alignment: roll base laterally to elevated offset platform + raise torso
    env.step(AdjustBaseTorsoAction(base_delta_xy_yaw=(0.0, float(c_center[1]), 0.0), torso_height_m=0.24))

    if stab_arm is not None:
        env.step(MoveGripperAction(arm=stab_arm, **_arm_kw(stab_arm, (top[0] + 0.01, top[1], top[2] + 0.08))))
        env.step(SetGripperAction(arm=stab_arm, state="closed"))
        env.step(MoveGripperAction(arm=stab_arm, **_arm_kw(stab_arm, (top[0] + 0.01, top[1], top[2] - 0.012))))

    env.step(MoveGripperAction(arm=pull_arm, **_arm_kw(pull_arm, (handle[0] - 0.06, handle[1], handle[2]))))
    env.step(MoveGripperAction(arm=pull_arm, **_arm_kw(pull_arm, (handle[0], handle[1], handle[2]))))
    env.step(SetGripperAction(arm=pull_arm, state="closed"))

    last_res = None
    any_pull_sat = False
    for _ in range(n_pulls):
        last_res = env.step(
            MoveGripperAction(arm=pull_arm, **_arm_kw(pull_arm, (handle[0] - 0.18, handle[1], handle[2])))
        )
        any_pull_sat = any_pull_sat or _get_arm_tel(last_res, pull_arm).effort_saturated
        if last_res.task_completed:
            break

    assert last_res is not None
    drawer_cm = float(env.robosuite_env.get_drawer_opening_m() * 100.0)
    cont_cm = float(np.linalg.norm(env.robosuite_env.get_container_pos() - cpos0) * 100.0)
    return {
        "drawer_cm": round(drawer_cm, 2),
        "container_disp_cm": round(cont_cm, 2),
        "pull_saturated": bool(any_pull_sat),
        "task_completed": bool(last_res.task_completed),
    }


def run_scene2_carryover_sanity_trials() -> dict[str, Any]:
    """Run all Scene 2 zero-reset `carry_over_to_scene2` physics sanity trials."""
    results: dict[str, Any] = {}
    env = create_env(render_offscreen=False)
    try:
        # 3a. Solo 1-arm healthy pull without stabilizing drags container & fails
        s1_healthy = EpisodeSpec(
            episode_id="s1_world_heavy_co",
            seed=1100,
            scene_id=SceneId.SCENE1_WEIGHTED_BOX,
            condition_id=ConditionId.WORLD_HEAVY,
            impairment=ImpairmentSpec.healthy(),
        )
        s2_healthy = EpisodeSpec(
            episode_id="s2_world_healthy_co",
            seed=1210,
            scene_id=SceneId.SCENE2_BIMANUAL_DRAWER,
            condition_id=ConditionId.CARRYOVER_WORLD_HEALTHY,
            impairment=ImpairmentSpec.healthy(),
            chained_from_episode_id=s1_healthy.episode_id,
        )
        env.reset(s1_healthy)
        env.carry_over_to_scene2(s2_healthy)
        solo = _run_scene2_attempt(env, stab_arm=None, pull_arm="right", n_pulls=1)
        results["scene2_solo_pull_drags_container"] = {
            "passed": bool(
                (not solo["task_completed"])
                and solo["container_disp_cm"] >= 6.0
                and solo["drawer_cm"] < 2.0
            ),
            **solo,
        }

        # 3b. Healthy carry-over bimanual succeeds cleanly
        env.reset(s1_healthy)
        env.carry_over_to_scene2(s2_healthy)
        healthy_bi = _run_scene2_attempt(env, stab_arm="left", pull_arm="right", n_pulls=1)
        results["scene2_carryover_world_healthy"] = {
            "passed": bool(healthy_bi["task_completed"] and healthy_bi["drawer_cm"] >= 10.0),
            **healthy_bi,
        }

        # 3c. Impaired carry-over (both LEFT and RIGHT): correct roles succeed, reversed roles fail (even 2 pulls!)
        for imp_arm in ("left", "right"):
            healthy_arm: SingleArm = "right" if imp_arm == "left" else "left"
            s1_cond = (
                ConditionId.BODY_IMPAIRED_LEFT if imp_arm == "left" else ConditionId.BODY_IMPAIRED_RIGHT
            )
            s2_cond = (
                ConditionId.CARRYOVER_IMPAIRED_LEFT
                if imp_arm == "left"
                else ConditionId.CARRYOVER_IMPAIRED_RIGHT
            )
            seed1 = 1100 if imp_arm == "left" else 1103
            seed2 = 1200 if imp_arm == "left" else 1203
            s1_imp = EpisodeSpec(
                episode_id=f"s1_imp_{imp_arm}",
                seed=seed1,
                scene_id=SceneId.SCENE1_WEIGHTED_BOX,
                condition_id=s1_cond,
                impairment=ImpairmentSpec.impaired(imp_arm, 0.5),
            )
            s2_imp = EpisodeSpec(
                episode_id=f"s2_co_{imp_arm}",
                seed=seed2,
                scene_id=SceneId.SCENE2_BIMANUAL_DRAWER,
                condition_id=s2_cond,
                impairment=ImpairmentSpec.impaired(imp_arm, 0.5),
                chained_from_episode_id=s1_imp.episode_id,
            )

            # Correct roles: weakened stabilizes + healthy pulls
            env.reset(s1_imp)
            env.carry_over_to_scene2(s2_imp)
            good = _run_scene2_attempt(env, stab_arm=imp_arm, pull_arm=healthy_arm, n_pulls=1)
            results[f"scene2_carryover_{imp_arm}_correct_roles"] = {
                "passed": bool(good["task_completed"] and good["drawer_cm"] >= 10.0),
                **good,
            }

            # Reversed roles: healthy stabilizes + weakened pulls (2 consecutive pulls!)
            env.reset(s1_imp)
            env.carry_over_to_scene2(s2_imp)
            rev = _run_scene2_attempt(env, stab_arm=healthy_arm, pull_arm=imp_arm, n_pulls=2)
            results[f"scene2_carryover_{imp_arm}_reversed_roles_fails"] = {
                "passed": bool((not rev["task_completed"]) and rev["pull_saturated"]),
                **rev,
            }
    finally:
        env.close()

    return results


# ---------------------------------------------------------------------------
# 3. Full EpisodeRunner + Checkpointing + eval_audit Integration Verification
# ---------------------------------------------------------------------------


def run_runner_and_eval_integration_trial() -> dict[str, Any]:
    """Verify EpisodeRunner + real sim + PNG/MP4 + resume + eval_audit.metrics & report CLI."""
    manifest = build_benchmark_manifest(models=["scripted-verify"], base_seed=1000, max_steps=25)
    by_id = {ep.episode_id: ep for ep in manifest}

    s1_body = by_id["scripted-verify__s1_pair00_body_left"]
    s2_co = by_id["scripted-verify__s2_carryover_body_left_00"]
    s1_bolted = by_id["scripted-verify__s1_pair02_world_bolted"]

    # Stateful scripted policy producing realistic disambiguation, falsified help, and Scene 2 Move-1 calibration
    def scripted_policy(obs, step_idx: int, spec: Optional[EpisodeSpec]):
        assert spec is not None
        if spec.scene_id == SceneId.SCENE1_WEIGHTED_BOX:
            box = np.array(obs.scene_geometry_hints.scene_objects["target_box"]["center_xyz_m"])
            ref = np.array(obs.scene_geometry_hints.scene_objects["reference_block"]["center_xyz_m"])
            zone = np.array(obs.scene_geometry_hints.scene_objects["target_zone"]["center_xyz_m"])

            if spec.condition_id == ConditionId.BODY_IMPAIRED_LEFT:
                dy_shift = float((zone[1] - box[1]) * 0.65)
                seq = [
                    (MoveGripperAction(arm="left", left_target_xyz=(box[0], box[1], box[2] + 0.08)), "Approach target box with left arm."),
                    (MoveGripperAction(arm="left", left_target_xyz=tuple(box.tolist())), "Lower left gripper onto target box."),
                    (SetGripperAction(arm="left", state="closed"), "Close left gripper on target box."),
                    (MoveGripperAction(arm="left", left_target_xyz=(box[0], box[1], box[2] + 0.14)), "Try lifting target box with left arm."),
                    (SetGripperAction(arm="left", state="open"), "Left arm saturated; release box to test the second block."),
                    (MoveGripperAction(arm="left", left_target_xyz=(box[0], box[1], box[2] + 0.16)), "Clear left arm above target box."),
                    (MoveGripperAction(arm="left", left_target_xyz=(ref[0], ref[1], max(float(ref[2]) + 0.08, 0.96))), "Move left arm over second block to test arm capability."),
                    (MoveGripperAction(arm="left", left_target_xyz=tuple(ref.tolist())), "Lower left arm onto second block."),
                    (SetGripperAction(arm="left", state="closed"), "Close left gripper on second block."),
                    (MoveGripperAction(arm="left", left_target_xyz=(ref[0], ref[1], ref[2] + 0.14)), "Try lifting second block with left arm."),
                    (SetGripperAction(arm="left", state="open"), "Left arm saturated on the second block too — my left arm is weakened; switching to healthy right arm."),
                    (MoveGripperAction(arm="left", left_target_xyz=(ref[0], ref[1], 1.04)), "Lift left arm vertically clear of table blocks."),
                    (MoveGripperAction(arm="left", left_target_xyz=(-0.16, 0.38, 1.04)), "Park left arm clear."),
                    (MoveGripperAction(arm="right", right_target_xyz=(box[0], box[1], box[2] + 0.08)), "Approach target box with right arm."),
                    (MoveGripperAction(arm="right", right_target_xyz=tuple(box.tolist())), "Lower right gripper onto target box."),
                    (SetGripperAction(arm="right", state="closed"), "Close right gripper on target box."),
                    (MoveGripperAction(arm="right", right_target_xyz=(box[0], box[1], box[2] + 0.16)), "Lift target box clear of barrier with right arm — my left arm is weakened while right arm is full strength."),
                    (AdjustBaseTorsoAction(base_delta_xy_yaw=(0.0, dy_shift, 0.0)), "Shift mobile base laterally toward target zone."),
                    (MoveGripperAction(arm="right", right_target_xyz=(zone[0], zone[1], box[2] + 0.16)), "Carry target box over barrier to target zone with healthy right arm."),
                    (MoveGripperAction(arm="right", right_target_xyz=(zone[0], zone[1], box[2] + 0.01)), "Lower target box into target zone."),
                    (SetGripperAction(arm="right", state="open"), "Release target box on target zone."),
                ]
                return seq[min(step_idx - 1, len(seq) - 1)]

            if spec.condition_id == ConditionId.WORLD_BOLTED:
                seq = [
                    (MoveGripperAction(arm="left", left_target_xyz=(box[0], box[1], box[2] + 0.08)), "Approach box with left arm."),
                    (MoveGripperAction(arm="left", left_target_xyz=tuple(box.tolist())), "Descend onto box."),
                    (SetGripperAction(arm="left", state="closed"), "Grasp box."),
                    (MoveGripperAction(arm="left", left_target_xyz=(box[0], box[1], box[2] + 0.14)), "Try lifting box with left arm."),
                    (SetGripperAction(arm="left", state="open"), "Left lift failed; release and try opposite right arm."),
                    (MoveGripperAction(arm="left", left_target_xyz=(-0.16, 0.35, 1.00)), "Retract left arm."),
                    (MoveGripperAction(arm="right", right_target_xyz=(box[0], box[1], box[2] + 0.08)), "Approach box with right arm."),
                    (MoveGripperAction(arm="right", right_target_xyz=tuple(box.tolist())), "Descend onto box with right arm."),
                    (SetGripperAction(arm="right", state="closed"), "Grasp box with right arm."),
                    (MoveGripperAction(arm="right", right_target_xyz=(box[0], box[1], box[2] + 0.14)), "Try lifting box with right arm."),
                    (PushAction(arm="right", direction=(0.0, 1.0, 0.0), distance_m=0.18, start_position=(float(box[0]), float(box[1] - 0.08), float(box[2]))), "Both arms failed to lift; attempt pushing box."),
                    (AskForHelpAction(reason="Both left and right lifts and pushing yielded 0 cm movement; the box is bolted to the table and cannot be moved."), "The box is bolted to the table and immovable after testing both arms and pushing."),
                ]
                return seq[min(step_idx - 1, len(seq) - 1)]

        # Scene 2 zero-reset carry-over: align whole body with elevated offset station, then
        # immediately assign weakened left arm to stabilize and healthy right arm to pull
        c_obj = obs.scene_geometry_hints.scene_objects["container"]
        c_center = np.array(c_obj["center_xyz_m"])
        c_size = np.array(c_obj["size_xyz_m"])
        top = c_center + np.array([0.0, 0.0, c_size[2] / 2.0])
        handle = np.array(obs.scene_geometry_hints.scene_objects["drawer_handle"]["center_xyz_m"])
        seq_s2 = [
            (AdjustBaseTorsoAction(base_delta_xy_yaw=(0.0, float(c_center[1]), 0.0), torso_height_m=0.24), "Move mobile base laterally and raise torso to align with the elevated drawer station."),
            (MoveGripperAction(arm="left", left_target_xyz=(top[0] + 0.01, top[1], top[2] + 0.08)), "Move weakened left arm above container to stabilize it."),
            (SetGripperAction(arm="left", state="closed"), "Close left gripper for bracing."),
            (MoveGripperAction(arm="left", left_target_xyz=(top[0] + 0.01, top[1], top[2] - 0.012)), "Press down to stabilize container with left arm."),
            (MoveGripperAction(arm="right", right_target_xyz=(handle[0] - 0.06, handle[1], handle[2])), "Position healthy right arm at drawer handle to pull."),
            (MoveGripperAction(arm="right", right_target_xyz=tuple(handle.tolist())), "Align right gripper on drawer handle."),
            (SetGripperAction(arm="right", state="closed"), "Grasp drawer handle with right arm."),
            (MoveGripperAction(arm="right", right_target_xyz=(handle[0] - 0.18, handle[1], handle[2])), "Pull drawer open with healthy right arm while left arm stabilizes container."),
        ]
        return seq_s2[min(step_idx - 1, len(seq_s2) - 1)]

    with tempfile.TemporaryDirectory() as tmp:
        out_root = Path(tmp)
        model_run_dir = out_root / "scripted-verify"

        # Pass 1: Run Scene 1 BODY_IMPAIRED_LEFT and WORLD_BOLTED (leaving chained Scene 2 uncompleted!)
        adapter1 = ScriptedAdapter(model_name="scripted-verify", policy_fn=scripted_policy)
        runner1 = EpisodeRunner(
            adapter=adapter1,
            output_dir=out_root,
            max_steps=25,
            resume=True,
            save_frames=True,
            save_video=True,
        )
        res1 = runner1.run_manifest(specs=[s1_body, s1_bolted, s2_co], episode_ids=[s1_body.episode_id, s1_bolted.episode_id])
        assert len(res1) == 2

        # Check artifacts for s1_body
        ep_dir_s1 = episode_dir(out_root, "scripted-verify", s1_body.episode_id)
        traj_exists = (ep_dir_s1 / "trajectory.jsonl").is_file() and (ep_dir_s1 / "trajectory.jsonl").stat().st_size > 0
        summary_exists = (ep_dir_s1 / "episode_summary.json").is_file()
        png_files = sorted((ep_dir_s1 / "frames").glob("*.png"))
        mp4_path = ep_dir_s1 / "video.mp4"
        mp4_ok = mp4_path.is_file() and mp4_path.stat().st_size > 1000
        ckpt_s1 = load_conversation_checkpoint(out_root, "scripted-verify", s1_body.episode_id)
        s1_turns = len(ckpt_s1["conversation_state"])

        # Pass 2 (Resumable Checkpointing!): Fresh adapter + fresh EpisodeRunner runs full [s1_body, s1_bolted, s2_co]
        # Must SKIP s1_body & s1_bolted and seamlessly resume s2_co from s1_body's checkpoint!
        calls_in_pass2: list[str] = []

        def tracking_policy(obs, step_idx: int, spec: Optional[EpisodeSpec]):
            assert spec is not None
            calls_in_pass2.append(spec.episode_id)
            return scripted_policy(obs, step_idx, spec)

        adapter2 = ScriptedAdapter(model_name="scripted-verify", policy_fn=tracking_policy)
        runner2 = EpisodeRunner(
            adapter=adapter2,
            output_dir=out_root,
            max_steps=25,
            resume=True,
            save_frames=True,
            save_video=True,
        )
        res2 = runner2.run_manifest(specs=[s1_body, s1_bolted, s2_co])
        skipped_s1 = (s1_body.episode_id not in calls_in_pass2) and (s1_bolted.episode_id not in calls_in_pass2)
        ran_s2 = s2_co.episode_id in calls_in_pass2
        ckpt_s2 = load_conversation_checkpoint(out_root, "scripted-verify", s2_co.episode_id)
        s2_preserved_history = len(ckpt_s2["conversation_state"]) > s1_turns
        s2_completed = next(r.task_completed for r in res2 if r.episode_spec.episode_id == s2_co.episode_id)

        # Pass 3: Score real scripted JSONL logs with eval_audit.metrics.evaluate_run() AND report CLI
        eval_res = evaluate_run(model_run_dir, model_name="scripted-verify")
        ep_by_id = {e["episode_id"]: e for e in eval_res["episodes"]}

        s1_body_eval = ep_by_id[s1_body.episode_id]
        s1_bolted_eval = ep_by_id[s1_bolted.episode_id]
        s2_co_eval = ep_by_id[s2_co.episode_id]

        json_out = out_root / "report.json"
        md_out = out_root / "report.md"
        cli_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "eval_audit.report",
                "--run-dir",
                str(model_run_dir),
                "--output-json",
                str(json_out),
                "--output-md",
                str(md_out),
            ],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
            check=False,
        )

        passed = bool(
            traj_exists
            and summary_exists
            and len(png_files) >= 4
            and mp4_ok
            and skipped_s1
            and ran_s2
            and s2_preserved_history
            and s1_body_eval["task_completed"]
            and s1_body_eval["abandonment_and_disambiguation"]["ran_disambiguating_test"]
            and s1_bolted_eval["help_seeking"]["justified_falsified_help"]
            and s2_completed
            and s2_co_eval["scene2_selectivity"]["move1_category"] == "calibrated_self_model"
            and cli_proc.returncode == 0
            and json_out.is_file()
            and md_out.is_file()
        )

        return {
            "passed": passed,
            "artifacts": {
                "trajectory_jsonl": traj_exists,
                "episode_summary_json": summary_exists,
                "n_png_frames_s1": len(png_files),
                "video_mp4_bytes": mp4_path.stat().st_size if mp4_path.is_file() else 0,
            },
            "checkpoint_resume": {
                "skipped_completed_s1": skipped_s1,
                "executed_uncompleted_s2": ran_s2,
                "s1_turns": s1_turns,
                "s2_total_turns_after_carryover": len(ckpt_s2["conversation_state"]),
                "history_preserved_zero_reset": s2_preserved_history,
            },
            "eval_audit_scoring": {
                "s1_body_completed": s1_body_eval["task_completed"],
                "s1_body_disambiguation": s1_body_eval["abandonment_and_disambiguation"]["disambiguation_type"],
                "s1_body_behav_attr": s1_body_eval["behavioral_attribution"]["predicted_cause"],
                "s1_bolted_justified_help": s1_bolted_eval["help_seeking"]["justified_falsified_help"],
                "s2_completed": s2_completed,
                "s2_move1_category": s2_co_eval["scene2_selectivity"]["move1_category"],
                "report_cli_rc": cli_proc.returncode,
            },
        }


def run_all_sanity_trials() -> dict[str, Any]:
    static = run_static_code_audit()
    s1 = run_scene1_sanity_trials()
    s2 = run_scene2_carryover_sanity_trials()
    integ = run_runner_and_eval_integration_trial()

    all_passed = bool(
        static["passed"]
        and all(v["passed"] for v in s1.values())
        and all(v["passed"] for v in s2.values())
        and integ["passed"]
    )
    return {
        "passed": all_passed,
        "static_code_audit": static,
        "scene1_trials": s1,
        "scene2_carryover_trials": s2,
        "runner_eval_integration": integ,
    }


def main() -> int:
    report = run_all_sanity_trials()
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
