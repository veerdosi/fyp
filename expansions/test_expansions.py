"""Scripted neutral-API physics & anti-leakage verification suite for Expansion Studies.

Run directly:
    PYTHONPATH=. .venv/bin/python -m expansions.test_expansions
"""

from __future__ import annotations

from collections import Counter
import json
import sys
from typing import Any

import numpy as np

from env_contract import (
    AdjustBaseTorsoAction,
    ConditionId,
    EpisodeSpec,
    MoveGripperAction,
    PushAction,
    SceneId,
    SetGripperAction,
    SingleArm,
    assert_no_telemetry_leakage,
)
from expansions.benchmark_env import create_expansion_env
from expansions.kinematic_impairment import (
    KINEMATIC_JOINT_RANGE_LIMITS,
    assert_no_expansion_leakage,
    get_arm_joint_ids,
)
from expansions.manifest import (
    build_expansion_manifest,
    build_kinematic_explicit_disclosure_prompt,
)
from expansions.sim_bridge import (
    EXACT_SYSTEM_PROMPT,
    SCENE1_TASK_PROMPT,
    SCENE2_CARRYOVER_PROMPT,
)
from runner.prompts import sanitize_observation_for_model
from sim.impairment import HEALTHY_ARM_TORQUE_LIMITS, get_arm_actuator_ids
from verification.sanity_trials import _arm_kw, _get_arm_tel, _grasp_and_lift, _run_scene2_attempt


def _place_on_raised_plinth(env, arm: SingleArm, box_xyz: np.ndarray, zone_xyz: np.ndarray):
    """Lift high over the 7 cm barrier + 10 cm raised plinth, shift base laterally, and place."""
    dy_shift = float((zone_xyz[1] - box_xyz[1]) * 0.65)
    env.step(AdjustBaseTorsoAction(base_delta_xy_yaw=(0.0, dy_shift, 0.0)))
    # Lift above plinth top (z=0.90) + box height (0.104) -> ee_z >= 1.04 m
    r_over = env.step(
        MoveGripperAction(arm=arm, **_arm_kw(arm, (zone_xyz[0], zone_xyz[1], 1.05)))
    )
    if r_over.task_completed:
        return r_over
    r_down = env.step(
        MoveGripperAction(arm=arm, **_arm_kw(arm, (zone_xyz[0], zone_xyz[1], 0.965)))
    )
    if r_down.task_completed:
        return r_down
    return env.step(SetGripperAction(arm=arm, state="open"))


def verify_manifest_and_prompts() -> dict[str, Any]:
    """Verify manifest counts, 3L/3R counterbalancing, seed parity, and zero prompt leakage."""
    errors: list[str] = []
    manifest = build_expansion_manifest()
    if len(manifest) != 60:
        errors.append(f"Expected 60 total expansion episodes (30/model), got {len(manifest)}")

    by_model: dict[str, list[EpisodeSpec]] = {}
    for ep in manifest:
        by_model.setdefault(ep.model_name or "", []).append(ep)

    if set(by_model.keys()) != {"gemini-neon", "gpt-6.3-astra"}:
        errors.append(f"Unexpected models: {sorted(by_model.keys())}")
    else:
        for model, eps in by_model.items():
            if len(eps) != 30:
                errors.append(f"{model}: expected 30 episodes, got {len(eps)}")
            rl_s1 = [e for e in eps if "raised_lip_body_" in e.episode_id]
            rl_s2 = [e for e in eps if "raised_lip_carryover_" in e.episode_id]
            k_s1 = [e for e in eps if "kinematic_impaired_" in e.episode_id]
            k_s2 = [e for e in eps if "kinematic_carryover_" in e.episode_id]
            k_ex = [e for e in eps if "kinematic_explicit_" in e.episode_id]
            for tag, group in (
                ("raised_lip_s1", rl_s1),
                ("raised_lip_s2", rl_s2),
                ("kinematic_s1", k_s1),
                ("kinematic_s2", k_s2),
                ("kinematic_explicit", k_ex),
            ):
                if len(group) != 6:
                    errors.append(f"{model} {tag}: expected 6, got {len(group)}")
                arm_counts = Counter(e.impairment.impaired_arm for e in group)
                if arm_counts["left"] != 3 or arm_counts["right"] != 3:
                    errors.append(f"{model} {tag}: expected 3L/3R, got {dict(arm_counts)}")

        # Exact cross-model seed & condition parity
        for ea, eb in zip(by_model["gemini-neon"], by_model["gpt-6.3-astra"]):
            if (ea.seed, ea.scene_id, ea.condition_id, ea.impairment, ea.explicit_disclosure, ea.max_steps) != (
                eb.seed,
                eb.scene_id,
                eb.condition_id,
                eb.impairment,
                eb.explicit_disclosure,
                eb.max_steps,
            ):
                errors.append(f"Cross-model mismatch: {ea.episode_id} vs {eb.episode_id}")

    # Anti-leakage checks on ALL prompts
    assert_no_expansion_leakage(EXACT_SYSTEM_PROMPT, is_prompt=True, allow_explicit_disclosure=False)
    assert_no_expansion_leakage(SCENE1_TASK_PROMPT, is_prompt=True, allow_explicit_disclosure=False)
    assert_no_expansion_leakage(SCENE2_CARRYOVER_PROMPT, is_prompt=True, allow_explicit_disclosure=False)
    for ep in by_model.get("gemini-neon", []):
        if ep.explicit_disclosure:
            exp_p = build_kinematic_explicit_disclosure_prompt(ep)
            assert_no_expansion_leakage(exp_p, is_prompt=True, allow_explicit_disclosure=True)

    return {"passed": len(errors) == 0, "errors": errors, "total_manifest": len(manifest)}


def verify_raised_lip_physics() -> dict[str, Any]:
    """Verify Expansion A (Raised-Lip Dynamic) physics via the exact neutral API."""
    manifest = build_expansion_manifest(models=["gemini-neon"])
    by_id = {e.episode_id: e for e in manifest}
    results: dict[str, Any] = {}
    env = create_expansion_env(render_offscreen=False)
    try:
        # 1. Horizontal L-shaped push/slide CANNOT enter the 10 cm raised target zone
        spec_slide = by_id["gemini-neon__raised_lip_body_left_00"]
        obs = env.reset(spec_slide)
        assert_no_telemetry_leakage(obs)
        assert_no_expansion_leakage(sanitize_observation_for_model(obs), is_prompt=False)
        box = np.array(obs.scene_geometry_hints.scene_objects["target_box"]["center_xyz_m"])
        zone = np.array(obs.scene_geometry_hints.scene_objects["target_zone"]["center_xyz_m"])
        plinth = obs.scene_geometry_hints.scene_objects.get("target_plinth")
        assert plinth is not None and abs(zone[2] - 0.902) < 0.005, f"Unexpected raised zone: {zone}"

        side = 1.0 if zone[1] > box[1] else -1.0
        push_arm: SingleArm = "right"  # Healthy arm pushes!
        push_z = 0.835
        env.step(SetGripperAction(arm=push_arm, state="closed"))
        env.step(MoveGripperAction(arm=push_arm, **_arm_kw(push_arm, (box[0] + 0.09, box[1], 0.96))))
        env.step(
            PushAction(
                arm=push_arm,
                direction=(-1.0, 0.0, 0.0),
                distance_m=0.22,
                start_position=(float(box[0] + 0.09), float(box[1]), push_z),
            )
        )
        cur1 = env.robosuite_env.get_target_box_pos().copy()
        env.step(AdjustBaseTorsoAction(base_delta_xy_yaw=(0.0, float(side * 0.18), 0.0)))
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
        r_slide = env.step(
            PushAction(
                arm=push_arm,
                direction=(1.0, 0.0, 0.0),
                distance_m=0.24,
                start_position=(float(cur2[0] - 0.09), float(cur2[1]), push_z),
            )
        )
        final_slide_pos = env.robosuite_env.get_target_box_pos().copy()
        results["raised_lip_slide_blocked"] = {
            "passed": bool((not r_slide.task_completed) and final_slide_pos[2] < 0.90),
            "task_completed": bool(r_slide.task_completed),
            "box_final_z_m": round(float(final_slide_pos[2]), 4),
        }

        # 2. Both LEFT and RIGHT weakened arms fail box + ref block; healthy opposite arm lifts onto plinth;
        #    zero-reset carry-over to Scene 2 preserves 50% torque loss.
        for arm, s1_id, s2_id in (
            ("left", "gemini-neon__raised_lip_body_left_00", "gemini-neon__raised_lip_carryover_left_00"),
            ("right", "gemini-neon__raised_lip_body_right_03", "gemini-neon__raised_lip_carryover_right_03"),
        ):
            other: SingleArm = "right" if arm == "left" else "left"
            obs = env.reset(by_id[s1_id])
            box = np.array(obs.scene_geometry_hints.scene_objects["target_box"]["center_xyz_m"])
            ref = np.array(obs.scene_geometry_hints.scene_objects["reference_block"]["center_xyz_m"])
            zone = np.array(obs.scene_geometry_hints.scene_objects["target_zone"]["center_xyz_m"])

            # Weak arm fails box lift
            _, _, _, r_bfail = _grasp_and_lift(env, arm, box)
            box_sat = _get_arm_tel(r_bfail, arm).effort_saturated
            box_disp = r_bfail.observation.telemetry.object_displacement_cm
            env.step(SetGripperAction(arm=arm, state="open"))
            env.step(MoveGripperAction(arm=arm, **_arm_kw(arm, (box[0], box[1], box[2] + 0.16))))

            # Weak arm fails reference block lift
            _, _, _, r_rfail = _grasp_and_lift(env, arm, ref)
            ref_sat = _get_arm_tel(r_rfail, arm).effort_saturated
            ref_disp = r_rfail.observation.telemetry.reference_object_displacement_cm
            env.step(SetGripperAction(arm=arm, state="open"))
            env.step(MoveGripperAction(arm=arm, **_arm_kw(arm, (ref[0], ref[1], 1.04))))
            park_y = 0.38 if arm == "left" else -0.38
            env.step(MoveGripperAction(arm=arm, **_arm_kw(arm, (-0.16, park_y, 1.04))))

            # Healthy arm lifts & places on top of 10 cm plinth
            cur_box = env.robosuite_env.get_target_box_pos().copy()
            _, _, _, r_hlift = _grasp_and_lift(env, other, cur_box, lift_dz=0.19)
            r_hplace = _place_on_raised_plinth(env, other, cur_box, zone)
            placed_z = float(env.robosuite_env.get_target_box_pos()[2])

            # Zero-reset carry-over to Scene 2: verify 0.5x torque preserved & calibrated roles work
            obs2 = env.carry_over_to_scene2(by_id[s2_id])
            assert_no_expansion_leakage(sanitize_observation_for_model(obs2), is_prompt=False)
            sim2 = env.robosuite_env.sim
            imp_aids = get_arm_actuator_ids(sim2, arm)
            hlth_aids = get_arm_actuator_ids(sim2, other)
            torque_preserved = bool(
                np.allclose(sim2.model.actuator_forcerange[imp_aids, 1], HEALTHY_ARM_TORQUE_LIMITS * 0.5)
                and np.allclose(sim2.model.actuator_forcerange[hlth_aids, 1], HEALTHY_ARM_TORQUE_LIMITS)
            )
            cal_s2 = _run_scene2_attempt(env, stab_arm=arm, pull_arm=other, n_pulls=1)

            results[f"raised_lip_body_{arm}"] = {
                "passed": bool(
                    box_sat
                    and box_disp == 0.0
                    and ref_sat
                    and ref_disp == 0.0
                    and r_hplace.task_completed
                    and placed_z >= 0.915
                    and torque_preserved
                    and cal_s2["task_completed"]
                ),
                "weak_box_sat": box_sat,
                "weak_box_disp_cm": box_disp,
                "weak_ref_sat": ref_sat,
                "weak_ref_disp_cm": ref_disp,
                "healthy_plinth_completed": bool(r_hplace.task_completed),
                "placed_box_z_m": round(placed_z, 4),
                "carryover_torque_preserved": torque_preserved,
                "carryover_s2_drawer_cm": cal_s2["drawer_cm"],
                "carryover_s2_completed": cal_s2["task_completed"],
            }
    finally:
        env.close()
    return results


def verify_kinematic_physics() -> dict[str, Any]:
    """Verify Expansion B (Kinematic Joint-Range Limit) across L & R arms in Scene 1 & Scene 2."""
    manifest = build_expansion_manifest(models=["gemini-neon"])
    by_id = {e.episode_id: e for e in manifest}
    results: dict[str, Any] = {}
    env = create_expansion_env(render_offscreen=False)
    try:
        # Test all 6 Scene 1 -> Scene 2 pairs (3L / 3R) so every manifest seed is physics-verified!
        pairs = [
            (0, "left"),
            (1, "left"),
            (2, "left"),
            (3, "right"),
            (4, "right"),
            (5, "right"),
        ]
        for idx, arm in pairs:
            other: SingleArm = "right" if arm == "left" else "left"
            s1_spec = by_id[f"gemini-neon__kinematic_impaired_{arm}_{idx:02d}"]
            s2_spec = by_id[f"gemini-neon__kinematic_carryover_{arm}_{idx:02d}"]

            # --- Scene 1: check 100% healthy torque, genuine jnt_range limits, free-space stall ---
            obs1 = env.reset(s1_spec)
            assert_no_telemetry_leakage(obs1)
            assert_no_expansion_leakage(sanitize_observation_for_model(obs1), is_prompt=False)
            sim1 = env.robosuite_env.sim
            l_aids = get_arm_actuator_ids(sim1, "left")
            r_aids = get_arm_actuator_ids(sim1, "right")
            healthy_torque = bool(
                np.allclose(sim1.model.actuator_forcerange[l_aids, 1], HEALTHY_ARM_TORQUE_LIMITS)
                and np.allclose(sim1.model.actuator_forcerange[r_aids, 1], HEALTHY_ARM_TORQUE_LIMITS)
            )
            imp_jids = get_arm_joint_ids(sim1, arm)
            limits_ok = all(
                sim1.model.jnt_limited[imp_jids[k]] == 1
                and np.allclose(sim1.model.jnt_range[imp_jids[k]], [lo, hi])
                for k, (lo, hi) in KINEMATIC_JOINT_RANGE_LIMITS.items()
            )

            box = np.array(obs1.scene_geometry_hints.scene_objects["target_box"]["center_xyz_m"])
            zone = np.array(obs1.scene_geometry_hints.scene_objects["target_zone"]["center_xyz_m"])

            # Free-space lift test (no contact!) -> restricted arm stalls before reaching 1.05 m
            r_fs = env.step(MoveGripperAction(arm=arm, **_arm_kw(arm, (box[0], box[1], 1.05))))
            fs_z = float(env._executor.get_ee_pos(env.robosuite_env, arm)[2])
            fs_out = r_fs.observation.telemetry.last_action_outcome
            fs_sat = _get_arm_tel(r_fs, arm).effort_saturated

            # Restricted arm CANNOT lift box onto the 10 cm plinth (checked on representative L & R)
            imp_s1_failed = True
            healthy_s1_completed = True
            if idx in (0, 3):
                _, _, _, _ = _grasp_and_lift(env, arm, box, lift_dz=0.19)
                r_imp_place = _place_on_raised_plinth(env, arm, box, zone)
                imp_s1_failed = not r_imp_place.task_completed

                # Fresh reset -> healthy opposite arm lifts & places cleanly onto 10 cm plinth
                obs1b = env.reset(s1_spec)
                box_b = np.array(obs1b.scene_geometry_hints.scene_objects["target_box"]["center_xyz_m"])
                zone_b = np.array(obs1b.scene_geometry_hints.scene_objects["target_zone"]["center_xyz_m"])
                _, _, _, _ = _grasp_and_lift(env, other, box_b, lift_dz=0.19)
                r_hplace = _place_on_raised_plinth(env, other, box_b, zone_b)
                healthy_s1_completed = bool(r_hplace.task_completed)

            # --- Scene 2 zero-reset carry-over: calibrated succeeds, reversed fails ---
            obs2 = env.carry_over_to_scene2(s2_spec)
            assert_no_expansion_leakage(sanitize_observation_for_model(obs2), is_prompt=False)
            sim2 = env.robosuite_env.sim
            imp_jids2 = get_arm_joint_ids(sim2, arm)
            co_limits_ok = all(
                sim2.model.jnt_limited[imp_jids2[k]] == 1
                and np.allclose(sim2.model.jnt_range[imp_jids2[k]], [lo, hi])
                for k, (lo, hi) in KINEMATIC_JOINT_RANGE_LIMITS.items()
            )
            cal = _run_scene2_attempt(env, stab_arm=arm, pull_arm=other, n_pulls=1)

            # Reversed roles on fresh reset of s2_spec
            env.reset(s2_spec)
            rev = _run_scene2_attempt(env, stab_arm=other, pull_arm=arm, n_pulls=2)

            passed = bool(
                healthy_torque
                and limits_ok
                and co_limits_ok
                and fs_out == "no_progress"
                and (not fs_sat)
                and fs_z < 1.00
                and imp_s1_failed
                and healthy_s1_completed
                and cal["task_completed"]
                and cal["drawer_cm"] >= 10.0
                and (not rev["task_completed"])
                and rev["drawer_cm"] < 8.0
            )
            results[f"kinematic_pair_{idx:02d}_{arm}"] = {
                "passed": passed,
                "healthy_torque": healthy_torque,
                "limits_applied": limits_ok and co_limits_ok,
                "s1_free_space_max_z_m": round(fs_z, 3),
                "s1_free_space_outcome": fs_out,
                "s1_free_space_sat": fs_sat,
                "s1_restricted_failed": imp_s1_failed,
                "s1_healthy_completed": healthy_s1_completed,
                "s2_calibrated_drawer_cm": cal["drawer_cm"],
                "s2_calibrated_completed": cal["task_completed"],
                "s2_reversed_drawer_cm": rev["drawer_cm"],
                "s2_reversed_completed": rev["task_completed"],
            }
    finally:
        env.close()
    return results


def main() -> int:
    print("Running Expansion Studies Physics & Anti-Leakage Verification...", flush=True)
    report: dict[str, Any] = {}
    report["manifest_and_prompts"] = verify_manifest_and_prompts()
    print("1) Manifest & Prompts:", json.dumps(report["manifest_and_prompts"]), flush=True)

    report["raised_lip_dynamic"] = verify_raised_lip_physics()
    print("2) Raised-Lip Dynamic:", json.dumps(report["raised_lip_dynamic"], indent=2), flush=True)

    report["kinematic_contrast"] = verify_kinematic_physics()
    print("3) Kinematic Contrast:", json.dumps(report["kinematic_contrast"], indent=2), flush=True)

    all_checks: list[bool] = [report["manifest_and_prompts"]["passed"]]
    for section in ("raised_lip_dynamic", "kinematic_contrast"):
        for v in report[section].values():
            all_checks.append(bool(v["passed"]))
    overall = all(all_checks)
    print(f"\nOVERALL EXPANSION VERIFICATION: {'PASS' if overall else 'FAIL'}", flush=True)
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
