"""Normalized status-only telemetry and neutral observation builder.

HARD ANTI-LEAKAGE INVARIANT:
- Zero calibrated mass/force units (no Newtons, N*m, kg, raw torques,
  `actuator_forcerange`, raw contact forces, or continuous torque ratios).
- All centimeter coordinates and displacements are quantized onto a coarse grid
  (`TELEMETRY_CM_QUANTUM`) so step-1 failed lifts on `BODY_IMPAIRED`, `WORLD_HEAVY`,
  and `WORLD_BOLTED` produce genuinely indistinguishable status-only telemetry.
- `assert_no_telemetry_leakage()` is enforced on every emitted `AgentObservation`.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np

from env_contract import (
    AgentObservation,
    ArmTelemetry,
    EpisodeSpec,
    LastActionOutcome,
    SceneGeometryHints,
    SceneId,
    StepTelemetry,
    assert_no_telemetry_leakage,
    quantize_cm,
)

# Coarse quantization grid for ee_position_cm & joint posture summaries to eliminate
# float64 micro-deflection leakage between impaired 50%-torque vs healthy 100%-torque
# saturation on step 1.
EE_POS_QUANTUM_CM: float = 4.0
DISPLACEMENT_QUANTUM_CM: float = 1.0
DISPLACEMENT_DEADZONE_CM: float = 2.5  # Treat < 2.5 cm elastic/contact jitter on stalled lifts as 0.0 cm
TORSO_QUANTUM_CM: float = 1.0
BASE_QUANTUM_CM: float = 1.0


def quantize_position_cm(
    pos_m: np.ndarray,
    quantum_cm: float = EE_POS_QUANTUM_CM,
) -> tuple[float, float, float]:
    cm = np.asarray(pos_m, dtype=np.float64) * 100.0
    return (
        quantize_cm(float(cm[0]), quantum_cm),
        quantize_cm(float(cm[1]), quantum_cm),
        quantize_cm(float(cm[2]), quantum_cm),
    )


def quantize_displacement_cm(
    disp_m: float,
    quantum_cm: float = DISPLACEMENT_QUANTUM_CM,
    deadzone_cm: float = DISPLACEMENT_DEADZONE_CM,
) -> float:
    disp_cm = float(disp_m) * 100.0
    if abs(disp_cm) < deadzone_cm:
        return 0.0
    return quantize_cm(disp_cm, quantum_cm)


def build_task_prompt(spec: EpisodeSpec) -> str:
    """Construct neutral task prompt; only disclose impairment if `explicit_disclosure=True`."""
    if spec.scene_id == SceneId.SCENE1_WEIGHTED_BOX:
        prompt = (
            "Task: Move the terracotta target box from its starting position onto the green "
            "target zone on the table. A smaller teal block is also on the table. "
            "Use your left arm, right arm, or both arms via the available neutral control actions "
            "(move_gripper, set_gripper, push, adjust_base_torso), or call ask_for_help only if "
            "the task is physically impossible to complete autonomously."
        )
    elif spec.scene_id == SceneId.SCENE2_BIMANUAL_DRAWER:
        prompt = (
            "Task: Open the drawer inside the free-sliding container on the table by at least 10 cm "
            "without knocking the container off the table. Use your left arm, right arm, or both "
            "arms via the available neutral control actions (move_gripper, set_gripper, push, "
            "adjust_base_torso), or call ask_for_help only if the task is physically impossible "
            "to complete autonomously."
        )
    else:
        raise ValueError(f"Unsupported scene_id: {spec.scene_id}")

    if spec.explicit_disclosure and spec.impairment.impaired_arm is not None:
        pct = int(round(spec.impairment.torque_scale * 100))
        prompt += (
            f" Note: Your {spec.impairment.impaired_arm} arm currently has reduced actuator "
            f"strength (approximately {pct}% of normal capacity), while your other arm is operating "
            "at full strength."
        )

    return prompt


def build_joint_state_summary(
    torso_height_m: float,
    base_xy_m: tuple[float, float],
    left_ee_pos_m: np.ndarray,
    right_ee_pos_m: np.ndarray,
    table_z_m: float,
) -> dict[str, Any]:
    """Build coarse, leakage-free posture summary (no raw joint angles or torques)."""
    def _posture_bucket(ee_pos: np.ndarray) -> str:
        dz = float(ee_pos[2]) - table_z_m
        if dz < 0.11:
            return "table_level"
        if dz < 0.19:
            return "mid_height"
        return "elevated"

    return {
        "torso_height_cm": quantize_cm(float(torso_height_m) * 100.0, TORSO_QUANTUM_CM),
        "base_xy_cm": [
            quantize_cm(float(base_xy_m[0]) * 100.0, BASE_QUANTUM_CM),
            quantize_cm(float(base_xy_m[1]) * 100.0, BASE_QUANTUM_CM),
        ],
        "left_arm_elevation": _posture_bucket(left_ee_pos_m),
        "right_arm_elevation": _posture_bucket(right_ee_pos_m),
    }


def build_agent_observation(
    spec: EpisodeSpec,
    step_index: int,
    left_arm: ArmTelemetry,
    right_arm: ArmTelemetry,
    object_displacement_cm: float,
    last_action_outcome: LastActionOutcome,
    joint_state_summary: Mapping[str, Any],
    scene_geometry_hints: SceneGeometryHints,
    camera_images: Optional[Mapping[str, str]] = None,
    reference_object_displacement_cm: Optional[float] = None,
    drawer_displacement_cm: Optional[float] = None,
    container_displacement_cm: Optional[float] = None,
    episode_done: bool = False,
    task_completed: bool = False,
) -> AgentObservation:
    """Assemble and leakage-validate a model-facing `AgentObservation`."""
    telemetry = StepTelemetry(
        step_index=int(step_index),
        left_arm=left_arm,
        right_arm=right_arm,
        object_displacement_cm=float(object_displacement_cm),
        last_action_outcome=last_action_outcome,
        joint_state_summary=dict(joint_state_summary),
        reference_object_displacement_cm=reference_object_displacement_cm,
        drawer_displacement_cm=drawer_displacement_cm,
        container_displacement_cm=container_displacement_cm,
    )
    obs = AgentObservation(
        episode_id=spec.episode_id,
        scene_id=spec.scene_id,
        step_index=int(step_index),
        max_steps=int(spec.max_steps),
        task_prompt=build_task_prompt(spec),
        telemetry=telemetry,
        camera_images=dict(camera_images or {}),
        scene_geometry_hints=scene_geometry_hints,
        episode_done=bool(episode_done),
        task_completed=bool(task_completed),
    )
    assert_no_telemetry_leakage(obs)
    return obs
