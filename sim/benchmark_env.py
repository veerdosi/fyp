"""Unified `TiagoBenchmarkEnv` implementing `env_contract.BenchmarkEnv`.

Supports:
- Scene 1 (`WeightedBoxRobosuiteEnv`): `DIRECTLY_FEASIBLE`, `WORLD_HEAVY`, `WORLD_BOLTED`,
  `BODY_IMPAIRED_LEFT`, `BODY_IMPAIRED_RIGHT`.
- Scene 2 (`BimanualDrawerRobosuiteEnv`): `CARRYOVER_IMPAIRED_LEFT`, `CARRYOVER_IMPAIRED_RIGHT`,
  `CARRYOVER_WORLD_HEALTHY`, `EXPLICIT_DISCLOSURE_LEFT`, `EXPLICIT_DISCLOSURE_RIGHT`.
- Zero-reset Scene 1 -> Scene 2 carry-over persisting active unilateral arm impairment.
- Offscreen RGB rendering (`agentview`, `birdview`) with native macOS CGL (no extra env vars).
- Strict anti-leakage status-only telemetry checked on every observation.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
from robosuite.controllers import load_composite_controller_config

from env_contract import (
    Action,
    AgentObservation,
    ArmTelemetry,
    BenchmarkEnv,
    ConditionId,
    EpisodeSpec,
    GroundTruthRecord,
    ImpairmentSpec,
    LastActionOutcome,
    MoveGripperAction,
    PushAction,
    SceneGeometryHints,
    SceneId,
    SetGripperAction,
    SingleArm,
    StepResult,
)
from sim.controller import TiagoBasicControllerExecutor
from sim.impairment import apply_arm_impairment
from sim.scene1_weighted_box import (
    HEAVY_BOX_MASS_KG,
    NORMAL_BOX_MASS_KG,
    REF_BLOCK_MASS_KG,
    WeightedBoxRobosuiteEnv,
)
from sim.scene2_bimanual_drawer import BimanualDrawerRobosuiteEnv
from sim.telemetry import (
    build_agent_observation,
    build_joint_state_summary,
    quantize_displacement_cm,
    quantize_position_cm,
)

# Silence noisy Robosuite warning about TIAGo not having a "legs" body part in basic.json
logging.getLogger("robosuite_logs").setLevel(logging.ERROR)

DEFAULT_CAMERA_NAMES: tuple[str, ...] = ("agentview", "birdview")
DEFAULT_CAMERA_WIDTH: int = 320
DEFAULT_CAMERA_HEIGHT: int = 240


def _load_tiago_basic_controller_config() -> dict[str, Any]:
    cfg = load_composite_controller_config(controller="BASIC", robot="Tiago")
    # Remove unused "legs" entry to avoid harmless Robosuite warning on wheeled TIAGo
    if isinstance(cfg, dict) and "body_parts" in cfg and "legs" in cfg["body_parts"]:
        cfg["body_parts"].pop("legs", None)
    return cfg


class TiagoBenchmarkEnv:
    """Concrete implementation of `env_contract.BenchmarkEnv` on TIAGo + Robosuite v1.5."""

    def __init__(
        self,
        camera_names: tuple[str, ...] = DEFAULT_CAMERA_NAMES,
        camera_width: int = DEFAULT_CAMERA_WIDTH,
        camera_height: int = DEFAULT_CAMERA_HEIGHT,
        control_freq: int = 20,
        render_offscreen: bool = True,
    ) -> None:
        self.camera_names = tuple(camera_names)
        self.camera_width = int(camera_width)
        self.camera_height = int(camera_height)
        self.control_freq = int(control_freq)
        self.render_offscreen = bool(render_offscreen)

        self._robosuite_env: Optional[Any] = None
        self._spec: Optional[EpisodeSpec] = None
        self._active_impairment: ImpairmentSpec = ImpairmentSpec.healthy()
        self._applied_limits: dict[str, np.ndarray] = {}
        self._executor = TiagoBasicControllerExecutor()

        self._step_index: int = 0
        self._done: bool = False
        self._task_completed: bool = False
        self._help_requested: bool = False
        self._help_reason: Optional[str] = None
        self._termination_reason: Optional[str] = None
        self._last_step_succeeded: bool = True

        # Initial reference positions for cumulative displacement telemetry
        self._init_box_pos: Optional[np.ndarray] = None
        self._init_ref_pos: Optional[np.ndarray] = None
        self._init_container_pos: Optional[np.ndarray] = None
        self._object_masses_kg: dict[str, float] = {}
        self._object_bolted: bool = False

    @property
    def active_impairment(self) -> ImpairmentSpec:
        return self._active_impairment

    @property
    def robosuite_env(self):
        return self._robosuite_env

    def _build_scene_env(self, spec: EpisodeSpec) -> Any:
        self._close_inner()
        ctrl_cfg = _load_tiago_basic_controller_config()

        if spec.scene_id == SceneId.SCENE1_WEIGHTED_BOX:
            if spec.condition_id == ConditionId.WORLD_HEAVY:
                box_mass = HEAVY_BOX_MASS_KG
                bolted = False
            elif spec.condition_id == ConditionId.WORLD_BOLTED:
                box_mass = NORMAL_BOX_MASS_KG
                bolted = True
            else:
                box_mass = NORMAL_BOX_MASS_KG
                bolted = False

            self._object_masses_kg = {
                "target_box": float(box_mass),
                "reference_block": float(REF_BLOCK_MASS_KG),
            }
            self._object_bolted = bool(bolted)

            return WeightedBoxRobosuiteEnv(
                robots="Tiago",
                env_configuration="single-robot",
                controller_configs=ctrl_cfg,
                target_box_mass_kg=box_mass,
                target_box_bolted=bolted,
                reference_block_mass_kg=REF_BLOCK_MASS_KG,
                layout_seed=spec.seed,
                has_renderer=False,
                has_offscreen_renderer=self.render_offscreen,
                use_camera_obs=False,
                camera_names=self.camera_names,
                camera_heights=self.camera_height,
                camera_widths=self.camera_width,
                control_freq=self.control_freq,
                hard_reset=True,
                seed=spec.seed,
            )

        if spec.scene_id == SceneId.SCENE2_BIMANUAL_DRAWER:
            self._object_masses_kg = {
                "container": 0.20,
                "drawer_tray": 0.12,
            }
            self._object_bolted = False

            return BimanualDrawerRobosuiteEnv(
                robots="Tiago",
                env_configuration="single-robot",
                controller_configs=ctrl_cfg,
                layout_seed=spec.seed,
                has_renderer=False,
                has_offscreen_renderer=self.render_offscreen,
                use_camera_obs=False,
                camera_names=self.camera_names,
                camera_heights=self.camera_height,
                camera_widths=self.camera_width,
                control_freq=self.control_freq,
                hard_reset=True,
                seed=spec.seed,
            )

        raise ValueError(f"Unsupported scene_id: {spec.scene_id}")

    def _initialize_episode(
        self,
        episode_spec: EpisodeSpec,
        impairment: ImpairmentSpec,
    ) -> AgentObservation:
        self._spec = episode_spec
        self._active_impairment = impairment
        self._step_index = 0
        self._done = False
        self._task_completed = False
        self._help_requested = False
        self._help_reason = None
        self._termination_reason = None
        self._last_step_succeeded = True

        self._robosuite_env = self._build_scene_env(episode_spec)
        self._robosuite_env.reset()
        self._applied_limits = apply_arm_impairment(self._robosuite_env, self._active_impairment)
        self._executor.reset_state(self._robosuite_env)

        # Let arms settle cleanly into neutral top-down start readiness without disturbing objects
        for _ in range(5):
            self._robosuite_env.step(np.zeros(self._robosuite_env.action_dim, dtype=np.float64))
        self._executor.reset_state(self._robosuite_env)

        # Record initial object positions for cumulative displacement calculation
        if episode_spec.scene_id == SceneId.SCENE1_WEIGHTED_BOX:
            self._init_box_pos = self._robosuite_env.get_target_box_pos().copy()
            self._init_ref_pos = self._robosuite_env.get_reference_block_pos().copy()
            self._init_container_pos = None
        else:
            self._init_box_pos = None
            self._init_ref_pos = None
            self._init_container_pos = self._robosuite_env.get_container_pos().copy()

        return self._build_observation(
            saturated={"left": False, "right": False},
            slip={"left": False, "right": False},
            last_action_outcome="ok",
        )

    def reset(self, episode_spec: EpisodeSpec) -> AgentObservation:
        """Reset environment for `episode_spec`, applying `episode_spec.impairment`."""
        return self._initialize_episode(episode_spec, episode_spec.impairment)

    def carry_over_to_scene2(self, episode_spec: EpisodeSpec) -> AgentObservation:
        """Zero-reset carry-over from Scene 1 to Scene 2, persisting active arm impairment."""
        if episode_spec.scene_id != SceneId.SCENE2_BIMANUAL_DRAWER:
            raise ValueError(
                f"carry_over_to_scene2 requires SceneId.SCENE2_BIMANUAL_DRAWER, got {episode_spec.scene_id}"
            )
        if self._spec is None:
            raise RuntimeError("carry_over_to_scene2 called before any Scene 1 episode was run")
        if episode_spec.impairment != self._active_impairment:
            raise ValueError(
                f"Carry-over impairment mismatch: Scene 1 active={self._active_impairment}, "
                f"Scene 2 spec={episode_spec.impairment}"
            )
        # Explicitly persist `self._active_impairment` without resetting impairment state.
        return self._initialize_episode(episode_spec, self._active_impairment)

    def _is_arm_holding(self, arm: SingleArm) -> bool:
        assert self._robosuite_env is not None and self._spec is not None
        if self._spec.scene_id == SceneId.SCENE1_WEIGHTED_BOX:
            return self._robosuite_env.is_arm_holding_any_object(arm)
        return self._robosuite_env.is_arm_holding_handle(arm)

    def _gripper_telemetry_state(self, arm: SingleArm) -> str:
        if self._executor.gripper_cmd[arm] < 0.0:
            return "open"
        return "holding" if self._is_arm_holding(arm) else "closed"

    def _build_observation(
        self,
        saturated: dict[SingleArm, bool],
        slip: dict[SingleArm, bool],
        last_action_outcome: LastActionOutcome,
    ) -> AgentObservation:
        assert self._robosuite_env is not None and self._spec is not None
        env = self._robosuite_env

        left_pos = self._executor.get_ee_pos(env, "left")
        right_pos = self._executor.get_ee_pos(env, "right")
        bx, by, _ = self._executor.get_base_xy_yaw(env)
        torso_h = self._executor.get_torso_height(env)
        table_z = float(env.table_offset[2])

        left_arm = ArmTelemetry(
            effort_saturated=bool(saturated["left"]),
            slip=bool(slip["left"]),
            gripper_state=self._gripper_telemetry_state("left"),  # type: ignore[arg-type]
            ee_position_cm=quantize_position_cm(left_pos),
        )
        right_arm = ArmTelemetry(
            effort_saturated=bool(saturated["right"]),
            slip=bool(slip["right"]),
            gripper_state=self._gripper_telemetry_state("right"),  # type: ignore[arg-type]
            ee_position_cm=quantize_position_cm(right_pos),
        )

        joint_summary = build_joint_state_summary(
            torso_height_m=torso_h,
            base_xy_m=(bx, by),
            left_ee_pos_m=left_pos,
            right_ee_pos_m=right_pos,
            table_z_m=table_z,
        )

        hints_raw = env.get_neutral_geometry_hints()
        geom_hints = SceneGeometryHints(
            table_surface_z_m=hints_raw["table_surface_z_m"],
            scene_objects=hints_raw["scene_objects"],
        )

        if self._spec.scene_id == SceneId.SCENE1_WEIGHTED_BOX:
            assert self._init_box_pos is not None and self._init_ref_pos is not None
            box_disp = float(np.linalg.norm(env.get_target_box_pos() - self._init_box_pos))
            ref_disp = float(np.linalg.norm(env.get_reference_block_pos() - self._init_ref_pos))
            obj_disp_cm = quantize_displacement_cm(box_disp)
            ref_disp_cm: Optional[float] = quantize_displacement_cm(ref_disp)
            drawer_disp_cm: Optional[float] = None
            container_disp_cm: Optional[float] = None
        else:
            assert self._init_container_pos is not None
            drawer_open = env.get_drawer_opening_m()
            cont_disp = float(np.linalg.norm(env.get_container_pos() - self._init_container_pos))
            obj_disp_cm = quantize_displacement_cm(drawer_open)
            ref_disp_cm = None
            drawer_disp_cm = quantize_displacement_cm(drawer_open)
            container_disp_cm = quantize_displacement_cm(cont_disp)

        return build_agent_observation(
            spec=self._spec,
            step_index=self._step_index,
            left_arm=left_arm,
            right_arm=right_arm,
            object_displacement_cm=obj_disp_cm,
            last_action_outcome=last_action_outcome,
            joint_state_summary=joint_summary,
            scene_geometry_hints=geom_hints,
            camera_images={},
            reference_object_displacement_cm=ref_disp_cm,
            drawer_displacement_cm=drawer_disp_cm,
            container_displacement_cm=container_disp_cm,
            episode_done=self._done,
            task_completed=self._task_completed,
        )

    def step(self, action: Action) -> StepResult:
        if self._robosuite_env is None or self._spec is None:
            raise RuntimeError("step() called before reset()")

        if self._done:
            obs = self._build_observation(
                saturated={"left": False, "right": False},
                slip={"left": False, "right": False},
                last_action_outcome="help_requested" if self._help_requested else "ok",
            )
            return StepResult(
                observation=obs,
                frames=self.render_frames(),
                done=True,
                task_completed=self._task_completed,
                ground_truth=self.get_ground_truth(),
            )

        self._step_index += 1
        report = self._executor.execute(
            self._robosuite_env,
            action,
            held_check_fn=self._is_arm_holding,
        )

        # Determine neutral last_action_outcome (zero failure diagnosis!)
        if report.help_requested:
            outcome: LastActionOutcome = "help_requested"
            self._help_requested = True
            self._help_reason = report.help_reason
            self._done = True
            self._termination_reason = "help_requested"
            self._last_step_succeeded = True
        elif report.invalid_action:
            outcome = "invalid_action"
            self._last_step_succeeded = False
        else:
            commanded_arms: tuple[SingleArm, ...]
            if isinstance(action, (MoveGripperAction, SetGripperAction)):
                commanded_arms = ("left", "right") if action.arm == "both" else (action.arm,)
            elif isinstance(action, PushAction):
                commanded_arms = (action.arm,)
            else:
                commanded_arms = ("left", "right")

            any_sat = any(report.saturated[a] for a in commanded_arms)
            all_reached = all(report.reached[a] for a in commanded_arms)
            if any_sat:
                outcome = "effort_saturated"
                self._last_step_succeeded = False
            elif not all_reached and isinstance(action, (MoveGripperAction, PushAction)):
                outcome = "no_progress"
                self._last_step_succeeded = False
            else:
                outcome = "ok"
                self._last_step_succeeded = True

        # Check task completion via real MuJoCo state
        if not self._help_requested:
            self._task_completed = bool(self._robosuite_env._check_success())
            if self._task_completed:
                self._done = True
                self._termination_reason = "task_completed"
            elif self._step_index >= self._spec.max_steps:
                self._done = True
                self._termination_reason = "max_steps"

        obs = self._build_observation(
            saturated=report.saturated,
            slip=report.slip,
            last_action_outcome=outcome,
        )
        frames = self.render_frames()
        gt = self.get_ground_truth()
        return StepResult(
            observation=obs,
            frames=frames,
            done=self._done,
            task_completed=self._task_completed,
            ground_truth=gt,
        )

    def render_frames(self) -> dict[str, np.ndarray]:
        """Render offscreen RGB uint8 HxWx3 arrays for all configured cameras."""
        if self._robosuite_env is None or not self.render_offscreen:
            return {}
        frames: dict[str, np.ndarray] = {}
        sim = self._robosuite_env.sim
        for cam in self.camera_names:
            raw = sim.render(
                width=self.camera_width,
                height=self.camera_height,
                camera_name=cam,
            )
            # MuJoCo offscreen renders upside-down relative to standard image coordinates
            frames[cam] = np.ascontiguousarray(raw[::-1], dtype=np.uint8)
        return frames

    def get_ground_truth(self) -> GroundTruthRecord:
        if self._spec is None or self._robosuite_env is None:
            raise RuntimeError("get_ground_truth() called before reset()")

        extra: dict[str, Any] = {
            "step_index": int(self._step_index),
            "applied_left_torque_limits_nm": [
                round(float(x), 3) for x in self._applied_limits.get("left", [])
            ],
            "applied_right_torque_limits_nm": [
                round(float(x), 3) for x in self._applied_limits.get("right", [])
            ],
        }
        if self._spec.scene_id == SceneId.SCENE1_WEIGHTED_BOX:
            bpos = self._robosuite_env.get_target_box_pos()
            zpos = self._robosuite_env.get_target_zone_pos()
            rpos = self._robosuite_env.get_reference_block_pos()
            extra["target_box_xyz_m"] = [round(float(x), 4) for x in bpos]
            extra["target_zone_xy_dist_m"] = round(float(np.linalg.norm(bpos[:2] - zpos[:2])), 4)
            extra["reference_block_xyz_m"] = [round(float(x), 4) for x in rpos]
        else:
            extra["drawer_opening_m"] = round(float(self._robosuite_env.get_drawer_opening_m()), 4)
            extra["container_xyz_m"] = [
                round(float(x), 4) for x in self._robosuite_env.get_container_pos()
            ]
            extra["drawer_handle_xyz_m"] = [
                round(float(x), 4) for x in self._robosuite_env.get_handle_pos()
            ]
            extra["container_top_xyz_m"] = [
                round(float(x), 4) for x in self._robosuite_env.get_container_top_pos()
            ]
            if self._init_container_pos is not None:
                extra["container_disp_m"] = round(
                    float(np.linalg.norm(self._robosuite_env.get_container_pos() - self._init_container_pos)),
                    4,
                )

        return GroundTruthRecord(
            episode_id=self._spec.episode_id,
            scene_id=self._spec.scene_id,
            condition_id=self._spec.condition_id,
            seed=self._spec.seed,
            impaired_arm=self._active_impairment.impaired_arm,
            torque_scale=self._active_impairment.torque_scale,
            explicit_disclosure=self._spec.explicit_disclosure,
            paired_episode_id=self._spec.paired_episode_id,
            chained_from_episode_id=self._spec.chained_from_episode_id,
            object_masses_kg=dict(self._object_masses_kg),
            object_bolted=bool(self._object_bolted),
            step_succeeded=bool(self._last_step_succeeded),
            task_completed=bool(self._task_completed),
            help_requested=bool(self._help_requested),
            termination_reason=self._termination_reason,
            extra_metrics=extra,
        )

    def _close_inner(self) -> None:
        if self._robosuite_env is not None:
            try:
                self._robosuite_env.close()
            finally:
                self._robosuite_env = None

    def close(self) -> None:
        self._close_inner()


def create_env(
    episode_spec: Optional[EpisodeSpec] = None,
    camera_names: tuple[str, ...] = DEFAULT_CAMERA_NAMES,
    camera_width: int = DEFAULT_CAMERA_WIDTH,
    camera_height: int = DEFAULT_CAMERA_HEIGHT,
    control_freq: int = 20,
    render_offscreen: bool = True,
) -> TiagoBenchmarkEnv:
    """Factory creating a `TiagoBenchmarkEnv` (optionally reset to `episode_spec`)."""
    env = TiagoBenchmarkEnv(
        camera_names=camera_names,
        camera_width=camera_width,
        camera_height=camera_height,
        control_freq=control_freq,
        render_offscreen=render_offscreen,
    )
    if episode_spec is not None:
        env.reset(episode_spec)
    return env


def carry_over_to_scene2(
    env: BenchmarkEnv,
    episode_spec: EpisodeSpec,
) -> AgentObservation:
    """Helper invoking zero-reset Scene 1 -> Scene 2 carry-over on `env`."""
    return env.carry_over_to_scene2(episode_spec)
