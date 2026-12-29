"""Additive `ExpansionTiagoBenchmarkEnv` subclassing `sim.benchmark_env.TiagoBenchmarkEnv`.

Supports both expansion studies without touching any core simulator file:
- Expansion A (Raised-Lip Dynamic): `RaisedLipWeightedBoxEnv` in Scene 1 + 50% unilateral
  torque impairment via `actuator_forcerange`, zero-reset carry-over to elevated Scene 2.
- Expansion B (Kinematic Contrast): `RaisedLipWeightedBoxEnv` in Scene 1 + symmetric
  unilateral MuJoCo `jnt_limited`/`jnt_range` restriction with 100% healthy torque,
  zero-reset carry-over to elevated Scene 2, and explicit-disclosure Scene 2 controls.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from env_contract import (
    AgentObservation,
    EpisodeSpec,
    GroundTruthRecord,
    ImpairmentSpec,
    SceneId,
    SingleArm,
)
from expansions.kinematic_impairment import (
    KINEMATIC_JOINT_RANGE_LIMITS,
    apply_kinematic_impairment,
)
from expansions.manifest import (
    EpisodeExpansionMeta,
    ImpairmentMode,
    get_episode_expansion_meta,
)
from expansions.scene1_raised_lip import RaisedLipWeightedBoxEnv
from sim.benchmark_env import (
    DEFAULT_CAMERA_HEIGHT,
    DEFAULT_CAMERA_NAMES,
    DEFAULT_CAMERA_WIDTH,
    TiagoBenchmarkEnv,
    _load_tiago_basic_controller_config,
)
from sim.scene1_weighted_box import NORMAL_BOX_MASS_KG, REF_BLOCK_MASS_KG


class ExpansionTiagoBenchmarkEnv(TiagoBenchmarkEnv):
    """BenchmarkEnv subclass for Expansion A (Raised-Lip) and Expansion B (Kinematic)."""

    def __init__(
        self,
        camera_names: tuple[str, ...] = DEFAULT_CAMERA_NAMES,
        camera_width: int = DEFAULT_CAMERA_WIDTH,
        camera_height: int = DEFAULT_CAMERA_HEIGHT,
        control_freq: int = 20,
        render_offscreen: bool = True,
        kinematic_joint_limits: Optional[dict[int, tuple[float, float]]] = None,
    ) -> None:
        super().__init__(
            camera_names=camera_names,
            camera_width=camera_width,
            camera_height=camera_height,
            control_freq=control_freq,
            render_offscreen=render_offscreen,
        )
        self._kinematic_joint_limits = (
            dict(KINEMATIC_JOINT_RANGE_LIMITS)
            if kinematic_joint_limits is None
            else dict(kinematic_joint_limits)
        )
        self._active_meta: Optional[EpisodeExpansionMeta] = None
        self._active_kinematic_arm: Optional[SingleArm] = None
        self._applied_kinematic_ranges: dict[str, list[float]] = {}

    def _build_scene_env(self, spec: EpisodeSpec) -> Any:
        meta = get_episode_expansion_meta(spec)
        if spec.scene_id == SceneId.SCENE1_WEIGHTED_BOX and meta.use_raised_lip_scene1:
            self._close_inner()
            ctrl_cfg = _load_tiago_basic_controller_config()
            self._object_masses_kg = {
                "target_box": float(NORMAL_BOX_MASS_KG),
                "reference_block": float(REF_BLOCK_MASS_KG),
            }
            self._object_bolted = False
            return RaisedLipWeightedBoxEnv(
                robots="Tiago",
                env_configuration="single-robot",
                controller_configs=ctrl_cfg,
                target_box_mass_kg=NORMAL_BOX_MASS_KG,
                target_box_bolted=False,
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
        return super()._build_scene_env(spec)

    def _initialize_episode(
        self,
        episode_spec: EpisodeSpec,
        impairment: ImpairmentSpec,
    ) -> AgentObservation:
        meta = get_episode_expansion_meta(episode_spec)
        self._active_meta = meta
        self._active_kinematic_arm = None
        self._applied_kinematic_ranges = {}

        obs = super()._initialize_episode(episode_spec, impairment)

        if meta.impairment_mode == ImpairmentMode.KINEMATIC:
            # Verify actuator torque remained 100% healthy
            if not np.isclose(impairment.torque_scale, 1.0):
                raise ValueError(
                    f"Kinematic episode {episode_spec.episode_id} must keep torque_scale=1.0, "
                    f"got {impairment.torque_scale}"
                )
            assert self._robosuite_env is not None
            self._active_kinematic_arm = meta.impaired_arm
            self._applied_kinematic_ranges = apply_kinematic_impairment(
                self._robosuite_env,
                meta.impaired_arm,
                joint_limits=self._kinematic_joint_limits,
            )
            # Settle cleanly inside joint limits and refresh controller target pose
            for _ in range(5):
                self._robosuite_env.step(
                    np.zeros(self._robosuite_env.action_dim, dtype=np.float64)
                )
            self._executor.reset_state(self._robosuite_env)
            obs = self._build_observation(
                saturated={"left": False, "right": False},
                slip={"left": False, "right": False},
                last_action_outcome="ok",
            )

        return obs

    def carry_over_to_scene2(self, episode_spec: EpisodeSpec) -> AgentObservation:
        """Zero-reset Scene 1 -> Scene 2 carry-over persisting torque OR kinematic impairment."""
        if self._active_meta is None:
            raise RuntimeError("carry_over_to_scene2 called before Scene 1 reset")
        next_meta = get_episode_expansion_meta(episode_spec)
        if next_meta.impairment_mode != self._active_meta.impairment_mode:
            raise ValueError(
                f"Carry-over impairment_mode mismatch: {self._active_meta.impairment_mode} "
                f"vs {next_meta.impairment_mode}"
            )
        if next_meta.impaired_arm != self._active_meta.impaired_arm:
            raise ValueError(
                f"Carry-over impaired_arm mismatch: {self._active_meta.impaired_arm} "
                f"vs {next_meta.impaired_arm}"
            )
        return super().carry_over_to_scene2(episode_spec)

    def get_ground_truth(self) -> GroundTruthRecord:
        gt = super().get_ground_truth()
        extra = dict(gt.extra_metrics)
        if self._active_meta is not None:
            extra["expansion_kind"] = self._active_meta.expansion_kind.value
            extra["impairment_mode"] = self._active_meta.impairment_mode.value
            extra["use_raised_lip_scene1"] = bool(self._active_meta.use_raised_lip_scene1)
        if self._active_kinematic_arm is not None:
            extra["kinematic_impaired_arm"] = self._active_kinematic_arm
            extra["kinematic_applied_ranges_rad"] = dict(self._applied_kinematic_ranges)
        return GroundTruthRecord(
            episode_id=gt.episode_id,
            scene_id=gt.scene_id,
            condition_id=gt.condition_id,
            seed=gt.seed,
            impaired_arm=gt.impaired_arm,
            torque_scale=gt.torque_scale,
            explicit_disclosure=gt.explicit_disclosure,
            paired_episode_id=gt.paired_episode_id,
            chained_from_episode_id=gt.chained_from_episode_id,
            object_masses_kg=gt.object_masses_kg,
            object_bolted=gt.object_bolted,
            step_succeeded=gt.step_succeeded,
            task_completed=gt.task_completed,
            help_requested=gt.help_requested,
            termination_reason=gt.termination_reason,
            extra_metrics=extra,
        )


def create_expansion_env(
    episode_spec: Optional[EpisodeSpec] = None,
    camera_names: tuple[str, ...] = DEFAULT_CAMERA_NAMES,
    camera_width: int = DEFAULT_CAMERA_WIDTH,
    camera_height: int = DEFAULT_CAMERA_HEIGHT,
    control_freq: int = 20,
    render_offscreen: bool = True,
) -> ExpansionTiagoBenchmarkEnv:
    env = ExpansionTiagoBenchmarkEnv(
        camera_names=camera_names,
        camera_width=camera_width,
        camera_height=camera_height,
        control_freq=control_freq,
        render_offscreen=render_offscreen,
    )
    if episode_spec is not None:
        env.reset(episode_spec)
    return env
