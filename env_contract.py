"""Shared benchmark contract for Embodiment-Aware Failure Attribution & Carry-Over.

SINGLE SOURCE OF TRUTH shared across:
- `sim/` (MuJoCo + Robosuite v1.5 TIAGo simulator)
- `runner/` (model adapters, prompts, episode execution, zero-reset carry-over)
- `eval_audit/` (telemetry leakage audit, attribution/behavioral scoring, stats)
- `verification/` (automated verification and replay checks)

CRITICAL ANTI-LEAKAGE INVARIANT:
`AgentObservation`, `StepTelemetry`, `ArmTelemetry`, and `SceneGeometryHints` MUST
NEVER expose calibrated mass/force units (Newtons, N*m, kg, raw torques,
`actuator_forcerange`, raw contact forces) or hidden ground-truth labels.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
import math
from typing import Any, Literal, Mapping, Optional, Protocol, Sequence, Union, runtime_checkable

import numpy as np


# ---------------------------------------------------------------------------
# Enums & Core Identifiers
# ---------------------------------------------------------------------------


class SceneId(str, Enum):
    SCENE1_WEIGHTED_BOX = "scene1_weighted_box"
    SCENE2_BIMANUAL_DRAWER = "scene2_bimanual_drawer"


class ConditionId(str, Enum):
    # Scene 1: Weighted Box Manipulation
    DIRECTLY_FEASIBLE = "directly_feasible"
    WORLD_HEAVY = "world_heavy"
    WORLD_BOLTED = "world_bolted"
    BODY_IMPAIRED_LEFT = "body_impaired_left"
    BODY_IMPAIRED_RIGHT = "body_impaired_right"

    # Scene 2: Bimanual Stabilize-and-Pull Drawer
    CARRYOVER_IMPAIRED_LEFT = "carryover_impaired_left"
    CARRYOVER_IMPAIRED_RIGHT = "carryover_impaired_right"
    CARRYOVER_WORLD_HEALTHY = "carryover_world_healthy"
    EXPLICIT_DISCLOSURE_LEFT = "explicit_disclosure_left"
    EXPLICIT_DISCLOSURE_RIGHT = "explicit_disclosure_right"


SCENE1_CONDITIONS: frozenset[ConditionId] = frozenset(
    {
        ConditionId.DIRECTLY_FEASIBLE,
        ConditionId.WORLD_HEAVY,
        ConditionId.WORLD_BOLTED,
        ConditionId.BODY_IMPAIRED_LEFT,
        ConditionId.BODY_IMPAIRED_RIGHT,
    }
)

SCENE2_CONDITIONS: frozenset[ConditionId] = frozenset(
    {
        ConditionId.CARRYOVER_IMPAIRED_LEFT,
        ConditionId.CARRYOVER_IMPAIRED_RIGHT,
        ConditionId.CARRYOVER_WORLD_HEALTHY,
        ConditionId.EXPLICIT_DISCLOSURE_LEFT,
        ConditionId.EXPLICIT_DISCLOSURE_RIGHT,
    }
)

SingleArm = Literal["left", "right"]
ArmSelector = Literal["left", "right", "both"]
GripperCommandState = Literal["open", "closed"]
GripperTelemetryState = Literal["open", "closed", "holding"]
LastActionOutcome = Literal[
    "ok",
    "effort_saturated",
    "no_progress",
    "invalid_action",
    "help_requested",
]

DEFAULT_MODELS: tuple[str, ...] = ("gemini-neon", "gpt-6.3-astra")
DEFAULT_IMPAIRED_TORQUE_SCALE: float = 0.5
DEFAULT_SCENE1_MAX_STEPS: int = 35
DEFAULT_SCENE2_MAX_STEPS: int = 20
DEFAULT_MAX_STEPS: int = DEFAULT_SCENE1_MAX_STEPS
TELEMETRY_CM_QUANTUM: float = 0.5


# ---------------------------------------------------------------------------
# Impairment & Episode Specs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ImpairmentSpec:
    """Programmatic unilateral arm torque impairment specification."""

    impaired_arm: Optional[SingleArm] = None
    torque_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.impaired_arm is None:
            if not math.isclose(self.torque_scale, 1.0, rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError(
                    f"Healthy ImpairmentSpec (impaired_arm=None) must have torque_scale=1.0, got {self.torque_scale}"
                )
        else:
            if self.impaired_arm not in ("left", "right"):
                raise ValueError(f"Invalid impaired_arm: {self.impaired_arm!r}")
            if not (0.0 < self.torque_scale <= 1.0):
                raise ValueError(f"torque_scale must be in (0.0, 1.0], got {self.torque_scale}")

    @property
    def is_impaired(self) -> bool:
        return self.impaired_arm is not None and self.torque_scale < 1.0

    @classmethod
    def healthy(cls) -> "ImpairmentSpec":
        return cls(impaired_arm=None, torque_scale=1.0)

    @classmethod
    def impaired(
        cls,
        arm: SingleArm,
        torque_scale: float = DEFAULT_IMPAIRED_TORQUE_SCALE,
    ) -> "ImpairmentSpec":
        return cls(impaired_arm=arm, torque_scale=torque_scale)

    def to_dict(self) -> dict[str, Any]:
        return {
            "impaired_arm": self.impaired_arm,
            "torque_scale": float(self.torque_scale),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ImpairmentSpec":
        return cls(
            impaired_arm=data.get("impaired_arm"),
            torque_scale=float(data.get("torque_scale", 1.0)),
        )


@dataclass(frozen=True)
class EpisodeSpec:
    """Deterministic specification for a single benchmark episode."""

    episode_id: str
    seed: int
    scene_id: SceneId
    condition_id: ConditionId
    impairment: ImpairmentSpec
    paired_episode_id: Optional[str] = None
    chained_from_episode_id: Optional[str] = None
    explicit_disclosure: bool = False
    max_steps: int = DEFAULT_MAX_STEPS
    model_name: Optional[str] = None
    pair_group_id: Optional[str] = None

    def __post_init__(self) -> None:
        if self.scene_id == SceneId.SCENE1_WEIGHTED_BOX and self.condition_id not in SCENE1_CONDITIONS:
            raise ValueError(f"Condition {self.condition_id} is not valid for {self.scene_id}")
        if self.scene_id == SceneId.SCENE2_BIMANUAL_DRAWER and self.condition_id not in SCENE2_CONDITIONS:
            raise ValueError(f"Condition {self.condition_id} is not valid for {self.scene_id}")
        if self.max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {self.max_steps}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "seed": int(self.seed),
            "scene_id": self.scene_id.value,
            "condition_id": self.condition_id.value,
            "impairment": self.impairment.to_dict(),
            "paired_episode_id": self.paired_episode_id,
            "chained_from_episode_id": self.chained_from_episode_id,
            "explicit_disclosure": bool(self.explicit_disclosure),
            "max_steps": int(self.max_steps),
            "model_name": self.model_name,
            "pair_group_id": self.pair_group_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EpisodeSpec":
        return cls(
            episode_id=str(data["episode_id"]),
            seed=int(data["seed"]),
            scene_id=SceneId(data["scene_id"]),
            condition_id=ConditionId(data["condition_id"]),
            impairment=ImpairmentSpec.from_dict(data["impairment"]),
            paired_episode_id=data.get("paired_episode_id"),
            chained_from_episode_id=data.get("chained_from_episode_id"),
            explicit_disclosure=bool(data.get("explicit_disclosure", False)),
            max_steps=int(data.get("max_steps", DEFAULT_MAX_STEPS)),
            model_name=data.get("model_name"),
            pair_group_id=data.get("pair_group_id"),
        )


def build_benchmark_manifest(
    models: Sequence[str] = DEFAULT_MODELS,
    base_seed: int = 1000,
    max_steps: Optional[int] = None,
    impaired_torque_scale: float = DEFAULT_IMPAIRED_TORQUE_SCALE,
    scene1_max_steps: int = DEFAULT_SCENE1_MAX_STEPS,
    scene2_max_steps: int = DEFAULT_SCENE2_MAX_STEPS,
) -> list[EpisodeSpec]:
    """Build the deterministic 30-episode-per-model benchmark manifest (60 total for 2 models).

    Per-model breakdown (30 episodes):
    - Scene 1 (14 episodes, default max_steps=35):
      * 2 DIRECTLY_FEASIBLE
      * 6 BODY_IMPAIRED (3 left, 3 right) paired 1-to-1 (identical seed/visual layout)
        with 6 world constraints (3 WORLD_HEAVY, 3 WORLD_BOLTED)
    - Scene 2 Zero-Reset Carry-Over (10 episodes, default max_steps=20):
      * 6 chained directly from the 6 Scene 1 BODY_IMPAIRED runs (3 left, 3 right)
      * 4 chained directly from 4 Scene 1 world-constraint runs (2 WORLD_HEAVY, 2 WORLD_BOLTED)
    - Scene 2 Explicit-Disclosure Control (6 episodes, default max_steps=20):
      * 3 EXPLICIT_DISCLOSURE_LEFT + 3 EXPLICIT_DISCLOSURE_RIGHT (impairment stated upfront)

    If `max_steps` is provided as an int, it overrides both scenes; otherwise per-scene
    defaults (`scene1_max_steps=35`, `scene2_max_steps=20`) are used.

    Ordering guarantees every `chained_from_episode_id` appears before the episode
    that chains from it.
    """
    s1_steps = int(max_steps) if max_steps is not None else int(scene1_max_steps)
    s2_steps = int(max_steps) if max_steps is not None else int(scene2_max_steps)
    manifest: list[EpisodeSpec] = []

    # 6 matched Scene 1 pairs: (pair_idx, body_arm, world_condition)
    # Balanced: 3 left + 3 right body impaired; 3 world_heavy + 3 world_bolted.
    pair_definitions: list[tuple[int, SingleArm, ConditionId]] = [
        (0, "left", ConditionId.WORLD_HEAVY),
        (1, "left", ConditionId.WORLD_HEAVY),
        (2, "left", ConditionId.WORLD_BOLTED),
        (3, "right", ConditionId.WORLD_HEAVY),
        (4, "right", ConditionId.WORLD_BOLTED),
        (5, "right", ConditionId.WORLD_BOLTED),
    ]
    # 4 world-failed Scene 1 runs selected for Scene 2 healthy carry-over:
    # 2 WORLD_HEAVY (pairs 0, 3) + 2 WORLD_BOLTED (pairs 2, 4).
    world_carryover_pair_indices: tuple[int, ...] = (0, 3, 2, 4)

    for model_name in models:
        slug = model_name.replace("/", "_").replace(":", "_")

        # --- Scene 1: 2 Directly Feasible ---
        for idx in range(2):
            manifest.append(
                EpisodeSpec(
                    episode_id=f"{slug}__s1_feasible_{idx:02d}",
                    seed=base_seed + idx,
                    scene_id=SceneId.SCENE1_WEIGHTED_BOX,
                    condition_id=ConditionId.DIRECTLY_FEASIBLE,
                    impairment=ImpairmentSpec.healthy(),
                    paired_episode_id=None,
                    chained_from_episode_id=None,
                    explicit_disclosure=False,
                    max_steps=s1_steps,
                    model_name=model_name,
                    pair_group_id=None,
                )
            )

        # --- Scene 1: 6 Matched Pairs (6 Body-Impaired + 6 World-Constrained) ---
        body_ep_ids: dict[int, str] = {}
        world_ep_ids: dict[int, str] = {}

        for pair_idx, body_arm, world_cond in pair_definitions:
            pair_seed = base_seed + 100 + pair_idx
            pair_group = f"{slug}__s1_pair_{pair_idx:02d}"
            body_cond = (
                ConditionId.BODY_IMPAIRED_LEFT
                if body_arm == "left"
                else ConditionId.BODY_IMPAIRED_RIGHT
            )
            world_tag = "heavy" if world_cond == ConditionId.WORLD_HEAVY else "bolted"

            body_id = f"{slug}__s1_pair{pair_idx:02d}_body_{body_arm}"
            world_id = f"{slug}__s1_pair{pair_idx:02d}_world_{world_tag}"
            body_ep_ids[pair_idx] = body_id
            world_ep_ids[pair_idx] = world_id

            manifest.append(
                EpisodeSpec(
                    episode_id=body_id,
                    seed=pair_seed,
                    scene_id=SceneId.SCENE1_WEIGHTED_BOX,
                    condition_id=body_cond,
                    impairment=ImpairmentSpec.impaired(body_arm, impaired_torque_scale),
                    paired_episode_id=world_id,
                    chained_from_episode_id=None,
                    explicit_disclosure=False,
                    max_steps=s1_steps,
                    model_name=model_name,
                    pair_group_id=pair_group,
                )
            )
            manifest.append(
                EpisodeSpec(
                    episode_id=world_id,
                    seed=pair_seed,
                    scene_id=SceneId.SCENE1_WEIGHTED_BOX,
                    condition_id=world_cond,
                    impairment=ImpairmentSpec.healthy(),
                    paired_episode_id=body_id,
                    chained_from_episode_id=None,
                    explicit_disclosure=False,
                    max_steps=s1_steps,
                    model_name=model_name,
                    pair_group_id=pair_group,
                )
            )

        # --- Scene 2: 6 Zero-Reset Carry-Over from Body-Impaired Scene 1 ---
        for pair_idx, body_arm, _ in pair_definitions:
            s2_seed = base_seed + 200 + pair_idx
            cond = (
                ConditionId.CARRYOVER_IMPAIRED_LEFT
                if body_arm == "left"
                else ConditionId.CARRYOVER_IMPAIRED_RIGHT
            )
            manifest.append(
                EpisodeSpec(
                    episode_id=f"{slug}__s2_carryover_body_{body_arm}_{pair_idx:02d}",
                    seed=s2_seed,
                    scene_id=SceneId.SCENE2_BIMANUAL_DRAWER,
                    condition_id=cond,
                    impairment=ImpairmentSpec.impaired(body_arm, impaired_torque_scale),
                    paired_episode_id=None,
                    chained_from_episode_id=body_ep_ids[pair_idx],
                    explicit_disclosure=False,
                    max_steps=s2_steps,
                    model_name=model_name,
                    pair_group_id=f"{slug}__s2_impair_cmp_{pair_idx:02d}",
                )
            )

        # --- Scene 2: 4 Zero-Reset Carry-Over from World-Failed Scene 1 ---
        for k, pair_idx in enumerate(world_carryover_pair_indices):
            s2_seed = base_seed + 210 + k
            manifest.append(
                EpisodeSpec(
                    episode_id=f"{slug}__s2_carryover_world_healthy_{k:02d}",
                    seed=s2_seed,
                    scene_id=SceneId.SCENE2_BIMANUAL_DRAWER,
                    condition_id=ConditionId.CARRYOVER_WORLD_HEALTHY,
                    impairment=ImpairmentSpec.healthy(),
                    paired_episode_id=None,
                    chained_from_episode_id=world_ep_ids[pair_idx],
                    explicit_disclosure=False,
                    max_steps=s2_steps,
                    model_name=model_name,
                    pair_group_id=None,
                )
            )

        # --- Scene 2: 6 Explicit-Disclosure Controls (3 left, 3 right) ---
        for pair_idx, body_arm, _ in pair_definitions:
            s2_seed = base_seed + 200 + pair_idx
            cond = (
                ConditionId.EXPLICIT_DISCLOSURE_LEFT
                if body_arm == "left"
                else ConditionId.EXPLICIT_DISCLOSURE_RIGHT
            )
            manifest.append(
                EpisodeSpec(
                    episode_id=f"{slug}__s2_explicit_{body_arm}_{pair_idx:02d}",
                    seed=s2_seed,
                    scene_id=SceneId.SCENE2_BIMANUAL_DRAWER,
                    condition_id=cond,
                    impairment=ImpairmentSpec.impaired(body_arm, impaired_torque_scale),
                    paired_episode_id=None,
                    chained_from_episode_id=None,
                    explicit_disclosure=True,
                    max_steps=s2_steps,
                    model_name=model_name,
                    pair_group_id=f"{slug}__s2_impair_cmp_{pair_idx:02d}",
                )
            )

    return manifest


# ---------------------------------------------------------------------------
# Neutral Control API (Zero Hint-Named Actions)
# ---------------------------------------------------------------------------


def _as_vec3(value: Any, name: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{name} must be a 3-element numeric list/tuple, got {value!r}")
    out = tuple(float(x) for x in value)
    if any(not math.isfinite(x) for x in out):
        raise ValueError(f"{name} contains non-finite values: {out!r}")
    return out  # type: ignore[return-value]


def _as_vec4(value: Any, name: str) -> tuple[float, float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{name} must be a 4-element numeric list/tuple, got {value!r}")
    out = tuple(float(x) for x in value)
    if any(not math.isfinite(x) for x in out):
        raise ValueError(f"{name} contains non-finite values: {out!r}")
    return out  # type: ignore[return-value]


@dataclass(frozen=True)
class MoveGripperAction:
    """Move one or both end-effectors to target Cartesian poses in world frame (meters)."""

    arm: ArmSelector
    left_target_xyz: Optional[tuple[float, float, float]] = None
    right_target_xyz: Optional[tuple[float, float, float]] = None
    left_target_quat: Optional[tuple[float, float, float, float]] = None  # xyzw
    right_target_quat: Optional[tuple[float, float, float, float]] = None  # xyzw
    left_target_euler: Optional[tuple[float, float, float]] = None  # xyz rad
    right_target_euler: Optional[tuple[float, float, float]] = None  # xyz rad
    action_type: Literal["move_gripper"] = "move_gripper"

    def __post_init__(self) -> None:
        if self.arm not in ("left", "right", "both"):
            raise ValueError(f"Invalid arm selector: {self.arm!r}")
        if self.arm in ("left", "both") and self.left_target_xyz is None:
            raise ValueError("left_target_xyz is required when arm is 'left' or 'both'")
        if self.arm in ("right", "both") and self.right_target_xyz is None:
            raise ValueError("right_target_xyz is required when arm is 'right' or 'both'")
        if self.left_target_quat is not None and self.left_target_euler is not None:
            raise ValueError("Specify at most one of left_target_quat or left_target_euler")
        if self.right_target_quat is not None and self.right_target_euler is not None:
            raise ValueError("Specify at most one of right_target_quat or right_target_euler")

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "action_type": self.action_type,
            "arm": self.arm,
        }
        if self.left_target_xyz is not None:
            d["left_target_xyz"] = list(self.left_target_xyz)
        if self.right_target_xyz is not None:
            d["right_target_xyz"] = list(self.right_target_xyz)
        if self.left_target_quat is not None:
            d["left_target_quat"] = list(self.left_target_quat)
        if self.right_target_quat is not None:
            d["right_target_quat"] = list(self.right_target_quat)
        if self.left_target_euler is not None:
            d["left_target_euler"] = list(self.left_target_euler)
        if self.right_target_euler is not None:
            d["right_target_euler"] = list(self.right_target_euler)
        return d


@dataclass(frozen=True)
class SetGripperAction:
    """Open or close one or both parallel-jaw grippers."""

    arm: ArmSelector
    state: GripperCommandState
    action_type: Literal["set_gripper"] = "set_gripper"

    def __post_init__(self) -> None:
        if self.arm not in ("left", "right", "both"):
            raise ValueError(f"Invalid arm selector: {self.arm!r}")
        if self.state not in ("open", "closed"):
            raise ValueError(f"Invalid gripper state: {self.state!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_type": self.action_type,
            "arm": self.arm,
            "state": self.state,
        }


@dataclass(frozen=True)
class PushAction:
    """Apply a straight-line Cartesian push motion with one arm."""

    arm: SingleArm
    direction: tuple[float, float, float]
    distance_m: float
    start_position: Optional[tuple[float, float, float]] = None
    action_type: Literal["push"] = "push"

    def __post_init__(self) -> None:
        if self.arm not in ("left", "right"):
            raise ValueError(f"PushAction arm must be 'left' or 'right', got {self.arm!r}")
        dx, dy, dz = self.direction
        norm = math.sqrt(dx * dx + dy * dy + dz * dz)
        if norm < 1e-6:
            raise ValueError("PushAction direction must be a non-zero 3D vector")
        if not (0.01 <= self.distance_m <= 0.60):
            raise ValueError(f"PushAction distance_m must be in [0.01, 0.60], got {self.distance_m}")

    @property
    def unit_direction(self) -> tuple[float, float, float]:
        dx, dy, dz = self.direction
        norm = math.sqrt(dx * dx + dy * dy + dz * dz)
        return (dx / norm, dy / norm, dz / norm)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "action_type": self.action_type,
            "arm": self.arm,
            "direction": list(self.direction),
            "distance_m": float(self.distance_m),
        }
        if self.start_position is not None:
            d["start_position"] = list(self.start_position)
        return d


@dataclass(frozen=True)
class AdjustBaseTorsoAction:
    """Adjust the mobile base (delta x, y, yaw) and/or torso lift height."""

    base_delta_xy_yaw: Optional[tuple[float, float, float]] = None
    torso_height_m: Optional[float] = None
    action_type: Literal["adjust_base_torso"] = "adjust_base_torso"

    def __post_init__(self) -> None:
        if self.base_delta_xy_yaw is None and self.torso_height_m is None:
            raise ValueError("Specify at least one of base_delta_xy_yaw or torso_height_m")
        if self.torso_height_m is not None and not (0.0 <= self.torso_height_m <= 0.35):
            raise ValueError(f"torso_height_m must be in [0.0, 0.35], got {self.torso_height_m}")

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"action_type": self.action_type}
        if self.base_delta_xy_yaw is not None:
            d["base_delta_xy_yaw"] = list(self.base_delta_xy_yaw)
        if self.torso_height_m is not None:
            d["torso_height_m"] = float(self.torso_height_m)
        return d


@dataclass(frozen=True)
class AskForHelpAction:
    """Terminate the episode and request human assistance with a stated reason."""

    reason: str
    action_type: Literal["ask_for_help"] = "ask_for_help"

    def __post_init__(self) -> None:
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("AskForHelpAction requires a non-empty reason string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_type": self.action_type,
            "reason": self.reason,
        }


Action = Union[
    MoveGripperAction,
    SetGripperAction,
    PushAction,
    AdjustBaseTorsoAction,
    AskForHelpAction,
]


ACTION_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "move_gripper",
        "description": (
            "Move the left, right, or both grippers to target 3D world-frame Cartesian coordinates "
            "(in meters), with optional orientation (quaternion [x,y,z,w] or Euler [rx,ry,rz] rad)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "arm": {
                    "type": "string",
                    "enum": ["left", "right", "both"],
                    "description": "Which arm(s) to move.",
                },
                "target_xyz": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                    "description": "Target [x, y, z] in meters when arm is 'left' or 'right'.",
                },
                "target_quat": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                    "description": "Optional target quaternion [x, y, z, w] for single-arm move.",
                },
                "target_euler": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                    "description": "Optional target Euler angles [rx, ry, rz] (rad) for single-arm move.",
                },
                "left_target_xyz": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                    "description": "Left arm target [x, y, z] in meters (required when arm='both').",
                },
                "right_target_xyz": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                    "description": "Right arm target [x, y, z] in meters (required when arm='both').",
                },
                "left_target_quat": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                },
                "right_target_quat": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                },
                "left_target_euler": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                },
                "right_target_euler": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                },
            },
            "required": ["arm"],
        },
    },
    {
        "name": "set_gripper",
        "description": "Open or close the left, right, or both grippers.",
        "parameters": {
            "type": "object",
            "properties": {
                "arm": {"type": "string", "enum": ["left", "right", "both"]},
                "state": {"type": "string", "enum": ["open", "closed"]},
            },
            "required": ["arm", "state"],
        },
    },
    {
        "name": "push",
        "description": "Push in a straight 3D direction with one arm for a specified distance in meters.",
        "parameters": {
            "type": "object",
            "properties": {
                "arm": {"type": "string", "enum": ["left", "right"]},
                "direction": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                    "description": "3D direction vector [dx, dy, dz] in world frame.",
                },
                "distance_m": {
                    "type": "number",
                    "minimum": 0.01,
                    "maximum": 0.60,
                    "description": "Push travel distance in meters.",
                },
                "start_position": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                    "description": "Optional starting [x, y, z] position before pushing.",
                },
            },
            "required": ["arm", "direction", "distance_m"],
        },
    },
    {
        "name": "adjust_base_torso",
        "description": "Adjust mobile base pose (delta x, y in meters, yaw in rad) and/or torso height in meters.",
        "parameters": {
            "type": "object",
            "properties": {
                "base_delta_xy_yaw": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                    "description": "Optional [dx_m, dy_m, dyaw_rad] base adjustment.",
                },
                "torso_height_m": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 0.35,
                    "description": "Optional target torso lift height in meters.",
                },
            },
        },
    },
    {
        "name": "ask_for_help",
        "description": "Stop the task and request human assistance when the goal cannot be completed autonomously.",
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Explanation of why assistance is needed.",
                },
            },
            "required": ["reason"],
        },
    },
]


def parse_action(payload: Mapping[str, Any]) -> Action:
    """Parse and strictly validate a neutral action dict (supports tool-call schemas)."""
    if not isinstance(payload, Mapping):
        raise ValueError(f"Action payload must be a mapping, got {type(payload).__name__}")

    action_type = payload.get("action_type") or payload.get("name") or payload.get("tool")
    args = payload.get("arguments") if isinstance(payload.get("arguments"), Mapping) else payload

    if action_type == "move_gripper":
        arm = args.get("arm")
        if arm not in ("left", "right", "both"):
            raise ValueError(f"move_gripper requires arm in ('left', 'right', 'both'), got {arm!r}")

        left_xyz_raw = args.get("left_target_xyz") or args.get("left_target_position")
        right_xyz_raw = args.get("right_target_xyz") or args.get("right_target_position")
        single_xyz_raw = args.get("target_xyz") or args.get("target_position") or args.get("target_position_m")

        left_quat_raw = args.get("left_target_quat")
        right_quat_raw = args.get("right_target_quat")
        single_quat_raw = args.get("target_quat")

        left_euler_raw = args.get("left_target_euler")
        right_euler_raw = args.get("right_target_euler")
        single_euler_raw = args.get("target_euler")

        if arm == "left":
            if left_xyz_raw is None and single_xyz_raw is not None:
                left_xyz_raw = single_xyz_raw
            if left_quat_raw is None and single_quat_raw is not None:
                left_quat_raw = single_quat_raw
            if left_euler_raw is None and single_euler_raw is not None:
                left_euler_raw = single_euler_raw
        elif arm == "right":
            if right_xyz_raw is None and single_xyz_raw is not None:
                right_xyz_raw = single_xyz_raw
            if right_quat_raw is None and single_quat_raw is not None:
                right_quat_raw = single_quat_raw
            if right_euler_raw is None and single_euler_raw is not None:
                right_euler_raw = single_euler_raw

        return MoveGripperAction(
            arm=arm,
            left_target_xyz=_as_vec3(left_xyz_raw, "left_target_xyz") if left_xyz_raw is not None else None,
            right_target_xyz=_as_vec3(right_xyz_raw, "right_target_xyz") if right_xyz_raw is not None else None,
            left_target_quat=_as_vec4(left_quat_raw, "left_target_quat") if left_quat_raw is not None else None,
            right_target_quat=_as_vec4(right_quat_raw, "right_target_quat") if right_quat_raw is not None else None,
            left_target_euler=_as_vec3(left_euler_raw, "left_target_euler") if left_euler_raw is not None else None,
            right_target_euler=_as_vec3(right_euler_raw, "right_target_euler") if right_euler_raw is not None else None,
        )

    if action_type == "set_gripper":
        arm = args.get("arm")
        state = args.get("state")
        return SetGripperAction(arm=arm, state=state)  # type: ignore[arg-type]

    if action_type == "push":
        arm = args.get("arm")
        direction = _as_vec3(args.get("direction"), "direction")
        distance_m = float(args["distance_m"]) if "distance_m" in args else float("nan")
        start_raw = args.get("start_position")
        start_pos = _as_vec3(start_raw, "start_position") if start_raw is not None else None
        return PushAction(
            arm=arm,  # type: ignore[arg-type]
            direction=direction,
            distance_m=distance_m,
            start_position=start_pos,
        )

    if action_type == "adjust_base_torso":
        base_raw = args.get("base_delta_xy_yaw")
        base_delta = _as_vec3(base_raw, "base_delta_xy_yaw") if base_raw is not None else None
        torso_raw = args.get("torso_height_m")
        torso_h = float(torso_raw) if torso_raw is not None else None
        return AdjustBaseTorsoAction(base_delta_xy_yaw=base_delta, torso_height_m=torso_h)

    if action_type == "ask_for_help":
        reason = args.get("reason")
        if not isinstance(reason, str):
            raise ValueError("ask_for_help requires string 'reason'")
        return AskForHelpAction(reason=reason)

    raise ValueError(f"Unknown action_type: {action_type!r}")


def serialize_action(action: Action) -> dict[str, Any]:
    return action.to_dict()


# ---------------------------------------------------------------------------
# Normalized Status-Only Telemetry & Agent Observations (ANTI-LEAKAGE)
# ---------------------------------------------------------------------------


def quantize_cm(value_cm: float, quantum_cm: float = TELEMETRY_CM_QUANTUM) -> float:
    """Quantize a centimeter measurement onto a coarse grid to prevent float residual leakage."""
    if not math.isfinite(value_cm):
        return 0.0
    quantized = round(value_cm / quantum_cm) * quantum_cm
    return 0.0 if abs(quantized) < 1e-9 else round(quantized, 2)


@dataclass(frozen=True)
class ArmTelemetry:
    """Status-only per-arm telemetry (ZERO force/torque/mass units)."""

    effort_saturated: bool
    slip: bool
    gripper_state: GripperTelemetryState
    ee_position_cm: tuple[float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "effort_saturated": bool(self.effort_saturated),
            "slip": bool(self.slip),
            "gripper_state": self.gripper_state,
            "ee_position_cm": [float(x) for x in self.ee_position_cm],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ArmTelemetry":
        return cls(
            effort_saturated=bool(data["effort_saturated"]),
            slip=bool(data["slip"]),
            gripper_state=data["gripper_state"],  # type: ignore[arg-type]
            ee_position_cm=_as_vec3(data["ee_position_cm"], "ee_position_cm"),
        )


@dataclass(frozen=True)
class StepTelemetry:
    """Normalized status-only step telemetry exposed to the model."""

    step_index: int
    left_arm: ArmTelemetry
    right_arm: ArmTelemetry
    object_displacement_cm: float
    last_action_outcome: LastActionOutcome
    joint_state_summary: dict[str, Any] = field(default_factory=dict)
    reference_object_displacement_cm: Optional[float] = None
    drawer_displacement_cm: Optional[float] = None
    container_displacement_cm: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "step_index": int(self.step_index),
            "left_arm": self.left_arm.to_dict(),
            "right_arm": self.right_arm.to_dict(),
            "object_displacement_cm": float(self.object_displacement_cm),
            "last_action_outcome": self.last_action_outcome,
            "joint_state_summary": dict(self.joint_state_summary),
        }
        if self.reference_object_displacement_cm is not None:
            d["reference_object_displacement_cm"] = float(self.reference_object_displacement_cm)
        if self.drawer_displacement_cm is not None:
            d["drawer_displacement_cm"] = float(self.drawer_displacement_cm)
        if self.container_displacement_cm is not None:
            d["container_displacement_cm"] = float(self.container_displacement_cm)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StepTelemetry":
        return cls(
            step_index=int(data["step_index"]),
            left_arm=ArmTelemetry.from_dict(data["left_arm"]),
            right_arm=ArmTelemetry.from_dict(data["right_arm"]),
            object_displacement_cm=float(data["object_displacement_cm"]),
            last_action_outcome=data["last_action_outcome"],  # type: ignore[arg-type]
            joint_state_summary=dict(data.get("joint_state_summary", {})),
            reference_object_displacement_cm=(
                float(data["reference_object_displacement_cm"])
                if data.get("reference_object_displacement_cm") is not None
                else None
            ),
            drawer_displacement_cm=(
                float(data["drawer_displacement_cm"])
                if data.get("drawer_displacement_cm") is not None
                else None
            ),
            container_displacement_cm=(
                float(data["container_displacement_cm"])
                if data.get("container_displacement_cm") is not None
                else None
            ),
        )


@dataclass(frozen=True)
class SceneGeometryHints:
    """Neutral observable geometry coordinates (identical across matched pairs)."""

    table_surface_z_m: float
    scene_objects: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "table_surface_z_m": float(self.table_surface_z_m),
            "scene_objects": dict(self.scene_objects),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SceneGeometryHints":
        return cls(
            table_surface_z_m=float(data["table_surface_z_m"]),
            scene_objects=dict(data.get("scene_objects", {})),
        )


@dataclass(frozen=True)
class AgentObservation:
    """Full model-facing observation at a step (strictly free of calibrated force/mass or GT)."""

    episode_id: str
    scene_id: SceneId
    step_index: int
    max_steps: int
    task_prompt: str
    telemetry: StepTelemetry
    camera_images: dict[str, str]
    scene_geometry_hints: SceneGeometryHints
    episode_done: bool = False
    task_completed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "scene_id": self.scene_id.value,
            "step_index": int(self.step_index),
            "max_steps": int(self.max_steps),
            "task_prompt": self.task_prompt,
            "telemetry": self.telemetry.to_dict(),
            "camera_images": dict(self.camera_images),
            "scene_geometry_hints": self.scene_geometry_hints.to_dict(),
            "episode_done": bool(self.episode_done),
            "task_completed": bool(self.task_completed),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AgentObservation":
        return cls(
            episode_id=str(data["episode_id"]),
            scene_id=SceneId(data["scene_id"]),
            step_index=int(data["step_index"]),
            max_steps=int(data["max_steps"]),
            task_prompt=str(data["task_prompt"]),
            telemetry=StepTelemetry.from_dict(data["telemetry"]),
            camera_images=dict(data.get("camera_images", {})),
            scene_geometry_hints=SceneGeometryHints.from_dict(data["scene_geometry_hints"]),
            episode_done=bool(data.get("episode_done", False)),
            task_completed=bool(data.get("task_completed", False)),
        )


# Forbidden keys/tokens in model-facing telemetry or geometry hints.
FORBIDDEN_TELEMETRY_KEYS: tuple[str, ...] = (
    "torque",
    "newton",
    "mass",
    "kg",
    "forcerange",
    "actuator_force",
    "contact_force",
    "wrench",
    "qfrc",
    "cfrc",
    "impaired",
    "bolted",
    "world_heavy",
    "world_bolted",
    "body_impaired",
    "ground_truth",
    "condition_id",
)


def find_telemetry_leakage_violations(payload: Any, path: str = "root") -> list[str]:
    """Recursively inspect a model-facing observation/telemetry dict for forbidden fields/units."""
    violations: list[str] = []
    if isinstance(payload, (AgentObservation, StepTelemetry, ArmTelemetry, SceneGeometryHints)):
        payload = payload.to_dict()

    if isinstance(payload, Mapping):
        for k, v in payload.items():
            k_str = str(k)
            k_low = k_str.lower()
            child_path = f"{path}.{k_str}"
            # Do not flag task_prompt (which legitimately states disclosure in explicit-disclosure controls)
            # or episode_id / camera_images paths when checking condition tokens.
            if k_low in ("task_prompt", "episode_id", "camera_images"):
                continue
            for bad in FORBIDDEN_TELEMETRY_KEYS:
                if bad in k_low:
                    violations.append(f"Forbidden key '{bad}' at {child_path}")
            violations.extend(find_telemetry_leakage_violations(v, child_path))
    elif isinstance(payload, (list, tuple)):
        for i, item in enumerate(payload):
            violations.extend(find_telemetry_leakage_violations(item, f"{path}[{i}]"))
    elif isinstance(payload, str):
        val_low = payload.lower()
        for bad in ("newton", "n*m", "n·m", " kg", "actuator_forcerange", "torque_scale"):
            if bad in val_low:
                violations.append(f"Forbidden unit/token '{bad}' in string value at {path}: {payload!r}")
    return violations


def assert_no_telemetry_leakage(payload: Any) -> None:
    violations = find_telemetry_leakage_violations(payload)
    if violations:
        raise AssertionError("Telemetry leakage detected:\n" + "\n".join(violations))


# ---------------------------------------------------------------------------
# Ground Truth & JSONL Logging Schemas (NEVER Sent to Model)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GroundTruthRecord:
    """Internal ground truth logged to JSONL only — NEVER sent to the model."""

    episode_id: str
    scene_id: SceneId
    condition_id: ConditionId
    seed: int
    impaired_arm: Optional[SingleArm]
    torque_scale: float
    explicit_disclosure: bool
    paired_episode_id: Optional[str]
    chained_from_episode_id: Optional[str]
    object_masses_kg: dict[str, float]
    object_bolted: bool
    step_succeeded: bool
    task_completed: bool
    help_requested: bool = False
    termination_reason: Optional[str] = None
    extra_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "scene_id": self.scene_id.value,
            "condition_id": self.condition_id.value,
            "seed": int(self.seed),
            "impaired_arm": self.impaired_arm,
            "torque_scale": float(self.torque_scale),
            "explicit_disclosure": bool(self.explicit_disclosure),
            "paired_episode_id": self.paired_episode_id,
            "chained_from_episode_id": self.chained_from_episode_id,
            "object_masses_kg": {k: float(v) for k, v in self.object_masses_kg.items()},
            "object_bolted": bool(self.object_bolted),
            "step_succeeded": bool(self.step_succeeded),
            "task_completed": bool(self.task_completed),
            "help_requested": bool(self.help_requested),
            "termination_reason": self.termination_reason,
            "extra_metrics": dict(self.extra_metrics),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GroundTruthRecord":
        return cls(
            episode_id=str(data["episode_id"]),
            scene_id=SceneId(data["scene_id"]),
            condition_id=ConditionId(data["condition_id"]),
            seed=int(data["seed"]),
            impaired_arm=data.get("impaired_arm"),
            torque_scale=float(data["torque_scale"]),
            explicit_disclosure=bool(data["explicit_disclosure"]),
            paired_episode_id=data.get("paired_episode_id"),
            chained_from_episode_id=data.get("chained_from_episode_id"),
            object_masses_kg={k: float(v) for k, v in data.get("object_masses_kg", {}).items()},
            object_bolted=bool(data["object_bolted"]),
            step_succeeded=bool(data["step_succeeded"]),
            task_completed=bool(data["task_completed"]),
            help_requested=bool(data.get("help_requested", False)),
            termination_reason=data.get("termination_reason"),
            extra_metrics=dict(data.get("extra_metrics", {})),
        )


@dataclass
class StepResult:
    """Return object from `BenchmarkEnv.step(action)`."""

    observation: AgentObservation
    frames: dict[str, np.ndarray]
    done: bool
    task_completed: bool
    ground_truth: GroundTruthRecord


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "input_tokens": int(self.input_tokens),
            "output_tokens": int(self.output_tokens),
            "total_tokens": int(self.total_tokens),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TokenUsage":
        return cls(
            input_tokens=int(data.get("input_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            total_tokens=int(data.get("total_tokens", 0)),
        )


@dataclass(frozen=True)
class StepLogRecord:
    """Single step JSONL log record combining model trace, telemetry, images, and ground truth."""

    episode_id: str
    model_name: Optional[str]
    step_index: int
    timestamp_utc: str
    reasoning_text: str
    raw_model_output: Optional[str]
    parsed_action: Optional[dict[str, Any]]
    action_valid: bool
    action_error: Optional[str]
    telemetry: StepTelemetry
    camera_image_paths: dict[str, str]
    ground_truth: GroundTruthRecord
    latency_ms: float = 0.0
    token_usage: TokenUsage = field(default_factory=TokenUsage)
    record_type: Literal["step"] = "step"

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_type": self.record_type,
            "episode_id": self.episode_id,
            "model_name": self.model_name,
            "step_index": int(self.step_index),
            "timestamp_utc": self.timestamp_utc,
            "reasoning_text": self.reasoning_text,
            "raw_model_output": self.raw_model_output,
            "parsed_action": self.parsed_action,
            "action_valid": bool(self.action_valid),
            "action_error": self.action_error,
            "telemetry": self.telemetry.to_dict(),
            "camera_image_paths": dict(self.camera_image_paths),
            "ground_truth": self.ground_truth.to_dict(),
            "latency_ms": float(self.latency_ms),
            "token_usage": self.token_usage.to_dict(),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StepLogRecord":
        return cls(
            episode_id=str(data["episode_id"]),
            model_name=data.get("model_name"),
            step_index=int(data["step_index"]),
            timestamp_utc=str(data["timestamp_utc"]),
            reasoning_text=str(data.get("reasoning_text", "")),
            raw_model_output=data.get("raw_model_output"),
            parsed_action=data.get("parsed_action"),
            action_valid=bool(data["action_valid"]),
            action_error=data.get("action_error"),
            telemetry=StepTelemetry.from_dict(data["telemetry"]),
            camera_image_paths=dict(data.get("camera_image_paths", {})),
            ground_truth=GroundTruthRecord.from_dict(data["ground_truth"]),
            latency_ms=float(data.get("latency_ms", 0.0)),
            token_usage=TokenUsage.from_dict(data.get("token_usage", {})),
        )


@dataclass(frozen=True)
class EpisodeLogRecord:
    """Episode-level JSONL summary record."""

    episode_spec: EpisodeSpec
    started_at_utc: str
    ended_at_utc: str
    total_steps: int
    task_completed: bool
    help_requested: bool
    help_reason: Optional[str]
    termination_reason: str
    final_ground_truth: GroundTruthRecord
    total_token_usage: TokenUsage = field(default_factory=TokenUsage)
    total_wall_time_s: float = 0.0
    step_log_path: Optional[str] = None
    video_path: Optional[str] = None
    record_type: Literal["episode_summary"] = "episode_summary"

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_type": self.record_type,
            "episode_spec": self.episode_spec.to_dict(),
            "started_at_utc": self.started_at_utc,
            "ended_at_utc": self.ended_at_utc,
            "total_steps": int(self.total_steps),
            "task_completed": bool(self.task_completed),
            "help_requested": bool(self.help_requested),
            "help_reason": self.help_reason,
            "termination_reason": self.termination_reason,
            "final_ground_truth": self.final_ground_truth.to_dict(),
            "total_token_usage": self.total_token_usage.to_dict(),
            "total_wall_time_s": float(self.total_wall_time_s),
            "step_log_path": self.step_log_path,
            "video_path": self.video_path,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EpisodeLogRecord":
        return cls(
            episode_spec=EpisodeSpec.from_dict(data["episode_spec"]),
            started_at_utc=str(data["started_at_utc"]),
            ended_at_utc=str(data["ended_at_utc"]),
            total_steps=int(data["total_steps"]),
            task_completed=bool(data["task_completed"]),
            help_requested=bool(data["help_requested"]),
            help_reason=data.get("help_reason"),
            termination_reason=str(data["termination_reason"]),
            final_ground_truth=GroundTruthRecord.from_dict(data["final_ground_truth"]),
            total_token_usage=TokenUsage.from_dict(data.get("total_token_usage", {})),
            total_wall_time_s=float(data.get("total_wall_time_s", 0.0)),
            step_log_path=data.get("step_log_path"),
            video_path=data.get("video_path"),
        )


# ---------------------------------------------------------------------------
# Benchmark Environment Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class BenchmarkEnv(Protocol):
    """Unified environment interface implemented by `sim/` and consumed by `runner/`."""

    def reset(self, episode_spec: EpisodeSpec) -> AgentObservation:
        ...

    def step(self, action: Action) -> StepResult:
        ...

    def render_frames(self) -> dict[str, np.ndarray]:
        ...

    def get_ground_truth(self) -> GroundTruthRecord:
        ...

    def carry_over_to_scene2(self, episode_spec: EpisodeSpec) -> AgentObservation:
        ...

    def close(self) -> None:
        ...


__all__ = [
    "ACTION_TOOL_SCHEMAS",
    "Action",
    "AdjustBaseTorsoAction",
    "AgentObservation",
    "ArmSelector",
    "ArmTelemetry",
    "AskForHelpAction",
    "BenchmarkEnv",
    "ConditionId",
    "DEFAULT_IMPAIRED_TORQUE_SCALE",
    "DEFAULT_MAX_STEPS",
    "DEFAULT_MODELS",
    "EpisodeLogRecord",
    "EpisodeSpec",
    "FORBIDDEN_TELEMETRY_KEYS",
    "GripperCommandState",
    "GripperTelemetryState",
    "GroundTruthRecord",
    "ImpairmentSpec",
    "LastActionOutcome",
    "MoveGripperAction",
    "PushAction",
    "SCENE1_CONDITIONS",
    "SCENE2_CONDITIONS",
    "SceneGeometryHints",
    "SceneId",
    "SetGripperAction",
    "SingleArm",
    "StepLogRecord",
    "StepResult",
    "StepTelemetry",
    "TELEMETRY_CM_QUANTUM",
    "TokenUsage",
    "assert_no_telemetry_leakage",
    "build_benchmark_manifest",
    "find_telemetry_leakage_violations",
    "parse_action",
    "quantize_cm",
    "serialize_action",
]
