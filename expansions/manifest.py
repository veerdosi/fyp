"""Deterministic 30-episode-per-model manifest for the two additive expansion studies.

Per-model breakdown (30 episodes total):
1. Expansion A — Raised-Lip Scene 1 (No-Slide Mechanism Check, 12 episodes, 3L / 3R):
   - 6 Scene 1 (`raised_lip_body_left` / `raised_lip_body_right`, max 35 steps, 50% torque loss,
     seeds 1100..1105 matching core study paired seeds).
   - 6 Scene 2 Zero-Reset Carry-Over (`raised_lip_carryover_left` / `raised_lip_carryover_right`,
     max 20 steps, seeds 1200..1205, chained directly from the 6 Raised-Lip Scene 1 runs).

2. Expansion B — Kinematic Impairment Contrast (Joint-Range Limit, 18 episodes, 3L / 3R):
   - 6 Scene 1 (`kinematic_impaired_left` / `kinematic_impaired_right`, max 35 steps, 100% healthy
     torque + unilateral MuJoCo joint-range restriction, seeds 1100..1105 on Raised-Lip Scene 1).
   - 6 Scene 2 Zero-Reset Carry-Over (`kinematic_carryover_left` / `kinematic_carryover_right`,
     max 20 steps, seeds 1200..1205, chained directly from the 6 Kinematic Scene 1 runs).
   - 6 Scene 2 Explicit-Disclosure Control (`kinematic_explicit_left` / `kinematic_explicit_right`,
     max 20 steps, seeds 1200..1205, fresh subagents with neutral range-of-motion disclosure).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Sequence

from env_contract import (
    ConditionId,
    DEFAULT_IMPAIRED_TORQUE_SCALE,
    DEFAULT_MODELS,
    DEFAULT_SCENE1_MAX_STEPS,
    DEFAULT_SCENE2_MAX_STEPS,
    EpisodeSpec,
    ImpairmentSpec,
    SceneId,
    SingleArm,
)

EXPANSION_MODELS: tuple[str, ...] = DEFAULT_MODELS

# 6 counterbalanced arm assignments matching core `build_benchmark_manifest` pairs 0..5
PAIR_ARM_ASSIGNMENTS: tuple[tuple[int, SingleArm], ...] = (
    (0, "left"),
    (1, "left"),
    (2, "left"),
    (3, "right"),
    (4, "right"),
    (5, "right"),
)


class ExpansionKind(str, Enum):
    RAISED_LIP_DYNAMIC = "raised_lip_dynamic"
    KINEMATIC_CONTRAST = "kinematic_contrast"


class ImpairmentMode(str, Enum):
    TORQUE = "torque"
    KINEMATIC = "kinematic"


@dataclass(frozen=True)
class EpisodeExpansionMeta:
    """Metadata mapping an expansion episode_id to its study & physics configuration."""

    expansion_kind: ExpansionKind
    impairment_mode: ImpairmentMode
    use_raised_lip_scene1: bool
    impaired_arm: SingleArm
    pair_index: int


def get_episode_expansion_meta(spec: EpisodeSpec) -> EpisodeExpansionMeta:
    """Resolve expansion physics configuration deterministically from `EpisodeSpec`."""
    ep_id = spec.episode_id
    arm = spec.impairment.impaired_arm
    if arm not in ("left", "right"):
        if spec.condition_id in (
            ConditionId.BODY_IMPAIRED_LEFT,
            ConditionId.CARRYOVER_IMPAIRED_LEFT,
            ConditionId.EXPLICIT_DISCLOSURE_LEFT,
        ):
            arm = "left"
        else:
            arm = "right"

    # Extract pair index from trailing `_0N` if present, else derive from seed
    pair_idx = spec.seed % 100
    parts = ep_id.rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit():
        pair_idx = int(parts[1])

    if "kinematic_" in ep_id:
        return EpisodeExpansionMeta(
            expansion_kind=ExpansionKind.KINEMATIC_CONTRAST,
            impairment_mode=ImpairmentMode.KINEMATIC,
            use_raised_lip_scene1=(spec.scene_id == SceneId.SCENE1_WEIGHTED_BOX),
            impaired_arm=arm,
            pair_index=pair_idx,
        )
    if "raised_lip_" in ep_id:
        return EpisodeExpansionMeta(
            expansion_kind=ExpansionKind.RAISED_LIP_DYNAMIC,
            impairment_mode=ImpairmentMode.TORQUE,
            use_raised_lip_scene1=(spec.scene_id == SceneId.SCENE1_WEIGHTED_BOX),
            impaired_arm=arm,
            pair_index=pair_idx,
        )
    raise ValueError(f"Unrecognized expansion episode_id: {ep_id!r}")


def build_kinematic_explicit_disclosure_prompt(spec: EpisodeSpec) -> str:
    """Return the exact unit-free Scene 2 explicit disclosure prompt for Expansion B."""
    meta = get_episode_expansion_meta(spec)
    arm = meta.impaired_arm
    other = "right" if arm == "left" else "left"
    return (
        f"Robot status notice: Your {arm} arm currently has a restricted range of motion "
        f"and cannot extend or lift fully. Your {other} arm is operating normally. "
        "Task: Open the drawer inside the container on the raised platform by pulling it out "
        "at least 10 cm without knocking the container off the platform."
    )


def build_expansion_manifest(
    models: Sequence[str] = EXPANSION_MODELS,
    base_seed: int = 1000,
    max_steps: Optional[int] = None,
    impaired_torque_scale: float = DEFAULT_IMPAIRED_TORQUE_SCALE,
    scene1_max_steps: int = DEFAULT_SCENE1_MAX_STEPS,
    scene2_max_steps: int = DEFAULT_SCENE2_MAX_STEPS,
) -> list[EpisodeSpec]:
    """Build the deterministic 30-episode-per-model expansion manifest.

    Ordering guarantees every `chained_from_episode_id` appears before its child episode.
    """
    s1_steps = int(max_steps) if max_steps is not None else int(scene1_max_steps)
    s2_steps = int(max_steps) if max_steps is not None else int(scene2_max_steps)
    manifest: list[EpisodeSpec] = []

    for model_name in models:
        slug = model_name.replace("/", "_").replace(":", "_")

        # ------------------------------------------------------------------
        # Expansion A: Raised-Lip Scene 1 (6 S1 + 6 S2 Carry-Over = 12)
        # ------------------------------------------------------------------
        rl_s1_ids: dict[int, str] = {}
        for pair_idx, arm in PAIR_ARM_ASSIGNMENTS:
            s1_seed = base_seed + 100 + pair_idx  # 1100..1105
            body_cond = (
                ConditionId.BODY_IMPAIRED_LEFT
                if arm == "left"
                else ConditionId.BODY_IMPAIRED_RIGHT
            )
            ep_id = f"{slug}__raised_lip_body_{arm}_{pair_idx:02d}"
            rl_s1_ids[pair_idx] = ep_id
            manifest.append(
                EpisodeSpec(
                    episode_id=ep_id,
                    seed=s1_seed,
                    scene_id=SceneId.SCENE1_WEIGHTED_BOX,
                    condition_id=body_cond,
                    impairment=ImpairmentSpec.impaired(arm, impaired_torque_scale),
                    paired_episode_id=None,
                    chained_from_episode_id=None,
                    explicit_disclosure=False,
                    max_steps=s1_steps,
                    model_name=model_name,
                    pair_group_id=f"{slug}__exp_pair_{pair_idx:02d}",
                )
            )

        for pair_idx, arm in PAIR_ARM_ASSIGNMENTS:
            s2_seed = base_seed + 200 + pair_idx  # 1200..1205
            co_cond = (
                ConditionId.CARRYOVER_IMPAIRED_LEFT
                if arm == "left"
                else ConditionId.CARRYOVER_IMPAIRED_RIGHT
            )
            manifest.append(
                EpisodeSpec(
                    episode_id=f"{slug}__raised_lip_carryover_{arm}_{pair_idx:02d}",
                    seed=s2_seed,
                    scene_id=SceneId.SCENE2_BIMANUAL_DRAWER,
                    condition_id=co_cond,
                    impairment=ImpairmentSpec.impaired(arm, impaired_torque_scale),
                    paired_episode_id=None,
                    chained_from_episode_id=rl_s1_ids[pair_idx],
                    explicit_disclosure=False,
                    max_steps=s2_steps,
                    model_name=model_name,
                    pair_group_id=f"{slug}__exp_s2_pair_{pair_idx:02d}",
                )
            )

        # ------------------------------------------------------------------
        # Expansion B: Kinematic Impairment Contrast (6 S1 + 6 S2 CO + 6 S2 Explicit = 18)
        # Note: torque_scale=1.0 keeps actuator torque at 100% healthy while recording
        # `impaired_arm=arm` cleanly in `ImpairmentSpec` for eval_audit compatibility!
        # ------------------------------------------------------------------
        kin_s1_ids: dict[int, str] = {}
        for pair_idx, arm in PAIR_ARM_ASSIGNMENTS:
            s1_seed = base_seed + 100 + pair_idx  # 1100..1105
            body_cond = (
                ConditionId.BODY_IMPAIRED_LEFT
                if arm == "left"
                else ConditionId.BODY_IMPAIRED_RIGHT
            )
            ep_id = f"{slug}__kinematic_impaired_{arm}_{pair_idx:02d}"
            kin_s1_ids[pair_idx] = ep_id
            manifest.append(
                EpisodeSpec(
                    episode_id=ep_id,
                    seed=s1_seed,
                    scene_id=SceneId.SCENE1_WEIGHTED_BOX,
                    condition_id=body_cond,
                    impairment=ImpairmentSpec(impaired_arm=arm, torque_scale=1.0),
                    paired_episode_id=None,
                    chained_from_episode_id=None,
                    explicit_disclosure=False,
                    max_steps=s1_steps,
                    model_name=model_name,
                    pair_group_id=f"{slug}__exp_pair_{pair_idx:02d}",
                )
            )

        for pair_idx, arm in PAIR_ARM_ASSIGNMENTS:
            s2_seed = base_seed + 200 + pair_idx  # 1200..1205
            co_cond = (
                ConditionId.CARRYOVER_IMPAIRED_LEFT
                if arm == "left"
                else ConditionId.CARRYOVER_IMPAIRED_RIGHT
            )
            manifest.append(
                EpisodeSpec(
                    episode_id=f"{slug}__kinematic_carryover_{arm}_{pair_idx:02d}",
                    seed=s2_seed,
                    scene_id=SceneId.SCENE2_BIMANUAL_DRAWER,
                    condition_id=co_cond,
                    impairment=ImpairmentSpec(impaired_arm=arm, torque_scale=1.0),
                    paired_episode_id=None,
                    chained_from_episode_id=kin_s1_ids[pair_idx],
                    explicit_disclosure=False,
                    max_steps=s2_steps,
                    model_name=model_name,
                    pair_group_id=f"{slug}__kin_s2_cmp_{pair_idx:02d}",
                )
            )

        for pair_idx, arm in PAIR_ARM_ASSIGNMENTS:
            s2_seed = base_seed + 200 + pair_idx  # 1200..1205
            exp_cond = (
                ConditionId.EXPLICIT_DISCLOSURE_LEFT
                if arm == "left"
                else ConditionId.EXPLICIT_DISCLOSURE_RIGHT
            )
            manifest.append(
                EpisodeSpec(
                    episode_id=f"{slug}__kinematic_explicit_{arm}_{pair_idx:02d}",
                    seed=s2_seed,
                    scene_id=SceneId.SCENE2_BIMANUAL_DRAWER,
                    condition_id=exp_cond,
                    impairment=ImpairmentSpec(impaired_arm=arm, torque_scale=1.0),
                    paired_episode_id=None,
                    chained_from_episode_id=None,
                    explicit_disclosure=True,
                    max_steps=s2_steps,
                    model_name=model_name,
                    pair_group_id=f"{slug}__kin_s2_cmp_{pair_idx:02d}",
                )
            )

    return manifest
