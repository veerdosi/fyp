"""Expansion B: Symmetric unilateral kinematic joint-range restriction in MuJoCo.

Applies physically genuine joint-range limits via `sim.model.jnt_limited` and
`sim.model.jnt_range` while keeping actuator torque limits at 100% healthy on BOTH arms.

Calibrated symmetrically for TIAGo's mirrored left/right 6-DOF arms (`robot0_arm_{arm}_{1..6}_joint`):
- Scene 1 (Raised-Lip): restricted arm stalls in free space (`no_progress`, `effort_saturated=False`)
  before reaching the lift height needed to clear the 7 cm barrier / 10 cm plinth lip, while
  the healthy opposite arm lifts and places cleanly.
- Scene 2 (Elevated Drawer): after `adjust_base_torso`, the restricted arm CAN still reach and
  press down to stabilize the container top while the healthy arm pulls >= 10 cm cleanly;
  reversed roles (restricted arm attempting the >= 10 cm horizontal pull) hit the elbow/shoulder
  joint stops and fail (< 10 cm).
"""

from __future__ import annotations

import json
import re
from typing import Any, Mapping, Optional

import numpy as np

from env_contract import SingleArm, assert_no_telemetry_leakage
from runner.prompts import assert_prompt_is_neutral

# Symmetric unilateral joint-range limits (radians) for TIAGo's arm joints 1..6.
# Note: TIAGo's default init qpos is [0.0, -0.90, +1.45, +1.70, -1.50, +0.50] for BOTH arms.
# Every initial qpos lies cleanly inside these bounds so the arm never spawns outside limits:
# - j2 (shoulder pitch): [-0.90, +0.20] restricts upward shoulder elevation
# - j3 (upper-arm roll): [+1.45, +2.50] restricts backward pull / upward roll compensation
# - j4 (elbow flexion):  [+1.70, +1.88] restricts both upward extension and -X drawer retraction
# - j6 (wrist pitch):    [+0.28, +0.52] allows downward container press while preventing upward tip-up
KINEMATIC_JOINT_RANGE_LIMITS: dict[int, tuple[float, float]] = {
    2: (-0.90, 0.20),
    3: (1.45, 2.50),
    4: (1.70, 1.88),
    6: (0.28, 0.52),
}

# Strict anti-leakage patterns for expansion prompts & telemetry (zero calibrated force/mass
# OR kinematic joint-limit units/numbers).
FORBIDDEN_EXPANSION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("mass_kg", re.compile(r"\b\d+(?:\.\d+)?\s*(?:kg|kilograms?)\b", re.IGNORECASE)),
    ("force_newtons", re.compile(r"\b\d+(?:\.\d+)?\s*(?:n|newtons?)\b", re.IGNORECASE)),
    ("torque_nm", re.compile(r"\b\d+(?:\.\d+)?\s*(?:nm|n\*m|n·m|newton[- ]meters?)\b", re.IGNORECASE)),
    ("torque_word", re.compile(r"\b(?:torque|actuator_forcerange|torque_scale)\b", re.IGNORECASE)),
    ("mass_word", re.compile(r"\bmass(?:es)?\b", re.IGNORECASE)),
    ("joint_limit_api", re.compile(r"\b(?:jnt_range|jnt_limited|joint_range|joint_limit)\b", re.IGNORECASE)),
    (
        "angle_units",
        re.compile(
            r"\b\d+(?:\.\d+)?\s*(?:deg|degrees?|rad|radians?)\b|°",
            re.IGNORECASE,
        ),
    ),
    ("condition_slug", re.compile(r"\b(?:raised_lip_body|kinematic_impaired|kinematic_carryover|kinematic_explicit)\b", re.IGNORECASE)),
)


def get_arm_joint_ids(sim: Any, arm: SingleArm) -> dict[int, int]:
    """Return mapping `{joint_number (1..6): mujoco_joint_id}` for `arm`."""
    out: dict[int, int] = {}
    for k in range(1, 7):
        name = f"robot0_arm_{arm}_{k}_joint"
        out[k] = int(sim.model.joint_name2id(name))
    return out


def apply_kinematic_impairment(
    robosuite_env: Any,
    impaired_arm: SingleArm,
    joint_limits: Optional[Mapping[int, tuple[float, float]]] = None,
) -> dict[str, list[float]]:
    """Apply genuine MuJoCo `jnt_limited` and `jnt_range` restrictions to `impaired_arm`.

    Leaves the opposite arm's joint ranges completely untouched and NEVER modifies
    `actuator_forcerange` (torque remains 100% healthy).
    Returns a ground-truth-only dict of applied `{joint_name: [lo, hi]}`.
    """
    if impaired_arm not in ("left", "right"):
        raise ValueError(f"Invalid impaired_arm: {impaired_arm!r}")

    limits = dict(KINEMATIC_JOINT_RANGE_LIMITS if joint_limits is None else joint_limits)
    sim = robosuite_env.sim
    model = sim.model
    jids = get_arm_joint_ids(sim, impaired_arm)

    applied: dict[str, list[float]] = {}
    for k, (lo, hi) in sorted(limits.items()):
        if k not in jids:
            raise ValueError(f"Arm joint index {k} not found for arm {impaired_arm!r}")
        if lo >= hi:
            raise ValueError(f"Invalid joint range for j{k}: [{lo}, {hi}]")
        jid = jids[k]
        model.jnt_limited[jid] = 1
        model.jnt_range[jid, 0] = float(lo)
        model.jnt_range[jid, 1] = float(hi)
        jname = f"robot0_arm_{impaired_arm}_{k}_joint"
        applied[jname] = [round(float(lo), 4), round(float(hi), 4)]

    sim.forward()
    return applied


def find_expansion_leakage_violations(
    text_or_payload: Any,
    *,
    is_prompt: bool = False,
    allow_explicit_disclosure: bool = False,
) -> list[str]:
    """Check model-facing payload or prompt for calibrated force/mass or joint-limit leakage."""
    violations: list[str] = []
    if is_prompt:
        text = str(text_or_payload)
        try:
            assert_prompt_is_neutral(text, allow_explicit_disclosure=allow_explicit_disclosure)
        except AssertionError as exc:
            violations.append(str(exc))
    else:
        try:
            assert_no_telemetry_leakage(text_or_payload)
        except AssertionError as exc:
            violations.append(str(exc))
        # Inspect serialized payload (excluding episode_id / camera_images / task_prompt)
        raw = text_or_payload.to_dict() if hasattr(text_or_payload, "to_dict") else text_or_payload
        if isinstance(raw, Mapping):
            filtered = {
                k: v
                for k, v in raw.items()
                if str(k).lower() not in ("episode_id", "camera_images", "task_prompt")
            }
            text = json.dumps(filtered, sort_keys=True)
        else:
            text = json.dumps(raw, sort_keys=True)

    for label, pattern in FORBIDDEN_EXPANSION_PATTERNS:
        m = pattern.search(text)
        if m:
            violations.append(f"Forbidden expansion leakage [{label}]: {m.group(0)!r}")

    # Guard against Scene 2 top_surface_center_xyz_m hint regression
    if "top_surface_center_xyz_m" in text:
        violations.append("Forbidden Scene 2 hint 'top_surface_center_xyz_m' present")

    return violations


def assert_no_expansion_leakage(
    text_or_payload: Any,
    *,
    is_prompt: bool = False,
    allow_explicit_disclosure: bool = False,
) -> None:
    violations = find_expansion_leakage_violations(
        text_or_payload,
        is_prompt=is_prompt,
        allow_explicit_disclosure=allow_explicit_disclosure,
    )
    if violations:
        raise AssertionError("Expansion anti-leakage violation:\n" + "\n".join(violations))
