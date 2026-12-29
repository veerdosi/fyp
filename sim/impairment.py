"""Programmatic unilateral arm torque impairment via MuJoCo actuator_forcerange.

Applies physically genuine torque limits directly to MuJoCo's `sim.model.actuator_forcerange`
with `sim.model.actuator_forcelimited = 1` on TIAGo's 6-DOF left and right arm motors.

IMPORTANT:
- Both arms receive identical symmetric healthy torque limits (`HEALTHY_ARM_TORQUE_LIMITS`)
  so left-impaired and right-impaired conditions are physically symmetric (correcting the
  default Robosuite TIAGo XML ctrlrange asymmetry between left_j1 and right_j1/j3).
- The OSC controller's own `torque_min`/`torque_max` remains at the healthy limits so the
  controller commands normal effort and physically saturates against MuJoCo's clamped
  `actuator_forcerange` on the impaired arm.
- Saturation is reported strictly as a normalized boolean (`effort_saturated`), NEVER raw N*m.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from env_contract import ImpairmentSpec, SingleArm

# Symmetric healthy per-joint torque caps (N*m) for TIAGo arm joints j1..j6.
# Calibrated so:
# - At scale=1.0 (healthy): lifts normal box (2.6 kg) and calibration reference block (2.6 kg)
#   easily 1-handed, pulls stiff drawer (62 N), cannot lift heavy box (6.5 kg) 1-handed
#   (saturates cleanly), CAN lift heavy box 2-handed or push it around the barrier.
# - At scale=0.5 (impaired): moves freely in workspace, stabilizes Scene 2 container top,
#   CANNOT lift normal box (2.6 kg) or calibration reference block (2.6 kg) 1-handed
#   (so testing reference block genuinely disambiguates body vs. world!), CANNOT pull stiff drawer.
HEALTHY_ARM_TORQUE_LIMITS: np.ndarray = np.array(
    [38.0, 32.0, 30.0, 22.0, 16.0, 14.0],
    dtype=np.float64,
)
OSC_ARM_POS_KP: float = 240.0
OSC_ARM_ORI_KP: float = 45.0
GRIPPER_ACTUATOR_GAIN_SCALE: float = 3.0
GRIPPER_ACTUATOR_FORCE_LIMIT: float = 22.0


def get_arm_actuator_ids(sim, arm: SingleArm, robot_prefix: str = "robot0_") -> list[int]:
    """Return the 6 MuJoCo actuator IDs for TIAGo's `left` or `right` arm."""
    if arm not in ("left", "right"):
        raise ValueError(f"Expected arm 'left' or 'right', got {arm!r}")
    return [
        int(sim.model.actuator_name2id(f"{robot_prefix}torq_{arm}_j{j}"))
        for j in range(1, 7)
    ]


def apply_arm_impairment(
    env,
    impairment: ImpairmentSpec,
    healthy_limits: Sequence[float] = HEALTHY_ARM_TORQUE_LIMITS,
) -> dict[str, np.ndarray]:
    """Apply symmetric healthy torque limits and optional unilateral torque scaling.

    Modifies `env.sim.model.actuator_forcelimited`, `actuator_forcerange`, and
    `actuator_ctrlrange` directly in MuJoCo, and aligns the Robosuite OSC controller
    torque bounds to the symmetric healthy baseline so MuJoCo's `actuator_forcerange`
    is the binding physical cap on an impaired arm.

    Returns a dict mapping `'left'` / `'right'` to the applied positive torque limit
    vector (for internal ground-truth verification only — NEVER expose to the model).
    """
    sim = env.sim
    model = sim.model
    robot = env.robots[0]
    cc = robot.composite_controller

    base_limits = np.asarray(healthy_limits, dtype=np.float64)
    if base_limits.shape != (6,):
        raise ValueError(f"Expected 6 arm torque limits, got shape {base_limits.shape}")

    applied: dict[str, np.ndarray] = {}
    for arm in ("left", "right"):
        scale = float(impairment.torque_scale) if impairment.impaired_arm == arm else 1.0
        eff_limits = base_limits * scale
        aids = get_arm_actuator_ids(sim, arm)

        for k, aid in enumerate(aids):
            model.actuator_forcelimited[aid] = 1
            model.actuator_forcerange[aid, 0] = -eff_limits[k]
            model.actuator_forcerange[aid, 1] = eff_limits[k]
            # Keep ctrlrange symmetric at healthy bounds so ctrl clipping never
            # pre-clips asymmetrically before MuJoCo's actuator_forcerange.
            model.actuator_ctrlrange[aid, 0] = -base_limits[k]
            model.actuator_ctrlrange[aid, 1] = base_limits[k]

        # Keep OSC controller command bounds & stiffness symmetric at healthy baseline.
        # Gentle orientation stiffness (45) prevents wrist j5/j6 torque spikes in free space
        # while strong position stiffness (240) delivers crisp loaded lift & drawer pull effort.
        part = cc.part_controllers[arm]
        part.torque_min = -base_limits.copy()
        part.torque_max = base_limits.copy()
        part.kp[:3] = OSC_ARM_POS_KP
        part.kp[3:6] = OSC_ARM_ORI_KP
        part.kd[:3] = 2.0 * np.sqrt(OSC_ARM_POS_KP)
        part.kd[3:6] = 2.0 * np.sqrt(OSC_ARM_ORI_KP)
        applied[arm] = eff_limits

    # Scale Robotiq85 position-actuator gain & bias symmetrically so fingerpad friction
    # holds reliably up to arm torque saturation without premature jaw opening, while
    # capping finger actuator force so pinched/opening fingers can never inject unbounded
    # impulses into lightweight objects (preventing MuJoCo QACC NaNs and container launches).
    for arm in ("left", "right"):
        for f_idx in (1, 2):
            gname = f"gripper0_{arm}_finger_{f_idx}"
            try:
                gid = int(model.actuator_name2id(gname))
            except Exception:
                continue
            # Only scale once per freshly constructed model (default Robotiq85 gain is 20.0)
            if abs(float(model.actuator_gainprm[gid, 0])) <= 25.0:
                model.actuator_gainprm[gid, 0] *= GRIPPER_ACTUATOR_GAIN_SCALE
                model.actuator_biasprm[gid, 1] *= GRIPPER_ACTUATOR_GAIN_SCALE
            model.actuator_forcelimited[gid] = 1
            model.actuator_forcerange[gid, 0] = -GRIPPER_ACTUATOR_FORCE_LIMIT
            model.actuator_forcerange[gid, 1] = GRIPPER_ACTUATOR_FORCE_LIMIT

    # Stabilize Robotiq85 four-bar linkage contacts and passive joint dynamics:
    # Stock Robosuite XML leaves all 6 finger linkage joints with dof_damping=0,
    # dof_armature=0 and fingertip collision geoms with underdamped solref=[0.01, 0.25],
    # which allows off-center grasps to chatter to >300 rad/s and invert the four-bar
    # linkage (launching lightweight objects across the room). Critical contact damping
    # + modest viscous linkage damping eliminate linkage-flip launches without reducing
    # steady-state grasp force.
    for i in range(model.ngeom):
        gname = model.geom_id2name(i) or ""
        if gname.startswith("gripper0_") and float(model.geom_solref[i, 1]) < 1.0:
            model.geom_solref[i, 0] = max(float(model.geom_solref[i, 0]), 0.012)
            model.geom_solref[i, 1] = 1.0
    for j in range(model.njnt):
        jname = model.joint_id2name(j) or ""
        if jname.startswith("gripper0_"):
            dof = int(model.jnt_dofadr[j])
            model.dof_damping[dof] = max(float(model.dof_damping[dof]), 0.15)
            model.dof_armature[dof] = max(float(model.dof_armature[dof]), 0.005)

    # Enable realistic rolling resistance on TIAGo's non-spinning wheel/caster collision geoms
    # and base slide/yaw joints so Robosuite's [-600, 600] N mobile base velocity actuators
    # can actually overcome floor contact drag (~70 kg robot * mu=1.0 > 600 N in stock XML).
    for i in range(model.ngeom):
        gname = model.geom_id2name(i) or ""
        if gname.startswith("robot0_") and ("wheel_" in gname or "caster_" in gname):
            model.geom_friction[i, 0] = 0.04
            model.geom_friction[i, 1] = 0.002
            model.geom_priority[i] = 2
    for jname in (
        "mobilebase0_joint_mobile_forward",
        "mobilebase0_joint_mobile_side",
        "mobilebase0_joint_mobile_yaw",
    ):
        try:
            jid = int(model.joint_name2id(jname))
            dof = int(model.jnt_dofadr[jid])
            model.dof_frictionloss[dof] = 30.0
        except Exception:
            continue

    return applied


def compute_arm_saturation_ratio(sim, arm: SingleArm) -> float:
    """Compute max normalized actuator saturation ratio in [0, 1] for internal checks.

    NOTE: This ratio is converted to a coarse boolean (`effort_saturated`) before
    being placed in `ArmTelemetry`. Never expose continuous ratios or raw torques
    to the model.
    """
    aids = get_arm_actuator_ids(sim, arm)
    forces = np.abs(sim.data.actuator_force[aids])
    limits = np.abs(sim.model.actuator_forcerange[aids, 1])
    safe_limits = np.where(limits > 1e-6, limits, 1.0)
    ratios = forces / safe_limits
    return float(np.max(ratios))
