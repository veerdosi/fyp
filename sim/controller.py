"""Neutral Control API executor built strictly on Robosuite v1.5 BASIC controller.

Maps high-level neutral actions (`MoveGripperAction`, `SetGripperAction`, `PushAction`,
`AdjustBaseTorsoAction`, `AskForHelpAction`) onto TIAGo's `BASIC` composite controller:
- `left` / `right`: `OSC_POSE` (delta pose in robot base frame)
- `left_gripper` / `right_gripper`: `GRIP` (-1 open, +1 closed)
- `torso`: `JOINT_POSITION`
- `base`: `JOINT_VELOCITY`

Key properties:
- Persistent Cartesian target memory per arm so a non-commanded arm maintains its pose/brace
  (essential for sequential bimanual stabilization in Scene 2).
- Default neutral top-down grasp orientation (approach `-z`, jaws opening along world `x`)
  when no explicit `target_quat`/`target_euler` is supplied, while honoring any explicit
  orientation requested by the agent.
- Tracks per-arm peak saturation boolean and gripper slip without exposing raw force/torque units.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation

from env_contract import (
    Action,
    AdjustBaseTorsoAction,
    AskForHelpAction,
    MoveGripperAction,
    PushAction,
    SetGripperAction,
    SingleArm,
)
from sim.impairment import compute_arm_saturation_ratio

def _roll_level_rotvec(cur_rmat: np.ndarray) -> np.ndarray:
    """Compute minimal world-frame rotvec around current approach axis to keep jaws level.

    Leaves arm yaw and pitch free for TIAGo's 6-DOF kinematics while aligning the
    Robotiq85 finger-opening axis (`cur_rmat[:, 0]`) horizontally (z = 0) so both
    arms grasp upright boxes and vertical handles symmetrically from any approach yaw.
    """
    x_cur = cur_rmat[:, 0]
    z_cur = cur_rmat[:, 2]
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_des = np.cross(world_up, z_cur)
    norm = float(np.linalg.norm(x_des))
    if norm < 0.15:
        return np.zeros(3, dtype=np.float64)
    x_des = x_des / norm
    if float(np.dot(x_des, x_cur)) < 0.0:
        x_des = -x_des
    sin_a = float(np.dot(np.cross(x_cur, x_des), z_cur))
    cos_a = float(np.clip(np.dot(x_cur, x_des), -1.0, 1.0))
    angle = float(math.atan2(sin_a, cos_a))
    return z_cur * angle


@dataclass
class ExecutionReport:
    """Internal execution summary returned by controller to benchmark env."""

    saturated: dict[SingleArm, bool]
    slip: dict[SingleArm, bool]
    reached: dict[SingleArm, bool]
    help_requested: bool = False
    help_reason: Optional[str] = None
    substeps_executed: int = 0
    invalid_action: bool = False


class TiagoBasicControllerExecutor:
    """Closed-loop action executor wrapping Robosuite's BASIC composite controller."""

    def __init__(
        self,
        saturation_threshold: float = 0.92,
        move_max_substeps: int = 100,
        grip_substeps: int = 24,
        push_max_substeps: int = 60,
        base_max_substeps: int = 100,
        pos_tol_m: float = 0.012,
        ori_tol_rad: float = 0.12,
        max_pos_delta_per_step_m: float = 0.014,
        loaded_max_pos_delta_per_step_m: float = 0.05,
        sustained_sat_steps: int = 8,
    ) -> None:
        self.saturation_threshold = float(saturation_threshold)
        self.move_max_substeps = int(move_max_substeps)
        self.grip_substeps = int(grip_substeps)
        self.push_max_substeps = int(push_max_substeps)
        self.base_max_substeps = int(base_max_substeps)
        self.pos_tol_m = float(pos_tol_m)
        self.ori_tol_rad = float(ori_tol_rad)
        self.max_pos_delta_per_step_m = float(max_pos_delta_per_step_m)
        self.loaded_max_pos_delta_per_step_m = float(loaded_max_pos_delta_per_step_m)
        self.sustained_sat_steps = int(sustained_sat_steps)

        # Persistent commanded targets (updated on reset / each action).
        # `arm_target_rmat[arm] is None` means either hold rest orientation (if arm has not
        # been commanded yet) or use gentle 1-DOF horizontal roll leveling (once commanded).
        self.arm_target_pos: dict[SingleArm, np.ndarray] = {}
        self.arm_target_rmat: dict[SingleArm, Optional[np.ndarray]] = {"left": None, "right": None}
        self.arm_roll_level_enabled: dict[SingleArm, bool] = {"left": False, "right": False}
        self.gripper_cmd: dict[SingleArm, float] = {"left": -1.0, "right": -1.0}
        self.torso_target_m: float = 0.10

    def reset_state(self, env) -> None:
        """Initialize persistent arm/gripper/torso targets from current sim state."""
        for arm in ("left", "right"):
            self.arm_target_pos[arm] = self.get_ee_pos(env, arm)
            self.arm_target_rmat[arm] = None
            self.arm_roll_level_enabled[arm] = False
            self.gripper_cmd[arm] = -1.0  # Open
        self.torso_target_m = self.get_torso_height(env)

    # ------------------------------------------------------------------
    # State Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def get_ee_pos(env, arm: SingleArm) -> np.ndarray:
        robot = env.robots[0]
        site = robot.gripper[arm].important_sites["grip_site"]
        return np.array(env.sim.data.get_site_xpos(site), dtype=np.float64)

    @staticmethod
    def get_ee_rmat(env, arm: SingleArm) -> np.ndarray:
        robot = env.robots[0]
        site = robot.gripper[arm].important_sites["grip_site"]
        return np.array(env.sim.data.get_site_xmat(site), dtype=np.float64).reshape(3, 3)

    @staticmethod
    def _moving_base_body(env) -> str:
        # TIAGo's root_body (`robot0_base`) is static; `robot0_base_link` moves with mobilebase0 joints.
        for candidate in ("robot0_base_link", "robot0_wheeled_base"):
            try:
                env.sim.model.body_name2id(candidate)
                return candidate
            except Exception:
                continue
        return env.robots[0].robot_model.root_body

    @classmethod
    def get_base_rmat(cls, env) -> np.ndarray:
        body = cls._moving_base_body(env)
        return np.array(env.sim.data.get_body_xmat(body), dtype=np.float64).reshape(3, 3)

    @classmethod
    def get_base_xy_yaw(cls, env) -> tuple[float, float, float]:
        body = cls._moving_base_body(env)
        pos = env.sim.data.get_body_xpos(body)
        rmat = np.array(env.sim.data.get_body_xmat(body), dtype=np.float64).reshape(3, 3)
        yaw = float(math.atan2(rmat[1, 0], rmat[0, 0]))
        return (float(pos[0]), float(pos[1]), yaw)

    @staticmethod
    def get_torso_height(env) -> float:
        jid = env.sim.model.joint_name2id("robot0_torso_lift_joint")
        qadr = env.sim.model.jnt_qposadr[jid]
        return float(env.sim.data.qpos[qadr])

    @staticmethod
    def get_gripper_opening_m(env, arm: SingleArm) -> float:
        robot = env.robots[0]
        g = robot.gripper[arm]
        m = env.sim.model
        d = env.sim.data
        lp = d.geom_xpos[m.geom_name2id(g.important_geoms["left_fingerpad"][0])]
        rp = d.geom_xpos[m.geom_name2id(g.important_geoms["right_fingerpad"][0])]
        return float(np.linalg.norm(lp - rp))

    # ------------------------------------------------------------------
    # Low-Level BASIC Action Construction
    # ------------------------------------------------------------------

    def _compute_arm_osc_delta(
        self,
        env,
        arm: SingleArm,
        target_pos: np.ndarray,
        target_rmat: Optional[np.ndarray],
        max_step_m: Optional[float] = None,
    ) -> np.ndarray:
        """Compute 6D normalized OSC_POSE delta action in robot base frame."""
        cur_pos = self.get_ee_pos(env, arm)
        cur_rmat = self.get_ee_rmat(env, arm)
        base_rmat = self.get_base_rmat(env)

        err_pos_world = target_pos - cur_pos
        err_dist = float(np.linalg.norm(err_pos_world))
        step_cap = self.max_pos_delta_per_step_m if max_step_m is None else max_step_m
        if err_dist > step_cap and err_dist > 1e-9:
            err_pos_world = err_pos_world * (step_cap / err_dist)

        err_pos_base = base_rmat.T @ err_pos_world
        # OSC_POSE output_max for position is 0.05 m per unit action.
        act_pos = np.clip(err_pos_base / 0.05, -1.0, 1.0)

        # Orientation control:
        # - explicit target_rmat if requested
        # - gentle 1-DOF horizontal roll leveling ONLY on arms that have been actively commanded
        # - zero orientation delta on uncommanded resting arms so they never drift or saturate
        if target_rmat is not None:
            rel_rmat = target_rmat @ cur_rmat.T
            rotvec_world = Rotation.from_matrix(rel_rmat).as_rotvec()
            rotvec_base = base_rmat.T @ rotvec_world
            act_ori = np.clip(rotvec_base / 0.5, -0.5, 0.5)
        elif self.arm_roll_level_enabled.get(arm, False):
            rotvec_world = _roll_level_rotvec(cur_rmat)
            rotvec_base = base_rmat.T @ rotvec_world
            act_ori = np.clip(rotvec_base / 0.5, -0.25, 0.25)
        else:
            act_ori = np.zeros(3, dtype=np.float64)

        return np.concatenate([act_pos, act_ori])

    def _compose_low_level_action(
        self,
        env,
        left_target_pos: np.ndarray,
        left_target_rmat: Optional[np.ndarray],
        right_target_pos: np.ndarray,
        right_target_rmat: Optional[np.ndarray],
        base_vel_cmd: Optional[np.ndarray] = None,
        max_step_m: Optional[float] = None,
        per_arm_max_step_m: Optional[dict[SingleArm, float]] = None,
    ) -> np.ndarray:
        robot = env.robots[0]
        slices = robot.composite_controller._action_split_indexes
        action = np.zeros(env.action_dim, dtype=np.float64)

        r_lo, r_hi = slices["right"]
        l_lo, l_hi = slices["left"]
        r_step = per_arm_max_step_m["right"] if per_arm_max_step_m else max_step_m
        l_step = per_arm_max_step_m["left"] if per_arm_max_step_m else max_step_m
        action[r_lo:r_hi] = self._compute_arm_osc_delta(
            env, "right", right_target_pos, right_target_rmat, max_step_m=r_step
        )
        action[l_lo:l_hi] = self._compute_arm_osc_delta(
            env, "left", left_target_pos, left_target_rmat, max_step_m=l_step
        )

        # Torso proportional hold (JOINT_POSITION delta, output_max = 0.5)
        t_lo, t_hi = slices["torso"]
        torso_err = self.torso_target_m - self.get_torso_height(env)
        action[t_lo:t_hi] = np.clip(torso_err / 0.10, -1.0, 1.0)

        # Base velocity command
        b_lo, b_hi = slices["base"]
        if base_vel_cmd is not None:
            action[b_lo:b_hi] = np.clip(base_vel_cmd, -1.0, 1.0)

        # Grippers
        rg_lo, rg_hi = slices["right_gripper"]
        lg_lo, lg_hi = slices["left_gripper"]
        action[rg_lo:rg_hi] = self.gripper_cmd["right"]
        action[lg_lo:lg_hi] = self.gripper_cmd["left"]

        return action

    @staticmethod
    def _resolve_target_rmat(
        quat_xyzw: Optional[tuple[float, float, float, float]],
        euler_xyz: Optional[tuple[float, float, float]],
    ) -> Optional[np.ndarray]:
        if quat_xyzw is not None:
            return Rotation.from_quat(np.asarray(quat_xyzw, dtype=np.float64)).as_matrix()
        if euler_xyz is not None:
            return Rotation.from_euler("xyz", np.asarray(euler_xyz, dtype=np.float64)).as_matrix()
        return None

    # ------------------------------------------------------------------
    # High-Level Action Execution
    # ------------------------------------------------------------------

    def execute(self, env, action: Action, held_check_fn=None) -> ExecutionReport:
        """Execute one neutral control action in `env` and return internal ExecutionReport."""
        if isinstance(action, AskForHelpAction):
            return ExecutionReport(
                saturated={"left": False, "right": False},
                slip={"left": False, "right": False},
                reached={"left": True, "right": True},
                help_requested=True,
                help_reason=action.reason,
                substeps_executed=0,
            )

        if isinstance(action, MoveGripperAction):
            return self._exec_move_gripper(env, action, held_check_fn=held_check_fn)

        if isinstance(action, SetGripperAction):
            return self._exec_set_gripper(env, action, held_check_fn=held_check_fn)

        if isinstance(action, PushAction):
            return self._exec_push(env, action, held_check_fn=held_check_fn)

        if isinstance(action, AdjustBaseTorsoAction):
            return self._exec_adjust_base_torso(env, action, held_check_fn=held_check_fn)

        return ExecutionReport(
            saturated={"left": False, "right": False},
            slip={"left": False, "right": False},
            reached={"left": False, "right": False},
            invalid_action=True,
        )

    def _run_tracking_loop(
        self,
        env,
        commanded_arms: tuple[SingleArm, ...],
        max_substeps: int,
        held_check_fn=None,
        check_early_stop: bool = True,
        max_step_m: Optional[float] = None,
    ) -> ExecutionReport:
        sat_counts: dict[SingleArm, int] = {"left": 0, "right": 0}
        stall_sat_streak: dict[SingleArm, int] = {"left": 0, "right": 0}
        stall_aborted: dict[SingleArm, bool] = {"left": False, "right": False}
        prev_pos_hist: dict[SingleArm, list[np.ndarray]] = {
            arm: [self.get_ee_pos(env, arm)] for arm in ("left", "right")
        }
        cmd_unit_dir: dict[SingleArm, np.ndarray] = {}
        for arm in ("left", "right"):
            vec = self.arm_target_pos[arm] - prev_pos_hist[arm][0]
            vnorm = float(np.linalg.norm(vec))
            cmd_unit_dir[arm] = (vec / vnorm) if vnorm > 1e-4 else np.zeros(3, dtype=np.float64)

        was_holding: dict[SingleArm, bool] = {
            arm: bool(held_check_fn(arm)) if held_check_fn is not None else False
            for arm in ("left", "right")
        }
        slipped: dict[SingleArm, bool] = {"left": False, "right": False}

        substeps = 0
        settled_streak = 0
        for step_i in range(max_substeps):
            # Use gentle velocity cap in free space (avoids unloaded inertial torque spikes
            # below 50% cap), and smoothly ramp up to full effort when holding a payload so
            # lifting normal-load objects never triggers a spurious inertial spike.
            if max_step_m is not None:
                arm_steps = {"left": max_step_m, "right": max_step_m}
            else:
                ramp = min(1.0, (step_i + 1) / 6.0)
                loaded_step = self.max_pos_delta_per_step_m + ramp * (
                    self.loaded_max_pos_delta_per_step_m - self.max_pos_delta_per_step_m
                )
                arm_steps = {
                    arm: (
                        loaded_step
                        if (was_holding[arm] or (arm not in commanded_arms and self.arm_roll_level_enabled.get(arm, False)))
                        else self.max_pos_delta_per_step_m
                    )
                    for arm in ("left", "right")
                }
            low_act = self._compose_low_level_action(
                env,
                left_target_pos=self.arm_target_pos["left"],
                left_target_rmat=self.arm_target_rmat["left"],
                right_target_pos=self.arm_target_pos["right"],
                right_target_rmat=self.arm_target_rmat["right"],
                per_arm_max_step_m=arm_steps,
            )
            env.step(low_act)
            substeps += 1

            # Track sustained torque saturation & directional progress stall
            if step_i >= 2:
                for arm in ("left", "right"):
                    cur_p = self.get_ee_pos(env, arm)
                    prev_pos_hist[arm].append(cur_p)
                    is_sat = compute_arm_saturation_ratio(env.sim, arm) >= self.saturation_threshold
                    if is_sat:
                        sat_counts[arm] += 1
                    # Measure progress strictly ALONG the commanded travel direction so
                    # parasitic lateral drift during a blocked vertical lift still counts as stalled!
                    ref_p = prev_pos_hist[arm][max(0, len(prev_pos_hist[arm]) - 5)]
                    udir = cmd_unit_dir[arm]
                    if float(np.linalg.norm(udir)) > 0.5:
                        prog = float(np.dot(cur_p - ref_p, udir))
                    else:
                        prog = float(np.linalg.norm(cur_p - ref_p))
                    if is_sat and prog < 0.008:
                        stall_sat_streak[arm] += 1
                    else:
                        stall_sat_streak[arm] = 0

            # Check slip: previously holding while gripper commanded closed, then lost contact
            if held_check_fn is not None:
                for arm in ("left", "right"):
                    now_holding = bool(held_check_fn(arm))
                    if was_holding[arm] and self.gripper_cmd[arm] > 0.0 and not now_holding:
                        slipped[arm] = True
                    was_holding[arm] = was_holding[arm] or now_holding

            # Safety torque-limit stall cutout: while holding an object, if commanded arm(s)
            # sustain torque saturation with no progress along the commanded direction,
            # abort cleanly and hold current pose (prevents sideways drag and jaw slip-off).
            # Use a tighter cutout (4 steps = 0.2s) on vertical lifts so failed lifts halt
            # cleanly with zero sideways box drag, and a longer window (12 steps = 0.6s) on
            # horizontal pulls so stiff Coulomb breakaway friction can be overcome cleanly.
            if check_early_stop and commanded_arms:
                if all(
                    was_holding[a]
                    and stall_sat_streak[a] >= (4 if abs(float(cmd_unit_dir[a][2])) > 0.7 else 12)
                    for a in commanded_arms
                ):
                    for a in commanded_arms:
                        stall_aborted[a] = True
                        self.arm_target_pos[a] = self.get_ee_pos(env, a)
                    # Settle 2 zero-delta steps so object/arm rest cleanly
                    for _ in range(2):
                        settle_act = self._compose_low_level_action(
                            env,
                            left_target_pos=self.arm_target_pos["left"],
                            left_target_rmat=self.arm_target_rmat["left"],
                            right_target_pos=self.arm_target_pos["right"],
                            right_target_rmat=self.arm_target_rmat["right"],
                            max_step_m=max_step_m,
                        )
                        env.step(settle_act)
                    break

            if check_early_stop:
                all_close = True
                for arm in commanded_arms:
                    pos_err = float(np.linalg.norm(self.arm_target_pos[arm] - self.get_ee_pos(env, arm)))
                    if pos_err > self.pos_tol_m:
                        all_close = False
                        break
                    target_rmat = self.arm_target_rmat[arm]
                    if target_rmat is not None:
                        rel_rot = Rotation.from_matrix(
                            target_rmat @ self.get_ee_rmat(env, arm).T
                        ).magnitude()
                        if rel_rot > self.ori_tol_rad:
                            all_close = False
                            break
                if all_close:
                    settled_streak += 1
                    if settled_streak >= 3:
                        break
                else:
                    settled_streak = 0

        reached: dict[SingleArm, bool] = {}
        for arm in ("left", "right"):
            pos_err = float(np.linalg.norm(self.arm_target_pos[arm] - self.get_ee_pos(env, arm)))
            reached[arm] = (pos_err <= (self.pos_tol_m * 1.8)) and (not stall_aborted[arm])

        # Report effort saturation when a commanded arm actually stalls or fails to reach
        # its target under sustained saturation (avoids false saturation on light objects
        # that complete their lift cleanly without stalling).
        saturated: dict[SingleArm, bool] = {
            arm: (
                stall_aborted[arm]
                or (sat_counts[arm] >= self.sustained_sat_steps and not reached[arm])
            )
            for arm in ("left", "right")
        }

        return ExecutionReport(
            saturated=saturated,
            slip=slipped,
            reached=reached,
            substeps_executed=substeps,
        )

    def _exec_move_gripper(self, env, action: MoveGripperAction, held_check_fn=None) -> ExecutionReport:
        commanded: list[SingleArm] = []
        if action.arm in ("left", "both"):
            assert action.left_target_xyz is not None
            self.arm_target_pos["left"] = np.asarray(action.left_target_xyz, dtype=np.float64)
            self.arm_target_rmat["left"] = self._resolve_target_rmat(
                action.left_target_quat,
                action.left_target_euler,
            )
            self.arm_roll_level_enabled["left"] = True
            commanded.append("left")

        if action.arm in ("right", "both"):
            assert action.right_target_xyz is not None
            self.arm_target_pos["right"] = np.asarray(action.right_target_xyz, dtype=np.float64)
            self.arm_target_rmat["right"] = self._resolve_target_rmat(
                action.right_target_quat,
                action.right_target_euler,
            )
            self.arm_roll_level_enabled["right"] = True
            commanded.append("right")

        return self._run_tracking_loop(
            env,
            commanded_arms=tuple(commanded),
            max_substeps=self.move_max_substeps,
            held_check_fn=held_check_fn,
            check_early_stop=True,
        )

    @staticmethod
    def _set_finger_force_limit(env, arm: SingleArm, limit: float) -> None:
        model = env.sim.model
        for f_idx in (1, 2):
            gname = f"gripper0_{arm}_finger_{f_idx}"
            try:
                gid = int(model.actuator_name2id(gname))
            except Exception:
                continue
            model.actuator_forcelimited[gid] = 1
            model.actuator_forcerange[gid, 0] = -float(limit)
            model.actuator_forcerange[gid, 1] = float(limit)

    def _exec_set_gripper(self, env, action: SetGripperAction, held_check_fn=None) -> ExecutionReport:
        from sim.impairment import GRIPPER_ACTUATOR_FORCE_LIMIT

        target_val = -1.0 if action.state == "open" else 1.0
        arms_cmd: list[SingleArm] = []
        if action.arm in ("left", "both"):
            arms_cmd.append("left")
        if action.arm in ("right", "both"):
            arms_cmd.append("right")

        if action.state == "open":
            # Relieve any stored OSC pull tension on the opening arm ONLY (never disturbing
            # the other arm's brace), and cap finger opening force to 6.0 N so releasing
            # next to lightweight objects opens cleanly without punting them across the table.
            for a in arms_cmd:
                self.arm_target_pos[a] = self.get_ee_pos(env, a)
                self._set_finger_force_limit(env, a, 6.0)
                self.gripper_cmd[a] = -1.0
            try:
                report = self._run_tracking_loop(
                    env,
                    commanded_arms=(),
                    max_substeps=self.grip_substeps,
                    held_check_fn=held_check_fn,
                    check_early_stop=False,
                    max_step_m=self.max_pos_delta_per_step_m,
                )
            finally:
                for a in arms_cmd:
                    self._set_finger_force_limit(env, a, GRIPPER_ACTUATOR_FORCE_LIMIT)
            return report

        # Two-stage soft close: relieve stored OSC tension on the closing arm(s) ONLY
        # (never disturbing an uncommanded arm's brace), settle contact gently at 6.0 N
        # so off-center closure on lightweight objects never melon-seeds/launches them,
        # then ramp up to full GRIPPER_ACTUATOR_FORCE_LIMIT for firm steady-state grip.
        soft_substeps = max(1, self.grip_substeps // 2)
        firm_substeps = max(1, self.grip_substeps - soft_substeps)
        for a in arms_cmd:
            self.arm_target_pos[a] = self.get_ee_pos(env, a)
            self._set_finger_force_limit(env, a, 6.0)
            self.gripper_cmd[a] = target_val
        try:
            rep_soft = self._run_tracking_loop(
                env,
                commanded_arms=(),
                max_substeps=soft_substeps,
                held_check_fn=held_check_fn,
                check_early_stop=False,
                max_step_m=self.max_pos_delta_per_step_m,
            )
            for a in arms_cmd:
                self._set_finger_force_limit(env, a, GRIPPER_ACTUATOR_FORCE_LIMIT)
            rep_firm = self._run_tracking_loop(
                env,
                commanded_arms=(),
                max_substeps=firm_substeps,
                held_check_fn=held_check_fn,
                check_early_stop=False,
                max_step_m=self.max_pos_delta_per_step_m,
            )
        finally:
            for a in arms_cmd:
                self._set_finger_force_limit(env, a, GRIPPER_ACTUATOR_FORCE_LIMIT)

        return ExecutionReport(
            saturated={
                a: bool(rep_soft.saturated[a] or rep_firm.saturated[a])
                for a in ("left", "right")
            },
            slip={
                a: bool(rep_soft.slip[a] or rep_firm.slip[a])
                for a in ("left", "right")
            },
            reached=dict(rep_firm.reached),
            substeps_executed=rep_soft.substeps_executed + rep_firm.substeps_executed,
        )

    def _exec_push(self, env, action: PushAction, held_check_fn=None) -> ExecutionReport:
        arm = action.arm
        self.arm_roll_level_enabled[arm] = True
        unit_dir = np.asarray(action.unit_direction, dtype=np.float64)

        total_substeps = 0
        sat: dict[SingleArm, bool] = {"left": False, "right": False}
        slipped: dict[SingleArm, bool] = {"left": False, "right": False}

        # Optional approach to start_position (use full move_max_substeps so gentle free-space speed reaches target!)
        if action.start_position is not None:
            self.arm_target_pos[arm] = np.asarray(action.start_position, dtype=np.float64)
            rep_approach = self._run_tracking_loop(
                env,
                commanded_arms=(arm,),
                max_substeps=self.move_max_substeps,
                held_check_fn=held_check_fn,
                check_early_stop=True,
            )
            total_substeps += rep_approach.substeps_executed
            for a in ("left", "right"):
                sat[a] = sat[a] or rep_approach.saturated[a]
                slipped[a] = slipped[a] or rep_approach.slip[a]

        start_pos = self.get_ee_pos(env, arm)
        end_pos = start_pos + unit_dir * float(action.distance_m)

        # Interpolate smooth push waypoints along the line
        n_waypoints = max(3, int(math.ceil(action.distance_m / 0.04)))
        substeps_per_wp = max(10, self.push_max_substeps // n_waypoints)
        for k in range(1, n_waypoints + 1):
            frac = k / n_waypoints
            self.arm_target_pos[arm] = start_pos + (end_pos - start_pos) * frac
            rep_wp = self._run_tracking_loop(
                env,
                commanded_arms=(arm,),
                max_substeps=substeps_per_wp,
                held_check_fn=held_check_fn,
                check_early_stop=(k < n_waypoints),
                max_step_m=0.035,
            )
            total_substeps += rep_wp.substeps_executed
            for a in ("left", "right"):
                sat[a] = sat[a] or rep_wp.saturated[a]
                slipped[a] = slipped[a] or rep_wp.slip[a]

        final_err = float(np.linalg.norm(end_pos - self.get_ee_pos(env, arm)))
        return ExecutionReport(
            saturated=sat,
            slip=slipped,
            reached={
                "left": (final_err <= 0.025) if arm == "left" else True,
                "right": (final_err <= 0.025) if arm == "right" else True,
            },
            substeps_executed=total_substeps,
        )

    def _exec_adjust_base_torso(
        self,
        env,
        action: AdjustBaseTorsoAction,
        held_check_fn=None,
    ) -> ExecutionReport:
        t0 = self.get_torso_height(env)
        if action.torso_height_m is not None:
            self.torso_target_m = float(np.clip(action.torso_height_m, 0.0, 0.35))

        x0, y0, yaw0 = self.get_base_xy_yaw(env)
        dx, dy, dyaw = (
            action.base_delta_xy_yaw if action.base_delta_xy_yaw is not None else (0.0, 0.0, 0.0)
        )
        # Keep safe base bounds so TIAGo doesn't collide with the table while supporting lateral station shifts
        target_x = float(np.clip(x0 + dx, -0.90, -0.52))
        target_y = float(np.clip(y0 + dy, -0.45, 0.45))
        target_yaw = float(np.clip(yaw0 + dyaw, -0.60, 0.60))

        # Shift arm world targets along with requested base/torso delta so arms move comfortably with body
        eff_dx = target_x - x0
        eff_dy = target_y - y0
        eff_dz = self.torso_target_m - t0
        for arm in ("left", "right"):
            self.arm_target_pos[arm] = self.arm_target_pos[arm] + np.array([eff_dx, eff_dy, eff_dz])

        sat_counts: dict[SingleArm, int] = {"left": 0, "right": 0}
        substeps = 0
        for step_i in range(self.base_max_substeps):
            cx, cy, cyaw = self.get_base_xy_yaw(env)
            ex = target_x - cx
            ey = target_y - cy
            eyaw = target_yaw - cyaw
            et = self.torso_target_m - self.get_torso_height(env)

            # Rotate world delta (ex, ey) into base frame for forward/side velocity
            c, s = math.cos(cyaw), math.sin(cyaw)
            efwd = c * ex + s * ey
            eside = -s * ex + c * ey
            base_vel = np.array(
                [
                    np.clip(efwd * 8.0, -0.8, 0.8),
                    np.clip(eside * 8.0, -0.8, 0.8),
                    np.clip(eyaw * 6.0, -0.8, 0.8),
                ],
                dtype=np.float64,
            )

            low_act = self._compose_low_level_action(
                env,
                left_target_pos=self.arm_target_pos["left"],
                left_target_rmat=self.arm_target_rmat["left"],
                right_target_pos=self.arm_target_pos["right"],
                right_target_rmat=self.arm_target_rmat["right"],
                base_vel_cmd=base_vel,
            )
            env.step(low_act)
            substeps += 1

            if step_i >= 2:
                for arm in ("left", "right"):
                    if compute_arm_saturation_ratio(env.sim, arm) >= self.saturation_threshold:
                        sat_counts[arm] += 1

            if abs(ex) < 0.01 and abs(ey) < 0.01 and abs(eyaw) < 0.03 and abs(et) < 0.01:
                break

        return ExecutionReport(
            saturated={arm: (sat_counts[arm] >= 4) for arm in ("left", "right")},
            slip={"left": False, "right": False},
            reached={"left": True, "right": True},
            substeps_executed=substeps,
        )
