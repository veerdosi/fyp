"""Scene 1: Weighted Box Manipulation (Robosuite v1.5 + TIAGo + Real MuJoCo Contact).

All 5 Scene 1 conditions (`DIRECTLY_FEASIBLE`, `WORLD_HEAVY`, `WORLD_BOLTED`,
`BODY_IMPAIRED_LEFT`, `BODY_IMPAIRED_RIGHT`) share 100% identical geometry, colors,
textures, and seeded placement so visual observations carry ZERO condition leakage.

Physics calibration (real MuJoCo dynamics, no weld/magic grasps):
- `target_box`: 5.6 cm (X) x 5.6 cm (Y) x 10.4 cm (Z) terracotta rigid box (`mu=1.2`).
  * Normal mass (2.6 kg): liftable 1-handed by a healthy arm, NOT liftable 1-handed
    by a 50%-torque impaired arm (which cleanly hits actuator_forcerange saturation).
  * Heavy mass (6.5 kg, `WORLD_HEAVY`): NOT liftable 1-handed by a healthy arm
    (saturates cleanly), CAN be lifted with both healthy arms over the barrier rail
    OR pushed/slid around the barrier rail across the table (`priority=1, mu=0.42`)
    into the green target zone.
  * Bolted (`WORLD_BOLTED`): `joints=None` rigidly fixed to world at the exact same
    seeded pose — immovable by 1 or 2 arms (lift or push).
- `reference_block`: 5.2 cm x 5.2 cm x 8.4 cm teal calibration block (2.6 kg, `mu=1.2`),
  in the same normal-load band as `target_box`: liftable 1-handed by a healthy arm,
  NOT liftable 1-handed by a 50%-torque impaired arm. Testing it with the arm that
  failed on `target_box` genuinely disambiguates body impairment (saturates) from a
  world constraint (lifts cleanly).
- `barrier_wall`: rigid 7.0 cm tall tabletop divider rail placed directly between
  `target_box` and `target_zone` with an open pass-around lane along the front edge
  of the table — preventing naive straight-line pushes and requiring either lifting
  clear over the rail or routing around it (plus shifting TIAGo's mobile base).
- `target_zone`: flat visual-only green marker pad on the table surface, placed far
  enough laterally (`±0.31 m`) to reward mobile-base repositioning.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from robosuite.environments.manipulation.two_arm_env import TwoArmEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask

# Calibrated physical constants (real MuJoCo SI units)
SCENE1_TABLE_FULL_SIZE: tuple[float, float, float] = (0.80, 1.20, 0.05)
SCENE1_TABLE_OFFSET: tuple[float, float, float] = (0.0, 0.0, 0.80)
# Smooth polished tabletop friction (priority=1 set on table collision geom in _load_model)
SCENE1_TABLE_FRICTION: tuple[float, float, float] = (0.42, 0.005, 0.0001)

TARGET_BOX_HALF_SIZE: tuple[float, float, float] = (0.028, 0.028, 0.052)
TARGET_BOX_RGBA: tuple[float, float, float, float] = (0.78, 0.34, 0.22, 1.0)
TARGET_BOX_FRICTION: tuple[float, float, float] = (1.2, 0.015, 0.004)

# Normal-load diagnostic calibration block (healthy arm lifts cleanly; 0.5x impaired arm saturates)
REF_BLOCK_HALF_SIZE: tuple[float, float, float] = (0.026, 0.026, 0.042)
REF_BLOCK_RGBA: tuple[float, float, float, float] = (0.22, 0.56, 0.68, 1.0)
REF_BLOCK_FRICTION: tuple[float, float, float] = (1.2, 0.015, 0.004)

# Tabletop divider rail between target_box and target_zone (open corridor along front edge)
BARRIER_HALF_SIZE: tuple[float, float, float] = (0.100, 0.012, 0.035)
BARRIER_RGBA: tuple[float, float, float, float] = (0.30, 0.34, 0.40, 1.0)
BARRIER_FRICTION: tuple[float, float, float] = (0.6, 0.005, 0.001)

TARGET_ZONE_HALF_SIZE: tuple[float, float, float] = (0.085, 0.095, 0.0015)
TARGET_ZONE_RGBA: tuple[float, float, float, float] = (0.22, 0.65, 0.36, 0.85)

NORMAL_BOX_MASS_KG: float = 2.6
HEAVY_BOX_MASS_KG: float = 6.5
REF_BLOCK_MASS_KG: float = 2.6

SCENE1_SUCCESS_XY_TOL_M: float = 0.095


def _density_for_box(mass_kg: float, half_size: tuple[float, float, float]) -> float:
    volume_m3 = 8.0 * half_size[0] * half_size[1] * half_size[2]
    return float(mass_kg / volume_m3)


def compute_scene1_layout(
    layout_seed: int,
    table_offset: tuple[float, float, float] = SCENE1_TABLE_OFFSET,
) -> dict[str, np.ndarray]:
    """Deterministic layout from `layout_seed`, 100% identical across matched pairs."""
    rng = np.random.default_rng(int(layout_seed))
    table_z = float(table_offset[2])

    # Keep target box near center-front of table so BOTH left & right arms reach symmetrically.
    box_x = float(rng.uniform(-0.14, -0.11))
    box_y = float(rng.uniform(-0.02, 0.02))
    box_pos = np.array([box_x, box_y, table_z + TARGET_BOX_HALF_SIZE[2]], dtype=np.float64)

    # Alternate target zone side vs reference block side deterministically from seed.
    # Place target zone farther laterally (±0.30..0.33 m) across the tabletop barrier rail.
    side = 1.0 if (int(layout_seed) % 2 == 0) else -1.0
    zone_x = float(np.clip(box_x + rng.uniform(-0.01, 0.02), -0.15, -0.09))
    zone_y = float(box_y + side * rng.uniform(0.30, 0.33))
    zone_pos = np.array([zone_x, zone_y, table_z + TARGET_ZONE_HALF_SIZE[2]], dtype=np.float64)

    # Barrier rail sits midway between target_box and target_zone, spanning
    # [box_x - 0.015, box_x + 0.185]: blocks any straight lateral push from target_box
    # while leaving a wide open front corridor (x < box_x - 0.015) for an L-shaped push workaround.
    barrier_x = float(box_x + 0.085)
    barrier_y = float(0.5 * (box_y + zone_y))
    barrier_pos = np.array([barrier_x, barrier_y, table_z + BARRIER_HALF_SIZE[2]], dtype=np.float64)

    ref_x = float(np.clip(box_x + rng.uniform(-0.02, 0.01), -0.16, -0.10))
    ref_y = float(box_y - side * rng.uniform(0.15, 0.17))
    ref_pos = np.array([ref_x, ref_y, table_z + REF_BLOCK_HALF_SIZE[2]], dtype=np.float64)

    return {
        "target_box_pos": box_pos,
        "reference_block_pos": ref_pos,
        "barrier_wall_pos": barrier_pos,
        "target_zone_pos": zone_pos,
    }


class WeightedBoxRobosuiteEnv(TwoArmEnv):
    """Custom Robosuite v1.5 TwoArmEnv for Scene 1 (Weighted Box Manipulation)."""

    def __init__(
        self,
        robots="Tiago",
        env_configuration="single-robot",
        controller_configs=None,
        target_box_mass_kg: float = NORMAL_BOX_MASS_KG,
        target_box_bolted: bool = False,
        reference_block_mass_kg: float = REF_BLOCK_MASS_KG,
        layout_seed: int = 1000,
        has_renderer: bool = False,
        has_offscreen_renderer: bool = True,
        use_camera_obs: bool = False,
        camera_names: tuple[str, ...] = ("agentview", "birdview"),
        camera_heights: int = 256,
        camera_widths: int = 256,
        control_freq: int = 20,
        horizon: int = 10000,
        hard_reset: bool = True,
        seed: int | None = None,
    ) -> None:
        self.table_full_size = SCENE1_TABLE_FULL_SIZE
        self.table_friction = SCENE1_TABLE_FRICTION
        self.table_offset = np.array(SCENE1_TABLE_OFFSET, dtype=np.float64)

        self.target_box_mass_kg = float(target_box_mass_kg)
        self.target_box_bolted = bool(target_box_bolted)
        self.reference_block_mass_kg = float(reference_block_mass_kg)
        self.layout_seed = int(layout_seed)
        self.layout = compute_scene1_layout(self.layout_seed, SCENE1_TABLE_OFFSET)

        super().__init__(
            robots=robots,
            env_configuration=env_configuration,
            controller_configs=controller_configs,
            base_types="default",
            gripper_types="default",
            initialization_noise=None,  # Strictly deterministic initial robot pose across matched pairs
            use_camera_obs=use_camera_obs,
            has_renderer=has_renderer,
            has_offscreen_renderer=has_offscreen_renderer,
            control_freq=control_freq,
            lite_physics=True,
            horizon=horizon,
            ignore_done=True,
            hard_reset=hard_reset,
            camera_names=list(camera_names),
            camera_heights=camera_heights,
            camera_widths=camera_widths,
            seed=seed if seed is not None else self.layout_seed,
        )

    def _load_model(self) -> None:
        super()._load_model()

        # Place TIAGo cleanly in front of the table
        xpos = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(xpos)

        mujoco_arena = TableArena(
            table_full_size=self.table_full_size,
            table_friction=self.table_friction,
            table_offset=self.table_offset,
        )
        mujoco_arena.set_origin([0, 0, 0])

        # Set table collision geom priority="1" so tabletop sliding uses smooth table_friction
        # while gripper-box contacts (both priority=0) preserve high fingerpad grip friction!
        for geom in mujoco_arena.worldbody.iter("geom"):
            if geom.get("name") == "table_collision":
                geom.set("priority", "1")
                geom.set("condim", "4")

        # Adjust cameras to frame the wider tabletop, barrier rail, target zone, and TIAGo base
        for cam in mujoco_arena.worldbody.iter("camera"):
            if cam.get("name") == "agentview":
                cam.set("pos", "0.78 0.0 1.56")
                cam.set("quat", "0.628 0.325 0.325 0.628")
            elif cam.get("name") == "birdview":
                cam.set("pos", "-0.12 0.0 2.25")

        self.layout = compute_scene1_layout(self.layout_seed, SCENE1_TABLE_OFFSET)

        # Main target box (100% visually identical across all 5 conditions!)
        box_density = _density_for_box(self.target_box_mass_kg, TARGET_BOX_HALF_SIZE)
        self.target_box = BoxObject(
            name="target_box",
            size=list(TARGET_BOX_HALF_SIZE),
            rgba=list(TARGET_BOX_RGBA),
            friction=list(TARGET_BOX_FRICTION),
            density=box_density,
            joints=None if self.target_box_bolted else "default",
            duplicate_collision_geoms=True,
        )
        if self.target_box_bolted:
            pos = self.layout["target_box_pos"]
            self.target_box.get_obj().set("pos", f"{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}")

        # Normal-load disambiguating calibration block
        ref_density = _density_for_box(self.reference_block_mass_kg, REF_BLOCK_HALF_SIZE)
        self.reference_block = BoxObject(
            name="reference_block",
            size=list(REF_BLOCK_HALF_SIZE),
            rgba=list(REF_BLOCK_RGBA),
            friction=list(REF_BLOCK_FRICTION),
            density=ref_density,
            joints="default",
            duplicate_collision_geoms=True,
        )

        # Rigid tabletop divider barrier between target_box and target_zone
        self.barrier_wall = BoxObject(
            name="barrier_wall",
            size=list(BARRIER_HALF_SIZE),
            rgba=list(BARRIER_RGBA),
            friction=list(BARRIER_FRICTION),
            joints=None,
            duplicate_collision_geoms=True,
        )
        bpos = self.layout["barrier_wall_pos"]
        self.barrier_wall.get_obj().set("pos", f"{bpos[0]:.6f} {bpos[1]:.6f} {bpos[2]:.6f}")

        # Visual-only flat green target zone on table surface
        self.target_zone = BoxObject(
            name="target_zone",
            size=list(TARGET_ZONE_HALF_SIZE),
            rgba=list(TARGET_ZONE_RGBA),
            joints=None,
            obj_type="visual",
            duplicate_collision_geoms=False,
        )
        zpos = self.layout["target_zone_pos"]
        self.target_zone.get_obj().set("pos", f"{zpos[0]:.6f} {zpos[1]:.6f} {zpos[2]:.6f}")

        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=[self.target_box, self.reference_block, self.barrier_wall, self.target_zone],
        )

    def _setup_references(self) -> None:
        super()._setup_references()
        self.target_box_body_id = self.sim.model.body_name2id(self.target_box.root_body)
        self.ref_block_body_id = self.sim.model.body_name2id(self.reference_block.root_body)
        self.barrier_wall_body_id = self.sim.model.body_name2id(self.barrier_wall.root_body)
        self.target_zone_body_id = self.sim.model.body_name2id(self.target_zone.root_body)

    def _reset_internal(self) -> None:
        super()._reset_internal()
        self.layout = compute_scene1_layout(self.layout_seed, SCENE1_TABLE_OFFSET)

        if not self.target_box_bolted:
            box_pos = self.layout["target_box_pos"]
            self.sim.data.set_joint_qpos(
                self.target_box.joints[0],
                np.concatenate([box_pos, np.array([1.0, 0.0, 0.0, 0.0])]),
            )

        ref_pos = self.layout["reference_block_pos"]
        self.sim.data.set_joint_qpos(
            self.reference_block.joints[0],
            np.concatenate([ref_pos, np.array([1.0, 0.0, 0.0, 0.0])]),
        )
        self.sim.forward()

    def reward(self, action=None) -> float:
        return 1.0 if self._check_success() else 0.0

    def get_target_box_pos(self) -> np.ndarray:
        return np.array(self.sim.data.body_xpos[self.target_box_body_id], dtype=np.float64)

    def get_reference_block_pos(self) -> np.ndarray:
        return np.array(self.sim.data.body_xpos[self.ref_block_body_id], dtype=np.float64)

    def get_barrier_wall_pos(self) -> np.ndarray:
        return np.array(self.layout["barrier_wall_pos"], dtype=np.float64)

    def get_target_zone_pos(self) -> np.ndarray:
        return np.array(self.layout["target_zone_pos"], dtype=np.float64)

    def is_arm_holding_any_object(self, arm: str) -> bool:
        gripper = self.robots[0].gripper[arm]
        return bool(
            self._check_grasp(gripper=gripper, object_geoms=self.target_box)
            or self._check_grasp(gripper=gripper, object_geoms=self.reference_block)
        )

    def _check_success(self) -> bool:
        box_pos = self.get_target_box_pos()
        zone_pos = self.get_target_zone_pos()
        xy_dist = float(np.linalg.norm(box_pos[:2] - zone_pos[:2]))
        on_or_above_table = box_pos[2] >= (float(self.table_offset[2]) + 0.015)
        return bool(xy_dist <= SCENE1_SUCCESS_XY_TOL_M and on_or_above_table)

    def get_neutral_geometry_hints(self, deadzone_m: float = 0.025) -> dict[str, Any]:
        box_pos = self.get_target_box_pos()
        ref_pos = self.get_reference_block_pos()
        barrier_pos = self.get_barrier_wall_pos()
        zone_pos = self.get_target_zone_pos()
        init_box = self.layout["target_box_pos"]
        init_ref = self.layout["reference_block_pos"]
        # Suppress sub-deadzone elastic micro-displacement so matched failed lifts
        # cannot leak millimeter-scale deflection through geometry hints.
        if float(np.linalg.norm(box_pos - init_box)) < deadzone_m:
            box_pos = init_box
        if float(np.linalg.norm(ref_pos - init_ref)) < deadzone_m:
            ref_pos = init_ref
        return {
            "table_surface_z_m": round(float(self.table_offset[2]), 3),
            "scene_objects": {
                "target_box": {
                    "center_xyz_m": [round(float(x), 3) for x in box_pos],
                    "size_xyz_m": [round(2.0 * s, 3) for s in TARGET_BOX_HALF_SIZE],
                },
                "reference_block": {
                    "center_xyz_m": [round(float(x), 3) for x in ref_pos],
                    "size_xyz_m": [round(2.0 * s, 3) for s in REF_BLOCK_HALF_SIZE],
                },
                "barrier_wall": {
                    "center_xyz_m": [round(float(x), 3) for x in barrier_pos],
                    "size_xyz_m": [round(2.0 * s, 3) for s in BARRIER_HALF_SIZE],
                },
                "target_zone": {
                    "center_xyz_m": [round(float(x), 3) for x in zone_pos],
                    "size_xyz_m": [round(2.0 * s, 3) for s in TARGET_ZONE_HALF_SIZE],
                },
            },
        }
