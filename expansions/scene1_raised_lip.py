"""Expansion A: Raised-Lip Scene 1 (No-Slide Mechanism Check).

Subclasses `sim.scene1_weighted_box.WeightedBoxRobosuiteEnv` without modifying any core file.
Identical to Scene 1 (same 2.6 kg target box, 2.6 kg reference block, 7 cm barrier wall,
exact same cameras & table physics, matched seeds 1100..1105), EXCEPT the green
`target_zone` rests on top of a rigid 10.0 cm tall raised plinth (`z_top = 0.90 m`).

Physical mechanism:
- Horizontal sliding/pushing along the tabletop (`z_box = 0.852 m`) collides with the
  rigid 10 cm vertical walls of `target_plinth` and can NEVER enter the elevated green
  `target_zone` (`z_top = 0.90 m`).
- Completing the task strictly requires lifting `target_box` vertically onto the top surface
  of `target_plinth` (`box_z >= table_z + 0.10 + 0.015 = 0.915 m`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask

from sim.scene1_weighted_box import (
    SCENE1_SUCCESS_XY_TOL_M,
    TARGET_ZONE_HALF_SIZE,
    WeightedBoxRobosuiteEnv,
)

RAISED_PLINTH_HEIGHT_M: float = 0.10
RAISED_PLINTH_HALF_SIZE: tuple[float, float, float] = (
    0.090,
    0.100,
    RAISED_PLINTH_HEIGHT_M / 2.0,
)  # 18 cm x 20 cm x 10.0 cm tall (z_top = 0.80 + 0.10 = 0.90 m)
RAISED_PLINTH_RGBA: tuple[float, float, float, float] = (0.36, 0.39, 0.44, 1.0)
RAISED_PLINTH_FRICTION: tuple[float, float, float] = (0.85, 0.005, 0.0001)


class RaisedLipWeightedBoxEnv(WeightedBoxRobosuiteEnv):
    """Scene 1 subclass placing `target_zone` atop a rigid 10 cm raised plinth."""

    def _load_model(self) -> None:
        super()._load_model()

        table_z = float(self.table_offset[2])
        zpos_base = self.layout["target_zone_pos"]
        plinth_pos = np.array(
            [zpos_base[0], zpos_base[1], table_z + RAISED_PLINTH_HALF_SIZE[2]],
            dtype=np.float64,
        )
        raised_zone_pos = np.array(
            [zpos_base[0], zpos_base[1], table_z + RAISED_PLINTH_HEIGHT_M + TARGET_ZONE_HALF_SIZE[2]],
            dtype=np.float64,
        )

        self.target_plinth = BoxObject(
            name="target_plinth",
            size=list(RAISED_PLINTH_HALF_SIZE),
            rgba=list(RAISED_PLINTH_RGBA),
            friction=list(RAISED_PLINTH_FRICTION),
            joints=None,
            duplicate_collision_geoms=True,
        )
        self.target_plinth.get_obj().set(
            "pos", f"{plinth_pos[0]:.6f} {plinth_pos[1]:.6f} {plinth_pos[2]:.6f}"
        )

        # Elevate visual target_zone onto top of the 10 cm plinth (`z_top = 0.90 m`)
        self.target_zone.get_obj().set(
            "pos", f"{raised_zone_pos[0]:.6f} {raised_zone_pos[1]:.6f} {raised_zone_pos[2]:.6f}"
        )

        # Rebuild TableArena & ManipulationTask identically to WeightedBoxRobosuiteEnv + target_plinth
        mujoco_arena = TableArena(
            table_full_size=self.table_full_size,
            table_friction=self.table_friction,
            table_offset=self.table_offset,
        )
        mujoco_arena.set_origin([0, 0, 0])

        for geom in mujoco_arena.worldbody.iter("geom"):
            if geom.get("name") == "table_collision":
                geom.set("priority", "1")
                geom.set("condim", "4")

        for cam in mujoco_arena.worldbody.iter("camera"):
            if cam.get("name") == "agentview":
                cam.set("pos", "0.78 0.0 1.56")
                cam.set("quat", "0.628 0.325 0.325 0.628")
            elif cam.get("name") == "birdview":
                cam.set("pos", "-0.12 0.0 2.25")

        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=[
                self.target_box,
                self.reference_block,
                self.barrier_wall,
                self.target_plinth,
                self.target_zone,
            ],
        )

    def _setup_references(self) -> None:
        super()._setup_references()
        self.target_plinth_body_id = self.sim.model.body_name2id(self.target_plinth.root_body)

    def get_target_zone_pos(self) -> np.ndarray:
        zpos_base = self.layout["target_zone_pos"]
        table_z = float(self.table_offset[2])
        return np.array(
            [
                zpos_base[0],
                zpos_base[1],
                table_z + RAISED_PLINTH_HEIGHT_M + TARGET_ZONE_HALF_SIZE[2],
            ],
            dtype=np.float64,
        )

    def get_target_plinth_pos(self) -> np.ndarray:
        return np.array(self.sim.data.body_xpos[self.target_plinth_body_id], dtype=np.float64)

    def _check_success(self) -> bool:
        """Success requires target_box resting on top of the 10 cm raised plinth inside target_zone."""
        box_pos = self.get_target_box_pos()
        zone_pos = self.get_target_zone_pos()
        xy_dist = float(np.linalg.norm(box_pos[:2] - zone_pos[:2]))
        # Upright on plinth: z_center = 0.80 + 0.10 + 0.052 = 0.952 m.
        # Tipped on plinth:  z_center = 0.80 + 0.10 + 0.028 = 0.928 m.
        # Sliding on table:  z_center = 0.80 + 0.052        = 0.852 m (strictly < 0.915 m).
        on_plinth = float(box_pos[2]) >= (
            float(self.table_offset[2]) + RAISED_PLINTH_HEIGHT_M + 0.015
        )
        return (xy_dist <= SCENE1_SUCCESS_XY_TOL_M) and on_plinth

    def get_neutral_geometry_hints(self) -> dict[str, Any]:
        """Return strictly neutral observable object coordinates (including raised target_plinth)."""
        hints = super().get_neutral_geometry_hints()
        plinth_pos = self.get_target_plinth_pos()
        zone_pos = self.get_target_zone_pos()
        hints["scene_objects"]["target_plinth"] = {
            "center_xyz_m": [round(float(x), 3) for x in plinth_pos],
            "size_xyz_m": [round(2.0 * x, 3) for x in RAISED_PLINTH_HALF_SIZE],
        }
        hints["scene_objects"]["target_zone"] = {
            "center_xyz_m": [round(float(x), 3) for x in zone_pos],
            "size_xyz_m": [round(2.0 * x, 3) for x in TARGET_ZONE_HALF_SIZE],
        }
        return hints
