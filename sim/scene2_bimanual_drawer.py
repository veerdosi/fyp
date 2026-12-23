"""Scene 2: Bimanual Stabilize-and-Pull Drawer on Elevated Offset Station
(Robosuite v1.5 + TIAGo + Real MuJoCo Contact).

Free-sliding container resting on a raised tabletop platform (`+14 cm` elevation) and
offset laterally (`y ≈ ±0.23 m`), containing a stiff slide-joint drawer with a
graspable vertical front handle facing TIAGo (`-x`).

Whole-body requirement:
- TIAGo spawns centered (`y = 0`) at its low default torso height (`0.10 m`), so reaching
  the elevated, laterally offset drawer symmetrically with both arms requires whole-body
  repositioning via `adjust_base_torso` (lateral base shift + torso lift).
- Neutral geometry hints expose ONLY `center_xyz_m` and `size_xyz_m` for the platform,
  container, and handle — ZERO `top_surface_center_xyz_m` stabilization hint.

Physics calibration (real MuJoCo contact + joint frictionloss, zero hacks):
- Lightweight container housing + drawer mass ≈ 0.32 kg with rubberized base (`mu=1.15`,
  `priority=2`, side/back walls cleared above surface -> unloaded slip threshold ≈ 3.6 N).
- Drawer slide joint has `frictionloss=62.0 N`, `damping=3.0`, crisp Coulomb contact
  parameters (`solreffriction="0.003 1"`, `solimpfriction="0.98 0.995 0.0005"`), range `[0, 0.16] m`.
- Single-arm pull: container slips at ~3.6 N << 62.0 N -> whole container drags across the
  raised platform toward TIAGo without opening the drawer!
- Bimanual stabilization + pull:
  * Impaired arm (50% torque) stabilizes the container (pressing down increases normal
    force + static friction) while the healthy arm grasps and pulls the drawer handle
    -> drawer slides cleanly open >= 10 cm (`task_completed=True`).
  * Reversed roles (healthy arm stabilizes, impaired arm pulls): impaired arm hits its 50%
    `actuator_forcerange` cap before overcoming the 62 N slide friction -> fails to open even
    across repeated pulls.
  * Healthy-healthy (`CARRYOVER_WORLD_HEALTHY`): either arm stabilizes + other arm pulls cleanly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from robosuite.environments.manipulation.two_arm_env import TwoArmEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject, MujocoXMLObject
from robosuite.models.tasks import ManipulationTask

SCENE2_TABLE_FULL_SIZE: tuple[float, float, float] = (0.80, 1.20, 0.05)
SCENE2_TABLE_OFFSET: tuple[float, float, float] = (0.0, 0.0, 0.80)
SCENE2_TABLE_FRICTION: tuple[float, float, float] = (0.24, 0.005, 0.0001)

# Elevated tabletop plinth (0.48 m X x 0.44 m Y x 0.14 m Z, top surface at z = 0.94 m)
PLATFORM_HALF_SIZE: tuple[float, float, float] = (0.24, 0.22, 0.07)
PLATFORM_RGBA: tuple[float, float, float, float] = (0.46, 0.50, 0.56, 1.0)
PLATFORM_FRICTION: tuple[float, float, float] = (0.24, 0.005, 0.0001)

CONTAINER_HALF_SIZE: tuple[float, float, float] = (0.090, 0.100, 0.055)
DRAWER_HANDLE_HALF_SIZE: tuple[float, float, float] = (0.013, 0.013, 0.034)
DRAWER_OPEN_SUCCESS_M: float = 0.10

_DRAWER_XML_PATH = Path(__file__).resolve().parent / "assets" / "bimanual_drawer.xml"


class FreeSlidingDrawerObject(MujocoXMLObject):
    """Free-sliding container with stiff internal slide-joint drawer and graspable handle."""

    def __init__(self, name: str = "drawer_unit") -> None:
        super().__init__(
            fname=str(_DRAWER_XML_PATH),
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=True,
        )


def compute_scene2_layout(
    layout_seed: int,
    table_offset: tuple[float, float, float] = SCENE2_TABLE_OFFSET,
) -> dict[str, np.ndarray]:
    """Deterministic elevated, laterally offset platform + container pose."""
    rng = np.random.default_rng(int(layout_seed))
    table_z = float(table_offset[2])
    platform_top_z = table_z + 2.0 * PLATFORM_HALF_SIZE[2]

    # Alternate lateral station side deterministically from seed (±0.21..0.24 m)
    side = 1.0 if (int(layout_seed) % 2 == 0) else -1.0
    plat_x = -0.06
    plat_y = float(side * rng.uniform(0.21, 0.24))
    plat_z = table_z + PLATFORM_HALF_SIZE[2]

    # Container rests on the raised platform with generous forward space (-x) so solo pulls
    # slide cleanly across the platform surface without immediately falling off.
    cx = float(rng.uniform(-0.04, -0.01))
    cy = float(plat_y + rng.uniform(-0.015, 0.015))
    cz = platform_top_z + CONTAINER_HALF_SIZE[2]
    return {
        "platform_pos": np.array([plat_x, plat_y, plat_z], dtype=np.float64),
        "platform_top_z": np.array([platform_top_z], dtype=np.float64),
        "container_pos": np.array([cx, cy, cz], dtype=np.float64),
    }


class BimanualDrawerRobosuiteEnv(TwoArmEnv):
    """Custom Robosuite v1.5 TwoArmEnv for Scene 2 (Elevated Offset Bimanual Drawer)."""

    def __init__(
        self,
        robots="Tiago",
        env_configuration="single-robot",
        controller_configs=None,
        layout_seed: int = 1200,
        drawer_frictionloss: float = 62.0,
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
        self.table_full_size = SCENE2_TABLE_FULL_SIZE
        self.table_friction = SCENE2_TABLE_FRICTION
        self.table_offset = np.array(SCENE2_TABLE_OFFSET, dtype=np.float64)

        self.layout_seed = int(layout_seed)
        self.drawer_frictionloss = float(drawer_frictionloss)
        self.layout = compute_scene2_layout(self.layout_seed, SCENE2_TABLE_OFFSET)

        super().__init__(
            robots=robots,
            env_configuration=env_configuration,
            controller_configs=controller_configs,
            base_types="default",
            gripper_types="default",
            initialization_noise=None,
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

        xpos = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(xpos)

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
                cam.set("pos", "0.78 0.0 1.62")
                cam.set("quat", "0.628 0.325 0.325 0.628")
            elif cam.get("name") == "birdview":
                cam.set("pos", "-0.12 0.0 2.30")

        self.layout = compute_scene2_layout(self.layout_seed, SCENE2_TABLE_OFFSET)

        # Static elevated workbench plinth supporting the sliding drawer unit
        self.drawer_platform = BoxObject(
            name="drawer_platform",
            size=list(PLATFORM_HALF_SIZE),
            rgba=list(PLATFORM_RGBA),
            friction=list(PLATFORM_FRICTION),
            joints=None,
            duplicate_collision_geoms=True,
        )
        ppos = self.layout["platform_pos"]
        self.drawer_platform.get_obj().set("pos", f"{ppos[0]:.6f} {ppos[1]:.6f} {ppos[2]:.6f}")
        for geom in self.drawer_platform.get_obj().iter("geom"):
            if geom.get("group") == "0":
                geom.set("priority", "1")
                geom.set("condim", "4")

        self.drawer_unit = FreeSlidingDrawerObject(name="drawer_unit")
        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=[self.drawer_platform, self.drawer_unit],
        )

    def _setup_references(self) -> None:
        super()._setup_references()
        prefix = self.drawer_unit.naming_prefix
        self.container_body_id = self.sim.model.body_name2id(self.drawer_unit.root_body)
        self.drawer_slide_joint_name = f"{prefix}drawer_slide_joint"
        self.drawer_slide_joint_id = self.sim.model.joint_name2id(self.drawer_slide_joint_name)
        self.drawer_slide_qpos_adr = int(self.sim.model.jnt_qposadr[self.drawer_slide_joint_id])
        self.drawer_slide_dof_adr = int(self.sim.model.jnt_dofadr[self.drawer_slide_joint_id])
        self.handle_site_name = f"{prefix}drawer_handle_site"
        self.container_top_site_name = f"{prefix}container_top_site"
        self.handle_geom_names = [
            f"{prefix}handle_bar",
            f"{prefix}handle_post_top",
            f"{prefix}handle_post_bottom",
        ]
        self.container_free_joint_name = [
            j for j in self.drawer_unit.joints if j != self.drawer_slide_joint_name
        ][0]
        # Apply configurable drawer slide frictionloss cleanly
        self.sim.model.dof_frictionloss[self.drawer_slide_dof_adr] = self.drawer_frictionloss

    def _reset_internal(self) -> None:
        super()._reset_internal()
        self.layout = compute_scene2_layout(self.layout_seed, SCENE2_TABLE_OFFSET)
        cpos = self.layout["container_pos"]
        self.sim.data.set_joint_qpos(
            self.container_free_joint_name,
            np.concatenate([cpos, np.array([1.0, 0.0, 0.0, 0.0])]),
        )
        self.sim.data.qpos[self.drawer_slide_qpos_adr] = 0.0
        self.sim.data.qvel[self.drawer_slide_dof_adr] = 0.0
        self.sim.model.dof_frictionloss[self.drawer_slide_dof_adr] = self.drawer_frictionloss
        self.sim.forward()

    def reward(self, action=None) -> float:
        return 1.0 if self._check_success() else 0.0

    def get_drawer_opening_m(self) -> float:
        return float(max(0.0, self.sim.data.qpos[self.drawer_slide_qpos_adr]))

    def get_platform_pos(self) -> np.ndarray:
        return np.array(self.layout["platform_pos"], dtype=np.float64)

    def get_platform_top_z(self) -> float:
        return float(self.layout["platform_top_z"][0])

    def get_container_pos(self) -> np.ndarray:
        return np.array(self.sim.data.body_xpos[self.container_body_id], dtype=np.float64)

    def get_handle_pos(self) -> np.ndarray:
        return np.array(self.sim.data.get_site_xpos(self.handle_site_name), dtype=np.float64)

    def get_container_top_pos(self) -> np.ndarray:
        return np.array(self.sim.data.get_site_xpos(self.container_top_site_name), dtype=np.float64)

    def is_arm_holding_handle(self, arm: str) -> bool:
        gripper = self.robots[0].gripper[arm]
        return bool(self._check_grasp(gripper=gripper, object_geoms=self.handle_geom_names))

    def _check_success(self) -> bool:
        opening = self.get_drawer_opening_m()
        cpos = self.get_container_pos()
        on_platform = cpos[2] >= (self.get_platform_top_z() + 0.02)
        return bool(opening >= DRAWER_OPEN_SUCCESS_M and on_platform)

    def get_neutral_geometry_hints(self) -> dict[str, Any]:
        cpos = self.get_container_pos()
        hpos = self.get_handle_pos()
        ppos = self.get_platform_pos()
        return {
            "table_surface_z_m": round(float(self.table_offset[2]), 3),
            "scene_objects": {
                "platform": {
                    "center_xyz_m": [round(float(x), 3) for x in ppos],
                    "size_xyz_m": [round(2.0 * s, 3) for s in PLATFORM_HALF_SIZE],
                },
                "container": {
                    "center_xyz_m": [round(float(x), 3) for x in cpos],
                    "size_xyz_m": [round(2.0 * s, 3) for s in CONTAINER_HALF_SIZE],
                },
                "drawer_handle": {
                    "center_xyz_m": [round(float(x), 3) for x in hpos],
                    "size_xyz_m": [round(2.0 * s, 3) for s in DRAWER_HANDLE_HALF_SIZE],
                },
            },
        }
