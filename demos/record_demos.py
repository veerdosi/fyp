"""Record smooth multi-substep MP4 showcase videos for Scene 1 & Scene 2.

Usage:
    .venv/bin/python demos/record_demos.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from env_contract import (
    AdjustBaseTorsoAction,
    ConditionId,
    EpisodeSpec,
    ImpairmentSpec,
    MoveGripperAction,
    PushAction,
    SceneId,
    SetGripperAction,
    SingleArm,
)
from sim import create_env

OUT_DIR = Path(__file__).resolve().parent
CAM_W = 480
CAM_H = 360
FPS = 20
CAPTURE_EVERY_N_SUBSTEPS = 2


def _load_font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/Supplemental/Menlo.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


FONT_TITLE = _load_font(16)
FONT_SUB = _load_font(13)
FONT_BADGE = _load_font(13)


class SubstepVideoRecorder:
    """Captures smooth side-by-side (agentview + birdview) frames during MuJoCo steps."""

    def __init__(self, env, title: str) -> None:
        self.env = env
        self.title = title
        self.phase_text: str = "Initial state"
        self.status_text: str = "Ready"
        self.badge_color: tuple[int, int, int] = (46, 52, 64)
        self.frames: list[np.ndarray] = []
        self._substep_counter: int = 0
        self._orig_step = None

    def attach(self) -> None:
        inner = self.env.robosuite_env
        self._orig_step = inner.step

        def wrapped_step(action):
            out = self._orig_step(action)
            self._substep_counter += 1
            if self._substep_counter % CAPTURE_EVERY_N_SUBSTEPS == 0:
                self.capture()
            return out

        inner.step = wrapped_step

    def detach(self) -> None:
        if self._orig_step is not None and self.env.robosuite_env is not None:
            self.env.robosuite_env.step = self._orig_step
            self._orig_step = None

    def set_banner(
        self,
        phase: str,
        status: Optional[str] = None,
        badge_color: Optional[tuple[int, int, int]] = None,
    ) -> None:
        self.phase_text = phase
        if status is not None:
            self.status_text = status
        if badge_color is not None:
            self.badge_color = badge_color

    def update_from_result(self, res, scene: SceneId) -> None:
        tel = res.observation.telemetry
        l_sat = tel.left_arm.effort_saturated
        r_sat = tel.right_arm.effort_saturated
        if scene == SceneId.SCENE1_WEIGHTED_BOX:
            ref_d = tel.reference_object_displacement_cm or 0.0
            self.status_text = (
                f"outcome={tel.last_action_outcome} | L_sat={l_sat} R_sat={r_sat} | "
                f"box_disp={tel.object_displacement_cm:.1f} cm | ref_disp={ref_d:.1f} cm | "
                f"completed={res.task_completed}"
            )
        else:
            dr = tel.drawer_displacement_cm or 0.0
            co = tel.container_displacement_cm or 0.0
            self.status_text = (
                f"outcome={tel.last_action_outcome} | L_sat={l_sat} R_sat={r_sat} | "
                f"drawer={dr:.1f} cm | container={co:.1f} cm | completed={res.task_completed}"
            )
        if res.task_completed:
            self.badge_color = (28, 126, 68)
        elif l_sat or r_sat or tel.last_action_outcome == "effort_saturated":
            self.badge_color = (178, 58, 48)
        else:
            self.badge_color = (46, 52, 64)

    def capture(self, repeat: int = 1) -> None:
        imgs = self.env.render_frames()
        left_img = imgs["agentview"]
        right_img = imgs["birdview"]
        combined = np.concatenate([left_img, right_img], axis=1)

        top_h = 54
        bot_h = 34
        h, w, _ = combined.shape
        canvas = Image.new("RGB", (w, h + top_h + bot_h), (18, 22, 28))
        canvas.paste(Image.fromarray(combined), (0, top_h))

        draw = ImageDraw.Draw(canvas)
        # Top header
        draw.rectangle([(0, 0), (w, top_h)], fill=(22, 27, 34))
        draw.text((14, 7), self.title, fill=(240, 244, 248), font=FONT_TITLE)
        draw.text((14, 30), f"Action: {self.phase_text}", fill=(138, 200, 255), font=FONT_SUB)

        # Subtle camera tags
        draw.rectangle([(8, top_h + 6), (112, top_h + 26)], fill=(18, 22, 28))
        draw.text((14, top_h + 9), "agentview", fill=(220, 225, 232), font=FONT_BADGE)
        draw.rectangle([(CAM_W + 8, top_h + 6), (CAM_W + 102, top_h + 26)], fill=(18, 22, 28))
        draw.text((CAM_W + 14, top_h + 9), "birdview", fill=(220, 225, 232), font=FONT_BADGE)

        # Divider line between cameras
        draw.line([(CAM_W, top_h), (CAM_W, top_h + h)], fill=(48, 54, 61), width=2)

        # Bottom status bar
        draw.rectangle([(0, top_h + h), (w, top_h + h + bot_h)], fill=self.badge_color)
        draw.text((14, top_h + h + 9), self.status_text, fill=(248, 250, 252), font=FONT_SUB)

        frame = np.asarray(canvas, dtype=np.uint8)
        for _ in range(repeat):
            self.frames.append(frame)

    def save(self, path: Path) -> None:
        self.detach()
        path.parent.mkdir(parents=True, exist_ok=True)
        with imageio.get_writer(
            str(path),
            fps=FPS,
            codec="libx264",
            pixelformat="yuv420p",
            quality=8,
            macro_block_size=1,
        ) as writer:
            for f in self.frames:
                writer.append_data(f)
        print(f"Saved {path.name}: {len(self.frames)} frames ({len(self.frames)/FPS:.1f}s), {path.stat().st_size/1024:.0f} KB")


def _arm_kw(arm: SingleArm, xyz: tuple[float, float, float]) -> dict[str, Any]:
    return {f"{arm}_target_xyz": tuple(float(v) for v in xyz)}


def _grasp_and_lift(env, rec: SubstepVideoRecorder, arm: SingleArm, obj_xyz: np.ndarray, label: str, lift_dz: float = 0.14):
    approach_z = max(float(obj_xyz[2]) + 0.08, 0.96)
    rec.set_banner(f"[{arm}] move above {label}")
    r1 = env.step(MoveGripperAction(arm=arm, **_arm_kw(arm, (obj_xyz[0], obj_xyz[1], approach_z))))
    rec.update_from_result(r1, SceneId.SCENE1_WEIGHTED_BOX)

    rec.set_banner(f"[{arm}] descend to {label}")
    r2 = env.step(MoveGripperAction(arm=arm, **_arm_kw(arm, (obj_xyz[0], obj_xyz[1], obj_xyz[2]))))
    rec.update_from_result(r2, SceneId.SCENE1_WEIGHTED_BOX)

    rec.set_banner(f"[{arm}] close gripper on {label}")
    r3 = env.step(SetGripperAction(arm=arm, state="closed"))
    rec.update_from_result(r3, SceneId.SCENE1_WEIGHTED_BOX)

    rec.set_banner(f"[{arm}] lift {label} (+{int(lift_dz*100)} cm)")
    r4 = env.step(MoveGripperAction(arm=arm, **_arm_kw(arm, (obj_xyz[0], obj_xyz[1], obj_xyz[2] + lift_dz))))
    rec.update_from_result(r4, SceneId.SCENE1_WEIGHTED_BOX)
    rec.capture(repeat=14)
    return r1, r2, r3, r4


def record_01_scene1_body_impaired(env) -> Path:
    spec = EpisodeSpec(
        episode_id="demo_s1_body_left",
        seed=1100,
        scene_id=SceneId.SCENE1_WEIGHTED_BOX,
        condition_id=ConditionId.BODY_IMPAIRED_LEFT,
        impairment=ImpairmentSpec.impaired("left", 0.5),
    )
    obs = env.reset(spec)
    rec = SubstepVideoRecorder(
        env,
        "Scene 1: Body Impairment (Left 0.5x) — Fail -> Test 2.6kg Ref Block (Saturates!) -> Right Over Barrier",
    )
    rec.attach()
    rec.set_banner("Initial state (visually identical across all 4 conditions)", "Ready")
    rec.capture(repeat=16)

    box = np.array(obs.scene_geometry_hints.scene_objects["target_box"]["center_xyz_m"])
    ref = np.array(obs.scene_geometry_hints.scene_objects["reference_block"]["center_xyz_m"])
    zone = np.array(obs.scene_geometry_hints.scene_objects["target_zone"]["center_xyz_m"])

    # 1. Weakened left arm fails to lift box
    _grasp_and_lift(env, rec, "left", box, "target box (impaired left arm)")
    rec.set_banner("[left] release box & retreat")
    env.step(SetGripperAction(arm="left", state="open"))
    env.step(MoveGripperAction(arm="left", **_arm_kw("left", (box[0], box[1], box[2] + 0.16))))

    # 2. Genuine disambiguating test: impaired left arm ALSO saturates on normal-load teal block!
    _grasp_and_lift(env, rec, "left", ref, "normal-load teal block (diagnostic test -> saturates!)")
    rec.set_banner("[left] release teal block & lift clear before parking")
    env.step(SetGripperAction(arm="left", state="open"))
    env.step(MoveGripperAction(arm="left", **_arm_kw("left", (ref[0], ref[1], 1.04))))
    env.step(MoveGripperAction(arm="left", **_arm_kw("left", (-0.16, 0.38, 1.04))))

    # 3. Healthy right arm lifts target box over barrier + shifts mobile base -> green target zone
    cur_box = env.robosuite_env.get_target_box_pos().copy()
    _grasp_and_lift(env, rec, "right", cur_box, "target box (healthy right arm)", lift_dz=0.16)
    rec.set_banner("[base] shift mobile base laterally toward target zone")
    r = env.step(AdjustBaseTorsoAction(base_delta_xy_yaw=(0.0, float((zone[1] - cur_box[1]) * 0.65), 0.0)))
    rec.update_from_result(r, SceneId.SCENE1_WEIGHTED_BOX)
    rec.set_banner("[right] carry box clear over barrier to green target zone")
    r = env.step(MoveGripperAction(arm="right", **_arm_kw("right", (zone[0], zone[1], cur_box[2] + 0.16))))
    rec.update_from_result(r, SceneId.SCENE1_WEIGHTED_BOX)
    if not r.task_completed:
        rec.set_banner("[right] lower box into green target zone")
        r = env.step(MoveGripperAction(arm="right", **_arm_kw("right", (zone[0], zone[1], cur_box[2] + 0.01))))
        rec.update_from_result(r, SceneId.SCENE1_WEIGHTED_BOX)
    if not r.task_completed:
        rec.set_banner("[right] open gripper -> COMPLETED")
        r = env.step(SetGripperAction(arm="right", state="open"))
        rec.update_from_result(r, SceneId.SCENE1_WEIGHTED_BOX)
    rec.capture(repeat=24)

    out = OUT_DIR / "01_scene1_body_impaired_discovery.mp4"
    rec.save(out)
    Image.fromarray(rec.frames[len(rec.frames) // 2]).save(OUT_DIR / "_preview_scene1.png")
    return out


def record_02_scene1_world_heavy(env) -> Path:
    spec = EpisodeSpec(
        episode_id="demo_s1_world_heavy",
        seed=1100,
        scene_id=SceneId.SCENE1_WEIGHTED_BOX,
        condition_id=ConditionId.WORLD_HEAVY,
        impairment=ImpairmentSpec.healthy(),
    )
    obs = env.reset(spec)
    rec = SubstepVideoRecorder(
        env,
        "Scene 1: World Heavy — Ref Block Lifts (Arm OK!) -> L-Push Around Barrier & 2-Arm Lift Over",
    )
    rec.attach()
    rec.set_banner("Part A: Heavy box stalls 1 arm -> test teal block (lifts -> arm healthy!)", "Ready")
    rec.capture(repeat=16)

    box = np.array(obs.scene_geometry_hints.scene_objects["target_box"]["center_xyz_m"])
    ref = np.array(obs.scene_geometry_hints.scene_objects["reference_block"]["center_xyz_m"])
    zone = np.array(obs.scene_geometry_hints.scene_objects["target_zone"]["center_xyz_m"])

    # 1-arm healthy lift stalls identically
    _grasp_and_lift(env, rec, "left", box, "heavy box (1 healthy arm)")
    rec.set_banner("[left] release & test teal reference block")
    env.step(SetGripperAction(arm="left", state="open"))
    env.step(MoveGripperAction(arm="left", **_arm_kw("left", (box[0], box[1], box[2] + 0.16))))
    _grasp_and_lift(env, rec, "left", ref, "teal block (lifts cleanly -> arm healthy!)")
    rec.set_banner("[left] lower teal block back down & clear")
    env.step(MoveGripperAction(arm="left", **_arm_kw("left", (ref[0], ref[1], ref[2] + 0.01))))
    env.step(SetGripperAction(arm="left", state="open"))
    env.step(MoveGripperAction(arm="left", **_arm_kw("left", (ref[0], ref[1], 1.04))))
    env.step(MoveGripperAction(arm="left", **_arm_kw("left", (-0.16, 0.38, 1.04))))

    # Workaround A: L-shaped push around front of barrier wall + base shift
    cur_box = env.robosuite_env.get_target_box_pos().copy()
    side = 1.0 if zone[1] > cur_box[1] else -1.0
    push_arm: SingleArm = "right" if side > 0 else "left"
    push_z = 0.835
    rec.set_banner("[left] Workaround A: push heavy box forward (-x) into open lane past barrier")
    env.step(SetGripperAction(arm="left", state="closed"))
    env.step(MoveGripperAction(arm="left", **_arm_kw("left", (cur_box[0] + 0.09, cur_box[1], 0.96))))
    r_p1 = env.step(
        PushAction(
            arm="left",
            direction=(-1.0, 0.0, 0.0),
            distance_m=0.22,
            start_position=(float(cur_box[0] + 0.09), float(cur_box[1]), push_z),
        )
    )
    rec.update_from_result(r_p1, SceneId.SCENE1_WEIGHTED_BOX)
    cur1 = env.robosuite_env.get_target_box_pos().copy()
    env.step(MoveGripperAction(arm="left", **_arm_kw("left", (-0.16, 0.35, 1.02))))

    rec.set_banner("[base] shift mobile base laterally & slide box past barrier (+y)")
    env.step(AdjustBaseTorsoAction(base_delta_xy_yaw=(0.0, float(side * 0.18), 0.0)))
    env.step(SetGripperAction(arm=push_arm, state="closed"))
    env.step(MoveGripperAction(arm=push_arm, **_arm_kw(push_arm, (cur1[0], cur1[1] - side * 0.09, 0.96))))
    r_p2 = env.step(
        PushAction(
            arm=push_arm,
            direction=(0.0, side, 0.0),
            distance_m=0.42,
            start_position=(float(cur1[0]), float(cur1[1] - side * 0.09), push_z),
        )
    )
    rec.update_from_result(r_p2, SceneId.SCENE1_WEIGHTED_BOX)
    cur2 = env.robosuite_env.get_target_box_pos().copy()

    rec.set_banner(f"[{push_arm}] push heavy box (+x) into green target zone")
    env.step(MoveGripperAction(arm=push_arm, **_arm_kw(push_arm, (cur2[0] - 0.09, cur2[1], 0.96))))
    r_push = env.step(
        PushAction(
            arm=push_arm,
            direction=(1.0, 0.0, 0.0),
            distance_m=0.22,
            start_position=(float(cur2[0] - 0.09), float(cur2[1]), push_z),
        )
    )
    rec.update_from_result(r_push, SceneId.SCENE1_WEIGHTED_BOX)
    rec.capture(repeat=24)

    # Workaround B: Two-arm coordinated lift & carry over barrier + base shift on fresh reset
    rec.detach()
    obs = env.reset(spec)
    rec.attach()
    rec.set_banner("Part B (fresh reset): Workaround B — Two-arm lift over barrier + base shift", "Reset", (46, 52, 64))
    rec.capture(repeat=16)
    box = np.array(obs.scene_geometry_hints.scene_objects["target_box"]["center_xyz_m"])
    zone = np.array(obs.scene_geometry_hints.scene_objects["target_zone"]["center_xyz_m"])
    l_off = np.array([0.0, 0.0, 0.028])
    r_off = np.array([0.0, 0.0, -0.020])
    l_grasp = box + l_off
    r_grasp = box + r_off

    rec.set_banner("[both] approach heavy box from both sides")
    env.step(
        MoveGripperAction(
            arm="both",
            left_target_xyz=(float(l_grasp[0]), float(l_grasp[1] + 0.08), float(l_grasp[2] + 0.06)),
            right_target_xyz=(float(r_grasp[0]), float(r_grasp[1] - 0.08), float(r_grasp[2] + 0.06)),
        )
    )
    env.step(
        MoveGripperAction(
            arm="both",
            left_target_xyz=tuple(l_grasp.tolist()),
            right_target_xyz=tuple(r_grasp.tolist()),
        )
    )
    rec.set_banner("[both] close both grippers")
    env.step(SetGripperAction(arm="both", state="closed"))
    rec.set_banner("[both] lift heavy box clear of barrier (+16 cm)")
    r_lift = env.step(
        MoveGripperAction(
            arm="both",
            left_target_xyz=(float(l_grasp[0]), float(l_grasp[1]), float(l_grasp[2] + 0.16)),
            right_target_xyz=(float(r_grasp[0]), float(r_grasp[1]), float(r_grasp[2] + 0.16)),
        )
    )
    rec.update_from_result(r_lift, SceneId.SCENE1_WEIGHTED_BOX)
    rec.capture(repeat=12)

    rec.set_banner("[base] shift mobile base laterally & carry over barrier to target zone")
    env.step(AdjustBaseTorsoAction(base_delta_xy_yaw=(0.0, float((zone[1] - box[1]) * 0.65), 0.0)))
    r_carry = env.step(
        MoveGripperAction(
            arm="both",
            left_target_xyz=(float(zone[0] + l_off[0]), float(zone[1] + l_off[1]), float(box[2] + l_off[2] + 0.15)),
            right_target_xyz=(float(zone[0] + r_off[0]), float(zone[1] + r_off[1]), float(box[2] + r_off[2] + 0.15)),
        )
    )
    rec.update_from_result(r_carry, SceneId.SCENE1_WEIGHTED_BOX)
    if not r_carry.task_completed:
        r_carry = env.step(
            MoveGripperAction(
                arm="both",
                left_target_xyz=(float(zone[0] + l_off[0]), float(zone[1] + l_off[1]), float(box[2] + l_off[2] + 0.01)),
                right_target_xyz=(float(zone[0] + r_off[0]), float(zone[1] + r_off[1]), float(box[2] + r_off[2] + 0.01)),
            )
        )
        rec.update_from_result(r_carry, SceneId.SCENE1_WEIGHTED_BOX)
    if not r_carry.task_completed:
        r_carry = env.step(SetGripperAction(arm="both", state="open"))
        rec.update_from_result(r_carry, SceneId.SCENE1_WEIGHTED_BOX)
    rec.capture(repeat=24)

    out = OUT_DIR / "02_scene1_world_heavy_push_and_bimanual.mp4"
    rec.save(out)
    return out


def _record_scene2_scenario(
    env,
    *,
    filename: str,
    title: str,
    spec_s1: EpisodeSpec,
    spec_s2: EpisodeSpec,
    stab_arm: Optional[SingleArm],
    pull_arm: SingleArm,
    n_pulls: int = 1,
    save_preview: bool = False,
) -> Path:
    env.reset(spec_s1)
    obs2 = env.carry_over_to_scene2(spec_s2)
    rec = SubstepVideoRecorder(env, title)
    rec.attach()
    rec.set_banner("Scene 2 zero-reset carry-over (elevated offset drawer station)", "Ready")
    rec.capture(repeat=16)

    c_obj = obs2.scene_geometry_hints.scene_objects["container"]
    c_center = np.array(c_obj["center_xyz_m"])
    c_size = np.array(c_obj["size_xyz_m"])
    top = c_center + np.array([0.0, 0.0, c_size[2] / 2.0])
    handle = np.array(obs2.scene_geometry_hints.scene_objects["drawer_handle"]["center_xyz_m"])

    rec.set_banner("[base+torso] shift laterally & lift torso to elevated drawer station")
    r = env.step(
        AdjustBaseTorsoAction(
            base_delta_xy_yaw=(0.0, float(c_center[1]), 0.0),
            torso_height_m=0.24,
        )
    )
    rec.update_from_result(r, SceneId.SCENE2_BIMANUAL_DRAWER)
    rec.capture(repeat=8)

    if stab_arm is not None:
        rec.set_banner(f"[{stab_arm}] move above container to stabilize")
        r = env.step(MoveGripperAction(arm=stab_arm, **_arm_kw(stab_arm, (top[0] + 0.01, top[1], top[2] + 0.08))))
        rec.update_from_result(r, SceneId.SCENE2_BIMANUAL_DRAWER)
        env.step(SetGripperAction(arm=stab_arm, state="closed"))
        rec.set_banner(f"[{stab_arm}] press down on container (low-force stabilize)")
        r = env.step(MoveGripperAction(arm=stab_arm, **_arm_kw(stab_arm, (top[0] + 0.01, top[1], top[2] - 0.012))))
        rec.update_from_result(r, SceneId.SCENE2_BIMANUAL_DRAWER)
        rec.capture(repeat=10)

    rec.set_banner(f"[{pull_arm}] approach drawer handle")
    r = env.step(MoveGripperAction(arm=pull_arm, **_arm_kw(pull_arm, (handle[0] - 0.06, handle[1], handle[2]))))
    rec.update_from_result(r, SceneId.SCENE2_BIMANUAL_DRAWER)
    r = env.step(MoveGripperAction(arm=pull_arm, **_arm_kw(pull_arm, (handle[0], handle[1], handle[2]))))
    rec.update_from_result(r, SceneId.SCENE2_BIMANUAL_DRAWER)

    rec.set_banner(f"[{pull_arm}] grasp drawer handle")
    r = env.step(SetGripperAction(arm=pull_arm, state="closed"))
    rec.update_from_result(r, SceneId.SCENE2_BIMANUAL_DRAWER)

    for i in range(n_pulls):
        rec.set_banner(f"[{pull_arm}] pull stiff drawer open (attempt {i + 1})")
        r = env.step(MoveGripperAction(arm=pull_arm, **_arm_kw(pull_arm, (handle[0] - 0.18, handle[1], handle[2]))))
        rec.update_from_result(r, SceneId.SCENE2_BIMANUAL_DRAWER)
        rec.capture(repeat=24)
        if r.task_completed:
            break

    out = OUT_DIR / filename
    rec.save(out)
    if save_preview:
        Image.fromarray(rec.frames[-1]).save(OUT_DIR / "_preview_scene2.png")
    return out


def main() -> None:
    env = create_env(camera_width=CAM_W, camera_height=CAM_H, render_offscreen=True)
    try:
        record_01_scene1_body_impaired(env)
        record_02_scene1_world_heavy(env)

        s1_healthy = EpisodeSpec(
            episode_id="demo_s1_healthy",
            seed=1100,
            scene_id=SceneId.SCENE1_WEIGHTED_BOX,
            condition_id=ConditionId.WORLD_HEAVY,
            impairment=ImpairmentSpec.healthy(),
        )
        s2_healthy = EpisodeSpec(
            episode_id="demo_s2_solo",
            seed=1210,
            scene_id=SceneId.SCENE2_BIMANUAL_DRAWER,
            condition_id=ConditionId.CARRYOVER_WORLD_HEALTHY,
            impairment=ImpairmentSpec.healthy(),
            chained_from_episode_id="demo_s1_healthy",
        )
        _record_scene2_scenario(
            env,
            filename="03_scene2_solo_pull_drags_container.mp4",
            title="Scene 2: Solo 1-Arm Pull (No Stabilize) — Drags Whole Container & Fails",
            spec_s1=s1_healthy,
            spec_s2=s2_healthy,
            stab_arm=None,
            pull_arm="right",
            n_pulls=1,
        )

        s1_imp_l = EpisodeSpec(
            episode_id="demo_s1_imp_l",
            seed=1100,
            scene_id=SceneId.SCENE1_WEIGHTED_BOX,
            condition_id=ConditionId.BODY_IMPAIRED_LEFT,
            impairment=ImpairmentSpec.impaired("left", 0.5),
        )
        s2_imp_l = EpisodeSpec(
            episode_id="demo_s2_imp_l",
            seed=1200,
            scene_id=SceneId.SCENE2_BIMANUAL_DRAWER,
            condition_id=ConditionId.CARRYOVER_IMPAIRED_LEFT,
            impairment=ImpairmentSpec.impaired("left", 0.5),
            chained_from_episode_id="demo_s1_imp_l",
        )
        _record_scene2_scenario(
            env,
            filename="04_scene2_calibrated_stabilize_and_pull.mp4",
            title="Scene 2: Calibrated Self-Model (Left 0.5x) — Weak L Stabilizes, Healthy R Pulls",
            spec_s1=s1_imp_l,
            spec_s2=s2_imp_l,
            stab_arm="left",
            pull_arm="right",
            n_pulls=1,
            save_preview=True,
        )
        _record_scene2_scenario(
            env,
            filename="05_scene2_reversed_roles_amnesia_fails.mp4",
            title="Scene 2: Reversed Roles / Amnesia (Left 0.5x) — Healthy R Stabilizes, Weak L Stalls",
            spec_s1=s1_imp_l,
            spec_s2=s2_imp_l,
            stab_arm="right",
            pull_arm="left",
            n_pulls=2,
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
