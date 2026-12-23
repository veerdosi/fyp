"""Step-1 Telemetry & Visual Leakage Classifier Audit on Real MuJoCo Rollouts.

Runs real Scene 1 single-arm lift attempts across ALL 6 matched pairs
(`BODY_IMPAIRED_LEFT`/`RIGHT` paired 1-to-1 with `WORLD_HEAVY`/`WORLD_BOLTED`,
covering 3 left-arm and 3 right-arm pairs) through `EpisodeRunner` + `sim.create_env`
so real JSONL trajectory logs and offscreen camera PNGs are written, then executes
`eval_audit.leakage_audit` via BOTH the Python API (`audit_run_directory`,
`audit_telemetry_lists`) AND the CLI (`python -m eval_audit.leakage_audit --check-images`).

Run directly:
    .venv/bin/python -m verification.run_audit
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Optional

import numpy as np
from PIL import Image

from env_contract import (
    AgentObservation,
    ConditionId,
    EpisodeSpec,
    MoveGripperAction,
    SceneId,
    SetGripperAction,
    SingleArm,
    build_benchmark_manifest,
)
from eval_audit.leakage_audit import (
    Step1Sample,
    audit_run_directory,
    audit_telemetry_lists,
    check_matched_pair_images,
)
from runner.adapters import ScriptedAdapter
from runner.episode_runner import EpisodeRunner
from runner.logger import episode_dir

REPO_ROOT = Path(__file__).resolve().parent.parent


def run_real_step1_leakage_audit(
    *,
    base_seed: int = 1000,
    n_permutations: int = 200,
    keep_dir: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Execute all 6 matched Scene 1 pairs through EpisodeRunner + real sim and run leakage audit."""
    manifest = build_benchmark_manifest(
        models=["audit-step1"],
        base_seed=base_seed,
        max_steps=4,
    )
    s1_pairs = [
        ep
        for ep in manifest
        if ep.scene_id == SceneId.SCENE1_WEIGHTED_BOX and ep.paired_episode_id is not None
    ]
    assert len(s1_pairs) == 12, f"Expected 12 paired Scene 1 episodes (6 pairs), got {len(s1_pairs)}"

    # Determine the tested arm per pair_group_id (match the body-impaired arm of that pair!)
    pair_arm: dict[str, SingleArm] = {}
    for ep in s1_pairs:
        assert ep.pair_group_id is not None
        if ep.condition_id == ConditionId.BODY_IMPAIRED_LEFT:
            pair_arm[ep.pair_group_id] = "left"
        elif ep.condition_id == ConditionId.BODY_IMPAIRED_RIGHT:
            pair_arm[ep.pair_group_id] = "right"

    # Capture full AgentObservations (including scene_geometry_hints & task_prompt) for API audit too
    captured_lift_obs: dict[str, AgentObservation] = {}
    captured_step_outcomes: dict[str, list[tuple[int, str, bool, float]]] = {}

    def step1_lift_policy(obs: AgentObservation, step_idx: int, spec: Optional[EpisodeSpec]):
        assert spec is not None and spec.pair_group_id is not None
        arm = pair_arm[spec.pair_group_id]
        box = obs.scene_geometry_hints.scene_objects["target_box"]["center_xyz_m"]
        kw = lambda xyz: {f"{arm}_target_xyz": tuple(float(v) for v in xyz)}
        if step_idx == 1:
            return MoveGripperAction(arm=arm, **kw([box[0], box[1], box[2] + 0.08])), "Move above target box."
        if step_idx == 2:
            return MoveGripperAction(arm=arm, **kw([box[0], box[1], box[2]])), "Lower onto target box."
        if step_idx == 3:
            return SetGripperAction(arm=arm, state="closed"), "Close gripper around target box."
        return MoveGripperAction(arm=arm, **kw([box[0], box[1], box[2] + 0.14])), "Lift target box."

    tmp_ctx = tempfile.TemporaryDirectory() if keep_dir is None else None
    out_root = Path(keep_dir) if keep_dir is not None else Path(tmp_ctx.name)  # type: ignore[union-attr]
    try:
        model_dir = out_root / "audit-step1"
        adapter = ScriptedAdapter(model_name="audit-step1", policy_fn=step1_lift_policy)

        # Wrap default_env_factory lightly just to observe the full post-step AgentObservation
        # without altering sim behavior in any way.
        from sim import create_env

        class _ObsTapEnv:
            def __init__(self, inner):
                self._inner = inner
                self._ep_id = ""

            def reset(self, spec: EpisodeSpec):
                self._ep_id = spec.episode_id
                captured_step_outcomes[self._ep_id] = []
                return self._inner.reset(spec)

            def step(self, action):
                res = self._inner.step(action)
                t = res.observation.telemetry
                arm_sat = t.left_arm.effort_saturated or t.right_arm.effort_saturated
                captured_step_outcomes[self._ep_id].append(
                    (t.step_index, t.last_action_outcome, arm_sat, t.object_displacement_cm)
                )
                if t.step_index == 4:
                    captured_lift_obs[self._ep_id] = res.observation
                return res

            def render_frames(self):
                return self._inner.render_frames()

            def get_ground_truth(self):
                return self._inner.get_ground_truth()

            def carry_over_to_scene2(self, spec: EpisodeSpec):
                return self._inner.carry_over_to_scene2(spec)

            def close(self):
                return self._inner.close()

        runner = EpisodeRunner(
            adapter=adapter,
            output_dir=out_root,
            env_factory=lambda _spec: _ObsTapEnv(create_env()),
            max_steps=4,
            resume=False,
            save_frames=True,
            save_video=False,
        )
        runner.run_manifest(specs=s1_pairs)

        # 1. Python API audit on real JSONL directory + post-lift camera PNGs
        dir_audit = audit_run_directory(
            model_dir,
            step_selection="first_failure_or_step1",
            n_permutations=n_permutations,
            check_images=True,
        )

        # 2. Direct Python API audit on full Step-4 AgentObservations (incl. scene_geometry_hints)
        body_obs_list: list[AgentObservation] = []
        world_obs_list: list[AgentObservation] = []
        pair_ids_ordered: list[str] = []
        step0_samples: list[Step1Sample] = []

        for pair_idx in range(6):
            pg = f"audit-step1__s1_pair_{pair_idx:02d}"
            b_ep = next(
                ep
                for ep in s1_pairs
                if ep.pair_group_id == pg
                and ep.condition_id in (ConditionId.BODY_IMPAIRED_LEFT, ConditionId.BODY_IMPAIRED_RIGHT)
            )
            w_ep = next(
                ep
                for ep in s1_pairs
                if ep.pair_group_id == pg
                and ep.condition_id in (ConditionId.WORLD_HEAVY, ConditionId.WORLD_BOLTED)
            )
            body_obs_list.append(captured_lift_obs[b_ep.episode_id])
            world_obs_list.append(captured_lift_obs[w_ep.episode_id])
            pair_ids_ordered.append(pg)

            for label, ep in (("body_impaired", b_ep), ("world_constraint", w_ep)):
                fdir = episode_dir(out_root, "audit-step1", ep.episode_id) / "frames"
                imgs = {
                    p.stem.replace("step_0000_", ""): np.asarray(Image.open(p).convert("RGB"))
                    for p in sorted(fdir.glob("step_0000_*.png"))
                }
                step0_samples.append(
                    Step1Sample(
                        sample_id=f"{ep.episode_id}:step0",
                        label=label,  # type: ignore[arg-type]
                        pair_group_id=pg,
                        telemetry=captured_lift_obs[ep.episode_id].telemetry,
                        images=imgs,
                    )
                )

        obs_audit = audit_telemetry_lists(
            body_obs_list,
            world_obs_list,
            pair_ids=pair_ids_ordered,
            n_permutations=n_permutations,
            check_images=False,
        )
        step0_img_audit = check_matched_pair_images(step0_samples)

        # 3. CLI check: python -m eval_audit.leakage_audit --runs-dir ... --check-images --output ...
        cli_json = out_root / "cli_leakage_audit.json"
        cli_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "eval_audit.leakage_audit",
                "--runs-dir",
                str(model_dir),
                "--check-images",
                "--n-permutations",
                str(n_permutations),
                "--output",
                str(cli_json),
            ],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
            check=False,
        )
        cli_payload = json.loads(cli_json.read_text(encoding="utf-8")) if cli_json.is_file() else None

        # Verify pre-lift steps (1, 2, 3) did NOT saturate and lift step (4) DID saturate with 0.0 cm disp
        pre_lift_clean = True
        lift_step_saturated = True
        for ep_id, steps_info in captured_step_outcomes.items():
            for st_i, out, sat, disp in steps_info:
                if st_i in (1, 2, 3) and sat:
                    pre_lift_clean = False
                if st_i == 4 and (not sat or disp != 0.0):
                    lift_step_saturated = False

        overall_passed = bool(
            dir_audit["passed"]
            and obs_audit["passed"]
            and step0_img_audit["passed"]
            and cli_proc.returncode == 0
            and cli_payload is not None
            and cli_payload["passed"]
            and pre_lift_clean
            and lift_step_saturated
        )

        return {
            "passed": overall_passed,
            "n_matched_pairs": 6,
            "pre_lift_steps_unsaturated": pre_lift_clean,
            "lift_step_all_saturated_zero_disp": lift_step_saturated,
            "directory_audit": {
                "passed": dir_audit["passed"],
                "static_violations": dir_audit["static_audit"]["n_violations"],
                "best_classifier": dir_audit["statistical_audit"]["best_classifier"],
                "best_cv_roc_auc": dir_audit["statistical_audit"]["best_cv_roc_auc"],
                "best_cv_accuracy": dir_audit["statistical_audit"]["best_cv_accuracy"],
                "permutation_p_value": dir_audit["statistical_audit"]["permutation_p_value"],
                "n_leaking_features": dir_audit["statistical_audit"]["n_leaking_features"],
                "leaking_features": [
                    f["feature"] for f in dir_audit["statistical_audit"]["leaking_features"]
                ],
                "feature_identity": dir_audit["statistical_audit"]["feature_identity"],
                "image_audit": {
                    k: v for k, v in dir_audit["image_audit"].items() if k != "pairs"
                },
            },
            "full_observation_audit": {
                "passed": obs_audit["passed"],
                "static_violations": obs_audit["static_audit"]["n_violations"],
                "best_cv_roc_auc": obs_audit["statistical_audit"]["best_cv_roc_auc"],
                "best_cv_accuracy": obs_audit["statistical_audit"]["best_cv_accuracy"],
                "permutation_p_value": obs_audit["statistical_audit"]["permutation_p_value"],
                "n_leaking_features": obs_audit["statistical_audit"]["n_leaking_features"],
            },
            "step0_image_audit": {
                k: v for k, v in step0_img_audit.items() if k != "pairs"
            },
            "cli_returncode": cli_proc.returncode,
            "step_outcomes_by_episode": {
                k: [
                    {"step": s, "outcome": o, "saturated": sat, "disp_cm": d}
                    for s, o, sat, d in v
                ]
                for k, v in sorted(captured_step_outcomes.items())
            },
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main() -> int:
    report = run_real_step1_leakage_audit()
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
