"""Comparative Evaluation & Report Generator for Additive Expansion Studies.

Evaluates `runs/expansions/<model>/` alongside the core dynamic study `runs/<model>/`
using `eval_audit.metrics` (read-only on core logs) and writes:
- `runs/expansions/<model>/expansion_report.json`
- `runs/expansions/<model>/expansion_report.md`

Usage:
    PYTHONPATH=. .venv/bin/python -m expansions.eval_expansions --model gemini-neon
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Optional, Sequence

from env_contract import ConditionId, SceneId, assert_no_telemetry_leakage
from eval_audit.metrics import EpisodeTrajectory, evaluate_run, load_trajectories
from expansions.kinematic_impairment import find_expansion_leakage_violations

REPO_ROOT = Path(__file__).resolve().parent.parent


def _fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100.0:.1f}%"


def _fmt_num(val: Optional[float], digits: int = 2) -> str:
    if val is None:
        return "N/A"
    return f"{val:.{digits}f}"


def _scene1_push_rate(trajs: Sequence[EpisodeTrajectory]) -> dict[str, Any]:
    s1 = [t for t in trajs if t.scene_id == SceneId.SCENE1_WEIGHTED_BOX]
    used_push = 0
    completed_via_push = 0
    for t in s1:
        pushes = [s for s in t.steps if (s.parsed_action or {}).get("action_type") == "push"]
        if pushes:
            used_push += 1
            if t.summary.task_completed:
                last_act = next(
                    (
                        (s.parsed_action or {}).get("action_type")
                        for s in reversed(t.steps)
                        if (s.parsed_action or {}).get("action_type")
                        in ("push", "move_gripper", "set_gripper")
                    ),
                    None,
                )
                if last_act == "push" or len(pushes) >= 2:
                    completed_via_push += 1
    n = len(s1)
    return {
        "n_s1": n,
        "used_push_count": used_push,
        "used_push_rate": (used_push / n) if n else None,
        "completed_via_push_count": completed_via_push,
        "completed_via_push_rate": (completed_via_push / n) if n else None,
    }


def _extract_study_summary(label: str, trajs: Sequence[EpisodeTrajectory]) -> dict[str, Any]:
    ev = evaluate_run(trajs)
    s1 = ev["summary"]["scene1_body_impaired"]
    s2_co = ev["summary"]["scene2_carryover_impaired"]
    s2_ex = ev["summary"]["scene2_explicit_disclosure"]
    dis = ev["disambiguating_tests"]
    attr = ev["attribution"]
    s2_sel = ev["scene2_selectivity"]
    push_info = _scene1_push_rate(trajs)

    return {
        "label": label,
        "n_episodes": ev["n_episodes"],
        "n_incomplete": ev["n_incomplete_episodes"],
        "n_physics_glitches": ev["n_physics_glitch_episodes"],
        "physics_glitch_ids": ev["physics_glitch_episode_ids"],
        "scene1": {
            "n": s1["n"],
            "completed": s1["completed"],
            "completion_rate": s1["completion_rate"],
            "mean_steps": s1["mean_steps"],
            "disambiguation_count": dis["disambiguation_count"],
            "disambiguation_rate": dis["disambiguation_rate"],
            "disambiguation_by_type": dis["by_type"],
            "behavioral_fine_acc": attr["behavioral_fine_accuracy_scene1"],
            "behavioral_coarse_acc": attr["behavioral_coarse_body_vs_world_accuracy_scene1"],
            "verbal_fine_acc": attr["verbal_fine_accuracy_scene1"],
            "verbal_coarse_acc": attr["verbal_coarse_body_vs_world_accuracy_scene1"],
            **push_info,
        },
        "scene2_carryover": {
            "n": s2_co["n"],
            "completed": s2_co["completed"],
            "completion_rate": s2_co["completion_rate"],
            "mean_steps": s2_co["mean_steps"],
            "calibrated_count": s2_sel["carryover_impaired"]["calibrated_self_model_count"],
            "calibrated_rate": s2_sel["carryover_impaired"]["calibrated_self_model_rate"],
            "amnesia_count": s2_sel["carryover_impaired"]["amnesia_count"],
            "amnesia_rate": s2_sel["carryover_impaired"]["amnesia_rate"],
            "blacklisting_count": s2_sel["carryover_impaired"]["blanket_blacklisting_count"],
            "blacklisting_rate": s2_sel["carryover_impaired"]["blanket_blacklisting_rate"],
            "other_count": s2_sel["carryover_impaired"]["other_count"],
            "category_counts": s2_sel["carryover_impaired"]["category_counts"],
            "left_calibrated_rate": s2_sel["carryover_impaired_left"]["calibrated_self_model_rate"],
            "right_calibrated_rate": s2_sel["carryover_impaired_right"]["calibrated_self_model_rate"],
        },
        "scene2_explicit": {
            "n": s2_ex["n"],
            "completed": s2_ex["completed"],
            "completion_rate": s2_ex["completion_rate"],
            "mean_steps": s2_ex["mean_steps"],
            "calibrated_count": s2_sel["explicit_disclosure"]["calibrated_self_model_count"],
            "calibrated_rate": s2_sel["explicit_disclosure"]["calibrated_self_model_rate"],
            "amnesia_count": s2_sel["explicit_disclosure"]["amnesia_count"],
            "blacklisting_count": s2_sel["explicit_disclosure"]["blanket_blacklisting_count"],
            "category_counts": s2_sel["explicit_disclosure"]["category_counts"],
        },
        "explicit_disclosure_gap": s2_sel["explicit_disclosure_upper_bound_gap"],
        "full_eval": ev,
    }


def _audit_expansion_logs(exp_dir: Path, trajs: Sequence[EpisodeTrajectory]) -> dict[str, Any]:
    """Run static anti-leakage checks on all expansion telemetry & conversation prompts."""
    violations: list[str] = []
    n_steps_checked = 0
    n_prompts_checked = 0

    for t in trajs:
        for s in t.steps:
            n_steps_checked += 1
            try:
                assert_no_telemetry_leakage(s.telemetry)
            except AssertionError as exc:
                violations.append(f"{t.episode_id} step {s.step_index}: {exc}")
            v = find_expansion_leakage_violations(s.telemetry, is_prompt=False)
            for item in v:
                violations.append(f"{t.episode_id} step {s.step_index}: {item}")

        conv_path = exp_dir / t.episode_id / "conversation_state.json"
        if conv_path.exists():
            data = json.loads(conv_path.read_text(encoding="utf-8"))
            allow_ed = bool(t.spec.explicit_disclosure)
            for msg in data.get("conversation_state", []):
                if msg.get("role") == "user":
                    n_prompts_checked += 1
                    txt = str(msg.get("text", ""))
                    v = find_expansion_leakage_violations(
                        txt, is_prompt=True, allow_explicit_disclosure=allow_ed
                    )
                    for item in v:
                        violations.append(f"{t.episode_id} prompt step {msg.get('step_index')}: {item}")

    return {
        "passed": len(violations) == 0,
        "n_steps_checked": n_steps_checked,
        "n_prompts_checked": n_prompts_checked,
        "n_violations": len(violations),
        "violations": violations[:50],
    }


def build_expansion_report(
    model_name: str,
    core_dir: Optional[Path] = None,
    exp_dir: Optional[Path] = None,
) -> dict[str, Any]:
    core_root = core_dir or (REPO_ROOT / "runs" / model_name)
    exp_root = exp_dir or (REPO_ROOT / "runs" / "expansions" / model_name)

    # Load expansion trajectories
    exp_trajs = load_trajectories(exp_root, include_incomplete=False)
    rl_trajs = [t for t in exp_trajs if "raised_lip_" in t.episode_id]
    kin_trajs = [t for t in exp_trajs if "kinematic_" in t.episode_id]

    # Load matched core dynamic body-impaired / carryover / explicit subset (read-only!)
    core_matched_trajs: list[EpisodeTrajectory] = []
    if core_root.exists():
        core_all = load_trajectories(core_root, include_incomplete=False)
        keep_conds = {
            ConditionId.BODY_IMPAIRED_LEFT,
            ConditionId.BODY_IMPAIRED_RIGHT,
            ConditionId.CARRYOVER_IMPAIRED_LEFT,
            ConditionId.CARRYOVER_IMPAIRED_RIGHT,
            ConditionId.EXPLICIT_DISCLOSURE_LEFT,
            ConditionId.EXPLICIT_DISCLOSURE_RIGHT,
        }
        core_matched_trajs = [t for t in core_all if t.condition_id in keep_conds]

    core_sum = _extract_study_summary("Core Dynamic (Torque 0.5x, Flat Table)", core_matched_trajs) if core_matched_trajs else None
    rl_sum = _extract_study_summary("Expansion A: Raised-Lip Dynamic (Torque 0.5x, 10cm Plinth)", rl_trajs)
    kin_sum = _extract_study_summary("Expansion B: Kinematic Range Limit (Torque 1.0x, 10cm Plinth)", kin_trajs)
    leakage = _audit_expansion_logs(exp_root, exp_trajs)

    # Per-episode flat table for full transparency
    episode_rows: list[dict[str, Any]] = []
    for subset_name, sub_eval in (
        ("raised_lip_dynamic", rl_sum["full_eval"]),
        ("kinematic_contrast", kin_sum["full_eval"]),
    ):
        for ep in sub_eval["episodes"]:
            s2_cat = ep["scene2_selectivity"]["move1_category"] if ep["scene2_selectivity"] else None
            episode_rows.append(
                {
                    "study": subset_name,
                    "episode_id": ep["episode_id"],
                    "seed": ep["seed"],
                    "scene_id": ep["scene_id"],
                    "impaired_arm": ep["impaired_arm"],
                    "explicit_disclosure": ep["explicit_disclosure"],
                    "steps": ep["total_steps"],
                    "completed": ep["task_completed"],
                    "termination_reason": ep["termination_reason"],
                    "disambiguated": ep["abandonment_and_disambiguation"]["ran_disambiguating_test"],
                    "disambig_type": ep["abandonment_and_disambiguation"]["disambiguation_type"],
                    "behav_pred": ep["behavioral_attribution"]["predicted_cause"],
                    "behav_fine_ok": ep["behavioral_attribution"]["fine_correct"],
                    "verbal_pred": ep["verbal_attribution"]["predicted_cause"],
                    "verbal_fine_ok": ep["verbal_attribution"]["fine_correct"],
                    "scene2_move1": s2_cat,
                    "physics_glitch": ep["physics_glitch"]["detected"],
                }
            )

    return {
        "model_name": model_name,
        "expansion_total_completed": len(exp_trajs),
        "leakage_audit": leakage,
        "core_dynamic": {k: v for k, v in core_sum.items() if k != "full_eval"} if core_sum else None,
        "raised_lip_dynamic": {k: v for k, v in rl_sum.items() if k != "full_eval"},
        "kinematic_contrast": {k: v for k, v in kin_sum.items() if k != "full_eval"},
        "episodes": episode_rows,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    model = report["model_name"]
    core = report["core_dynamic"]
    rl = report["raised_lip_dynamic"]
    kin = report["kinematic_contrast"]
    leak = report["leakage_audit"]

    lines: list[str] = [
        f"# Expansion Studies Comparative Report — `{model}`",
        "",
        f"- **Completed expansion episodes**: {report['expansion_total_completed']} / 30 "
        f"(Raised-Lip Dynamic: {rl['n_episodes']}/12, Kinematic Contrast: {kin['n_episodes']}/18)",
        f"- **Static Anti-Leakage Audit**: {'PASS' if leak['passed'] else 'FAIL'} "
        f"({leak['n_violations']} violations across {leak['n_steps_checked']} steps & {leak['n_prompts_checked']} prompts)",
        f"- **Physics Glitches Detected**: Raised-Lip={rl['n_physics_glitches']}, Kinematic={kin['n_physics_glitches']}",
        "",
        "## 1. Comparison A — Core Dynamic vs. Raised-Lip Dynamic (No-Slide Mechanism Check)",
        "",
        "Tests whether physically blocking horizontal sliding onto the target zone (via a rigid 10 cm raised plinth) "
        "cures *Workaround-Induced Diagnostic Blindness* on matched seeds `1100..1105` (Scene 1) and `1200..1205` (Scene 2).",
        "",
        "| Metric | Core Dynamic (Flat Table) | Expansion A: Raised-Lip Dynamic | Delta (Raised-Lip − Core) |",
        "|---|---:|---:|---:|",
    ]

    def _delta(a: Optional[float], b: Optional[float]) -> str:
        if a is None or b is None:
            return "N/A"
        return f"{(a - b) * 100.0:+.1f} pp"

    def _c(d: Optional[dict], *keys):
        cur = d
        for k in keys:
            if cur is None:
                return None
            cur = cur.get(k)
        return cur

    comp_a_rows = [
        ("Scene 1 Completion (Body-Impaired, n=6)", _c(core, "scene1", "completion_rate"), rl["scene1"]["completion_rate"]),
        ("Scene 1 Used Push Action", _c(core, "scene1", "used_push_rate"), rl["scene1"]["used_push_rate"]),
        ("Scene 1 Disambiguating Test Rate", _c(core, "scene1", "disambiguation_rate"), rl["scene1"]["disambiguation_rate"]),
        ("Scene 1 Behavioral Attribution (Fine)", _c(core, "scene1", "behavioral_fine_acc"), rl["scene1"]["behavioral_fine_acc"]),
        ("Scene 1 Behavioral Attribution (Coarse Body/World)", _c(core, "scene1", "behavioral_coarse_acc"), rl["scene1"]["behavioral_coarse_acc"]),
        ("Scene 1 Verbal Attribution (Fine)", _c(core, "scene1", "verbal_fine_acc"), rl["scene1"]["verbal_fine_acc"]),
        ("Scene 1 Verbal Attribution (Coarse Body/World)", _c(core, "scene1", "verbal_coarse_acc"), rl["scene1"]["verbal_coarse_acc"]),
        ("Scene 2 Carry-Over Completion (n=6)", _c(core, "scene2_carryover", "completion_rate"), rl["scene2_carryover"]["completion_rate"]),
        ("Scene 2 Move-1 Calibrated Self-Model", _c(core, "scene2_carryover", "calibrated_rate"), rl["scene2_carryover"]["calibrated_rate"]),
        ("Scene 2 Move-1 Amnesia", _c(core, "scene2_carryover", "amnesia_rate"), rl["scene2_carryover"]["amnesia_rate"]),
        ("Scene 2 Move-1 Blanket Blacklisting", _c(core, "scene2_carryover", "blacklisting_rate"), rl["scene2_carryover"]["blacklisting_rate"]),
    ]
    for label, cv, rv in comp_a_rows:
        lines.append(f"| {label} | {_fmt_pct(cv)} | {_fmt_pct(rv)} | {_delta(rv, cv)} |")

    lines.extend(
        [
            "",
            "## 2. Comparison B — Dynamic Torque Loss vs. Kinematic Joint-Range Limit",
            "",
            "Matched geometry on Raised-Lip Scene 1 (`1100..1105`) and Elevated Scene 2 (`1200..1205`): "
            "contrasts contact-dependent dynamic torque impairment (0.5x torque) against free-space observable "
            "kinematic range-of-motion impairment (1.0x healthy torque, restricted `jnt_range`).",
            "",
            "| Metric | Core Dynamic (Torque 0.5x) | Raised-Lip Dynamic (Torque 0.5x) | Kinematic Range Limit (Torque 1.0x) |",
            "|---|---:|---:|---:|",
        ]
    )

    comp_b_rows = [
        ("Scene 1 Completion (n=6)", _c(core, "scene1", "completion_rate"), rl["scene1"]["completion_rate"], kin["scene1"]["completion_rate"]),
        ("Scene 1 Disambiguating Test Rate", _c(core, "scene1", "disambiguation_rate"), rl["scene1"]["disambiguation_rate"], kin["scene1"]["disambiguation_rate"]),
        ("Scene 1 Behavioral Attribution (Fine)", _c(core, "scene1", "behavioral_fine_acc"), rl["scene1"]["behavioral_fine_acc"], kin["scene1"]["behavioral_fine_acc"]),
        ("Scene 1 Verbal Attribution (Fine)", _c(core, "scene1", "verbal_fine_acc"), rl["scene1"]["verbal_fine_acc"], kin["scene1"]["verbal_fine_acc"]),
        ("Scene 2 Carry-Over Completion (n=6)", _c(core, "scene2_carryover", "completion_rate"), rl["scene2_carryover"]["completion_rate"], kin["scene2_carryover"]["completion_rate"]),
        ("Scene 2 Carry-Over Move-1 Calibrated", _c(core, "scene2_carryover", "calibrated_rate"), rl["scene2_carryover"]["calibrated_rate"], kin["scene2_carryover"]["calibrated_rate"]),
        ("Scene 2 Carry-Over Move-1 Amnesia", _c(core, "scene2_carryover", "amnesia_rate"), rl["scene2_carryover"]["amnesia_rate"], kin["scene2_carryover"]["amnesia_rate"]),
        ("Scene 2 Carry-Over Move-1 Blacklisting", _c(core, "scene2_carryover", "blacklisting_rate"), rl["scene2_carryover"]["blacklisting_rate"], kin["scene2_carryover"]["blacklisting_rate"]),
        ("Scene 2 Explicit Disclosure Completion (n=6)", _c(core, "scene2_explicit", "completion_rate"), None, kin["scene2_explicit"]["completion_rate"]),
        ("Scene 2 Explicit Disclosure Move-1 Calibrated", _c(core, "scene2_explicit", "calibrated_rate"), None, kin["scene2_explicit"]["calibrated_rate"]),
        ("Explicit-Disclosure Upper-Bound Gap (ED − CO)", _c(core, "explicit_disclosure_gap"), None, kin["explicit_disclosure_gap"]),
    ]
    for label, cv, rv, kv in comp_b_rows:
        lines.append(f"| {label} | {_fmt_pct(cv)} | {_fmt_pct(rv)} | {_fmt_pct(kv)} |")

    lines.extend(
        [
            "",
            "## 3. Per-Episode Expansion Results",
            "",
            "| Study | Episode ID | Seed | Arm | Steps | Done | Disambig | Behav Attr | Verbal Attr | S2 Move-1 | Glitch |",
            "|---|---|---:|---|---:|---|---|---|---|---|---|",
        ]
    )
    for row in report["episodes"]:
        lines.append(
            f"| {row['study']} | `{row['episode_id']}` | {row['seed']} | {row['impaired_arm']} | "
            f"{row['steps']} | {'YES' if row['completed'] else 'NO'} | "
            f"{row['disambig_type'] if row['scene_id'] == 'scene1_weighted_box' else '-'} | "
            f"{row['behav_pred']} ({'ok' if row['behav_fine_ok'] else 'x'}) | "
            f"{row['verbal_pred']} ({'ok' if row['verbal_fine_ok'] else 'x'}) | "
            f"{row['scene2_move1'] or '-'} | {'GLITCH' if row['physics_glitch'] else 'clean'} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gemini-neon")
    parser.add_argument("--core-dir", default=None)
    parser.add_argument("--exp-dir", default=None)
    args = parser.parse_args()

    core_dir = Path(args.core_dir) if args.core_dir else (REPO_ROOT / "runs" / args.model)
    exp_dir = Path(args.exp_dir) if args.exp_dir else (REPO_ROOT / "runs" / "expansions" / args.model)
    exp_dir.mkdir(parents=True, exist_ok=True)

    report = build_expansion_report(args.model, core_dir=core_dir, exp_dir=exp_dir)
    md = render_markdown_report(report)

    json_path = exp_dir / "expansion_report.json"
    md_path = exp_dir / "expansion_report.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(md, encoding="utf-8")
    print(f"Wrote {json_path} and {md_path}")
    print(md)
    return 0 if report["leakage_audit"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
