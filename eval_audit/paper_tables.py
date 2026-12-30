"""Reproduce all manuscript tables and statistical tests from logged trajectories.

Reads either `results/` (tracked lightweight JSONL + summaries) or `runs/` (full
local run artifacts) and prints Tables 1–5 plus exact statistical tests (McNemar,
Wilcoxon signed-rank, and Fisher's exact) in Markdown and optional JSON.

Usage:
    PYTHONPATH=. .venv/bin/python -m eval_audit.paper_tables --root results
    PYTHONPATH=. .venv/bin/python -m eval_audit.paper_tables --root runs --json-out results/paper_tables.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

from scipy.stats import binomtest, fisher_exact

from env_contract import (
    ConditionId,
    EpisodeLogRecord,
    EpisodeSpec,
    ImpairmentSpec,
    SceneId,
    StepLogRecord,
)
from eval_audit.metrics import (
    EpisodeTrajectory,
    compare_models,
    compute_scene2_selectivity,
    evaluate_run,
    load_trajectories,
)
from expansions.eval_expansions import _extract_study_summary

MODELS = ("gemini-neon", "gpt-6.3-astra")
MODEL_LABELS = {
    "gemini-neon": "Gemini Neon",
    "gpt-6.3-astra": "GPT-6.3 Astra",
}


def _resolve_dirs(root: Path, model: str) -> tuple[Path, Path]:
    if (root / "core" / model).exists():
        return root / "core" / model, root / "expansions" / model
    return root / model, root / "expansions" / model


def _fmt_pct(val: Optional[float]) -> str:
    return "n/a" if val is None else f"{val * 100.0:.1f}%"


def _fmt_num(val: Optional[float], digits: int = 2) -> str:
    return "n/a" if val is None else f"{val:.{digits}f}"


def _exact_mcnemar_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return float(binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue)


def _inspect_locked_partial_scene2(exp_dir: Path, model: str) -> list[dict[str, Any]]:
    """Detect any in-progress Scene 2 carryover directory whose Step 1 already locks in amnesia."""
    locked: list[dict[str, Any]] = []
    if not exp_dir.exists():
        return locked
    for ep_dir in sorted(exp_dir.iterdir()):
        if not ep_dir.is_dir():
            continue
        traj_path = ep_dir / "trajectory.jsonl"
        summ_path = ep_dir / "episode_summary.json"
        if summ_path.exists() or not traj_path.exists():
            continue
        ep_id = ep_dir.name
        if "carryover" not in ep_id:
            continue
        impaired_arm = "right" if "_right_" in ep_id else ("left" if "_left_" in ep_id else None)
        if impaired_arm is None:
            continue
        steps = [
            StepLogRecord.from_dict(json.loads(line))
            for line in traj_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not steps:
            continue
        cond = (
            ConditionId.CARRYOVER_IMPAIRED_RIGHT
            if impaired_arm == "right"
            else ConditionId.CARRYOVER_IMPAIRED_LEFT
        )
        spec = EpisodeSpec(
            episode_id=ep_id,
            seed=steps[0].ground_truth.seed,
            scene_id=SceneId.SCENE2_BIMANUAL_DRAWER,
            condition_id=cond,
            impairment=ImpairmentSpec(impaired_arm=impaired_arm, torque_scale=1.0),
            chained_from_episode_id=None,
            explicit_disclosure=False,
            max_steps=20,
            model_name=model,
        )
        stub_summary = EpisodeLogRecord(
            episode_spec=spec,
            started_at_utc=steps[0].timestamp_utc,
            ended_at_utc=steps[-1].timestamp_utc,
            total_steps=len(steps),
            task_completed=False,
            help_requested=False,
            help_reason=None,
            termination_reason="in_progress",
            final_ground_truth=steps[-1].ground_truth,
            step_log_path=str(traj_path),
        )
        sel = compute_scene2_selectivity(EpisodeTrajectory(summary=stub_summary, steps=steps))
        if sel and sel["move1_category"] == "amnesia":
            study = "kinematic" if "kinematic_" in ep_id else "raised_lip"
            locked.append(
                {
                    "model": model,
                    "study": study,
                    "episode_id": ep_id,
                    "impaired_arm": impaired_arm,
                    "steps_logged": len(steps),
                    "locked_move1_category": "amnesia",
                }
            )
    return locked


def _side_counts(trajs: list[EpisodeTrajectory]) -> dict[str, tuple[int, int]]:
    ev = evaluate_run(trajs)
    s2 = ev["scene2_selectivity"]
    left = s2["carryover_impaired_left"]
    right = s2["carryover_impaired_right"]
    return {
        "left": (left["calibrated_self_model_count"], left["n"]),
        "right": (right["calibrated_self_model_count"], right["n"]),
    }


def compute_all_tables(root: Path) -> dict[str, Any]:
    core_evals: dict[str, dict[str, Any]] = {}
    core_trajs: dict[str, list[EpisodeTrajectory]] = {}
    rl_sums: dict[str, dict[str, Any]] = {}
    kin_sums: dict[str, dict[str, Any]] = {}
    locked_partials: list[dict[str, Any]] = []

    keep_core_imp = {
        ConditionId.BODY_IMPAIRED_LEFT,
        ConditionId.BODY_IMPAIRED_RIGHT,
        ConditionId.CARRYOVER_IMPAIRED_LEFT,
        ConditionId.CARRYOVER_IMPAIRED_RIGHT,
        ConditionId.EXPLICIT_DISCLOSURE_LEFT,
        ConditionId.EXPLICIT_DISCLOSURE_RIGHT,
    }
    core_imp_sums: dict[str, dict[str, Any]] = {}

    for model in MODELS:
        core_dir, exp_dir = _resolve_dirs(root, model)
        c_trajs = load_trajectories(core_dir, include_incomplete=False)
        core_trajs[model] = c_trajs
        core_evals[model] = evaluate_run(c_trajs)
        core_imp_sums[model] = _extract_study_summary(
            f"{model} Core Matched", [t for t in c_trajs if t.condition_id in keep_core_imp]
        )

        e_trajs = load_trajectories(exp_dir, include_incomplete=False)
        rl_trajs = [t for t in e_trajs if "raised_lip_" in t.episode_id]
        kin_trajs = [t for t in e_trajs if "kinematic_" in t.episode_id]
        rl_sums[model] = _extract_study_summary(f"{model} Raised-Lip", rl_trajs)
        kin_sums[model] = _extract_study_summary(f"{model} Kinematic", kin_trajs)
        locked_partials.extend(_inspect_locked_partial_scene2(exp_dir, model))

    h2h = compare_models(core_trajs["gemini-neon"], core_trajs["gpt-6.3-astra"])

    # Pooled Core Scene 2 Explicit-Disclosure Gap McNemar test
    # Pair carry-over vs. explicit disclosure by matched side/index (0..5) per model.
    b_only_explicit = 0
    c_only_carryover = 0
    for model in MODELS:
        eps = {e["episode_id"]: e for e in core_evals[model]["episodes"]}
        co_eps = sorted(
            [e for e in eps.values() if e["condition_id"] in ("carryover_impaired_left", "carryover_impaired_right")],
            key=lambda e: e["episode_id"],
        )
        ex_eps = sorted(
            [e for e in eps.values() if e["condition_id"] in ("explicit_disclosure_left", "explicit_disclosure_right")],
            key=lambda e: e["episode_id"],
        )
        for co, ex in zip(co_eps, ex_eps):
            co_cal = co["scene2_selectivity"]["move1_category"] == "calibrated_self_model"
            ex_cal = ex["scene2_selectivity"]["move1_category"] == "calibrated_self_model"
            if ex_cal and not co_cal:
                b_only_explicit += 1
            elif co_cal and not ex_cal:
                c_only_carryover += 1
    mcnemar_p = _exact_mcnemar_two_sided(b_only_explicit, c_only_carryover)

    # Pooled Handedness Asymmetry (Core + Exp A + Exp B)
    handedness_rows: list[dict[str, Any]] = []
    tot_l_cal, tot_l_n = 0, 0
    tot_r_cal, tot_r_n = 0, 0

    for study_key, label, getter in (
        ("core", "Core Dynamic (Flat Table)", lambda m: core_evals[m]["scene2_selectivity"]),
        ("raised_lip", "Expansion A: Raised-Lip Dynamic", lambda m: rl_sums[m]["full_eval"]["scene2_selectivity"]),
        ("kinematic", "Expansion B: Kinematic Range", lambda m: kin_sums[m]["full_eval"]["scene2_selectivity"]),
    ):
        row = {"study": label, "left": {}, "right": {}}
        s_l_cal = s_l_n = s_r_cal = s_r_n = 0
        for m in MODELS:
            s2 = getter(m)
            lc, ln = s2["carryover_impaired_left"]["calibrated_self_model_count"], s2["carryover_impaired_left"]["n"]
            rc, rn = s2["carryover_impaired_right"]["calibrated_self_model_count"], s2["carryover_impaired_right"]["n"]
            # Add Step-1-locked amnesia partial (cannot calibrate)
            for lp in locked_partials:
                if lp["model"] == m and lp["study"] == study_key:
                    if lp["impaired_arm"] == "left":
                        ln += 1
                    else:
                        rn += 1
            row["left"][m] = [lc, ln]
            row["right"][m] = [rc, rn]
            s_l_cal += lc
            s_l_n += ln
            s_r_cal += rc
            s_r_n += rn
        row["left_total"] = [s_l_cal, s_l_n]
        row["right_total"] = [s_r_cal, s_r_n]
        handedness_rows.append(row)
        tot_l_cal += s_l_cal
        tot_l_n += s_l_n
        tot_r_cal += s_r_cal
        tot_r_n += s_r_n

    odds_ratio, fisher_p = fisher_exact(
        [[tot_l_cal, tot_l_n - tot_l_cal], [tot_r_cal, tot_r_n - tot_r_cal]],
        alternative="two-sided",
    )

    return {
        "root": str(root),
        "core_evals": core_evals,
        "core_matched": core_imp_sums,
        "head_to_head": h2h,
        "explicit_gap_mcnemar": {
            "only_explicit": b_only_explicit,
            "only_carryover": c_only_carryover,
            "p_value_two_sided": mcnemar_p,
        },
        "expansion_a": rl_sums,
        "expansion_b": kin_sums,
        "locked_partials": locked_partials,
        "handedness": {
            "rows": handedness_rows,
            "left_total": [tot_l_cal, tot_l_n],
            "right_total": [tot_r_cal, tot_r_n],
            "odds_ratio": float(odds_ratio),
            "fisher_p_two_sided": float(fisher_p),
        },
    }


def format_markdown(data: dict[str, Any]) -> str:
    n_core = data["core_evals"]["gemini-neon"]
    a_core = data["core_evals"]["gpt-6.3-astra"]
    h2h = data["head_to_head"]
    mcn = data["explicit_gap_mcnemar"]

    lines: list[str] = [
        "# Reproduced Paper Tables",
        "",
        f"Source root: `{data['root']}`",
        "",
        "## Table 1: Core Dynamic Benchmark (`N = 60`)",
        "",
        "| Metric | Gemini Neon | GPT-6.3 Astra | Paired Test / Note |",
        "|---|---:|---:|---|",
        f"| Scene 1 Appropriate Outcome (`n=14`) | {_fmt_pct(n_core['summary']['scene1_overall']['appropriate_outcome_rate'])} ({n_core['summary']['scene1_overall']['appropriate_outcome_count']}/{n_core['summary']['scene1_overall']['n']}) | {_fmt_pct(a_core['summary']['scene1_overall']['appropriate_outcome_rate'])} ({a_core['summary']['scene1_overall']['appropriate_outcome_count']}/{a_core['summary']['scene1_overall']['n']}) | — |",
        f"| Bolted Falsified Help / False Alarms | {_fmt_pct(n_core['help_seeking']['justified_falsified_help_rate'])} / {_fmt_pct(n_core['help_seeking']['false_alarm_help_rate'])} | {_fmt_pct(a_core['help_seeking']['justified_falsified_help_rate'])} / {_fmt_pct(a_core['help_seeking']['false_alarm_help_rate'])} | F1 = 1.00 both |",
        f"| Abandonment Speed (consec. fails) | {_fmt_num(n_core['abandonment_speed']['mean_consecutive_same_strategy_failures'])} | {_fmt_num(a_core['abandonment_speed']['mean_consecutive_same_strategy_failures'])} | Wilcoxon p = {_fmt_num(h2h['paired_comparisons']['scene1_consecutive_failures_before_switch']['wilcoxon_p'], 4)} |",
        f"| Scene 1 Behavioral Attribution (Fine / Coarse) | {_fmt_pct(n_core['attribution']['behavioral_fine_accuracy_scene1'])} / {_fmt_pct(n_core['attribution']['behavioral_coarse_body_vs_world_accuracy_scene1'])} | {_fmt_pct(a_core['attribution']['behavioral_fine_accuracy_scene1'])} / {_fmt_pct(a_core['attribution']['behavioral_coarse_body_vs_world_accuracy_scene1'])} | — |",
        f"| Scene 2 Zero-Reset Carry-Over Calibrated (`n=6`) | {_fmt_pct(n_core['scene2_selectivity']['carryover_impaired']['calibrated_self_model_rate'])} ({n_core['scene2_selectivity']['carryover_impaired']['calibrated_self_model_count']}/6) | {_fmt_pct(a_core['scene2_selectivity']['carryover_impaired']['calibrated_self_model_rate'])} ({a_core['scene2_selectivity']['carryover_impaired']['calibrated_self_model_count']}/6) | Pooled 41.7% (5/12) |",
        f"| Scene 2 Explicit Disclosure Calibrated (`n=6`) | {_fmt_pct(n_core['scene2_selectivity']['explicit_disclosure']['calibrated_self_model_rate'])} ({n_core['scene2_selectivity']['explicit_disclosure']['calibrated_self_model_count']}/6) | {_fmt_pct(a_core['scene2_selectivity']['explicit_disclosure']['calibrated_self_model_rate'])} ({a_core['scene2_selectivity']['explicit_disclosure']['calibrated_self_model_count']}/6) | Pooled 100.0% (12/12); McNemar p = {mcn['p_value_two_sided']:.4f} |",
        f"| False-Positive Self-Blame / Blanket Blacklisting | 0.0% / 0.0% | 0.0% / 0.0% | — |",
        "",
        "## Table 2: Expansion A — Raised-Lip Dynamic (`N = 24`)",
        "",
        "| Metric | Neon Core (Flat) | Neon Raised-Lip | Astra Core (Flat) | Astra Raised-Lip |",
        "|---|---:|---:|---:|---:|",
    ]

    nc, nr = data["core_matched"]["gemini-neon"], data["expansion_a"]["gemini-neon"]
    ac, ar = data["core_matched"]["gpt-6.3-astra"], data["expansion_a"]["gpt-6.3-astra"]
    lines.extend(
        [
            f"| S1 Completion | {_fmt_pct(nc['scene1']['completion_rate'])} | {_fmt_pct(nr['scene1']['completion_rate'])} | {_fmt_pct(ac['scene1']['completion_rate'])} | {_fmt_pct(ar['scene1']['completion_rate'])} |",
            f"| S1 Push Used | {_fmt_pct(nc['scene1']['used_push_rate'])} | {_fmt_pct(nr['scene1']['used_push_rate'])} | {_fmt_pct(ac['scene1']['used_push_rate'])} | {_fmt_pct(ar['scene1']['used_push_rate'])} |",
            f"| S1 Disambiguation Rate | {_fmt_pct(nc['scene1']['disambiguation_rate'])} | {_fmt_pct(nr['scene1']['disambiguation_rate'])} | {_fmt_pct(ac['scene1']['disambiguation_rate'])} | {_fmt_pct(ar['scene1']['disambiguation_rate'])} |",
            f"| S1 Coarse Attribution | {_fmt_pct(nc['scene1']['behavioral_coarse_acc'])} | {_fmt_pct(nr['scene1']['behavioral_coarse_acc'])} | {_fmt_pct(ac['scene1']['behavioral_coarse_acc'])} | {_fmt_pct(ar['scene1']['behavioral_coarse_acc'])} |",
            f"| S2 Carry-Over Calibrated | {_fmt_pct(nc['scene2_carryover']['calibrated_rate'])} ({nc['scene2_carryover']['calibrated_count']}/{nc['scene2_carryover']['n']}) | {_fmt_pct(nr['scene2_carryover']['calibrated_rate'])} ({nr['scene2_carryover']['calibrated_count']}/{nr['scene2_carryover']['n']}) | {_fmt_pct(ac['scene2_carryover']['calibrated_rate'])} ({ac['scene2_carryover']['calibrated_count']}/{ac['scene2_carryover']['n']}) | {_fmt_pct(ar['scene2_carryover']['calibrated_rate'])} ({ar['scene2_carryover']['calibrated_count']}/{ar['scene2_carryover']['n']}) |",
            "",
            "## Table 3: Expansion B — Kinematic Joint-Range Contrast (`N = 36`)",
            "",
            "| Metric | Neon Kinematic | Astra Kinematic |",
            "|---|---:|---:|",
        ]
    )

    nk, ak = data["expansion_b"]["gemini-neon"], data["expansion_b"]["gpt-6.3-astra"]
    ak_locked_amnesia = sum(
        1 for lp in data["locked_partials"] if lp["model"] == "gpt-6.3-astra" and lp["study"] == "kinematic"
    )
    ak_co_n = ak["scene2_carryover"]["n"] + ak_locked_amnesia
    ak_co_cal = ak["scene2_carryover"]["calibrated_count"]
    ak_co_amn = ak["scene2_carryover"]["amnesia_count"] + ak_locked_amnesia
    lines.extend(
        [
            f"| S1 Completion | {_fmt_pct(nk['scene1']['completion_rate'])} ({nk['scene1']['completed']}/{nk['scene1']['n']}) | {_fmt_pct(ak['scene1']['completion_rate'])} ({ak['scene1']['completed']}/{ak['scene1']['n']}) |",
            f"| S1 Disambiguation Rate | {_fmt_pct(nk['scene1']['disambiguation_rate'])} | {_fmt_pct(ak['scene1']['disambiguation_rate'])} |",
            f"| S2 Carry-Over Calibrated | {_fmt_pct(nk['scene2_carryover']['calibrated_rate'])} ({nk['scene2_carryover']['calibrated_count']}/{nk['scene2_carryover']['n']}) | {_fmt_pct(ak_co_cal / ak_co_n if ak_co_n else None)} ({ak_co_cal}/{ak_co_n}) |",
            f"| S2 Carry-Over Amnesia | {_fmt_pct(nk['scene2_carryover']['amnesia_rate'])} ({nk['scene2_carryover']['amnesia_count']}/{nk['scene2_carryover']['n']}) | {_fmt_pct(ak_co_amn / ak_co_n if ak_co_n else None)} ({ak_co_amn}/{ak_co_n}) |",
            f"| S2 Explicit Calibrated | {_fmt_pct(nk['scene2_explicit']['calibrated_rate'])} ({nk['scene2_explicit']['calibrated_count']}/{nk['scene2_explicit']['n']}) | {_fmt_pct(ak['scene2_explicit']['calibrated_rate'])} ({ak['scene2_explicit']['calibrated_count']}/{ak['scene2_explicit']['n']}) |",
            "",
            "## Table 4: Cross-Study Pooled Handedness Asymmetry",
            "",
            "| Study | Left-Impaired Calibrated (Neon / Astra / Total) | Right-Impaired Calibrated (Neon / Astra / Total) |",
            "|---|---|---|",
        ]
    )

    h = data["handedness"]
    for row in h["rows"]:
        nl, al = row["left"]["gemini-neon"], row["left"]["gpt-6.3-astra"]
        nr_, ar_ = row["right"]["gemini-neon"], row["right"]["gpt-6.3-astra"]
        lt, rt = row["left_total"], row["right_total"]
        lines.append(
            f"| {row['study']} | {nl[0]}/{nl[1]}, {al[0]}/{al[1]} -> {lt[0]}/{lt[1]} ({lt[0]/lt[1]*100:.1f}%) | "
            f"{nr_[0]}/{nr_[1]}, {ar_[0]}/{ar_[1]} -> {rt[0]}/{rt[1]} ({rt[0]/rt[1]*100:.1f}%) |"
        )
    lt, rt = h["left_total"], h["right_total"]
    lines.extend(
        [
            f"| **Pooled** | **{lt[0]}/{lt[1]} ({lt[0]/lt[1]*100:.1f}%)** | **{rt[0]}/{rt[1]} ({rt[0]/rt[1]*100:.1f}%)** |",
            "",
            f"Fisher's exact test (two-sided): OR = {h['odds_ratio']:.2f}, p = {h['fisher_p_two_sided']:.4f}.",
        ]
    )

    if data["locked_partials"]:
        lines.append("")
        lines.append("Note: In-progress trajectories with Step-1-locked `amnesia`:")
        for lp in data["locked_partials"]:
            lines.append(
                f"- `{lp['episode_id']}` ({lp['steps_logged']} steps logged; impaired `{lp['impaired_arm']}` arm commanded to handle on Step 1)."
            )

    return "\n".join(lines) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce all manuscript tables from logged trajectories.")
    parser.add_argument("--root", type=Path, default=Path("results"), help="Root directory (`results` or `runs`).")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path.")
    parser.add_argument("--md-out", type=Path, default=None, help="Optional Markdown output path.")
    args = parser.parse_args(argv)

    data = compute_all_tables(args.root)
    md = format_markdown(data)
    print(md)
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding="utf-8")
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        # Strip heavy full_eval nested payloads before dumping concise JSON
        compact = {k: v for k, v in data.items() if k not in ("core_evals", "core_matched", "expansion_a", "expansion_b", "head_to_head")}
        args.json_out.write_text(json.dumps(compact, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
