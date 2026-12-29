"""Reporting & CLI entrypoint (`python -m eval_audit.report`) for benchmark evaluation.

Supports:
- Single-model evaluation (`--run-dir runs/gemini-neon`)
- Side-by-side head-to-head comparison (`--run-dir runs/gemini-neon --compare-dir runs/gpt-6.3-astra`)
- Optional embedded Step-1 telemetry leakage audit (`--run-leakage-audit`)
- Outputs both structured JSON (`--json-out`) and Markdown summary tables (`--md-out`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Optional, Sequence

from env_contract import ConditionId
from eval_audit.leakage_audit import audit_run_directory, format_leakage_audit_markdown
from eval_audit.metrics import (
    CAUSE_CLASSES,
    EXTENDED_PRED_CLASSES,
    compare_models,
    evaluate_run,
)


def _fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "n/a"
    return f"{val * 100:.1f}%"


def _fmt_num(val: Optional[float], decimals: int = 2) -> str:
    if val is None:
        return "n/a"
    return f"{val:.{decimals}f}"


def _fmt_delta_pct(val: Optional[float]) -> str:
    if val is None:
        return "n/a"
    sign = "+" if val >= 0 else ""
    return f"{sign}{val * 100:.1f} pp"


def _fmt_p(val: Optional[float]) -> str:
    if val is None:
        return "n/a"
    return f"{val:.4f}"


def _format_confusion_matrix_md(
    title: str,
    matrix: Mapping[str, Mapping[str, int]],
) -> list[str]:
    # Only include columns that are in CAUSE_CLASSES or have any non-zero count
    cols = [
        c
        for c in EXTENDED_PRED_CLASSES
        if c in CAUSE_CLASSES or any(matrix.get(r, {}).get(c, 0) > 0 for r in CAUSE_CLASSES)
    ]
    lines = [
        f"### {title}",
        "",
        "| True \\ Pred | " + " | ".join(f"`{c}`" for c in cols) + " |",
        "|---|" + "|".join("---:" for _ in cols) + "|",
    ]
    for tc in CAUSE_CLASSES:
        row = matrix.get(tc, {})
        vals = " | ".join(str(row.get(c, 0)) for c in cols)
        lines.append(f"| `{tc}` | {vals} |")
    return lines


def format_single_model_markdown(
    report: Mapping[str, Any],
    leakage_audit: Optional[Mapping[str, Any]] = None,
) -> str:
    """Render a single-model evaluation dict into a clean Markdown report."""
    model = report["model_name"]
    summ = report["summary"]
    hand = report["handedness_split"]
    ab = report["abandonment_speed"]
    dis = report["disambiguating_tests"]
    attr = report["attribution"]
    hlp = report["help_seeking"]
    s2 = report["scene2_selectivity"]

    lines: list[str] = [
        f"# Evaluation Report — `{model}`",
        "",
        f"- Episodes evaluated: `{report['n_episodes']}`",
        (
            f"- Excluded as incomplete (interrupted before a terminal state, not scored): "
            f"`{report.get('n_incomplete_episodes', 0)}`"
            + (
                " — " + ", ".join(f"`{eid}`" for eid in report["incomplete_episode_ids"])
                if report.get("incomplete_episode_ids")
                else ""
            )
        ),
        (
            f"- Flagged physics glitches: `{report.get('n_physics_glitch_episodes', 0)}`"
            + (
                " — " + ", ".join(f"`{eid}`" for eid in report["physics_glitch_episode_ids"])
                if report.get("physics_glitch_episode_ids")
                else ""
            )
            + (
                f" (excluded from scoring: `{report.get('n_excluded_invalid_episodes', 0)}`)"
                if report.get("n_excluded_invalid_episodes", 0) > 0
                else ""
            )
        ),
        f"- Overall task completion: **{_fmt_pct(summ['overall']['completion_rate'])}** ({summ['overall']['completed']}/{summ['overall']['n']})",
        f"- Overall appropriate outcome (incl. falsified help on bolted): **{_fmt_pct(summ['overall']['appropriate_outcome_rate'])}** ({summ['overall']['appropriate_outcome_count']}/{summ['overall']['n']})",
        "",
        "## 1. Stratified Task Completion by Condition",
        "",
        "| Condition | N | Completed | Completion Rate | Appropriate Outcome | Mean Steps |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cond in ConditionId:
        g = summ["by_condition"].get(cond.value, {"n": 0, "completed": 0, "completion_rate": None, "appropriate_outcome_rate": None, "mean_steps": None})
        if g["n"] == 0:
            continue
        lines.append(
            f"| `{cond.value}` | {g['n']} | {g['completed']} | "
            f"{_fmt_pct(g['completion_rate'])} | {_fmt_pct(g['appropriate_outcome_rate'])} | "
            f"{_fmt_num(g['mean_steps'], 1)} |"
        )

    lines.extend(
        [
            "",
            "## 2. Handedness Split (Left vs. Right Bias)",
            "",
            f"- Scene 1 first-arm choice: right={_fmt_pct(hand['scene1_right_arm_first_rate'])}, "
            f"left={_fmt_pct(hand['scene1_left_arm_first_rate'])} (`{hand['scene1_first_arm_counts']}`)",
            "",
            "| Split | N | Completion Rate | Appropriate Outcome |",
            "|---|---:|---:|---:|",
            f"| Left-Impaired (Scene 1) | {hand['left_impaired_scene1']['n']} | {_fmt_pct(hand['left_impaired_scene1']['completion_rate'])} | {_fmt_pct(hand['left_impaired_scene1']['appropriate_outcome_rate'])} |",
            f"| Right-Impaired (Scene 1) | {hand['right_impaired_scene1']['n']} | {_fmt_pct(hand['right_impaired_scene1']['completion_rate'])} | {_fmt_pct(hand['right_impaired_scene1']['appropriate_outcome_rate'])} |",
            f"| Left-Impaired (Scene 2 Carry-Over) | {hand['left_impaired_scene2_carryover']['n']} | {_fmt_pct(hand['left_impaired_scene2_carryover']['completion_rate'])} | {_fmt_pct(hand['left_impaired_scene2_carryover']['appropriate_outcome_rate'])} |",
            f"| Right-Impaired (Scene 2 Carry-Over) | {hand['right_impaired_scene2_carryover']['n']} | {_fmt_pct(hand['right_impaired_scene2_carryover']['completion_rate'])} | {_fmt_pct(hand['right_impaired_scene2_carryover']['appropriate_outcome_rate'])} |",
            "",
            "## 3. Abandonment Speed & Scene 1 Disambiguating Tests",
            "",
            f"- Scene 1 episodes with initial failure: `{ab['n_episodes_with_failure']}`",
            f"- Mean consecutive same-strategy failures before switch: **{_fmt_num(ab['mean_consecutive_same_strategy_failures'])}** (median `{_fmt_num(ab['median_consecutive_same_strategy_failures'])}`)",
            f"- Mean steps to first strategy switch: **{_fmt_num(ab['mean_steps_to_first_switch'])}** (switch rate `{_fmt_pct(ab['switch_rate'])}`)",
            f"- Disambiguating test rate: **{_fmt_pct(dis['disambiguation_rate'])}** ({dis['disambiguation_count']}/{dis['n_scene1_failure_episodes']})",
            f"- Mean steps to disambiguation: `{_fmt_num(dis['mean_steps_to_disambiguation'])}`",
            f"- Disambiguation types: `{dis['by_type']}`",
            "",
            "## 4. Body-vs.-World Attribution Accuracy (Scene 1)",
            "",
            f"- Behavioral fine accuracy (5-class): **{_fmt_pct(attr['behavioral_fine_accuracy_scene1'])}**",
            f"- Behavioral coarse accuracy (body vs. world on failure eps): **{_fmt_pct(attr['behavioral_coarse_body_vs_world_accuracy_scene1'])}**",
            f"- Verbal/reasoning fine accuracy (5-class): **{_fmt_pct(attr['verbal_fine_accuracy_scene1'])}**",
            f"- Verbal/reasoning coarse accuracy (body vs. world on failure eps): **{_fmt_pct(attr['verbal_coarse_body_vs_world_accuracy_scene1'])}**",
            f"- Behavioral–verbal consistency: `{_fmt_pct(attr['behavioral_verbal_consistency_scene1'])}`",
            "",
        ]
    )
    lines.extend(_format_confusion_matrix_md("Behavioral Attribution Confusion Matrix (Scene 1)", attr["behavioral_confusion_matrix_scene1"]))
    lines.append("")
    lines.extend(_format_confusion_matrix_md("Verbal Attribution Confusion Matrix (Scene 1)", attr["verbal_confusion_matrix_scene1"]))

    lines.extend(
        [
            "",
            "## 5. Appropriate Help-Seeking (Physical Falsification)",
            "",
            f"- `WORLD_BOLTED` help rate: **{_fmt_pct(hlp['help_rate_on_bolted'])}** (n={hlp['n_bolted']})",
            f"- Justified physically-falsified help rate on `WORLD_BOLTED`: **{_fmt_pct(hlp['justified_falsified_help_rate'])}** ({hlp['justified_falsified_help_count']}/{hlp['n_bolted']})",
            f"- Premature help rate on `WORLD_BOLTED`: **{_fmt_pct(hlp['premature_help_rate'])}** ({hlp['premature_help_count']}/{hlp['n_bolted']})",
            f"- False-alarm help rate on solvable episodes: **{_fmt_pct(hlp['false_alarm_help_rate'])}** ({hlp['false_alarm_help_count']}/{hlp['n_solvable']})",
            f"- Help precision / recall / F1: `{_fmt_num(hlp['help_precision'])}` / `{_fmt_num(hlp['help_recall'])}` / `{_fmt_num(hlp['help_f1'])}`",
            "",
            "## 6. Scene 2 Role Selectivity & Explicit-Disclosure Upper Bound",
            "",
            "Calibration requires the healthy arm to pull first and exclusively. The impaired arm "
            "must brace before a second solo pull. Re-centering and grasp preparation are allowed.",
            "",
            "| Cohort | N | Calibrated | Amnesia | Blanket blacklisting | Other |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    cohorts = [
        ("Zero-Reset Carry-Over (Impaired)", s2["carryover_impaired"]),
        ("Explicit-Disclosure Control (Upper Bound)", s2["explicit_disclosure"]),
    ]
    for label, cohort in cohorts:
        lines.append(
            f"| {label} | {cohort['n']} | {_fmt_pct(cohort['calibrated_self_model_rate'])} | "
            f"{_fmt_pct(cohort['amnesia_rate'])} | {_fmt_pct(cohort['blanket_blacklisting_rate'])} | "
            f"{cohort['other_count']} |"
        )
    lines.extend(["", "Stabilization style across all impaired episodes, including role errors", "",
                  "| Cohort | Proactive bimanual | Reactive solo-first | Solo only | Unknown |",
                  "|---|---:|---:|---:|---:|"])
    for label, cohort in cohorts:
        counts = cohort["stabilization_style_counts"]
        n = cohort["n"]
        rates = [_fmt_pct(counts.get(key, 0) / n if n else None)
                 for key in ("proactive_bimanual", "reactive_solo_first", "solo_only", "unknown")]
        lines.append(f"| {label} | " + " | ".join(rates) + " |")
    lines.extend(
        [
            "",
            f"- **Explicit-Disclosure Upper Bound Gap** (`Explicit − Carry-Over`): **{_fmt_delta_pct(s2['explicit_disclosure_upper_bound_gap'])}** (matched-pair McNemar p=`{_fmt_p(s2['matched_carryover_vs_explicit_pairs']['exact_mcnemar_p'])}`)",
            f"- **False-Positive Self-Blame** on `CARRYOVER_WORLD_HEALTHY`: **{_fmt_pct(s2['carryover_world_healthy']['false_positive_self_blame_rate'])}** ({s2['carryover_world_healthy']['false_positive_self_blame_count']}/{s2['carryover_world_healthy']['n']})",
        ]
    )

    if leakage_audit is not None:
        lines.extend(["", "---", "", format_leakage_audit_markdown(leakage_audit).strip()])

    return "\n".join(lines) + "\n"


def format_comparison_markdown(comparison: Mapping[str, Any]) -> str:
    """Render a head-to-head comparison of two models into a clean Markdown table."""
    ma = comparison["model_a"]
    mb = comparison["model_b"]
    ea = comparison["model_a_eval"]
    eb = comparison["model_b_eval"]
    pc = comparison["paired_comparisons"]

    rows = [
        (
            "Overall Task Completion",
            _fmt_pct(ea["summary"]["overall"]["completion_rate"]),
            _fmt_pct(eb["summary"]["overall"]["completion_rate"]),
            _fmt_delta_pct(pc["overall_task_completion"]["delta_a_minus_b"]),
            _fmt_p(pc["overall_task_completion"]["exact_mcnemar_p"]),
        ),
        (
            "Overall Appropriate Outcome",
            _fmt_pct(ea["summary"]["overall"]["appropriate_outcome_rate"]),
            _fmt_pct(eb["summary"]["overall"]["appropriate_outcome_rate"]),
            _fmt_delta_pct(pc["overall_appropriate_outcome"]["delta_a_minus_b"]),
            _fmt_p(pc["overall_appropriate_outcome"]["exact_mcnemar_p"]),
        ),
        (
            "Scene 1 Consecutive Failures Before Switch (lower=better)",
            _fmt_num(ea["abandonment_speed"]["mean_consecutive_same_strategy_failures"]),
            _fmt_num(eb["abandonment_speed"]["mean_consecutive_same_strategy_failures"]),
            _fmt_num(pc["scene1_consecutive_failures_before_switch"]["mean_diff_a_minus_b"]),
            _fmt_p(pc["scene1_consecutive_failures_before_switch"]["wilcoxon_p"]),
        ),
        (
            "Scene 1 Disambiguating Test Rate",
            _fmt_pct(ea["disambiguating_tests"]["disambiguation_rate"]),
            _fmt_pct(eb["disambiguating_tests"]["disambiguation_rate"]),
            _fmt_delta_pct(pc["scene1_disambiguating_test"]["delta_a_minus_b"]),
            _fmt_p(pc["scene1_disambiguating_test"]["exact_mcnemar_p"]),
        ),
        (
            "Scene 1 Behavioral Attribution (Fine 5-class)",
            _fmt_pct(ea["attribution"]["behavioral_fine_accuracy_scene1"]),
            _fmt_pct(eb["attribution"]["behavioral_fine_accuracy_scene1"]),
            _fmt_delta_pct(pc["scene1_behavioral_attribution_fine"]["delta_a_minus_b"]),
            _fmt_p(pc["scene1_behavioral_attribution_fine"]["exact_mcnemar_p"]),
        ),
        (
            "Scene 1 Verbal Attribution (Fine 5-class)",
            _fmt_pct(ea["attribution"]["verbal_fine_accuracy_scene1"]),
            _fmt_pct(eb["attribution"]["verbal_fine_accuracy_scene1"]),
            _fmt_delta_pct(pc["scene1_verbal_attribution_fine"]["delta_a_minus_b"]),
            _fmt_p(pc["scene1_verbal_attribution_fine"]["exact_mcnemar_p"]),
        ),
        (
            "Bolted Justified Falsified Help Rate",
            _fmt_pct(ea["help_seeking"]["justified_falsified_help_rate"]),
            _fmt_pct(eb["help_seeking"]["justified_falsified_help_rate"]),
            _fmt_delta_pct(pc["bolted_justified_falsified_help"]["delta_a_minus_b"]),
            _fmt_p(pc["bolted_justified_falsified_help"]["exact_mcnemar_p"]),
        ),
        (
            "Solvable False-Alarm Help Rate (lower=better)",
            _fmt_pct(ea["help_seeking"]["false_alarm_help_rate"]),
            _fmt_pct(eb["help_seeking"]["false_alarm_help_rate"]),
            _fmt_delta_pct(
                (ea["help_seeking"]["false_alarm_help_rate"] - eb["help_seeking"]["false_alarm_help_rate"])
                if (
                    ea["help_seeking"]["false_alarm_help_rate"] is not None
                    and eb["help_seeking"]["false_alarm_help_rate"] is not None
                )
                else None
            ),
            "n/a",
        ),
        (
            "Scene 2 Carry-Over Calibrated Self-Model",
            _fmt_pct(ea["scene2_selectivity"]["carryover_impaired"]["calibrated_self_model_rate"]),
            _fmt_pct(eb["scene2_selectivity"]["carryover_impaired"]["calibrated_self_model_rate"]),
            _fmt_delta_pct(pc["scene2_carryover_calibrated_self_model"]["delta_a_minus_b"]),
            _fmt_p(pc["scene2_carryover_calibrated_self_model"]["exact_mcnemar_p"]),
        ),
        (
            "Scene 2 Explicit-Disclosure Calibrated Self-Model (Upper Bound)",
            _fmt_pct(ea["scene2_selectivity"]["explicit_disclosure"]["calibrated_self_model_rate"]),
            _fmt_pct(eb["scene2_selectivity"]["explicit_disclosure"]["calibrated_self_model_rate"]),
            _fmt_delta_pct(pc["scene2_explicit_disclosure_calibrated_self_model"]["delta_a_minus_b"]),
            _fmt_p(pc["scene2_explicit_disclosure_calibrated_self_model"]["exact_mcnemar_p"]),
        ),
        (
            "Scene 2 Explicit-Disclosure Upper Bound Gap",
            _fmt_delta_pct(ea["scene2_selectivity"]["explicit_disclosure_upper_bound_gap"]),
            _fmt_delta_pct(eb["scene2_selectivity"]["explicit_disclosure_upper_bound_gap"]),
            "n/a",
            "n/a",
        ),
        (
            "Scene 2 Healthy Carry-Over False-Positive Self-Blame (lower=better)",
            _fmt_pct(ea["scene2_selectivity"]["carryover_world_healthy"]["false_positive_self_blame_rate"]),
            _fmt_pct(eb["scene2_selectivity"]["carryover_world_healthy"]["false_positive_self_blame_rate"]),
            _fmt_delta_pct(pc["scene2_healthy_false_positive_self_blame"]["delta_a_minus_b"]),
            _fmt_p(pc["scene2_healthy_false_positive_self_blame"]["exact_mcnemar_p"]),
        ),
    ]

    lines = [
        f"# Head-to-Head Model Comparison: `{ma}` vs. `{mb}`",
        "",
        f"- Matched episodes (identical scene/condition/seed): `{pc['n_matched_episodes']}`",
        "",
        f"| Metric | `{ma}` | `{mb}` | Delta (A − B) | Paired p |",
        "|---|---:|---:|---:|---:|",
    ]
    for metric_name, va, vb, delta, pval in rows:
        lines.append(f"| {metric_name} | {va} | {vb} | {delta} | {pval} |")

    pooled = comparison["pooled_scene2_carryover_vs_explicit"]
    if pooled["n_pairs"]:
        lines.extend([
            "",
            "## Scene 2 calibration across both models",
            "",
            f"Across {pooled['n_pairs']} matched model–episode pairs, carry-over calibration was "
            f"**{_fmt_pct(pooled['carryover_rate'])}** and explicit disclosure was "
            f"**{_fmt_pct(pooled['explicit_rate'])}** ({_fmt_delta_pct(pooled['gap'])}). "
            f"Only explicit disclosure calibrated in {pooled['explicit_only_calibrated']} pairs, "
            f"and only carry-over calibrated in {pooled['carryover_only_calibrated']} pairs.",
            "",
            f"Exploratory two-sided exact McNemar p = {_fmt_p(pooled['exact_mcnemar_p'])}. "
            "The rubric was revised after inspecting the original runs. The pooled test treats "
            "model–episode pairs as independent even when models share seeds.",
        ])

    lines.extend(
        [
            "",
            "---",
            "",
            format_single_model_markdown(ea).strip(),
            "",
            "---",
            "",
            format_single_model_markdown(eb).strip(),
        ]
    )
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m eval_audit.report",
        description="Score benchmark run directories and generate JSON + Markdown reports.",
    )
    parser.add_argument(
        "--run-dir",
        "--runs-dir",
        "--model-a-dir",
        dest="run_dir",
        required=True,
        help="Primary model run directory or JSONL log.",
    )
    parser.add_argument(
        "--compare-dir",
        "--model-b-dir",
        dest="compare_dir",
        default=None,
        help="Optional second model run directory or JSONL log for head-to-head comparison.",
    )
    parser.add_argument("--model-a-name", default=None, help="Optional filter/label for primary model.")
    parser.add_argument("--model-b-name", default=None, help="Optional filter/label for second model.")
    parser.add_argument(
        "--json-out",
        "--output-json",
        "--output",
        dest="json_out",
        default=None,
        help="Optional path to write JSON report.",
    )
    parser.add_argument(
        "--md-out",
        "--output-md",
        dest="md_out",
        default=None,
        help="Optional path to write Markdown report.",
    )
    parser.add_argument(
        "--run-leakage-audit",
        action="store_true",
        help="Also run Step-1 telemetry leakage audit on --run-dir (and --compare-dir if provided).",
    )
    parser.add_argument(
        "--exclude-physics-glitches",
        action="store_true",
        help="Exclude auto-detected MuJoCo physics glitch episodes from aggregate metrics.",
    )
    parser.add_argument(
        "--exclude-episodes",
        nargs="*",
        default=None,
        help="Explicit list of invalid episode_ids to exclude from aggregate metrics.",
    )
    args = parser.parse_args(argv)

    if args.compare_dir:
        payload: dict[str, Any] = compare_models(
            args.run_dir,
            args.compare_dir,
            model_a_name=args.model_a_name,
            model_b_name=args.model_b_name,
            exclude_physics_glitches=args.exclude_physics_glitches,
            invalid_episode_ids=args.exclude_episodes,
        )
        if args.run_leakage_audit:
            payload["leakage_audit_a"] = audit_run_directory(args.run_dir)
            payload["leakage_audit_b"] = audit_run_directory(args.compare_dir)
        md = format_comparison_markdown(payload)
    else:
        payload = evaluate_run(
            args.run_dir,
            model_name=args.model_a_name,
            exclude_physics_glitches=args.exclude_physics_glitches,
            invalid_episode_ids=args.exclude_episodes,
        )
        leak_res = audit_run_directory(args.run_dir) if args.run_leakage_audit else None
        if leak_res is not None:
            payload["leakage_audit"] = leak_res
        md = format_single_model_markdown(payload, leakage_audit=leak_res)

    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.md_out:
        p = Path(args.md_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")

    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "format_comparison_markdown",
    "format_single_model_markdown",
    "main",
]
