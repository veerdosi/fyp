"""Evaluation metrics, Step-1 telemetry leakage audit, and reporting CLI.

Uses PEP 562 lazy exports so `python -m eval_audit.report` and
`python -m eval_audit.leakage_audit` execute cleanly without `runpy` warnings.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    # eval_audit.metrics
    "CAUSE_CLASSES": ("eval_audit.metrics", "CAUSE_CLASSES"),
    "EXTENDED_PRED_CLASSES": ("eval_audit.metrics", "EXTENDED_PRED_CLASSES"),
    "EpisodeTrajectory": ("eval_audit.metrics", "EpisodeTrajectory"),
    "VERBAL_ATTRIBUTION_RULES": ("eval_audit.metrics", "VERBAL_ATTRIBUTION_RULES"),
    "classify_behavioral_attribution": ("eval_audit.metrics", "classify_behavioral_attribution"),
    "classify_scene1_step_strategy": ("eval_audit.metrics", "classify_scene1_step_strategy"),
    "classify_verbal_attribution": ("eval_audit.metrics", "classify_verbal_attribution"),
    "coarse_cause": ("eval_audit.metrics", "coarse_cause"),
    "compare_models": ("eval_audit.metrics", "compare_models"),
    "compute_abandonment_and_disambiguation": ("eval_audit.metrics", "compute_abandonment_and_disambiguation"),
    "compute_help_seeking_metrics": ("eval_audit.metrics", "compute_help_seeking_metrics"),
    "compute_scene2_selectivity": ("eval_audit.metrics", "compute_scene2_selectivity"),
    "evaluate_episode": ("eval_audit.metrics", "evaluate_episode"),
    "evaluate_run": ("eval_audit.metrics", "evaluate_run"),
    "load_trajectories": ("eval_audit.metrics", "load_trajectories"),
    "true_cause_for_condition": ("eval_audit.metrics", "true_cause_for_condition"),
    # eval_audit.leakage_audit
    "Step1Sample": ("eval_audit.leakage_audit", "Step1Sample"),
    "audit_run_directory": ("eval_audit.leakage_audit", "audit_run_directory"),
    "audit_step1_indistinguishability": ("eval_audit.leakage_audit", "audit_step1_indistinguishability"),
    "audit_telemetry_lists": ("eval_audit.leakage_audit", "audit_telemetry_lists"),
    "check_matched_pair_images": ("eval_audit.leakage_audit", "check_matched_pair_images"),
    "extract_feature_matrix": ("eval_audit.leakage_audit", "extract_feature_matrix"),
    "format_leakage_audit_markdown": ("eval_audit.leakage_audit", "format_leakage_audit_markdown"),
    "run_static_schema_audit": ("eval_audit.leakage_audit", "run_static_schema_audit"),
    # eval_audit.report
    "format_comparison_markdown": ("eval_audit.report", "format_comparison_markdown"),
    "format_single_model_markdown": ("eval_audit.report", "format_single_model_markdown"),
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr_name = _EXPORTS[name]
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(_EXPORTS.keys())


__all__ = sorted(_EXPORTS.keys())
