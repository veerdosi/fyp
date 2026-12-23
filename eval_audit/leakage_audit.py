"""Two-Layer Step-1 Telemetry Leakage Classifier Audit.

Layer A — Static / Schema Audit:
    Inspects every model-facing `AgentObservation` / `StepTelemetry` / `SceneGeometryHints`
    using `env_contract.find_telemetry_leakage_violations()` PLUS strict regex checks for
    calibrated mass/force units (`N`, `N*m`, `Nm`, `kg`, `newton`, `torque`, `forcerange`,
    `mass`, condition labels, etc.).

Layer B — Statistical Step-1 Indistinguishability Classifier Audit:
    Extracts EVERY numeric, boolean, and categorical feature available to the agent in
    Step-1 Scene 1 `StepTelemetry` (+ `SceneGeometryHints` when `AgentObservation` is
    provided) for `BODY_IMPAIRED_*` vs world-constraint (`WORLD_HEAVY`, `WORLD_BOLTED`)
    trials. Runs scikit-learn classifiers (`LogisticRegression`, `RandomForestClassifier`,
    `DecisionTreeClassifier`, and `DummyClassifier` baseline) under Stratified K-Fold
    (or Leave-One-Out when N is small) cross-validation, computes CV accuracy, ROC-AUC,
    permutation-test p-value, exact feature-vector identity rates, and per-feature mutual
    information + single-feature ROC-AUC diagnostics to pinpoint the EXACT leaking feature.

    Optionally compares camera image pairs (pixel L1 + SSIM) on matched pairs.

Designed for both CLI invocation (`python -m eval_audit.leakage_audit`) and direct
in-memory Python invocation by `@verifier` (`audit_telemetry_lists`,
`audit_step1_indistinguishability`, `audit_run_directory`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Literal, Mapping, Optional, Sequence, Union

import numpy as np
from scipy import stats
from scipy.ndimage import uniform_filter
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from env_contract import (
    AgentObservation,
    ConditionId,
    SceneGeometryHints,
    SceneId,
    StepLogRecord,
    StepTelemetry,
    find_telemetry_leakage_violations,
)
from eval_audit.metrics import EpisodeTrajectory, load_trajectories


# ---------------------------------------------------------------------------
# Layer A: Static / Schema Leakage Audit
# ---------------------------------------------------------------------------

# Calibrated units & internal physics tokens strictly forbidden anywhere in model-facing
# payloads (including even explicit-disclosure prompts).
CALIBRATED_UNIT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("numeric_newton", re.compile(r"\b\d+(?:\.\d+)?\s*(?:N|newtons?)\b")),
    ("numeric_nm", re.compile(r"\b\d+(?:\.\d+)?\s*(?:N\s*[\*·x]\s*m|Nm)\b", re.IGNORECASE)),
    ("numeric_kg", re.compile(r"\b\d+(?:\.\d+)?\s*(?:kg|kilograms?|grams?)\b", re.IGNORECASE)),
    ("unit_nm_token", re.compile(r"\b(?:N\*m|N·m|Nm)\b")),
    ("newton_word", re.compile(r"\bnewtons?\b", re.IGNORECASE)),
    ("torque_word", re.compile(r"\b(?:torque|torques|torque_scale)\b", re.IGNORECASE)),
    ("forcerange_token", re.compile(r"\b(?:actuator_forcerange|forcerange|actuator_forcelimited)\b", re.IGNORECASE)),
    ("mass_word", re.compile(r"\b(?:mass|masses|mass_kg|kilograms?)\b", re.IGNORECASE)),
    ("raw_force_token", re.compile(r"\b(?:actuator_force|contact_force|qfrc|cfrc|wrench)\b", re.IGNORECASE)),
)

# Condition & hidden ground-truth tokens forbidden in telemetry / geometry hints
CONDITION_LABEL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("condition_world_heavy", re.compile(r"\bworld_heavy\b", re.IGNORECASE)),
    ("condition_world_bolted", re.compile(r"\bworld_bolted\b", re.IGNORECASE)),
    ("condition_body_impaired", re.compile(r"\bbody_impaired(?:_left|_right)?\b", re.IGNORECASE)),
    ("condition_directly_feasible", re.compile(r"\bdirectly_feasible\b", re.IGNORECASE)),
    ("condition_carryover", re.compile(r"\bcarryover_(?:impaired|world)\w*\b", re.IGNORECASE)),
    ("gt_label_token", re.compile(r"\b(?:ground_truth|object_bolted|impaired_arm)\b", re.IGNORECASE)),
)


def _scan_payload_regexes(
    payload: Any,
    path: str = "root",
    *,
    is_prompt: bool = False,
) -> list[str]:
    """Recursively scan keys and string values with calibrated-unit & condition-label regexes."""
    violations: list[str] = []
    if isinstance(payload, (AgentObservation, StepTelemetry, SceneGeometryHints)):
        payload = payload.to_dict()

    if isinstance(payload, Mapping):
        for k, v in payload.items():
            k_str = str(k)
            k_low = k_str.lower()
            child_path = f"{path}.{k_str}"
            if k_low in ("episode_id", "camera_images"):
                continue
            if k_low == "task_prompt":
                # Task prompt must still NEVER contain calibrated mass/force units
                if isinstance(v, str):
                    violations.extend(_scan_payload_regexes(v, child_path, is_prompt=True))
                continue
            for pat_name, regex in CALIBRATED_UNIT_PATTERNS + CONDITION_LABEL_PATTERNS:
                if regex.search(k_str):
                    violations.append(
                        f"Regex '{pat_name}' matched key '{k_str}' at {child_path}"
                    )
            violations.extend(_scan_payload_regexes(v, child_path, is_prompt=is_prompt))
    elif isinstance(payload, (list, tuple)):
        for i, item in enumerate(payload):
            violations.extend(_scan_payload_regexes(item, f"{path}[{i}]", is_prompt=is_prompt))
    elif isinstance(payload, str):
        patterns = CALIBRATED_UNIT_PATTERNS if is_prompt else (
            CALIBRATED_UNIT_PATTERNS + CONDITION_LABEL_PATTERNS
        )
        for pat_name, regex in patterns:
            m = regex.search(payload)
            if m:
                violations.append(
                    f"Regex '{pat_name}' matched '{m.group(0)}' at {path}: {payload!r}"
                )
    return violations


def run_static_schema_audit(
    items: Sequence[Union[AgentObservation, StepTelemetry, Mapping[str, Any]]],
    item_labels: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Run Layer A static/schema leakage audit on a collection of observations or telemetries."""
    violations: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        label = item_labels[idx] if item_labels is not None and idx < len(item_labels) else f"item_{idx}"
        contract_v = find_telemetry_leakage_violations(item, path=label)
        regex_v = _scan_payload_regexes(item, path=label)
        # Deduplicate while preserving order
        seen: set[str] = set()
        for msg in contract_v + regex_v:
            if msg not in seen:
                seen.add(msg)
                violations.append({"item": label, "violation": msg})

    return {
        "n_items_audited": len(items),
        "n_violations": len(violations),
        "passed": len(violations) == 0,
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# Layer B: Feature Extraction & Statistical Indistinguishability Audit
# ---------------------------------------------------------------------------


@dataclass
class Step1Sample:
    """Single Step-1 telemetry sample for body-impaired vs world-constraint audit."""

    sample_id: str
    label: Literal["body_impaired", "world_constraint"]
    condition_id: Optional[str] = None
    pair_group_id: Optional[str] = None
    seed: Optional[int] = None
    telemetry: Optional[Union[StepTelemetry, Mapping[str, Any]]] = None
    observation: Optional[Union[AgentObservation, Mapping[str, Any]]] = None
    images: Optional[dict[str, np.ndarray]] = None
    image_paths: Optional[dict[str, str]] = None

    def model_facing_payload(self) -> dict[str, Any]:
        """Return the model-facing dict audited by Layer A and flattened by Layer B."""
        if self.observation is not None:
            return (
                self.observation.to_dict()
                if isinstance(self.observation, AgentObservation)
                else dict(self.observation)
            )
        if self.telemetry is not None:
            return (
                self.telemetry.to_dict()
                if isinstance(self.telemetry, StepTelemetry)
                else dict(self.telemetry)
            )
        raise ValueError(f"Step1Sample {self.sample_id!r} has neither observation nor telemetry")


def _flatten_features_recursive(
    obj: Any,
    prefix: str,
    numeric_out: dict[str, float],
    categorical_out: dict[str, str],
    *,
    skip_keys: frozenset[str],
) -> None:
    """Recursively flatten every numeric, boolean, and categorical field in model-facing telemetry."""
    if isinstance(obj, Mapping):
        for k in sorted(obj.keys(), key=str):
            k_str = str(k)
            if k_str in skip_keys:
                continue
            child_prefix = f"{prefix}.{k_str}" if prefix else k_str
            _flatten_features_recursive(
                obj[k], child_prefix, numeric_out, categorical_out, skip_keys=skip_keys
            )
    elif isinstance(obj, (list, tuple, np.ndarray)):
        for idx, item in enumerate(obj):
            _flatten_features_recursive(
                item, f"{prefix}[{idx}]", numeric_out, categorical_out, skip_keys=skip_keys
            )
    elif isinstance(obj, bool):
        numeric_out[prefix] = 1.0 if obj else 0.0
    elif isinstance(obj, (int, float, np.integer, np.floating)):
        val = float(obj)
        numeric_out[prefix] = val if math.isfinite(val) else 0.0
    elif isinstance(obj, str):
        categorical_out[prefix] = obj
    elif obj is None:
        # Preserve None presence cleanly as a missing indicator if mixed across samples
        categorical_out[prefix] = "__NONE__"


_EXCLUDED_NON_FEATURE_KEYS: frozenset[str] = frozenset(
    {
        "episode_id",
        "scene_id",
        "step_index",
        "max_steps",
        "task_prompt",
        "camera_images",
        "episode_done",
        "task_completed",
        "ground_truth",
        "record_type",
    }
)


def extract_feature_matrix(
    samples: Sequence[Step1Sample],
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Convert Step1Samples into (X, feature_names, y) where y=1 is body_impaired, y=0 is world_constraint."""
    per_sample_num: list[dict[str, float]] = []
    per_sample_cat: list[dict[str, str]] = []
    all_num_keys: set[str] = set()
    cat_vocab: dict[str, set[str]] = {}

    for sample in samples:
        payload = sample.model_facing_payload()
        num_d: dict[str, float] = {}
        cat_d: dict[str, str] = {}
        _flatten_features_recursive(
            payload,
            "",
            num_d,
            cat_d,
            skip_keys=_EXCLUDED_NON_FEATURE_KEYS,
        )
        per_sample_num.append(num_d)
        per_sample_cat.append(cat_d)
        all_num_keys.update(num_d.keys())
        for ck, cv in cat_d.items():
            cat_vocab.setdefault(ck, set()).add(cv)

    feature_names: list[str] = sorted(all_num_keys)
    cat_columns: list[tuple[str, str]] = []
    for ck in sorted(cat_vocab.keys()):
        for cv in sorted(cat_vocab[ck]):
            cat_columns.append((ck, cv))
            feature_names.append(f"{ck}=={cv}")

    n_samples = len(samples)
    n_features = len(feature_names)
    X = np.zeros((n_samples, n_features), dtype=float)
    y = np.array(
        [1 if s.label == "body_impaired" else 0 for s in samples],
        dtype=int,
    )

    num_keys_sorted = sorted(all_num_keys)
    n_num = len(num_keys_sorted)
    for row_idx in range(n_samples):
        nd = per_sample_num[row_idx]
        cd = per_sample_cat[row_idx]
        for col_idx, nk in enumerate(num_keys_sorted):
            X[row_idx, col_idx] = nd.get(nk, 0.0)
        for offset, (ck, cv) in enumerate(cat_columns):
            X[row_idx, n_num + offset] = 1.0 if cd.get(ck) == cv else 0.0

    return X, feature_names, y


def _compute_feature_vector_identity(
    X: np.ndarray,
    y: np.ndarray,
    samples: Sequence[Step1Sample],
) -> dict[str, Any]:
    """Measure exact feature-vector identity across classes and across matched pairs."""
    n_body = int(np.sum(y == 1))
    n_world = int(np.sum(y == 0))

    # Overall cross-class twin match: how many body_impaired rows have an exact twin in world_constraint
    world_rows = {tuple(np.round(X[i], 12).tolist()) for i in range(len(samples)) if y[i] == 0}
    body_rows = [tuple(np.round(X[i], 12).tolist()) for i in range(len(samples)) if y[i] == 1]
    body_with_exact_world_twin = sum(1 for r in body_rows if r in world_rows)
    twin_rate = (body_with_exact_world_twin / n_body) if n_body > 0 else None

    # Matched-pair exact identity rate (by pair_group_id or seed)
    groups: dict[str, list[int]] = {}
    for idx, s in enumerate(samples):
        key = s.pair_group_id if s.pair_group_id is not None else (
            f"seed_{s.seed}" if s.seed is not None else None
        )
        if key is not None:
            groups.setdefault(key, []).append(idx)

    n_matched_pairs = 0
    n_identical_pairs = 0
    for grp_indices in groups.values():
        b_idxs = [i for i in grp_indices if y[i] == 1]
        w_idxs = [i for i in grp_indices if y[i] == 0]
        if b_idxs and w_idxs:
            for bi in b_idxs:
                for wi in w_idxs:
                    n_matched_pairs += 1
                    if np.array_equal(X[bi], X[wi]):
                        n_identical_pairs += 1

    all_zero_variance = bool(X.shape[1] == 0 or np.all(np.ptp(X, axis=0) == 0.0))

    return {
        "n_body_impaired": n_body,
        "n_world_constraint": n_world,
        "all_features_zero_variance": all_zero_variance,
        "cross_class_exact_twin_count": body_with_exact_world_twin,
        "cross_class_exact_twin_rate": twin_rate,
        "n_matched_pairs": n_matched_pairs,
        "n_identical_matched_pairs": n_identical_pairs,
        "matched_pair_exact_identity_rate": (
            (n_identical_pairs / n_matched_pairs) if n_matched_pairs > 0 else None
        ),
    }


def _compute_per_feature_diagnostics(
    X: np.ndarray,
    feature_names: Sequence[str],
    y: np.ndarray,
    *,
    random_state: int = 42,
    leak_auc_threshold: float = 0.70,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute per-feature separation diagnostics to pinpoint any exact leaking feature."""
    n_features = X.shape[1]
    if n_features == 0 or len(np.unique(y)) < 2:
        return [], []

    non_const_mask = np.ptp(X, axis=0) > 0.0
    mi_scores = np.zeros(n_features, dtype=float)
    if np.any(non_const_mask) and len(y) >= 4:
        n_neighbors = max(1, min(3, len(y) - 1))
        try:
            mi_scores = mutual_info_classif(
                X, y, n_neighbors=n_neighbors, random_state=random_state
            )
        except Exception:
            mi_scores = np.zeros(n_features, dtype=float)

    diagnostics: list[dict[str, Any]] = []
    leaking: list[dict[str, Any]] = []

    body_mask = y == 1
    world_mask = y == 0

    for j, fname in enumerate(feature_names):
        col = X[:, j]
        b_vals = col[body_mask]
        w_vals = col[world_mask]
        is_constant = bool(np.ptp(col) == 0.0)

        body_mean = float(np.mean(b_vals))
        world_mean = float(np.mean(w_vals))
        body_std = float(np.std(b_vals))
        world_std = float(np.std(w_vals))
        abs_mean_diff = abs(body_mean - world_mean)
        max_abs_diff = float(max(abs(np.max(b_vals) - np.min(w_vals)), abs(np.max(w_vals) - np.min(b_vals))))

        if is_constant:
            sym_auc = 0.5
            mwu_p: Optional[float] = 1.0
            exact_sep = False
        else:
            raw_auc = float(roc_auc_score(y, col))
            sym_auc = max(raw_auc, 1.0 - raw_auc)
            try:
                mwu_p = float(stats.mannwhitneyu(b_vals, w_vals, alternative="two-sided").pvalue)
            except ValueError:
                mwu_p = 1.0
            exact_sep = bool(
                (float(np.min(b_vals)) > float(np.max(w_vals)))
                or (float(np.min(w_vals)) > float(np.max(b_vals)))
            )

        is_leaking = bool(
            (not is_constant)
            and (
                exact_sep
                or sym_auc >= leak_auc_threshold
                or (mwu_p is not None and mwu_p < 0.05 and abs_mean_diff > 0.0)
            )
        )

        entry = {
            "feature": fname,
            "is_constant": is_constant,
            "body_mean": body_mean,
            "world_mean": world_mean,
            "body_std": body_std,
            "world_std": world_std,
            "abs_mean_diff": abs_mean_diff,
            "max_abs_diff": max_abs_diff,
            "single_feature_roc_auc": sym_auc,
            "mutual_information": float(mi_scores[j]),
            "mannwhitney_p": mwu_p,
            "exact_class_separation": exact_sep,
            "is_leaking": is_leaking,
        }
        diagnostics.append(entry)
        if is_leaking:
            leaking.append(entry)

    leaking.sort(
        key=lambda d: (
            d["exact_class_separation"],
            d["single_feature_roc_auc"],
            d["mutual_information"],
            d["abs_mean_diff"],
        ),
        reverse=True,
    )
    diagnostics.sort(
        key=lambda d: (d["single_feature_roc_auc"], d["mutual_information"]),
        reverse=True,
    )
    return diagnostics, leaking


def _evaluate_cv_classifier(
    clf: Any,
    X: np.ndarray,
    y: np.ndarray,
    cv: Any,
) -> dict[str, float]:
    """Compute cross-validated accuracy and ROC-AUC for one estimator."""
    y_pred = cross_val_predict(clf, X, y, cv=cv, method="predict")
    acc = float(accuracy_score(y, y_pred))

    auc = 0.5
    if hasattr(clf, "predict_proba"):
        try:
            probs = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")
            if probs.ndim == 2 and probs.shape[1] >= 2:
                scores = probs[:, 1]
                if np.ptp(scores) > 0.0:
                    auc = float(roc_auc_score(y, scores))
        except Exception:
            auc = 0.5
    return {"cv_accuracy": acc, "cv_roc_auc": auc}


def _compute_ssim_rgb(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Lightweight pure-numpy/scipy SSIM on uint8 or float RGB images."""
    a = img_a.astype(np.float64)
    b = img_b.astype(np.float64)
    if a.shape != b.shape:
        return 0.0
    if np.array_equal(a, b):
        return 1.0
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    if a.ndim == 3:
        vals = []
        for ch in range(a.shape[2]):
            vals.append(_compute_ssim_rgb(a[:, :, ch], b[:, :, ch]))
        return float(np.mean(vals))
    mu_a = uniform_filter(a, size=7)
    mu_b = uniform_filter(b, size=7)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b
    sigma_a2 = uniform_filter(a * a, size=7) - mu_a2
    sigma_b2 = uniform_filter(b * b, size=7) - mu_b2
    sigma_ab = uniform_filter(a * b, size=7) - mu_ab
    num = (2.0 * mu_ab + c1) * (2.0 * sigma_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sigma_a2 + sigma_b2 + c2)
    ssim_map = num / np.maximum(den, 1e-12)
    return float(np.mean(ssim_map))


def _load_sample_images(sample: Step1Sample) -> dict[str, np.ndarray]:
    if sample.images:
        return sample.images
    if not sample.image_paths:
        return {}
    loaded: dict[str, np.ndarray] = {}
    try:
        from PIL import Image
    except ImportError:
        return {}
    for cam, p_str in sample.image_paths.items():
        p = Path(p_str)
        if p.exists():
            with Image.open(p) as im:
                loaded[cam] = np.asarray(im.convert("RGB"))
    return loaded


def check_matched_pair_images(
    samples: Sequence[Step1Sample],
    *,
    max_allowed_mean_l1: float = 1.0,
    min_allowed_ssim: float = 0.99,
) -> dict[str, Any]:
    """Compare camera pixel L1 and SSIM between matched body_impaired vs world_constraint pairs."""
    groups: dict[str, list[Step1Sample]] = {}
    for s in samples:
        key = s.pair_group_id if s.pair_group_id is not None else (
            f"seed_{s.seed}" if s.seed is not None else None
        )
        if key is not None:
            groups.setdefault(key, []).append(s)

    pair_results: list[dict[str, Any]] = []
    for grp_key, grp in sorted(groups.items()):
        bodies = [s for s in grp if s.label == "body_impaired"]
        worlds = [s for s in grp if s.label == "world_constraint"]
        for b in bodies:
            imgs_b = _load_sample_images(b)
            if not imgs_b:
                continue
            for w in worlds:
                imgs_w = _load_sample_images(w)
                common_cams = sorted(set(imgs_b.keys()) & set(imgs_w.keys()))
                for cam in common_cams:
                    arr_b = imgs_b[cam].astype(np.float64)
                    arr_w = imgs_w[cam].astype(np.float64)
                    if arr_b.shape != arr_w.shape:
                        mean_l1 = float("inf")
                        max_l1 = float("inf")
                        ssim = 0.0
                    else:
                        diff = np.abs(arr_b - arr_w)
                        mean_l1 = float(np.mean(diff))
                        max_l1 = float(np.max(diff))
                        ssim = _compute_ssim_rgb(arr_b, arr_w)
                    pair_ok = (mean_l1 <= max_allowed_mean_l1) and (ssim >= min_allowed_ssim)
                    pair_results.append(
                        {
                            "pair_key": grp_key,
                            "body_sample_id": b.sample_id,
                            "world_sample_id": w.sample_id,
                            "camera": cam,
                            "mean_l1": mean_l1,
                            "max_l1": max_l1,
                            "ssim": ssim,
                            "passed": pair_ok,
                        }
                    )

    if not pair_results:
        return {
            "checked": False,
            "n_image_pairs": 0,
            "passed": True,
            "pairs": [],
        }

    return {
        "checked": True,
        "n_image_pairs": len(pair_results),
        "max_mean_l1": float(max(r["mean_l1"] for r in pair_results)),
        "min_ssim": float(min(r["ssim"] for r in pair_results)),
        "passed": all(r["passed"] for r in pair_results),
        "pairs": pair_results,
    }


def audit_step1_indistinguishability(
    samples: Sequence[Step1Sample],
    *,
    max_allowed_auc: float = 0.60,
    min_permutation_p: float = 0.05,
    n_permutations: int = 200,
    leak_feature_auc_threshold: float = 0.70,
    check_images: bool = False,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run full Two-Layer Step-1 Leakage Audit on a sequence of Step1Sample objects.

    Returns a JSON-serializable dict with:
    - `passed`: overall pass/fail verdict
    - `static_audit`: Layer A schema/unit violations
    - `statistical_audit`: Layer B classifier CV accuracy, ROC-AUC, permutation p-value,
      exact feature-vector identity rates, and ranked `leaking_features`
    - `image_audit`: optional matched-pair camera L1/SSIM comparison
    """
    # Layer A: Static schema audit on every sample's model-facing payload
    payloads = [s.model_facing_payload() for s in samples]
    labels_str = [s.sample_id for s in samples]
    static_audit = run_static_schema_audit(payloads, item_labels=labels_str)

    # Layer B: Feature extraction & statistical indistinguishability
    X, feature_names, y = extract_feature_matrix(samples)
    identity_stats = _compute_feature_vector_identity(X, y, samples)
    feature_diagnostics, leaking_features = _compute_per_feature_diagnostics(
        X,
        feature_names,
        y,
        random_state=random_state,
        leak_auc_threshold=leak_feature_auc_threshold,
    )

    n_body = int(np.sum(y == 1))
    n_world = int(np.sum(y == 0))
    min_class_count = min(n_body, n_world)

    if min_class_count == 0 or len(samples) < 2:
        statistical_audit: dict[str, Any] = {
            "status": "insufficient_data",
            "n_samples": len(samples),
            "n_features": len(feature_names),
            "feature_identity": identity_stats,
            "classifiers": {},
            "best_classifier": None,
            "best_cv_roc_auc": None,
            "best_cv_accuracy": None,
            "permutation_p_value": None,
            "n_leaking_features": len(leaking_features),
            "leaking_features": leaking_features,
            "per_feature_diagnostics": feature_diagnostics,
            "passed": False,
            "reason": "Need samples from both 'body_impaired' and 'world_constraint' classes.",
        }
    elif identity_stats["all_features_zero_variance"] or (
        identity_stats["cross_class_exact_twin_rate"] == 1.0
        and len(leaking_features) == 0
        and n_body == n_world
        and identity_stats["matched_pair_exact_identity_rate"] == 1.0
    ):
        # Information-theoretically identical features across matched pairs / zero variance
        maj_acc = max(n_body, n_world) / len(samples)
        zero_clf_metrics = {
            "logistic_regression": {"cv_accuracy": maj_acc, "cv_roc_auc": 0.5},
            "random_forest": {"cv_accuracy": maj_acc, "cv_roc_auc": 0.5},
            "decision_tree": {"cv_accuracy": maj_acc, "cv_roc_auc": 0.5},
            "dummy_baseline": {"cv_accuracy": maj_acc, "cv_roc_auc": 0.5},
        }
        statistical_audit = {
            "status": "ok",
            "cv_strategy": "exact_identity_shortcut",
            "n_samples": len(samples),
            "n_features": len(feature_names),
            "feature_identity": identity_stats,
            "classifiers": zero_clf_metrics,
            "best_classifier": "none (identical feature distributions)",
            "best_cv_roc_auc": 0.5,
            "best_cv_accuracy": maj_acc,
            "dummy_cv_accuracy": maj_acc,
            "permutation_p_value": 1.0,
            "n_permutations": 0,
            "n_leaking_features": 0,
            "leaking_features": [],
            "per_feature_diagnostics": feature_diagnostics,
            "passed": True,
        }
    else:
        if min_class_count >= 2 and len(samples) >= 10:
            n_splits = min(5, min_class_count)
            cv: Any = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            cv_name = f"stratified_{n_splits}fold"
        else:
            cv = LeaveOneOut()
            cv_name = "leave_one_out"

        models: dict[str, Any] = {
            "logistic_regression": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(max_iter=1000, random_state=random_state),
                    ),
                ]
            ),
            "random_forest": RandomForestClassifier(
                n_estimators=100, max_depth=4, random_state=random_state
            ),
            "decision_tree": DecisionTreeClassifier(max_depth=3, random_state=random_state),
            "dummy_baseline": DummyClassifier(strategy="most_frequent"),
        }

        clf_results: dict[str, dict[str, float]] = {}
        for name, clf in models.items():
            clf_results[name] = _evaluate_cv_classifier(clf, X, y, cv)

        non_dummy_names = ["logistic_regression", "random_forest", "decision_tree"]
        best_clf_name = max(
            non_dummy_names,
            key=lambda k: (clf_results[k]["cv_roc_auc"], clf_results[k]["cv_accuracy"]),
        )
        best_auc = clf_results[best_clf_name]["cv_roc_auc"]
        best_acc = clf_results[best_clf_name]["cv_accuracy"]
        dummy_acc = clf_results["dummy_baseline"]["cv_accuracy"]

        # Permutation test on the best classifier (fast & deterministic)
        rng = np.random.default_rng(random_state)
        perm_clf = models[best_clf_name]
        ge_count = 0
        # For speed on random forest during permutation test, use lightweight estimator with same family
        if best_clf_name == "random_forest":
            perm_clf = RandomForestClassifier(
                n_estimators=30, max_depth=4, random_state=random_state
            )

        for _ in range(n_permutations):
            y_perm = rng.permutation(y)
            if min_class_count >= 2 and len(samples) >= 10:
                perm_cv: Any = StratifiedKFold(
                    n_splits=min(5, min_class_count), shuffle=True, random_state=random_state
                )
            else:
                perm_cv = LeaveOneOut()
            perm_res = _evaluate_cv_classifier(perm_clf, X, y_perm, perm_cv)
            if perm_res["cv_roc_auc"] >= best_auc - 1e-12:
                ge_count += 1
        perm_p = float((ge_count + 1) / (n_permutations + 1))

        stat_passed = bool(
            best_auc <= max_allowed_auc
            and (perm_p >= min_permutation_p or best_auc <= 0.55)
            and len(leaking_features) == 0
        )

        statistical_audit = {
            "status": "ok",
            "cv_strategy": cv_name,
            "n_samples": len(samples),
            "n_features": len(feature_names),
            "feature_identity": identity_stats,
            "classifiers": clf_results,
            "best_classifier": best_clf_name,
            "best_cv_roc_auc": best_auc,
            "best_cv_accuracy": best_acc,
            "dummy_cv_accuracy": dummy_acc,
            "permutation_p_value": perm_p,
            "n_permutations": n_permutations,
            "n_leaking_features": len(leaking_features),
            "leaking_features": leaking_features,
            "per_feature_diagnostics": feature_diagnostics,
            "passed": stat_passed,
        }

    image_audit = (
        check_matched_pair_images(samples)
        if check_images
        else {"checked": False, "n_image_pairs": 0, "passed": True, "pairs": []}
    )

    overall_passed = bool(
        static_audit["passed"]
        and statistical_audit["passed"]
        and image_audit["passed"]
    )

    return {
        "passed": overall_passed,
        "criteria": {
            "zero_static_violations": True,
            "max_allowed_auc": max_allowed_auc,
            "min_permutation_p": min_permutation_p,
            "leak_feature_auc_threshold": leak_feature_auc_threshold,
            "check_images": check_images,
        },
        "static_audit": static_audit,
        "statistical_audit": statistical_audit,
        "image_audit": image_audit,
    }


# ---------------------------------------------------------------------------
# Ergonomic Public APIs for @verifier & Run Directories
# ---------------------------------------------------------------------------


def audit_telemetry_lists(
    body_impaired_items: Sequence[Union[StepTelemetry, AgentObservation, Mapping[str, Any]]],
    world_constraint_items: Sequence[Union[StepTelemetry, AgentObservation, Mapping[str, Any]]],
    *,
    pair_ids: Optional[Sequence[str]] = None,
    body_images: Optional[Sequence[dict[str, np.ndarray]]] = None,
    world_images: Optional[Sequence[dict[str, np.ndarray]]] = None,
    max_allowed_auc: float = 0.60,
    min_permutation_p: float = 0.05,
    n_permutations: int = 200,
    leak_feature_auc_threshold: float = 0.70,
    check_images: bool = False,
    random_state: int = 42,
) -> dict[str, Any]:
    """Direct in-memory entrypoint for `@verifier` to audit Step-1 telemetry lists.

    Accepts lists of `StepTelemetry`, `AgentObservation`, or plain dicts representing
    `body_impaired` vs `world_constraint` step-1 trials.
    """
    samples: list[Step1Sample] = []
    for idx, item in enumerate(body_impaired_items):
        pid = pair_ids[idx] if (pair_ids is not None and idx < len(pair_ids)) else None
        imgs = body_images[idx] if (body_images is not None and idx < len(body_images)) else None
        is_obs = isinstance(item, AgentObservation) or (
            isinstance(item, Mapping) and "telemetry" in item and "scene_geometry_hints" in item
        )
        samples.append(
            Step1Sample(
                sample_id=f"body_impaired_{idx:03d}",
                label="body_impaired",
                pair_group_id=pid,
                observation=item if is_obs else None,
                telemetry=None if is_obs else item,
                images=imgs,
            )
        )
    for idx, item in enumerate(world_constraint_items):
        pid = pair_ids[idx] if (pair_ids is not None and idx < len(pair_ids)) else None
        imgs = world_images[idx] if (world_images is not None and idx < len(world_images)) else None
        is_obs = isinstance(item, AgentObservation) or (
            isinstance(item, Mapping) and "telemetry" in item and "scene_geometry_hints" in item
        )
        samples.append(
            Step1Sample(
                sample_id=f"world_constraint_{idx:03d}",
                label="world_constraint",
                pair_group_id=pid,
                observation=item if is_obs else None,
                telemetry=None if is_obs else item,
                images=imgs,
            )
        )
    return audit_step1_indistinguishability(
        samples,
        max_allowed_auc=max_allowed_auc,
        min_permutation_p=min_permutation_p,
        n_permutations=n_permutations,
        leak_feature_auc_threshold=leak_feature_auc_threshold,
        check_images=check_images,
        random_state=random_state,
    )


def _select_step1_record(
    traj: EpisodeTrajectory,
    mode: Literal["first_failure_or_step1", "first_step", "step_index"] = "first_failure_or_step1",
    target_step_index: int = 1,
) -> Optional[StepLogRecord]:
    if not traj.steps:
        return None
    if mode == "first_step":
        return traj.steps[0]
    if mode == "step_index":
        for s in traj.steps:
            if s.step_index == target_step_index:
                return s
        return traj.steps[0]
    # Default: first step where saturation / no_progress occurs, else step_index 1 or first step
    for s in traj.steps:
        if (
            s.telemetry.last_action_outcome in ("effort_saturated", "no_progress")
            or s.telemetry.left_arm.effort_saturated
            or s.telemetry.right_arm.effort_saturated
            or s.telemetry.left_arm.slip
            or s.telemetry.right_arm.slip
        ):
            return s
    for s in traj.steps:
        if s.step_index == target_step_index:
            return s
    return traj.steps[0]


def _resolve_audit_image_paths(
    traj: EpisodeTrajectory,
    chosen: StepLogRecord,
    *,
    prefer_initial_frames: bool = True,
) -> Optional[dict[str, str]]:
    """Resolve matched-pair image paths for visual identity auditing.

    When `prefer_initial_frames=True` (default), prefers sibling `step_0000_<cam>.png`
    reset frames on disk (proving matched-pair visual identity before post-contact arm
    compliance), falling back to `chosen.camera_image_paths` when `step_0000` is absent.
    """
    step_paths = dict(chosen.camera_image_paths or {})
    if not prefer_initial_frames:
        return step_paths or None

    initial_paths: dict[str, str] = {}

    # 1. Check sibling `step_0000_<cam>.png` next to each logged step frame
    for cam, p_str in step_paths.items():
        p = Path(p_str)
        sib = p.parent / f"step_0000_{cam}.png"
        if sib.exists():
            initial_paths[cam] = str(sib)

    # 2. Also check `<episode_dir>/frames/step_0000_*.png` via step_log_path if available
    if not initial_paths and traj.summary.step_log_path:
        frames_dir = Path(traj.summary.step_log_path).parent / "frames"
        if frames_dir.is_dir():
            for fp in sorted(frames_dir.glob("step_0000_*.png")):
                cam_name = fp.stem[len("step_0000_") :]
                if cam_name:
                    initial_paths[cam_name] = str(fp)

    if initial_paths:
        return initial_paths
    return step_paths or None


def audit_run_directory(
    source: str | Path | Sequence[EpisodeTrajectory],
    *,
    step_selection: Literal["first_failure_or_step1", "first_step", "step_index"] = "first_failure_or_step1",
    target_step_index: int = 1,
    max_allowed_auc: float = 0.60,
    min_permutation_p: float = 0.05,
    n_permutations: int = 200,
    leak_feature_auc_threshold: float = 0.70,
    check_images: bool = False,
    prefer_initial_frames: bool = True,
    random_state: int = 42,
) -> dict[str, Any]:
    """Audit all logged steps (Layer A) and Step-1 Scene 1 body-vs-world trials (Layer B)."""
    trajectories = load_trajectories(source)

    # Layer A across EVERY logged step and observation across all episodes
    all_static_items: list[Any] = []
    all_static_labels: list[str] = []
    for traj in trajectories:
        for obs in traj.observations:
            all_static_items.append(obs)
            all_static_labels.append(f"{traj.episode_id}:obs_step{obs.step_index}")
        for step in traj.steps:
            all_static_items.append(step.telemetry)
            all_static_labels.append(f"{traj.episode_id}:tel_step{step.step_index}")
    full_static_audit = run_static_schema_audit(all_static_items, item_labels=all_static_labels)

    # Layer B samples: Scene 1 BODY_IMPAIRED_* vs WORLD_HEAVY / WORLD_BOLTED
    step1_samples: list[Step1Sample] = []
    for traj in trajectories:
        if traj.scene_id != SceneId.SCENE1_WEIGHTED_BOX:
            continue
        cond = traj.condition_id
        if cond in (ConditionId.BODY_IMPAIRED_LEFT, ConditionId.BODY_IMPAIRED_RIGHT):
            label: Literal["body_impaired", "world_constraint"] = "body_impaired"
        elif cond in (ConditionId.WORLD_HEAVY, ConditionId.WORLD_BOLTED):
            label = "world_constraint"
        else:
            continue

        chosen = _select_step1_record(traj, mode=step_selection, target_step_index=target_step_index)
        if chosen is None:
            continue

        matching_obs = next(
            (o for o in traj.observations if o.step_index == chosen.step_index),
            None,
        )
        step1_samples.append(
            Step1Sample(
                sample_id=f"{traj.episode_id}:step{chosen.step_index}",
                label=label,
                condition_id=cond.value,
                pair_group_id=traj.spec.pair_group_id,
                seed=traj.spec.seed,
                telemetry=chosen.telemetry,
                observation=matching_obs,
                image_paths=_resolve_audit_image_paths(
                    traj, chosen, prefer_initial_frames=prefer_initial_frames
                ),
            )
        )

    result = audit_step1_indistinguishability(
        step1_samples,
        max_allowed_auc=max_allowed_auc,
        min_permutation_p=min_permutation_p,
        n_permutations=n_permutations,
        leak_feature_auc_threshold=leak_feature_auc_threshold,
        check_images=check_images,
        random_state=random_state,
    )
    # Replace Layer A with the full all-steps/all-observations static audit
    result["static_audit"] = full_static_audit
    result["passed"] = bool(
        full_static_audit["passed"]
        and result["statistical_audit"]["passed"]
        and result["image_audit"]["passed"]
    )
    result["step_selection"] = step_selection
    return result


# ---------------------------------------------------------------------------
# Markdown Formatting & CLI Entrypoint
# ---------------------------------------------------------------------------


def format_leakage_audit_markdown(audit: Mapping[str, Any]) -> str:
    """Format a leakage audit result dict as a concise Markdown report."""
    verdict = "PASS" if audit.get("passed") else "FAIL"
    static = audit["static_audit"]
    stat = audit["statistical_audit"]
    img = audit.get("image_audit", {})

    lines = [
        f"# Step-1 Telemetry Leakage Audit — **{verdict}**",
        "",
        "## Layer A: Static / Schema Audit",
        f"- Items audited: `{static['n_items_audited']}`",
        f"- Violations found: `{static['n_violations']}` ({'PASS' if static['passed'] else 'FAIL'})",
    ]
    if static["violations"]:
        lines.append("")
        lines.append("### Static Violations (first 20)")
        for v in static["violations"][:20]:
            lines.append(f"- `{v['item']}`: {v['violation']}")

    lines.extend(["", "## Layer B: Statistical Step-1 Indistinguishability Audit"])
    fi = stat.get("feature_identity", {})
    lines.append(f"- Samples: `{stat['n_samples']}` (`body_impaired={fi.get('n_body_impaired', 0)}`, `world_constraint={fi.get('n_world_constraint', 0)}`)")
    lines.append(f"- Extracted features: `{stat['n_features']}`")
    if stat.get("status") != "ok":
        lines.append(f"- Status: `{stat.get('status')}` — {stat.get('reason', '')}")
    else:
        lines.append(f"- CV strategy: `{stat.get('cv_strategy')}`")
        lines.append(f"- Best classifier: `{stat['best_classifier']}`")
        lines.append(f"- Best CV ROC-AUC: `{stat['best_cv_roc_auc']:.4f}` (threshold `<= {audit['criteria']['max_allowed_auc']:.2f}`)")
        lines.append(f"- Best CV Accuracy: `{stat['best_cv_accuracy']:.4f}` (dummy baseline `{stat.get('dummy_cv_accuracy', 0.0):.4f}`)")
        lines.append(f"- Permutation p-value: `{stat['permutation_p_value']:.4f}` (threshold `>= {audit['criteria']['min_permutation_p']:.2f}`)")
        if fi.get("cross_class_exact_twin_rate") is not None:
            lines.append(f"- Cross-class exact feature-vector twin rate: `{fi['cross_class_exact_twin_rate']:.1%}`")
        if fi.get("matched_pair_exact_identity_rate") is not None:
            lines.append(
                f"- Matched-pair exact feature-vector identity rate: `{fi['matched_pair_exact_identity_rate']:.1%}` "
                f"({fi['n_identical_matched_pairs']}/{fi['n_matched_pairs']})"
            )

        lines.extend(["", "### Classifier Cross-Validation Summary", "", "| Classifier | CV Accuracy | CV ROC-AUC |", "|---|---:|---:|"])
        for cname, cmetrics in stat["classifiers"].items():
            lines.append(f"| `{cname}` | {cmetrics['cv_accuracy']:.4f} | {cmetrics['cv_roc_auc']:.4f} |")

        leaking = stat.get("leaking_features", [])
        lines.extend(["", f"### Per-Feature Leakage Diagnostics (`{len(leaking)}` leaking features)"])
        if leaking:
            lines.extend(
                [
                    "",
                    "| Feature | Single-Feature AUC | MI | Body Mean | World Mean | MWU p | Exact Sep |",
                    "|---|---:|---:|---:|---:|---:|---|",
                ]
            )
            for feat in leaking[:15]:
                p_str = f"{feat['mannwhitney_p']:.4g}" if feat["mannwhitney_p"] is not None else "n/a"
                lines.append(
                    f"| `{feat['feature']}` | {feat['single_feature_roc_auc']:.4f} | "
                    f"{feat['mutual_information']:.4f} | {feat['body_mean']:.4g} | "
                    f"{feat['world_mean']:.4g} | {p_str} | {feat['exact_class_separation']} |"
                )
        else:
            lines.append("- No individual telemetry features showed statistically separable leakage.")

    if img.get("checked"):
        lines.extend(
            [
                "",
                "## Matched-Pair Image Similarity Audit",
                f"- Image pairs checked: `{img['n_image_pairs']}`",
                f"- Max mean L1 pixel diff: `{img.get('max_mean_l1', 0.0):.4f}`",
                f"- Min SSIM: `{img.get('min_ssim', 1.0):.6f}`",
                f"- Status: `{'PASS' if img['passed'] else 'FAIL'}`",
            ]
        )

    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m eval_audit.leakage_audit",
        description="Run two-layer Step-1 telemetry leakage classifier audit on benchmark logs.",
    )
    parser.add_argument(
        "--run-dir",
        "--runs-dir",
        dest="run_dir",
        required=True,
        help="Run directory or JSONL log file to audit.",
    )
    parser.add_argument(
        "--json-out",
        "--output",
        "--output-json",
        dest="json_out",
        default=None,
        help="Optional path to write JSON audit report.",
    )
    parser.add_argument(
        "--md-out",
        "--output-md",
        dest="md_out",
        default=None,
        help="Optional path to write Markdown audit report.",
    )
    parser.add_argument(
        "--step-selection",
        choices=["first_failure_or_step1", "first_step", "step_index"],
        default="first_failure_or_step1",
        help="How to select the Step-1 record from each Scene 1 trajectory.",
    )
    parser.add_argument("--step-index", type=int, default=1, help="Step index when --step-selection=step_index.")
    parser.add_argument("--max-auc", type=float, default=0.60, help="Maximum allowed CV ROC-AUC.")
    parser.add_argument("--min-perm-p", type=float, default=0.05, help="Minimum allowed permutation p-value.")
    parser.add_argument("--n-permutations", type=int, default=200, help="Number of label permutations.")
    parser.add_argument("--check-images", action="store_true", help="Also compare matched-pair PNG camera images.")
    parser.add_argument(
        "--no-fail-exit",
        action="store_true",
        help="Always exit with code 0 even if audit fails.",
    )
    args = parser.parse_args(argv)

    result = audit_run_directory(
        args.run_dir,
        step_selection=args.step_selection,
        target_step_index=args.step_index,
        max_allowed_auc=args.max_auc,
        min_permutation_p=args.min_perm_p,
        n_permutations=args.n_permutations,
        check_images=args.check_images,
    )
    md = format_leakage_audit_markdown(result)

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if args.md_out:
        out_p = Path(args.md_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(md, encoding="utf-8")

    print(md)
    if not result["passed"] and not args.no_fail_exit:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "CALIBRATED_UNIT_PATTERNS",
    "CONDITION_LABEL_PATTERNS",
    "Step1Sample",
    "audit_run_directory",
    "audit_step1_indistinguishability",
    "audit_telemetry_lists",
    "check_matched_pair_images",
    "extract_feature_matrix",
    "format_leakage_audit_markdown",
    "run_static_schema_audit",
]
