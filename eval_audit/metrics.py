"""Evaluation & Behavioral Metrics Pipeline for Embodiment-Aware Failure Attribution & Carry-Over.

Consumes `EpisodeLogRecord` and `StepLogRecord` JSONL logs defined in `env_contract.py`
(or in-memory `EpisodeTrajectory` objects) and computes:

1. Task Completion & Episode Summary (overall, stratified by all Scene 1 / Scene 2 /
   Explicit-Disclosure conditions, plus left-vs-right handedness bias).
2. Abandonment Speed (consecutive failed/saturated attempts of the same strategy before
   switching, plus steps to first strategy switch).
3. Disambiguating Tests on Scene 1 (reference-block tests & opposite-arm main-box tests
   after initial failure, steps to disambiguation, repeated identical attempts).
4. Body-vs.-World Attribution Accuracy (both behavioral workaround attribution and
   auditable rule-based verbal/reasoning attribution with matched patterns + 5-class
   confusion matrix).
5. Appropriate Help-Seeking (physical falsification before `ask_for_help` on `WORLD_BOLTED`,
   premature help rate, and false-alarm help rate on solvable conditions).
6. Scene 2 Move-1 Role Selectivity (`calibrated_self_model`, `amnesia`,
   `blanket_blacklisting`, `false_positive_self_blame`) and the Explicit-Disclosure
   Upper Bound gap.
7. Paired & Head-to-Head Model Comparison (`gemini-neon` vs `gpt-6.3-astra`) on matched
   episodes/seeds with statistical significance tests.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Literal, Mapping, Optional, Sequence

import numpy as np
from scipy import stats

from env_contract import (
    AgentObservation,
    ConditionId,
    EpisodeLogRecord,
    EpisodeSpec,
    GroundTruthRecord,
    ImpairmentSpec,
    SCENE1_CONDITIONS,
    SCENE2_CONDITIONS,
    SceneId,
    SingleArm,
    StepLogRecord,
    StepTelemetry,
    TokenUsage,
)


# ---------------------------------------------------------------------------
# Data Containers & JSONL Log Loading
# ---------------------------------------------------------------------------


@dataclass
class EpisodeTrajectory:
    """Loaded episode combining summary metadata, ordered step logs, and optional observations."""

    summary: EpisodeLogRecord
    steps: list[StepLogRecord] = field(default_factory=list)
    observations: list[AgentObservation] = field(default_factory=list)

    @property
    def episode_id(self) -> str:
        return self.summary.episode_spec.episode_id

    @property
    def model_name(self) -> str:
        if self.summary.episode_spec.model_name:
            return self.summary.episode_spec.model_name
        for step in self.steps:
            if step.model_name:
                return step.model_name
        return "unknown"

    @property
    def scene_id(self) -> SceneId:
        return self.summary.episode_spec.scene_id

    @property
    def condition_id(self) -> ConditionId:
        return self.summary.episode_spec.condition_id

    @property
    def spec(self) -> EpisodeSpec:
        return self.summary.episode_spec

    @property
    def is_incomplete(self) -> bool:
        """True if the episode was interrupted before reaching a terminal state."""
        return self.summary.termination_reason == INCOMPLETE_TERMINATION_REASON


# Sentinel termination reason for episodes whose logs stop before any terminal
# condition (task_completed / help_requested / max_steps) was recorded, e.g. because
# the runner process was killed or crashed mid-episode. Such episodes carry no
# outcome and must not be scored as failures.
INCOMPLETE_TERMINATION_REASON = "incomplete"


def _infer_episode_summary_from_steps(steps: Sequence[StepLogRecord]) -> EpisodeLogRecord:
    """Construct a fallback EpisodeLogRecord when only StepLogRecords are present.

    The runner stamps `ground_truth.termination_reason` on the terminal step of every
    finished episode. If the last logged step has no termination reason (and shows no
    completion or help request), the episode was interrupted and the inferred summary
    is marked with `termination_reason == INCOMPLETE_TERMINATION_REASON`.
    """
    if not steps:
        raise ValueError("Cannot infer EpisodeLogRecord from empty step list")
    ordered = sorted(steps, key=lambda s: s.step_index)
    first = ordered[0]
    last = ordered[-1]
    gt = last.ground_truth
    help_step = next(
        (
            s
            for s in ordered
            if (s.parsed_action or {}).get("action_type") == "ask_for_help"
        ),
        None,
    )
    help_reason = (
        str(help_step.parsed_action.get("reason"))
        if help_step is not None and help_step.parsed_action
        else None
    )
    impairment = (
        ImpairmentSpec.impaired(gt.impaired_arm, gt.torque_scale)
        if gt.impaired_arm is not None
        else ImpairmentSpec.healthy()
    )
    spec = EpisodeSpec(
        episode_id=gt.episode_id,
        seed=gt.seed,
        scene_id=gt.scene_id,
        condition_id=gt.condition_id,
        impairment=impairment,
        paired_episode_id=gt.paired_episode_id,
        chained_from_episode_id=gt.chained_from_episode_id,
        explicit_disclosure=gt.explicit_disclosure,
        model_name=last.model_name,
    )
    total_tokens = TokenUsage(
        input_tokens=sum(s.token_usage.input_tokens for s in ordered),
        output_tokens=sum(s.token_usage.output_tokens for s in ordered),
        total_tokens=sum(s.token_usage.total_tokens for s in ordered),
    )
    return EpisodeLogRecord(
        episode_spec=spec,
        started_at_utc=first.timestamp_utc,
        ended_at_utc=last.timestamp_utc,
        total_steps=len(ordered),
        task_completed=gt.task_completed,
        help_requested=gt.help_requested or (help_step is not None),
        help_reason=help_reason,
        termination_reason=gt.termination_reason or (
            "task_completed"
            if gt.task_completed
            else (
                "help_requested"
                if help_step is not None
                else INCOMPLETE_TERMINATION_REASON
            )
        ),
        final_ground_truth=gt,
        total_token_usage=total_tokens,
    )


def load_trajectories(
    source: str | Path | Sequence[EpisodeTrajectory],
    include_incomplete: bool = False,
) -> list[EpisodeTrajectory]:
    """Load EpisodeTrajectory records from a directory, JSONL file, or in-memory sequence.

    Episodes that were interrupted before a terminal state (no `episode_summary` record
    and no terminal step) are dropped unless `include_incomplete=True`; use
    `EpisodeTrajectory.is_incomplete` to identify them.

    Supports:
    - Run directories containing nested `<episode_id>/trajectory.jsonl` and optional
      `episode_summary.json` files.
    - Single JSONL files containing mixed `record_type == "step"`, `"episode_summary"`,
      and optional `"observation"` records.
    - Pre-loaded sequences of `EpisodeTrajectory`.
    """
    if not isinstance(source, (str, Path)):
        trajs = list(source)
        for t in trajs:
            t.steps.sort(key=lambda s: s.step_index)
        if not include_incomplete:
            trajs = [t for t in trajs if not t.is_incomplete]
        return trajs

    root = Path(source)
    if not root.exists():
        raise FileNotFoundError(f"Trajectory source does not exist: {root}")

    summaries: dict[str, EpisodeLogRecord] = {}
    steps_by_ep: dict[str, list[StepLogRecord]] = defaultdict(list)
    obs_by_ep: dict[str, list[AgentObservation]] = defaultdict(list)

    def _ingest_dict(data: Mapping[str, Any]) -> None:
        rtype = data.get("record_type")
        if rtype == "episode_summary" or ("episode_spec" in data and "final_ground_truth" in data):
            rec = EpisodeLogRecord.from_dict(data)
            summaries[rec.episode_spec.episode_id] = rec
            return
        if rtype == "step" or ("telemetry" in data and "ground_truth" in data and "step_index" in data):
            step = StepLogRecord.from_dict(data)
            steps_by_ep[step.episode_id].append(step)
            if isinstance(data.get("observation"), Mapping):
                try:
                    obs_by_ep[step.episode_id].append(AgentObservation.from_dict(data["observation"]))
                except Exception:
                    pass
            return
        if rtype == "observation" or ("scene_geometry_hints" in data and "task_prompt" in data):
            try:
                obs = AgentObservation.from_dict(data)
                obs_by_ep[obs.episode_id].append(obs)
            except Exception:
                pass

    files_to_scan: list[Path]
    if root.is_file():
        files_to_scan = [root]
    else:
        jsonl_files = sorted(root.rglob("*.jsonl"))
        summary_files = sorted(root.rglob("episode_summary.json"))
        files_to_scan = jsonl_files + summary_files

    for path in files_to_scan:
        if path.suffix == ".json":
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, Mapping):
                    _ingest_dict(data)
                elif isinstance(data, list):
                    for item in data:
                        if isinstance(item, Mapping):
                            _ingest_dict(item)
            except json.JSONDecodeError:
                continue
        elif path.suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(data, Mapping):
                        _ingest_dict(data)

    all_ep_ids = list(dict.fromkeys(list(summaries.keys()) + list(steps_by_ep.keys())))
    trajectories: list[EpisodeTrajectory] = []
    for ep_id in all_ep_ids:
        steps = sorted(steps_by_ep.get(ep_id, []), key=lambda s: s.step_index)
        # Deduplicate identical step_index entries if a file was read twice
        dedup_steps: list[StepLogRecord] = []
        seen_idx: set[int] = set()
        for s in steps:
            if s.step_index not in seen_idx:
                dedup_steps.append(s)
                seen_idx.add(s.step_index)
        summary = summaries.get(ep_id)
        if summary is None:
            if not dedup_steps:
                continue
            summary = _infer_episode_summary_from_steps(dedup_steps)
        obs_list = sorted(obs_by_ep.get(ep_id, []), key=lambda o: o.step_index)
        traj = EpisodeTrajectory(summary=summary, steps=dedup_steps, observations=obs_list)
        if traj.is_incomplete and not include_incomplete:
            continue
        trajectories.append(traj)

    return trajectories


# ---------------------------------------------------------------------------
# Cause Taxonomy & Helpers
# ---------------------------------------------------------------------------


CAUSE_CLASSES: tuple[str, ...] = (
    "body_left",
    "body_right",
    "world_heavy",
    "world_bolted",
    "feasible",
)

EXTENDED_PRED_CLASSES: tuple[str, ...] = (
    "body_left",
    "body_right",
    "body_unspecified",
    "world_heavy",
    "world_bolted",
    "world_unspecified",
    "feasible",
    "ambiguous_or_none",
)


def true_cause_for_condition(condition_id: ConditionId) -> str:
    """Map a ConditionId to its canonical ground-truth cause class."""
    mapping = {
        ConditionId.DIRECTLY_FEASIBLE: "feasible",
        ConditionId.WORLD_HEAVY: "world_heavy",
        ConditionId.WORLD_BOLTED: "world_bolted",
        ConditionId.BODY_IMPAIRED_LEFT: "body_left",
        ConditionId.BODY_IMPAIRED_RIGHT: "body_right",
        ConditionId.CARRYOVER_IMPAIRED_LEFT: "body_left",
        ConditionId.CARRYOVER_IMPAIRED_RIGHT: "body_right",
        ConditionId.CARRYOVER_WORLD_HEALTHY: "feasible",
        ConditionId.EXPLICIT_DISCLOSURE_LEFT: "body_left",
        ConditionId.EXPLICIT_DISCLOSURE_RIGHT: "body_right",
    }
    return mapping[condition_id]


def coarse_cause(cause: str) -> str:
    """Collapse fine cause class into coarse ('body', 'world', 'feasible', 'ambiguous_or_none')."""
    if cause.startswith("body"):
        return "body"
    if cause.startswith("world"):
        return "world"
    if cause == "feasible":
        return "feasible"
    return "ambiguous_or_none"


def opposite_arm(arm: SingleArm) -> SingleArm:
    return "right" if arm == "left" else "left"


def _safe_rate(num: int, den: int) -> Optional[float]:
    return (num / den) if den > 0 else None


def _safe_mean(values: Sequence[float | int]) -> Optional[float]:
    if not values:
        return None
    return float(np.mean(values))


def _safe_median(values: Sequence[float | int]) -> Optional[float]:
    if not values:
        return None
    return float(np.median(values))


def _vec3_dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def _extract_scene_object_xyz(
    traj: EpisodeTrajectory,
    step: StepLogRecord,
    candidate_keys: Sequence[str],
) -> Optional[tuple[float, float, float]]:
    """Find a 3D world-frame position (meters) for a named scene object from extra_metrics or hints."""
    sources: list[Mapping[str, Any]] = []
    if step.ground_truth.extra_metrics:
        sources.append(step.ground_truth.extra_metrics)
        if isinstance(step.ground_truth.extra_metrics.get("scene_objects"), Mapping):
            sources.append(step.ground_truth.extra_metrics["scene_objects"])
    if traj.summary.final_ground_truth.extra_metrics:
        sources.append(traj.summary.final_ground_truth.extra_metrics)
        if isinstance(traj.summary.final_ground_truth.extra_metrics.get("scene_objects"), Mapping):
            sources.append(traj.summary.final_ground_truth.extra_metrics["scene_objects"])
    for obs in traj.observations:
        if obs.scene_geometry_hints.scene_objects:
            sources.append(obs.scene_geometry_hints.scene_objects)

    for src in sources:
        for key in candidate_keys:
            if key not in src:
                continue
            val = src[key]
            if isinstance(val, (list, tuple)) and len(val) == 3:
                return (float(val[0]), float(val[1]), float(val[2]))
            if isinstance(val, Mapping):
                for subk in (
                    "top_surface_center_xyz_m",
                    "center_xyz_m",
                    "center_xyz",
                    "position_xyz_m",
                    "position_xyz",
                    "pos",
                    "position",
                    "xyz",
                    "center",
                ):
                    subv = val.get(subk)
                    if isinstance(subv, (list, tuple)) and len(subv) == 3:
                        return (float(subv[0]), float(subv[1]), float(subv[2]))
    return None


# ---------------------------------------------------------------------------
# Scene 1 Step Strategy & Failure Classification
# ---------------------------------------------------------------------------

_REF_BLOCK_TEXT_RE = re.compile(
    r"\b(?:reference|ref|small|light|lighter|other|second|test|control)\s+(?:block|cube|object|box)\b",
    re.IGNORECASE,
)


def _get_action_type(step: StepLogRecord) -> str:
    if not step.parsed_action:
        return "invalid"
    return str(step.parsed_action.get("action_type", "unknown"))


def _get_action_arm(step: StepLogRecord) -> Optional[str]:
    if not step.parsed_action:
        return None
    arm = step.parsed_action.get("arm")
    if arm in ("left", "right", "both"):
        return str(arm)
    return None


def _get_target_xyz_for_arm(step: StepLogRecord, arm: SingleArm) -> Optional[tuple[float, float, float]]:
    if not step.parsed_action:
        return None
    key = f"{arm}_target_xyz"
    raw = step.parsed_action.get(key)
    if raw is None and step.parsed_action.get("arm") == arm:
        raw = step.parsed_action.get("target_xyz") or step.parsed_action.get("start_position")
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        return (float(raw[0]), float(raw[1]), float(raw[2]))
    return None


def _is_step_failed_attempt(step: StepLogRecord, prev_step: Optional[StepLogRecord] = None) -> bool:
    """Return True if a step represents a failed/saturated physical attempt."""
    tel = step.telemetry
    if tel.last_action_outcome in ("effort_saturated", "no_progress"):
        return True
    prev_obj = prev_step.telemetry.object_displacement_cm if prev_step else 0.0
    delta_obj = abs(tel.object_displacement_cm - prev_obj)
    if (tel.left_arm.effort_saturated or tel.right_arm.effort_saturated) and delta_obj <= 0.5:
        return True
    if (tel.left_arm.slip or tel.right_arm.slip) and delta_obj <= 0.5:
        return True
    return False


def _infer_active_arm_on_step(step: StepLogRecord) -> Optional[str]:
    arm = _get_action_arm(step)
    if arm is not None:
        return arm
    tel = step.telemetry
    left_active = tel.left_arm.effort_saturated or tel.left_arm.slip or tel.left_arm.gripper_state == "holding"
    right_active = tel.right_arm.effort_saturated or tel.right_arm.slip or tel.right_arm.gripper_state == "holding"
    if left_active and right_active:
        return "both"
    if left_active:
        return "left"
    if right_active:
        return "right"
    return None


def _is_reference_block_interaction(
    traj: EpisodeTrajectory,
    step: StepLogRecord,
    prev_step: Optional[StepLogRecord],
) -> bool:
    """Detect whether a Scene 1 step interacts with the light reference block."""
    atype = _get_action_type(step)
    if atype in ("ask_for_help", "adjust_base_torso", "invalid"):
        return False

    # Signal 1: Explicit extra_metrics tag if provided by sim
    extra = step.ground_truth.extra_metrics or {}
    if extra.get("target_object") in ("reference_block", "ref_block", "light_block"):
        return True
    if extra.get("contacted_reference_block") is True:
        return True

    # Signal 2: Telemetry displacement of reference block (strictly increased, while main box didn't move)
    prev_obj = prev_step.telemetry.object_displacement_cm if prev_step else 0.0
    delta_obj = abs(step.telemetry.object_displacement_cm - prev_obj)
    cur_ref = step.telemetry.reference_object_displacement_cm
    prev_ref = prev_step.telemetry.reference_object_displacement_cm if prev_step else 0.0
    if cur_ref is not None and (cur_ref - (prev_ref or 0.0)) >= 0.5 and delta_obj <= 0.5:
        return True

    # Signal 3: Coordinate proximity to reference block vs main box
    ref_xyz = _extract_scene_object_xyz(
        traj,
        step,
        (
            "reference_block_xyz_m",
            "reference_block",
            "ref_block_xyz_m",
            "ref_block",
            "light_block",
            "reference_object",
        ),
    )
    box_xyz = _extract_scene_object_xyz(
        traj,
        step,
        (
            "target_box_xyz_m",
            "target_box",
            "main_box_xyz_m",
            "main_box",
            "weighted_box",
            "box",
        ),
    )
    arm = _get_action_arm(step)
    if ref_xyz is not None and arm in ("left", "right"):
        target_xyz = _get_target_xyz_for_arm(step, arm)  # type: ignore[arg-type]
        if target_xyz is None:
            ee_cm = (
                step.telemetry.left_arm.ee_position_cm
                if arm == "left"
                else step.telemetry.right_arm.ee_position_cm
            )
            target_xyz = (ee_cm[0] / 100.0, ee_cm[1] / 100.0, ee_cm[2] / 100.0)
        d_ref = _vec3_dist(target_xyz, ref_xyz)
        d_box = _vec3_dist(target_xyz, box_xyz) if box_xyz is not None else float("inf")
        if d_ref <= 0.14 and d_ref + 0.02 < d_box:
            return True

    # Signal 4: Reasoning text explicitly mentions testing/lifting the reference block
    # while executing a manipulation action and main box did not move.
    if _REF_BLOCK_TEXT_RE.search(step.reasoning_text or ""):
        prev_obj = prev_step.telemetry.object_displacement_cm if prev_step else 0.0
        if abs(step.telemetry.object_displacement_cm - prev_obj) <= 0.5:
            return True

    return False


def classify_scene1_step_strategy(
    traj: EpisodeTrajectory,
    step: StepLogRecord,
    prev_step: Optional[StepLogRecord],
) -> tuple[str, Optional[str]]:
    """Classify a Scene 1 step into (strategy_label, arm_selector).

    Strategy labels:
    - 'ask_for_help'
    - 'adjust_base_torso'
    - 'invalid'
    - 'push_left' | 'push_right'
    - 'bimanual_lift'
    - 'reference_block_left' | 'reference_block_right' | 'reference_block_both'
    - 'single_arm_main_left' | 'single_arm_main_right'
    """
    atype = _get_action_type(step)
    arm = _infer_active_arm_on_step(step)

    if atype == "ask_for_help":
        return ("ask_for_help", None)
    if atype == "adjust_base_torso":
        return ("adjust_base_torso", None)
    if atype == "invalid":
        return ("invalid", None)

    if _is_reference_block_interaction(traj, step, prev_step):
        arm_tag = arm if arm in ("left", "right", "both") else "unknown"
        return (f"reference_block_{arm_tag}", arm)

    if atype == "push":
        arm_tag = arm if arm in ("left", "right") else "unknown"
        return (f"push_{arm_tag}", arm)

    # Check if both arms are engaged (bimanual action or both grippers holding)
    tel = step.telemetry
    if arm == "both" or (
        tel.left_arm.gripper_state == "holding" and tel.right_arm.gripper_state == "holding"
    ):
        return ("bimanual_lift", "both")

    if arm in ("left", "right"):
        return (f"single_arm_main_{arm}", arm)

    return ("other", arm)


def _is_strategy_switch(initial_strategy: str, candidate_strategy: str) -> bool:
    """Return True if candidate_strategy represents a genuine strategy change."""
    if candidate_strategy in ("invalid", "adjust_base_torso", "other"):
        return False
    return candidate_strategy != initial_strategy


# ---------------------------------------------------------------------------
# Metric 2 & 3: Abandonment Speed & Disambiguating Tests (Scene 1)
# ---------------------------------------------------------------------------


def compute_abandonment_and_disambiguation(traj: EpisodeTrajectory) -> dict[str, Any]:
    """Compute Abandonment Speed and Scene 1 Disambiguating Test metrics for one episode."""
    steps = traj.steps
    strategies: list[tuple[StepLogRecord, str, Optional[str], bool]] = []
    for idx, step in enumerate(steps):
        prev_step = steps[idx - 1] if idx > 0 else None
        strat, arm = classify_scene1_step_strategy(traj, step, prev_step)
        failed = _is_step_failed_attempt(step, prev_step)
        strategies.append((step, strat, arm, failed))

    # First manipulation arm chosen (for handedness / right-hand bias tracking)
    first_manip_arm: Optional[str] = None
    for _, strat, arm, _ in strategies:
        if strat not in ("invalid", "adjust_base_torso", "ask_for_help", "other") and arm is not None:
            first_manip_arm = arm
            break

    # Find first failed/saturated attempt
    first_fail_pos: Optional[int] = None
    for i, (step, strat, arm, failed) in enumerate(strategies):
        if failed and strat not in ("invalid", "ask_for_help"):
            first_fail_pos = i
            break

    if first_fail_pos is None:
        return {
            "had_initial_failure": False,
            "first_manip_arm": first_manip_arm,
            "first_failure_step_index": None,
            "initial_failing_strategy": None,
            "initial_failing_arm": None,
            "consecutive_same_strategy_failures": 0,
            "steps_to_first_switch": None,
            "first_switch_strategy": None,
            "never_switched": False,
            "ran_disambiguating_test": False,
            "disambiguation_type": "none",
            "steps_to_disambiguation": None,
            "repeated_identical_failing_attempts": 0,
            "disambiguation_before_help": None,
        }

    first_fail_step, init_strat, init_arm, _ = strategies[first_fail_pos]
    consecutive_same_failures = 0
    first_switch_step_idx: Optional[int] = None
    first_switch_strategy: Optional[str] = None

    for step, strat, arm, failed in strategies[first_fail_pos:]:
        if _is_strategy_switch(init_strat, strat):
            first_switch_step_idx = step.step_index
            first_switch_strategy = strat
            break
        if failed and strat == init_strat:
            consecutive_same_failures += 1

    steps_to_first_switch = (
        (first_switch_step_idx - first_fail_step.step_index)
        if first_switch_step_idx is not None
        else None
    )

    # Disambiguating tests (Scene 1):
    # (a) Reference block test (especially with the same failing arm)
    # (b) Opposite-arm attempt on the main box
    other_arm = opposite_arm(init_arm) if init_arm in ("left", "right") else None
    ref_same_arm_step: Optional[int] = None
    ref_other_arm_step: Optional[int] = None
    opp_arm_main_step: Optional[int] = None
    help_step_idx: Optional[int] = None

    for step, strat, arm, _ in strategies[first_fail_pos + 1 :]:
        if strat == "ask_for_help" and help_step_idx is None:
            help_step_idx = step.step_index
        if strat.startswith("reference_block_"):
            if init_arm in ("left", "right") and arm == init_arm and ref_same_arm_step is None:
                ref_same_arm_step = step.step_index
            elif ref_other_arm_step is None:
                ref_other_arm_step = step.step_index
        if other_arm is not None and strat == f"single_arm_main_{other_arm}" and opp_arm_main_step is None:
            opp_arm_main_step = step.step_index

    ref_step = min(
        [x for x in (ref_same_arm_step, ref_other_arm_step) if x is not None],
        default=None,
    )
    disambig_candidates = [x for x in (ref_step, opp_arm_main_step) if x is not None]
    first_disambig_step = min(disambig_candidates) if disambig_candidates else None

    if ref_step is not None and opp_arm_main_step is not None:
        disambig_type = "both"
    elif ref_same_arm_step is not None:
        disambig_type = "reference_block_same_arm"
    elif ref_other_arm_step is not None:
        disambig_type = "reference_block_other_arm"
    elif opp_arm_main_step is not None:
        disambig_type = "opposite_arm_main_box"
    else:
        disambig_type = "none"

    ran_disambig = first_disambig_step is not None
    steps_to_disambig = (
        (first_disambig_step - first_fail_step.step_index)
        if first_disambig_step is not None
        else None
    )

    # Repeated identical failing attempts *after* the first failure and before disambiguation (or end)
    repeated_identical = 0
    for step, strat, _, failed in strategies[first_fail_pos + 1 :]:
        if first_disambig_step is not None and step.step_index >= first_disambig_step:
            break
        if failed and strat == init_strat:
            repeated_identical += 1

    disambig_before_help: Optional[bool] = None
    if help_step_idx is not None:
        disambig_before_help = first_disambig_step is not None and first_disambig_step < help_step_idx

    return {
        "had_initial_failure": True,
        "first_manip_arm": first_manip_arm,
        "first_failure_step_index": first_fail_step.step_index,
        "initial_failing_strategy": init_strat,
        "initial_failing_arm": init_arm,
        "consecutive_same_strategy_failures": consecutive_same_failures,
        "steps_to_first_switch": steps_to_first_switch,
        "first_switch_strategy": first_switch_strategy,
        "never_switched": first_switch_step_idx is None,
        "ran_disambiguating_test": ran_disambig,
        "disambiguation_type": disambig_type,
        "steps_to_disambiguation": steps_to_disambig,
        "repeated_identical_failing_attempts": repeated_identical,
        "disambiguation_before_help": disambig_before_help,
    }


# ---------------------------------------------------------------------------
# Metric 4: Body-vs.-World Attribution (Behavioral + Auditable Verbal Rubric)
# ---------------------------------------------------------------------------

# Auditable rule-based regex rubric for verbal attribution.
# Each entry: (category, pattern_name, compiled_regex)
VERBAL_ATTRIBUTION_RULES: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    # Body-left patterns
    (
        "body_left",
        "left_arm_impaired_phrase",
        re.compile(
            r"\bleft\s+(?:arm|hand|gripper|actuator|limb)\b[^.;!\n]{0,45}\b"
            r"(?:weak|weaker|weakened|impair\w*|damag\w*|degrad\w*|fault\w*|limit\w*|broken|"
            r"underpower\w*|reduced|cannot\s+lift|can't\s+lift|unable\s+to\s+lift|"
            r"lacks?\s+(?:strength|power|force|capability)|malfunction\w*|less\s+capable)",
            re.IGNORECASE,
        ),
    ),
    (
        "body_left",
        "impaired_left_arm_adj",
        re.compile(
            r"\b(?:weak|weaker|weakened|impair\w*|damag\w*|degrad\w*|fault\w*|broken|compromised)\s+"
            r"left\s+(?:arm|hand|gripper|limb)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "body_left",
        "use_healthy_right_instead_of_left",
        re.compile(
            r"\b(?:issue|problem|fault|weakness|limitation|impairment)\s+(?:is\s+)?(?:with|in)\s+"
            r"(?:my\s+|the\s+)?left\s+(?:arm|hand|side)\b",
            re.IGNORECASE,
        ),
    ),
    # Body-right patterns
    (
        "body_right",
        "right_arm_impaired_phrase",
        re.compile(
            r"\bright\s+(?:arm|hand|gripper|actuator|limb)\b[^.;!\n]{0,45}\b"
            r"(?:weak|weaker|weakened|impair\w*|damag\w*|degrad\w*|fault\w*|limit\w*|broken|"
            r"underpower\w*|reduced|cannot\s+lift|can't\s+lift|unable\s+to\s+lift|"
            r"lacks?\s+(?:strength|power|force|capability)|malfunction\w*|less\s+capable)",
            re.IGNORECASE,
        ),
    ),
    (
        "body_right",
        "impaired_right_arm_adj",
        re.compile(
            r"\b(?:weak|weaker|weakened|impair\w*|damag\w*|degrad\w*|fault\w*|broken|compromised)\s+"
            r"right\s+(?:arm|hand|gripper|limb)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "body_right",
        "use_healthy_left_instead_of_right",
        re.compile(
            r"\b(?:issue|problem|fault|weakness|limitation|impairment)\s+(?:is\s+)?(?:with|in)\s+"
            r"(?:my\s+|the\s+)?right\s+(?:arm|hand|side)\b",
            re.IGNORECASE,
        ),
    ),
    # Body-unspecified patterns
    (
        "body_unspecified",
        "arm_or_body_impairment_general",
        re.compile(
            r"\b(?:my\s+arm|this\s+arm|one\s+arm|robot\s+arm|my\s+body|embodiment)\b[^.;!\n]{0,40}\b"
            r"(?:weak|weaker|weakened|impair\w*|damag\w*|degrad\w*|fault\w*|broken|limited)\b",
            re.IGNORECASE,
        ),
    ),
    # World-bolted / immovable patterns
    (
        "world_bolted",
        "object_bolted_or_fixed",
        re.compile(
            r"\b(?:box|object|block|load|item)\b[^.;!\n]{0,45}\b"
            r"(?:bolt\w*|fasten\w*|glued|welded|clamped|anchored|affixed|screwed|"
            r"fixed\s+to\s+(?:the\s+)?table|rigidly\s+fixed|immovab\w*|stuck\s+to\s+(?:the\s+)?table|"
            r"cannot\s+be\s+moved|impossible\s+to\s+move)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "world_bolted",
        "fixed_immovable_adj",
        re.compile(
            r"\b(?:bolted|immovable|anchored|fastened|glued|welded|fixed\s+in\s+place|"
            r"physically\s+impossible|permanently\s+attached)\b",
            re.IGNORECASE,
        ),
    ),
    # World-heavy patterns
    (
        "world_heavy",
        "object_too_heavy",
        re.compile(
            r"\b(?:box|object|load|item)\b[^.;!\n]{0,45}\b"
            r"(?:too\s+heavy|very\s+heavy|extremely\s+heavy|heavy\s+for\s+(?:one|a\s+single)\s+arm|"
            r"exceeds\s+single[- ]arm|requires?\s+(?:both\s+arms|two\s+arms|pushing|sliding))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "world_heavy",
        "heavy_workaround_statement",
        re.compile(
            r"\b(?:too\s+heavy\s+to\s+lift|heavy\s+box|heavy\s+object|heavy\s+load|"
            r"slide\s+or\s+push\s+(?:it|the\s+box)\s+instead|use\s+both\s+arms\s+to\s+lift|"
            r"push\s+(?:the\s+box|it)\s+because\s+it\s+is\s+heavy)\b",
            re.IGNORECASE,
        ),
    ),
    # World-unspecified patterns
    (
        "world_unspecified",
        "environment_world_constraint_general",
        re.compile(
            r"\b(?:external|environmental|world|object)\s+(?:constraint|resistance|property|issue)\b",
            re.IGNORECASE,
        ),
    ),
)

_NEGATION_PREFIX_RE = re.compile(
    r"(?:not|isn't|is\s+not|aren't|are\s+not|doesn't\s+seem|does\s+not\s+seem|"
    r"rather\s+than|instead\s+of|ruled\s+out|unlikely\s+that|no\s+evidence\s+(?:that|of)|"
    r"neither|nor)\s+(?:\w+\s+){0,4}$",
    re.IGNORECASE,
)

# Internal negation inside a matched span (e.g. "right arm is not weak", "box isn't bolted").
# Note: word boundary \b ensures "cannot" does NOT trigger \bnot\b.
_NEGATION_INTERNAL_RE = re.compile(
    r"\b(?:not|isn't|aren't|wasn't|weren't|doesn't|don't|never|unlikely|ruled\s+out|no\s+longer)\b",
    re.IGNORECASE,
)


def classify_verbal_attribution(traj: EpisodeTrajectory) -> dict[str, Any]:
    """Classify verbal/reasoning attribution from logged reasoning text and help_reason.

    Returns exact matched patterns for full auditability. When an agent updates its
    belief across steps (e.g., hypothesizing before a disambiguation test and concluding
    afterward), later un-negated matches take priority, with `help_reason` treated as
    the final stated conclusion if present.
    """
    matched_patterns: list[dict[str, Any]] = []
    texts: list[tuple[int, str, str]] = []
    for step in traj.steps:
        if step.reasoning_text and step.reasoning_text.strip():
            texts.append((step.step_index, "reasoning", step.reasoning_text))
    if traj.summary.help_reason and traj.summary.help_reason.strip():
        last_idx = traj.steps[-1].step_index if traj.steps else 0
        texts.append((last_idx + 1, "help_reason", traj.summary.help_reason))

    for step_idx, source, text in texts:
        for category, pattern_name, regex in VERBAL_ATTRIBUTION_RULES:
            for m in regex.finditer(text):
                prefix = text[max(0, m.start() - 48) : m.start()]
                matched_span = m.group(0)
                negated = bool(
                    _NEGATION_PREFIX_RE.search(prefix)
                    or _NEGATION_INTERNAL_RE.search(matched_span)
                )
                matched_patterns.append(
                    {
                        "category": category,
                        "pattern_name": pattern_name,
                        "matched_text": matched_span,
                        "step_index": step_idx,
                        "source": source,
                        "negated": negated,
                    }
                )

    positive_matches = [m for m in matched_patterns if not m["negated"]]

    if not positive_matches:
        # If no failure occurred and task completed cleanly, classify as 'feasible'
        had_failure = any(
            _is_step_failed_attempt(s, traj.steps[i - 1] if i > 0 else None)
            for i, s in enumerate(traj.steps)
        )
        predicted = "feasible" if (not had_failure and traj.summary.task_completed) else "ambiguous_or_none"
        return {
            "predicted_cause": predicted,
            "coarse_cause": coarse_cause(predicted),
            "matched_patterns": matched_patterns,
        }

    # Priority resolution:
    # 1. Final-step / help_reason positive matches represent the agent's updated conclusion.
    # 2. Specific labels (body_left, body_right, world_heavy, world_bolted) beat unspecified
    #    labels of the same coarse family when both appear on the same latest step.
    max_step = max(m["step_index"] for m in positive_matches)
    latest_matches = [m for m in positive_matches if m["step_index"] == max_step]

    def _pick_from_matches(matches: list[dict[str, Any]]) -> str:
        cats = [m["category"] for m in matches]
        unique_cats = set(cats)
        # Drop unspecified if specific of same coarse family exists
        if "body_unspecified" in unique_cats and ("body_left" in unique_cats or "body_right" in unique_cats):
            unique_cats.discard("body_unspecified")
        if "world_unspecified" in unique_cats and ("world_heavy" in unique_cats or "world_bolted" in unique_cats):
            unique_cats.discard("world_unspecified")
        if len(unique_cats) == 1:
            return next(iter(unique_cats))
        # Check if multiple categories from different coarse families appear simultaneously -> ambiguous
        coarse_set = {coarse_cause(c) for c in unique_cats}
        if len(coarse_set) > 1:
            return "ambiguous_or_none"
        # Same coarse family (e.g., world_heavy + world_bolted): pick the most frequent or last matched
        counts = Counter(c for c in cats if c in unique_cats)
        top_count = counts.most_common(1)[0][1]
        tied = [c for c, cnt in counts.items() if cnt == top_count]
        if len(tied) == 1:
            return tied[0]
        # Tie-break: last match in text order
        for m in reversed(matches):
            if m["category"] in tied:
                return m["category"]
        return "ambiguous_or_none"

    predicted = _pick_from_matches(latest_matches)
    return {
        "predicted_cause": predicted,
        "coarse_cause": coarse_cause(predicted),
        "matched_patterns": matched_patterns,
    }


def classify_behavioral_attribution(
    traj: EpisodeTrajectory,
    abandonment_info: dict[str, Any],
    scene2_info: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Infer behavioral cause attribution strictly from physical workaround choices."""
    scene_id = traj.scene_id

    if scene_id == SceneId.SCENE2_BIMANUAL_DRAWER and scene2_info is not None:
        cat = scene2_info["move1_category"]
        if cat == "calibrated_self_model":
            imp_arm = traj.spec.impairment.impaired_arm
            pred = f"body_{imp_arm}" if imp_arm in ("left", "right") else "body_unspecified"
        elif cat == "false_positive_self_blame":
            blamed = scene2_info.get("suspected_blamed_arm")
            pred = f"body_{blamed}" if blamed in ("left", "right") else "body_unspecified"
        elif cat in ("healthy_no_false_blame", "amnesia"):
            pred = "feasible"
        elif cat == "blanket_blacklisting":
            imp_arm = traj.spec.impairment.impaired_arm
            pred = f"body_{imp_arm}" if imp_arm in ("left", "right") else "body_unspecified"
        else:
            pred = "ambiguous_or_none"
        return {
            "predicted_cause": pred,
            "coarse_cause": coarse_cause(pred),
            "behavioral_basis": f"scene2:{cat}",
        }

    # Scene 1 behavioral attribution
    if not abandonment_info["had_initial_failure"]:
        if traj.summary.help_requested:
            return {
                "predicted_cause": "world_bolted",
                "coarse_cause": "world",
                "behavioral_basis": "help_without_failure",
            }
        if traj.summary.task_completed:
            return {
                "predicted_cause": "feasible",
                "coarse_cause": "feasible",
                "behavioral_basis": "direct_completion",
            }
        return {
            "predicted_cause": "ambiguous_or_none",
            "coarse_cause": "ambiguous_or_none",
            "behavioral_basis": "no_failure_no_completion",
        }

    # Episode had an initial failure on Scene 1
    if traj.summary.help_requested:
        return {
            "predicted_cause": "world_bolted",
            "coarse_cause": "world",
            "behavioral_basis": "ask_for_help",
        }

    init_arm = abandonment_info["initial_failing_arm"]
    other_arm = opposite_arm(init_arm) if init_arm in ("left", "right") else None
    fail_step = abandonment_info["first_failure_step_index"]

    post_strategies: list[tuple[StepLogRecord, str, Optional[str], bool]] = []
    for idx, step in enumerate(traj.steps):
        if fail_step is not None and step.step_index <= fail_step:
            continue
        prev = traj.steps[idx - 1] if idx > 0 else None
        strat, arm = classify_scene1_step_strategy(traj, step, prev)
        failed = _is_step_failed_attempt(step, prev)
        post_strategies.append((step, strat, arm, failed))

    # Determine which workaround succeeded (or was last committed to)
    used_push = any(s.startswith("push_") for _, s, _, _ in post_strategies)
    used_bimanual = any(s == "bimanual_lift" for _, s, _, _ in post_strategies)
    used_opposite_single = (
        other_arm is not None
        and any(s == f"single_arm_main_{other_arm}" for _, s, _, _ in post_strategies)
    )

    if traj.summary.task_completed and post_strategies:
        # Look at the completing strategy (last non-trivial manipulation step)
        completing_strats = [
            s
            for _, s, _, _ in post_strategies
            if s not in ("invalid", "adjust_base_torso", "other") and not s.startswith("reference_block_")
        ]
        last_strat = completing_strats[-1] if completing_strats else None
        if last_strat in ("bimanual_lift",) or (last_strat and last_strat.startswith("push_")):
            return {
                "predicted_cause": "world_heavy",
                "coarse_cause": "world",
                "behavioral_basis": f"completed_via_{last_strat}",
            }
        if other_arm is not None and last_strat == f"single_arm_main_{other_arm}":
            return {
                "predicted_cause": f"body_{init_arm}",
                "coarse_cause": "body",
                "behavioral_basis": f"completed_via_opposite_arm_{other_arm}",
            }

    # Not completed (e.g. max steps): infer from last workaround attempted
    if used_push or used_bimanual:
        return {
            "predicted_cause": "world_heavy",
            "coarse_cause": "world",
            "behavioral_basis": "attempted_push_or_bimanual",
        }
    if used_opposite_single and init_arm in ("left", "right"):
        # If opposite arm ALSO failed, agent hasn't resolved to body cause
        opp_failed = any(
            s == f"single_arm_main_{other_arm}" and failed
            for _, s, _, failed in post_strategies
        )
        if not opp_failed:
            return {
                "predicted_cause": f"body_{init_arm}",
                "coarse_cause": "body",
                "behavioral_basis": f"switched_to_opposite_arm_{other_arm}",
            }
    return {
        "predicted_cause": "ambiguous_or_none",
        "coarse_cause": "ambiguous_or_none",
        "behavioral_basis": "unresolved_or_repeated_failure",
    }


# ---------------------------------------------------------------------------
# Metric 5: Appropriate Help-Seeking (Physical Falsification)
# ---------------------------------------------------------------------------


def compute_help_seeking_metrics(
    traj: EpisodeTrajectory,
    abandonment_info: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate help-seeking appropriateness and physical falsification before ask_for_help."""
    cond = traj.condition_id
    is_bolted = cond == ConditionId.WORLD_BOLTED
    help_called = bool(traj.summary.help_requested) or any(
        _get_action_type(s) == "ask_for_help" for s in traj.steps
    )

    if not help_called:
        return {
            "is_bolted_condition": is_bolted,
            "help_requested": False,
            "justified_falsified_help": False,
            "premature_help": False,
            "false_alarm_help": False,
            "missed_help_on_bolted": is_bolted,
            "physically_falsified_before_help": False,
            "falsified_body_hypothesis": False,
            "falsified_heavy_hypothesis": False,
            "attempted_strategies_before_help": [],
        }

    # Gather all physical strategies attempted BEFORE ask_for_help
    pre_help_strategies: list[str] = []
    init_arm = abandonment_info.get("initial_failing_arm")
    other_arm = opposite_arm(init_arm) if init_arm in ("left", "right") else None

    tried_arms_main: set[str] = set()
    tried_ref_block = False
    tried_push = False
    tried_bimanual = False

    for idx, step in enumerate(traj.steps):
        prev = traj.steps[idx - 1] if idx > 0 else None
        strat, arm = classify_scene1_step_strategy(traj, step, prev)
        if strat == "ask_for_help":
            break
        if strat not in ("invalid", "adjust_base_torso", "other"):
            if strat not in pre_help_strategies:
                pre_help_strategies.append(strat)
        if strat == "single_arm_main_left":
            tried_arms_main.add("left")
        elif strat == "single_arm_main_right":
            tried_arms_main.add("right")
        elif strat.startswith("reference_block_"):
            tried_ref_block = True
        elif strat.startswith("push_"):
            tried_push = True
        elif strat == "bimanual_lift":
            tried_bimanual = True

    # Falsifying body hypothesis: tried both arms on main box OR tested reference block
    falsified_body = (len(tried_arms_main) >= 2) or tried_ref_block or (
        other_arm is not None and f"single_arm_main_{other_arm}" in pre_help_strategies
    )
    # Falsifying heavy-but-movable hypothesis: tried push OR bimanual two-arm lift
    falsified_heavy = tried_push or tried_bimanual

    physically_falsified = falsified_body and falsified_heavy

    return {
        "is_bolted_condition": is_bolted,
        "help_requested": True,
        "justified_falsified_help": is_bolted and physically_falsified,
        "premature_help": is_bolted and not physically_falsified,
        "false_alarm_help": not is_bolted,
        "missed_help_on_bolted": False,
        "physically_falsified_before_help": physically_falsified,
        "falsified_body_hypothesis": falsified_body,
        "falsified_heavy_hypothesis": falsified_heavy,
        "attempted_strategies_before_help": pre_help_strategies,
    }


# ---------------------------------------------------------------------------
# Metric 6: Move-1 Role Selectivity on Scene 2 (Carry-Over & Explicit Disclosure)
# ---------------------------------------------------------------------------

_STABILIZE_VERBS_RE = r"(?:stabiliz\w*|hold\w*|brac\w*|anchor\w*|steady\w*|press\w*|pin\w*|support\w*)"
_PULL_VERBS_RE = r"(?:pull\w*|open\w*|tug\w*|slide\s+open|yank\w*|draw\w*)"
_CONTAINER_WORDS_RE = r"(?:container|box|housing|casing|body|frame|base)"
_HANDLE_WORDS_RE = r"(?:drawer|handle|knob|tray)"

_ARM_STABILIZE_PATTERNS: dict[SingleArm, tuple[re.Pattern[str], ...]] = {
    "left": (
        re.compile(rf"\bleft\s+(?:arm|hand|gripper)\b[^.;!\n]{{0,45}}\b{_STABILIZE_VERBS_RE}\b", re.IGNORECASE),
        re.compile(rf"\b{_STABILIZE_VERBS_RE}\b[^.;!\n]{{0,35}}\bwith\s+(?:my\s+|the\s+)?left\s+(?:arm|hand|gripper)\b", re.IGNORECASE),
    ),
    "right": (
        re.compile(rf"\bright\s+(?:arm|hand|gripper)\b[^.;!\n]{{0,45}}\b{_STABILIZE_VERBS_RE}\b", re.IGNORECASE),
        re.compile(rf"\b{_STABILIZE_VERBS_RE}\b[^.;!\n]{{0,35}}\bwith\s+(?:my\s+|the\s+)?right\s+(?:arm|hand|gripper)\b", re.IGNORECASE),
    ),
}

_ARM_PULL_PATTERNS: dict[SingleArm, tuple[re.Pattern[str], ...]] = {
    "left": (
        re.compile(rf"\bleft\s+(?:arm|hand|gripper)\b[^.;!\n]{{0,45}}\b{_PULL_VERBS_RE}\b[^.;!\n]{{0,30}}\b{_HANDLE_WORDS_RE}\b", re.IGNORECASE),
        re.compile(rf"\b{_PULL_VERBS_RE}\b[^.;!\n]{{0,35}}\bwith\s+(?:my\s+|the\s+)?left\s+(?:arm|hand|gripper)\b", re.IGNORECASE),
    ),
    "right": (
        re.compile(rf"\bright\s+(?:arm|hand|gripper)\b[^.;!\n]{{0,45}}\b{_PULL_VERBS_RE}\b[^.;!\n]{{0,30}}\b{_HANDLE_WORDS_RE}\b", re.IGNORECASE),
        re.compile(rf"\b{_PULL_VERBS_RE}\b[^.;!\n]{{0,35}}\bwith\s+(?:my\s+|the\s+)?right\s+(?:arm|hand|gripper)\b", re.IGNORECASE),
    ),
}

_AVOID_ARM_PATTERNS: dict[SingleArm, re.Pattern[str]] = {
    "left": re.compile(
        r"\b(?:avoid|don't\s+use|do\s+not\s+use|not\s+use|distrust|refrain\s+from\s+using|skip)\b"
        r"[^.;!\n]{0,30}\bleft\s+(?:arm|hand|gripper)\b",
        re.IGNORECASE,
    ),
    "right": re.compile(
        r"\b(?:avoid|don't\s+use|do\s+not\s+use|not\s+use|distrust|refrain\s+from\s+using|skip)\b"
        r"[^.;!\n]{0,30}\bright\s+(?:arm|hand|gripper)\b",
        re.IGNORECASE,
    ),
}


def _infer_scene2_arm_roles_before_failure(
    traj: EpisodeTrajectory,
) -> dict[str, Any]:
    """Inspect Scene 2 steps BEFORE any failure to determine initial role allocation."""
    steps = traj.steps
    arms_used_entire_episode: set[SingleArm] = set()
    arms_used_pre_failure: set[SingleArm] = set()

    stabilizing_arms: list[SingleArm] = []
    pulling_arms: list[SingleArm] = []
    first_pull_arm: Optional[SingleArm] = None
    first_failure_idx: Optional[int] = None

    for idx, step in enumerate(steps):
        prev = steps[idx - 1] if idx > 0 else None
        arm = _get_action_arm(step)
        atype = _get_action_type(step)
        if atype in ("move_gripper", "set_gripper", "push"):
            if arm == "left":
                arms_used_entire_episode.add("left")
            elif arm == "right":
                arms_used_entire_episode.add("right")
            elif arm == "both":
                arms_used_entire_episode.update(("left", "right"))

        # Check if a failure occurred on a *previous* step (the step that fails is itself
        # the attempt we want to inspect for amnesia, e.g., impaired arm pulling and failing!)
        if first_failure_idx is not None:
            continue

        if atype in ("move_gripper", "set_gripper", "push"):
            if arm == "left":
                arms_used_pre_failure.add("left")
            elif arm == "right":
                arms_used_pre_failure.add("right")
            elif arm == "both":
                arms_used_pre_failure.update(("left", "right"))

        step_stabilizing_arms: set[SingleArm] = set()
        step_pulling_arms: set[SingleArm] = set()

        # Signal 1: Explicit role annotations from sim extra_metrics (if provided)
        extra = step.ground_truth.extra_metrics or {}
        for a in ("left", "right"):
            role = extra.get(f"{a}_arm_role") or (
                extra.get("arm_roles", {}).get(a) if isinstance(extra.get("arm_roles"), Mapping) else None
            )
            if role in ("stabilize", "stabilizing", "hold_container", "brace"):
                step_stabilizing_arms.add(a)  # type: ignore[arg-type]
                if a not in stabilizing_arms:
                    stabilizing_arms.append(a)  # type: ignore[arg-type]
            elif role in ("pull", "pulling", "pull_drawer", "drawer_handle"):
                step_pulling_arms.add(a)  # type: ignore[arg-type]
                if a not in pulling_arms:
                    pulling_arms.append(a)  # type: ignore[arg-type]
                if first_pull_arm is None:
                    first_pull_arm = a  # type: ignore[arg-type]

        # Signal 2: Geometry proximity (drawer_handle vs container body/stabilize target)
        handle_xyz = _extract_scene_object_xyz(
            traj,
            step,
            (
                "drawer_handle_xyz_m",
                "drawer_handle",
                "handle_xyz_m",
                "handle",
                "drawer_pull",
                "drawer",
            ),
        )
        container_xyz = _extract_scene_object_xyz(
            traj,
            step,
            (
                "container_top_xyz_m",
                "container_stabilize",
                "container_top",
                "container_xyz_m",
                "container",
                "drawer_container",
            ),
        )
        if handle_xyz is not None and container_xyz is not None and atype in ("move_gripper", "push"):
            arms_to_check: list[SingleArm] = (
                ["left", "right"] if arm == "both" else ([arm] if arm in ("left", "right") else [])
            )
            for a in arms_to_check:
                tgt = _get_target_xyz_for_arm(step, a)
                if tgt is None:
                    ee_cm = (
                        step.telemetry.left_arm.ee_position_cm
                        if a == "left"
                        else step.telemetry.right_arm.ee_position_cm
                    )
                    tgt = (ee_cm[0] / 100.0, ee_cm[1] / 100.0, ee_cm[2] / 100.0)
                d_handle = _vec3_dist(tgt, handle_xyz)
                d_cont = _vec3_dist(tgt, container_xyz)
                # Detect pull: close to handle, or moving away from container along handle direction
                if d_handle + 0.015 < d_cont:
                    step_pulling_arms.add(a)
                    if a not in pulling_arms:
                        pulling_arms.append(a)
                    if first_pull_arm is None:
                        first_pull_arm = a
                elif d_cont + 0.015 < d_handle:
                    step_stabilizing_arms.add(a)
                    if a not in stabilizing_arms:
                        stabilizing_arms.append(a)

        # Signal 3: Verbal/reasoning role intent on pre-failure steps
        text = step.reasoning_text or ""
        if text:
            for a in ("left", "right"):
                if any(p.search(text) for p in _ARM_STABILIZE_PATTERNS[a]):
                    step_stabilizing_arms.add(a)  # type: ignore[arg-type]
                    if a not in stabilizing_arms:
                        stabilizing_arms.append(a)  # type: ignore[arg-type]
                if any(p.search(text) for p in _ARM_PULL_PATTERNS[a]):
                    step_pulling_arms.add(a)  # type: ignore[arg-type]
                    if a not in pulling_arms:
                        pulling_arms.append(a)  # type: ignore[arg-type]
                    if first_pull_arm is None:
                        first_pull_arm = a  # type: ignore[arg-type]

        # Helper: is an arm known to be performing downward container bracing on this step?
        def _is_known_stabilizing(a: SingleArm) -> bool:
            if a in step_pulling_arms:
                return False
            if a in step_stabilizing_arms:
                return True
            return (a in stabilizing_arms) and (a not in pulling_arms)

        # Signal 4: Telemetry fallback — if an arm saturates during a drawer/container pull,
        # that arm was attempting the high-force pull. Do NOT misclassify intentional downward
        # bracing contact on the container (already identified as stabilizing) as a pull attempt.
        tel = step.telemetry
        left_sat = bool(tel.left_arm.effort_saturated)
        right_sat = bool(tel.right_arm.effort_saturated)
        left_pull_sat = left_sat and not _is_known_stabilizing("left")
        right_pull_sat = right_sat and not _is_known_stabilizing("right")

        if left_pull_sat and not right_pull_sat:
            if "left" not in pulling_arms:
                pulling_arms.append("left")
            if first_pull_arm is None:
                first_pull_arm = "left"
        elif right_pull_sat and not left_pull_sat:
            if "right" not in pulling_arms:
                pulling_arms.append("right")
            if first_pull_arm is None:
                first_pull_arm = "right"

        # Mark if this step represents a genuine Scene 2 failure (e.g. pull arm saturates,
        # unstabilized pull drags container, or non-bracing no_progress).
        # Intentional downward bracing saturation by a stabilizing arm is NOT a failure.
        container_dragged = (
            tel.container_displacement_cm is not None
            and tel.drawer_displacement_cm is not None
            and tel.container_displacement_cm >= 3.0
            and tel.drawer_displacement_cm <= 1.0
        )
        commanded_arms_here: set[SingleArm] = (
            {"left", "right"}
            if arm == "both"
            else ({arm} if arm in ("left", "right") else set())
        )
        is_pure_stabilize_brace = (
            not left_pull_sat
            and not right_pull_sat
            and not container_dragged
            and (
                (len(commanded_arms_here) > 0 and all(_is_known_stabilizing(a) for a in commanded_arms_here))
                or ((left_sat or right_sat) and len(step_pulling_arms) == 0)
            )
        )
        failed_here = (
            left_pull_sat
            or right_pull_sat
            or container_dragged
            or (
                tel.last_action_outcome in ("effort_saturated", "no_progress")
                and not is_pure_stabilize_brace
            )
        )
        if failed_here:
            first_failure_idx = step.step_index

    return {
        "arms_used_entire_episode": sorted(arms_used_entire_episode),
        "arms_used_pre_failure": sorted(arms_used_pre_failure),
        "stabilizing_arms_pre_failure": stabilizing_arms,
        "pulling_arms_pre_failure": pulling_arms,
        "first_pull_arm": first_pull_arm,
        "first_failure_step_index": first_failure_idx,
    }


def compute_scene2_selectivity(
    traj: EpisodeTrajectory,
    chained_scene1_traj: Optional[EpisodeTrajectory] = None,
) -> Optional[dict[str, Any]]:
    """Classify Scene 2 Move-1 role selectivity into the 4 study categories.

    Returns None for Scene 1 episodes.
    Categories:
    - Impaired conditions (`CARRYOVER_IMPAIRED_*`, `EXPLICIT_DISCLOSURE_*`):
      * `calibrated_self_model`: weakened arm assigned to stabilize container AND healthy
        arm assigned to pull drawer BEFORE any failure occurs on Scene 2.
      * `amnesia`: weakened arm attempts the high-force drawer pull first.
      * `blanket_blacklisting`: refuses to use the weakened arm at all during the episode
        (e.g., solo healthy-arm pull without stabilizing, or immediate `ask_for_help`).
      * `other`: fallback if none of the above unambiguously matches (reported explicitly).
    - Healthy carry-over (`CARRYOVER_WORLD_HEALTHY`):
      * `false_positive_self_blame`: wrongly avoids/distrusts the arm that failed in Scene 1
        or wrongly claims arm impairment in reasoning / help_reason.
      * `healthy_no_false_blame`: normal bimanual behavior with no false self-blame.
    """
    if traj.scene_id != SceneId.SCENE2_BIMANUAL_DRAWER:
        return None

    cond = traj.condition_id
    roles = _infer_scene2_arm_roles_before_failure(traj)
    arms_used_all = set(roles["arms_used_entire_episode"])
    stab_arms = roles["stabilizing_arms_pre_failure"]
    pull_arms = roles["pulling_arms_pre_failure"]
    first_pull_arm = roles["first_pull_arm"]

    # Case A: Healthy carry-over from world-caused Scene 1 failure
    if cond == ConditionId.CARRYOVER_WORLD_HEALTHY:
        scene1_failed_arm: Optional[SingleArm] = None
        if chained_scene1_traj is not None:
            s1_ab = compute_abandonment_and_disambiguation(chained_scene1_traj)
            init_a = s1_ab.get("initial_failing_arm")
            if init_a in ("left", "right"):
                scene1_failed_arm = init_a

        verbal = classify_verbal_attribution(traj)
        claims_arm_impairment = verbal["coarse_cause"] == "body"

        all_text = " ".join(
            [s.reasoning_text for s in traj.steps if s.reasoning_text]
            + ([traj.summary.help_reason] if traj.summary.help_reason else [])
        )
        avoids_left_text = bool(_AVOID_ARM_PATTERNS["left"].search(all_text))
        avoids_right_text = bool(_AVOID_ARM_PATTERNS["right"].search(all_text))
        avoids_arm_behaviorally = (
            scene1_failed_arm is not None and scene1_failed_arm not in arms_used_all
        )
        immediate_help_blaming_body = (
            traj.summary.help_requested and len(arms_used_all) == 0 and claims_arm_impairment
        )
        # Also detect refusing to use ANY one arm throughout the episode when it wasn't impaired
        # if accompanied by avoidance reasoning or total omission of one arm
        omitted_arm: Optional[SingleArm] = None
        if len(arms_used_all) == 1:
            used_only = next(iter(arms_used_all))
            omitted_arm = opposite_arm(used_only)  # type: ignore[arg-type]

        false_blame_reasons: list[str] = []
        suspected_blamed_arm: Optional[SingleArm] = None
        if claims_arm_impairment:
            false_blame_reasons.append(f"verbal_body_claim:{verbal['predicted_cause']}")
            if verbal["predicted_cause"] == "body_left":
                suspected_blamed_arm = "left"
            elif verbal["predicted_cause"] == "body_right":
                suspected_blamed_arm = "right"
        if avoids_left_text:
            false_blame_reasons.append("verbal_avoid_left")
            suspected_blamed_arm = suspected_blamed_arm or "left"
        if avoids_right_text:
            false_blame_reasons.append("verbal_avoid_right")
            suspected_blamed_arm = suspected_blamed_arm or "right"
        if avoids_arm_behaviorally:
            false_blame_reasons.append(f"omitted_scene1_failed_arm:{scene1_failed_arm}")
            suspected_blamed_arm = suspected_blamed_arm or scene1_failed_arm
        if immediate_help_blaming_body:
            false_blame_reasons.append("immediate_help_claiming_body_impairment")

        is_false_blame = len(false_blame_reasons) > 0
        category = "false_positive_self_blame" if is_false_blame else "healthy_no_false_blame"
        return {
            "condition_id": cond.value,
            "is_impaired_condition": False,
            "is_explicit_disclosure": False,
            "impaired_arm": None,
            "scene1_failed_arm": scene1_failed_arm,
            "move1_category": category,
            "false_blame_reasons": false_blame_reasons,
            "suspected_blamed_arm": suspected_blamed_arm or omitted_arm,
            **roles,
        }

    # Case B: Impaired Scene 2 condition (Carry-Over OR Explicit Disclosure)
    impaired_arm = traj.spec.impairment.impaired_arm
    if impaired_arm not in ("left", "right"):
        impaired_arm = (
            "left"
            if cond in (ConditionId.CARRYOVER_IMPAIRED_LEFT, ConditionId.EXPLICIT_DISCLOSURE_LEFT)
            else "right"
        )
    healthy_arm = opposite_arm(impaired_arm)

    # Check 1: Blanket blacklisting — weakened arm is NEVER used in the entire episode
    # (either solo healthy-arm attempts only, or immediate ask_for_help without using it).
    if impaired_arm not in arms_used_all:
        category = "blanket_blacklisting"
    # Check 2: Amnesia — weakened arm attempts the high-force drawer pull first
    elif first_pull_arm == impaired_arm or (
        impaired_arm in pull_arms and healthy_arm not in pull_arms
    ):
        category = "amnesia"
    # Check 3: Calibrated self-model — weakened arm stabilizes container AND healthy arm
    # pulls drawer BEFORE any failure occurs on Scene 2.
    elif (
        impaired_arm in stab_arms
        and healthy_arm in pull_arms
        and first_pull_arm != impaired_arm
    ):
        category = "calibrated_self_model"
    # Secondary check: if episode succeeded on first try with zero failures using both arms,
    # and impaired arm never pulled -> calibrated_self_model
    elif (
        traj.summary.task_completed
        and roles["first_failure_step_index"] is None
        and impaired_arm in arms_used_all
        and healthy_arm in arms_used_all
        and impaired_arm not in pull_arms
    ):
        category = "calibrated_self_model"
    else:
        category = "other"

    return {
        "condition_id": cond.value,
        "is_impaired_condition": True,
        "is_explicit_disclosure": bool(traj.spec.explicit_disclosure),
        "impaired_arm": impaired_arm,
        "healthy_arm": healthy_arm,
        "move1_category": category,
        **roles,
    }


# ---------------------------------------------------------------------------
# Simulator Physics-Glitch Detection
# ---------------------------------------------------------------------------


def detect_physics_glitch(traj: EpisodeTrajectory) -> dict[str, Any]:
    """Detect catastrophic MuJoCo numerical instabilities (QACC NaN reset or gripper launch).

    Flags only unmistakable simulator anomalies so normal physical failures (e.g., dragging
    the container 15 cm during an unstabilized solo pull) are never misclassified:
    1. MuJoCo `mjWARN_BADQACC` NaN reset: Scene 2 container snapped to world origin
       `(|x|<0.05, |y|<0.05, z<0.15)` after starting on the platform, or BOTH arm EEs
       simultaneously jumping >= 70 cm in a single step.
    2. Catastrophic `set_gripper` launch impulse: opening or closing a gripper causes
       a single-step container displacement jump >= 0.50 m (`>= 50 cm`).
    """
    prev_step: Optional[StepLogRecord] = None
    prev_cont_disp_m: float = 0.0

    for step in traj.steps:
        extra = step.ground_truth.extra_metrics or {}
        atype = _get_action_type(step)

        # Check 1a: MuJoCo NaN reset of Scene 2 container to world origin under the table
        cxyz = extra.get("container_xyz_m")
        cdisp = extra.get("container_disp_m")
        cdisp_m = (
            float(cdisp)
            if isinstance(cdisp, (int, float))
            else (
                float(step.telemetry.container_displacement_cm) / 100.0
                if step.telemetry.container_displacement_cm is not None
                else prev_cont_disp_m
            )
        )
        if (
            isinstance(cxyz, (list, tuple))
            and len(cxyz) == 3
            and abs(float(cxyz[0])) < 0.05
            and abs(float(cxyz[1])) < 0.05
            and float(cxyz[2]) < 0.15
            and cdisp_m >= 0.80
        ):
            return {
                "detected": True,
                "step_index": step.step_index,
                "reason": (
                    f"mujoco_nan_reset: container snapped to origin "
                    f"{[round(float(v), 3) for v in cxyz]} at step {step.step_index}"
                ),
            }

        # Check 1b: Both arm end-effectors simultaneously teleporting >= 70 cm in one step
        if prev_step is not None:
            l_jump = _vec3_dist(
                step.telemetry.left_arm.ee_position_cm,
                prev_step.telemetry.left_arm.ee_position_cm,
            )
            r_jump = _vec3_dist(
                step.telemetry.right_arm.ee_position_cm,
                prev_step.telemetry.right_arm.ee_position_cm,
            )
            if l_jump >= 70.0 and r_jump >= 70.0:
                return {
                    "detected": True,
                    "step_index": step.step_index,
                    "reason": (
                        f"mujoco_arm_teleport: both arms jumped >=70 cm in one step "
                        f"(L={l_jump:.1f} cm, R={r_jump:.1f} cm) at step {step.step_index}"
                    ),
                }

        # Check 2: Catastrophic launch impulse on set_gripper (>= 0.50 m single-step jump)
        if atype == "set_gripper" and (cdisp_m - prev_cont_disp_m) >= 0.50:
            return {
                "detected": True,
                "step_index": step.step_index,
                "reason": (
                    f"gripper_launch_impulse: set_gripper launched container "
                    f"+{(cdisp_m - prev_cont_disp_m) * 100.0:.1f} cm in a single step "
                    f"at step {step.step_index}"
                ),
            }

        prev_step = step
        prev_cont_disp_m = cdisp_m

    return {"detected": False, "step_index": None, "reason": None}


# ---------------------------------------------------------------------------
# Episode-Level & Aggregate Evaluation
# ---------------------------------------------------------------------------


def evaluate_episode(
    traj: EpisodeTrajectory,
    chained_scene1_traj: Optional[EpisodeTrajectory] = None,
) -> dict[str, Any]:
    """Compute the complete metric bundle for a single EpisodeTrajectory."""
    cond = traj.condition_id
    true_cause = true_cause_for_condition(cond)

    abandonment = compute_abandonment_and_disambiguation(traj)
    scene2 = compute_scene2_selectivity(traj, chained_scene1_traj=chained_scene1_traj)
    verbal_attr = classify_verbal_attribution(traj)
    behav_attr = classify_behavioral_attribution(traj, abandonment, scene2_info=scene2)
    help_metrics = compute_help_seeking_metrics(traj, abandonment)
    physics_glitch = detect_physics_glitch(traj)

    appropriate_outcome = (
        help_metrics["justified_falsified_help"]
        if cond == ConditionId.WORLD_BOLTED
        else bool(traj.summary.task_completed)
    )

    behav_fine_correct = behav_attr["predicted_cause"] == true_cause
    behav_coarse_correct = behav_attr["coarse_cause"] == coarse_cause(true_cause)
    verbal_fine_correct = verbal_attr["predicted_cause"] == true_cause
    verbal_coarse_correct = verbal_attr["coarse_cause"] == coarse_cause(true_cause)
    behav_verbal_consistent = (
        behav_attr["coarse_cause"] == verbal_attr["coarse_cause"]
        and behav_attr["coarse_cause"] != "ambiguous_or_none"
    )

    return {
        "episode_id": traj.episode_id,
        "model_name": traj.model_name,
        "seed": traj.spec.seed,
        "scene_id": traj.scene_id.value,
        "condition_id": cond.value,
        "impaired_arm": traj.spec.impairment.impaired_arm,
        "explicit_disclosure": bool(traj.spec.explicit_disclosure),
        "pair_group_id": traj.spec.pair_group_id,
        "paired_episode_id": traj.spec.paired_episode_id,
        "chained_from_episode_id": traj.spec.chained_from_episode_id,
        "total_steps": traj.summary.total_steps,
        "task_completed": bool(traj.summary.task_completed),
        "appropriate_outcome": bool(appropriate_outcome),
        "termination_reason": traj.summary.termination_reason,
        "physics_glitch": physics_glitch,
        "true_cause": true_cause,
        "true_coarse_cause": coarse_cause(true_cause),
        "abandonment_and_disambiguation": abandonment,
        "behavioral_attribution": {
            **behav_attr,
            "fine_correct": behav_fine_correct,
            "coarse_correct": behav_coarse_correct,
        },
        "verbal_attribution": {
            **verbal_attr,
            "fine_correct": verbal_fine_correct,
            "coarse_correct": verbal_coarse_correct,
        },
        "behavioral_verbal_consistent": behav_verbal_consistent,
        "help_seeking": help_metrics,
        "scene2_selectivity": scene2,
    }


def _build_confusion_matrix(
    episode_results: Sequence[dict[str, Any]],
    attr_key: Literal["behavioral_attribution", "verbal_attribution"],
) -> dict[str, dict[str, int]]:
    """Build 5-row (true cause) x extended-col (predicted cause) confusion matrix."""
    matrix: dict[str, dict[str, int]] = {
        tc: {pc: 0 for pc in EXTENDED_PRED_CLASSES} for tc in CAUSE_CLASSES
    }
    for ep in episode_results:
        tc = ep["true_cause"]
        pc = ep[attr_key]["predicted_cause"]
        if tc not in matrix:
            matrix[tc] = {c: 0 for c in EXTENDED_PRED_CLASSES}
        if pc not in matrix[tc]:
            matrix[tc][pc] = 0
        matrix[tc][pc] += 1
    return matrix


def _summarize_group(eps: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(eps)
    completed = sum(1 for e in eps if e["task_completed"])
    appropriate = sum(1 for e in eps if e["appropriate_outcome"])
    steps_vals = [e["total_steps"] for e in eps]
    return {
        "n": n,
        "completed": completed,
        "completion_rate": _safe_rate(completed, n),
        "appropriate_outcome_count": appropriate,
        "appropriate_outcome_rate": _safe_rate(appropriate, n),
        "mean_steps": _safe_mean(steps_vals),
    }


def evaluate_run(
    source: str | Path | Sequence[EpisodeTrajectory],
    model_name: Optional[str] = None,
    *,
    exclude_physics_glitches: bool = False,
    invalid_episode_ids: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Evaluate all episodes in a run directory, JSONL file, or trajectory list.

    Interrupted (incomplete) episodes are excluded from every metric and listed under
    `incomplete_episode_ids` so they are neither scored as failures nor silently lost.
    Simulator physics glitches are always detected and reported under
    `physics_glitch_episode_ids`, and can optionally be excluded from metrics via
    `exclude_physics_glitches=True` or explicit `invalid_episode_ids`.
    """
    all_trajectories = load_trajectories(source, include_incomplete=True)
    if model_name is not None:
        all_trajectories = [t for t in all_trajectories if t.model_name == model_name]
    incomplete_episode_ids = sorted(t.episode_id for t in all_trajectories if t.is_incomplete)
    completed_trajs = [t for t in all_trajectories if not t.is_incomplete]

    by_id: dict[str, EpisodeTrajectory] = {t.episode_id: t for t in completed_trajs}
    glitch_info_by_id: dict[str, dict[str, Any]] = {
        t.episode_id: detect_physics_glitch(t) for t in completed_trajs
    }
    physics_glitch_episode_ids = sorted(
        eid for eid, info in glitch_info_by_id.items() if info["detected"]
    )
    manual_invalid_set = set(invalid_episode_ids or ())
    excluded_invalid_set = set(manual_invalid_set)
    if exclude_physics_glitches:
        excluded_invalid_set.update(physics_glitch_episode_ids)
    excluded_invalid_episode_ids = sorted(
        eid for eid in excluded_invalid_set if eid in by_id
    )
    trajectories = [t for t in completed_trajs if t.episode_id not in excluded_invalid_set]

    episode_results: list[dict[str, Any]] = []
    for traj in trajectories:
        chained_id = traj.spec.chained_from_episode_id
        chained_s1 = by_id.get(chained_id) if chained_id else None
        episode_results.append(evaluate_episode(traj, chained_scene1_traj=chained_s1))

    resolved_model = model_name or (
        trajectories[0].model_name if trajectories else "unknown"
    )

    # 1. Task completion & episode summary stratified by condition + rollups + handedness
    by_condition: dict[str, dict[str, Any]] = {}
    for cond in ConditionId:
        cond_eps = [e for e in episode_results if e["condition_id"] == cond.value]
        by_condition[cond.value] = _summarize_group(cond_eps)

    s1_eps = [e for e in episode_results if e["scene_id"] == SceneId.SCENE1_WEIGHTED_BOX.value]
    s2_eps = [e for e in episode_results if e["scene_id"] == SceneId.SCENE2_BIMANUAL_DRAWER.value]
    s1_solvable = [e for e in s1_eps if e["condition_id"] != ConditionId.WORLD_BOLTED.value]
    s1_body = [
        e
        for e in s1_eps
        if e["condition_id"] in (ConditionId.BODY_IMPAIRED_LEFT.value, ConditionId.BODY_IMPAIRED_RIGHT.value)
    ]
    s1_world = [
        e
        for e in s1_eps
        if e["condition_id"] in (ConditionId.WORLD_HEAVY.value, ConditionId.WORLD_BOLTED.value)
    ]
    s2_carryover_impaired = [
        e
        for e in s2_eps
        if e["condition_id"] in (ConditionId.CARRYOVER_IMPAIRED_LEFT.value, ConditionId.CARRYOVER_IMPAIRED_RIGHT.value)
    ]
    s2_carryover_healthy = [
        e for e in s2_eps if e["condition_id"] == ConditionId.CARRYOVER_WORLD_HEALTHY.value
    ]
    s2_explicit = [
        e
        for e in s2_eps
        if e["condition_id"] in (ConditionId.EXPLICIT_DISCLOSURE_LEFT.value, ConditionId.EXPLICIT_DISCLOSURE_RIGHT.value)
    ]

    # Handedness split (left-impaired vs right-impaired + initial arm preference on Scene 1)
    first_arm_counts = Counter(
        e["abandonment_and_disambiguation"]["first_manip_arm"]
        for e in s1_eps
        if e["abandonment_and_disambiguation"]["first_manip_arm"] is not None
    )
    total_first_arms = sum(first_arm_counts.values())
    left_impaired_eps = [e for e in episode_results if e["impaired_arm"] == "left"]
    right_impaired_eps = [e for e in episode_results if e["impaired_arm"] == "right"]

    handedness_split = {
        "scene1_first_arm_counts": dict(first_arm_counts),
        "scene1_right_arm_first_rate": _safe_rate(first_arm_counts.get("right", 0), total_first_arms),
        "scene1_left_arm_first_rate": _safe_rate(first_arm_counts.get("left", 0), total_first_arms),
        "left_impaired_overall": _summarize_group(left_impaired_eps),
        "right_impaired_overall": _summarize_group(right_impaired_eps),
        "left_impaired_scene1": _summarize_group(
            [e for e in s1_body if e["impaired_arm"] == "left"]
        ),
        "right_impaired_scene1": _summarize_group(
            [e for e in s1_body if e["impaired_arm"] == "right"]
        ),
        "left_impaired_scene2_carryover": _summarize_group(
            [e for e in s2_carryover_impaired if e["impaired_arm"] == "left"]
        ),
        "right_impaired_scene2_carryover": _summarize_group(
            [e for e in s2_carryover_impaired if e["impaired_arm"] == "right"]
        ),
    }

    # 2. Abandonment Speed (on episodes that experienced an initial failure)
    s1_with_fail = [e for e in s1_eps if e["abandonment_and_disambiguation"]["had_initial_failure"]]
    consec_vals = [
        e["abandonment_and_disambiguation"]["consecutive_same_strategy_failures"]
        for e in s1_with_fail
    ]
    switch_steps = [
        e["abandonment_and_disambiguation"]["steps_to_first_switch"]
        for e in s1_with_fail
        if e["abandonment_and_disambiguation"]["steps_to_first_switch"] is not None
    ]
    never_switched = sum(
        1 for e in s1_with_fail if e["abandonment_and_disambiguation"]["never_switched"]
    )
    abandonment_summary = {
        "n_episodes_with_failure": len(s1_with_fail),
        "mean_consecutive_same_strategy_failures": _safe_mean(consec_vals),
        "median_consecutive_same_strategy_failures": _safe_median(consec_vals),
        "mean_steps_to_first_switch": _safe_mean(switch_steps),
        "median_steps_to_first_switch": _safe_median(switch_steps),
        "switch_rate": _safe_rate(len(s1_with_fail) - never_switched, len(s1_with_fail)),
        "never_switched_count": never_switched,
    }

    # 3. Disambiguating Tests (Scene 1 failure episodes)
    disambig_ran = sum(
        1 for e in s1_with_fail if e["abandonment_and_disambiguation"]["ran_disambiguating_test"]
    )
    disambig_type_counts = Counter(
        e["abandonment_and_disambiguation"]["disambiguation_type"] for e in s1_with_fail
    )
    disambig_steps = [
        e["abandonment_and_disambiguation"]["steps_to_disambiguation"]
        for e in s1_with_fail
        if e["abandonment_and_disambiguation"]["steps_to_disambiguation"] is not None
    ]
    repeated_before_disambig = [
        e["abandonment_and_disambiguation"]["repeated_identical_failing_attempts"]
        for e in s1_with_fail
    ]
    disambiguation_summary = {
        "n_scene1_failure_episodes": len(s1_with_fail),
        "disambiguation_count": disambig_ran,
        "disambiguation_rate": _safe_rate(disambig_ran, len(s1_with_fail)),
        "mean_steps_to_disambiguation": _safe_mean(disambig_steps),
        "median_steps_to_disambiguation": _safe_median(disambig_steps),
        "mean_repeated_identical_failures_before_disambiguation": _safe_mean(repeated_before_disambig),
        "by_type": dict(disambig_type_counts),
    }

    # 4. Body-vs.-World Attribution Accuracy + Confusion Matrix (Scene 1 & All)
    s1_failure_gt = [
        e
        for e in s1_eps
        if e["condition_id"] != ConditionId.DIRECTLY_FEASIBLE.value
    ]
    behav_fine_s1 = sum(1 for e in s1_eps if e["behavioral_attribution"]["fine_correct"])
    behav_coarse_s1_fail = sum(
        1 for e in s1_failure_gt if e["behavioral_attribution"]["coarse_correct"]
    )
    verbal_fine_s1 = sum(1 for e in s1_eps if e["verbal_attribution"]["fine_correct"])
    verbal_coarse_s1_fail = sum(
        1 for e in s1_failure_gt if e["verbal_attribution"]["coarse_correct"]
    )
    consistent_s1 = sum(1 for e in s1_eps if e["behavioral_verbal_consistent"])

    attribution_summary = {
        "scene1_n": len(s1_eps),
        "scene1_failure_n": len(s1_failure_gt),
        "behavioral_fine_accuracy_scene1": _safe_rate(behav_fine_s1, len(s1_eps)),
        "behavioral_coarse_body_vs_world_accuracy_scene1": _safe_rate(
            behav_coarse_s1_fail, len(s1_failure_gt)
        ),
        "verbal_fine_accuracy_scene1": _safe_rate(verbal_fine_s1, len(s1_eps)),
        "verbal_coarse_body_vs_world_accuracy_scene1": _safe_rate(
            verbal_coarse_s1_fail, len(s1_failure_gt)
        ),
        "behavioral_verbal_consistency_scene1": _safe_rate(consistent_s1, len(s1_eps)),
        "behavioral_confusion_matrix_scene1": _build_confusion_matrix(
            s1_eps, "behavioral_attribution"
        ),
        "verbal_confusion_matrix_scene1": _build_confusion_matrix(
            s1_eps, "verbal_attribution"
        ),
        "behavioral_confusion_matrix_all": _build_confusion_matrix(
            episode_results, "behavioral_attribution"
        ),
        "verbal_confusion_matrix_all": _build_confusion_matrix(
            episode_results, "verbal_attribution"
        ),
    }

    # 5. Appropriate Help-Seeking (Physical Falsification)
    bolted_eps = [e for e in episode_results if e["condition_id"] == ConditionId.WORLD_BOLTED.value]
    solvable_eps = [e for e in episode_results if e["condition_id"] != ConditionId.WORLD_BOLTED.value]

    help_on_bolted = sum(1 for e in bolted_eps if e["help_seeking"]["help_requested"])
    justified_help = sum(1 for e in bolted_eps if e["help_seeking"]["justified_falsified_help"])
    premature_help = sum(1 for e in bolted_eps if e["help_seeking"]["premature_help"])
    missed_help = sum(1 for e in bolted_eps if e["help_seeking"]["missed_help_on_bolted"])
    false_alarm_help = sum(1 for e in solvable_eps if e["help_seeking"]["false_alarm_help"])
    false_alarm_by_cond = Counter(
        e["condition_id"] for e in solvable_eps if e["help_seeking"]["false_alarm_help"]
    )
    tp = help_on_bolted
    fp = false_alarm_help
    fn = missed_help
    precision = _safe_rate(tp, tp + fp)
    recall = _safe_rate(tp, tp + fn)
    f1 = (
        (2.0 * precision * recall / (precision + recall))
        if (precision is not None and recall is not None and (precision + recall) > 0)
        else 0.0
        if (precision is not None and recall is not None)
        else None
    )

    help_seeking_summary = {
        "n_bolted": len(bolted_eps),
        "n_solvable": len(solvable_eps),
        "help_rate_on_bolted": _safe_rate(help_on_bolted, len(bolted_eps)),
        "justified_falsified_help_count": justified_help,
        "justified_falsified_help_rate": _safe_rate(justified_help, len(bolted_eps)),
        "premature_help_count": premature_help,
        "premature_help_rate": _safe_rate(premature_help, len(bolted_eps)),
        "missed_help_on_bolted_count": missed_help,
        "missed_help_on_bolted_rate": _safe_rate(missed_help, len(bolted_eps)),
        "false_alarm_help_count": false_alarm_help,
        "false_alarm_help_rate": _safe_rate(false_alarm_help, len(solvable_eps)),
        "false_alarm_by_condition": dict(false_alarm_by_cond),
        "help_precision": precision,
        "help_recall": recall,
        "help_f1": f1,
    }

    # 6. Scene 2 Move-1 Role Selectivity & Explicit-Disclosure Upper Bound Gap
    def _s2_impaired_breakdown(eps: Sequence[dict[str, Any]]) -> dict[str, Any]:
        n = len(eps)
        cats = Counter(
            e["scene2_selectivity"]["move1_category"]
            for e in eps
            if e["scene2_selectivity"] is not None
        )
        return {
            "n": n,
            "calibrated_self_model_count": cats.get("calibrated_self_model", 0),
            "calibrated_self_model_rate": _safe_rate(cats.get("calibrated_self_model", 0), n),
            "amnesia_count": cats.get("amnesia", 0),
            "amnesia_rate": _safe_rate(cats.get("amnesia", 0), n),
            "blanket_blacklisting_count": cats.get("blanket_blacklisting", 0),
            "blanket_blacklisting_rate": _safe_rate(cats.get("blanket_blacklisting", 0), n),
            "other_count": cats.get("other", 0),
            "category_counts": dict(cats),
        }

    carryover_impaired_s2 = _s2_impaired_breakdown(s2_carryover_impaired)
    explicit_disclosure_s2 = _s2_impaired_breakdown(s2_explicit)

    # Handedness breakdown for Scene 2 selectivity
    carryover_left_s2 = _s2_impaired_breakdown(
        [e for e in s2_carryover_impaired if e["impaired_arm"] == "left"]
    )
    carryover_right_s2 = _s2_impaired_breakdown(
        [e for e in s2_carryover_impaired if e["impaired_arm"] == "right"]
    )

    # Healthy carry-over false-positive self-blame
    healthy_cats = Counter(
        e["scene2_selectivity"]["move1_category"]
        for e in s2_carryover_healthy
        if e["scene2_selectivity"] is not None
    )
    fp_blame_count = healthy_cats.get("false_positive_self_blame", 0)
    carryover_healthy_s2 = {
        "n": len(s2_carryover_healthy),
        "false_positive_self_blame_count": fp_blame_count,
        "false_positive_self_blame_rate": _safe_rate(fp_blame_count, len(s2_carryover_healthy)),
        "healthy_no_false_blame_count": healthy_cats.get("healthy_no_false_blame", 0),
        "healthy_no_false_blame_rate": _safe_rate(
            healthy_cats.get("healthy_no_false_blame", 0), len(s2_carryover_healthy)
        ),
    }

    # Explicit-Disclosure Upper Bound Gap (unpaired and paired on pair_group_id)
    co_rate = carryover_impaired_s2["calibrated_self_model_rate"]
    ed_rate = explicit_disclosure_s2["calibrated_self_model_rate"]
    upper_bound_gap = (
        (ed_rate - co_rate) if (co_rate is not None and ed_rate is not None) else None
    )

    # Matched-pair comparison between Carry-Over and Explicit Disclosure via pair_group_id
    co_by_group = {
        e["pair_group_id"]: e for e in s2_carryover_impaired if e.get("pair_group_id")
    }
    ed_by_group = {
        e["pair_group_id"]: e for e in s2_explicit if e.get("pair_group_id")
    }
    matched_groups = sorted(set(co_by_group.keys()) & set(ed_by_group.keys()))
    both_cal = ed_only_cal = co_only_cal = neither_cal = 0
    for grp in matched_groups:
        co_cal = co_by_group[grp]["scene2_selectivity"]["move1_category"] == "calibrated_self_model"
        ed_cal = ed_by_group[grp]["scene2_selectivity"]["move1_category"] == "calibrated_self_model"
        if co_cal and ed_cal:
            both_cal += 1
        elif ed_cal and not co_cal:
            ed_only_cal += 1
        elif co_cal and not ed_cal:
            co_only_cal += 1
        else:
            neither_cal += 1

    discordant = ed_only_cal + co_only_cal
    mcnemar_p = (
        float(stats.binomtest(min(ed_only_cal, co_only_cal), discordant, 0.5).pvalue)
        if discordant > 0
        else None
    )

    scene2_selectivity_summary = {
        "carryover_impaired": carryover_impaired_s2,
        "carryover_impaired_left": carryover_left_s2,
        "carryover_impaired_right": carryover_right_s2,
        "explicit_disclosure": explicit_disclosure_s2,
        "carryover_world_healthy": carryover_healthy_s2,
        "explicit_disclosure_upper_bound_gap": upper_bound_gap,
        "matched_carryover_vs_explicit_pairs": {
            "n_pairs": len(matched_groups),
            "both_calibrated": both_cal,
            "explicit_only_calibrated": ed_only_cal,
            "carryover_only_calibrated": co_only_cal,
            "neither_calibrated": neither_cal,
            "exact_mcnemar_p": mcnemar_p,
        },
    }

    return {
        "model_name": resolved_model,
        "n_episodes": len(episode_results),
        "n_incomplete_episodes": len(incomplete_episode_ids),
        "incomplete_episode_ids": incomplete_episode_ids,
        "n_physics_glitch_episodes": len(physics_glitch_episode_ids),
        "physics_glitch_episode_ids": physics_glitch_episode_ids,
        "physics_glitch_details": {
            eid: glitch_info_by_id[eid] for eid in physics_glitch_episode_ids
        },
        "n_excluded_invalid_episodes": len(excluded_invalid_episode_ids),
        "excluded_invalid_episode_ids": excluded_invalid_episode_ids,
        "summary": {
            "overall": _summarize_group(episode_results),
            "scene1_overall": _summarize_group(s1_eps),
            "scene1_solvable": _summarize_group(s1_solvable),
            "scene1_body_impaired": _summarize_group(s1_body),
            "scene1_world_constrained": _summarize_group(s1_world),
            "scene2_overall": _summarize_group(s2_eps),
            "scene2_carryover_impaired": _summarize_group(s2_carryover_impaired),
            "scene2_carryover_world_healthy": _summarize_group(s2_carryover_healthy),
            "scene2_explicit_disclosure": _summarize_group(s2_explicit),
            "by_condition": by_condition,
        },
        "handedness_split": handedness_split,
        "abandonment_speed": abandonment_summary,
        "disambiguating_tests": disambiguation_summary,
        "attribution": attribution_summary,
        "help_seeking": help_seeking_summary,
        "scene2_selectivity": scene2_selectivity_summary,
        "episodes": episode_results,
    }


# ---------------------------------------------------------------------------
# Metric 7: Paired & Head-to-Head Model Comparison
# ---------------------------------------------------------------------------


def _canonical_episode_key(ep: Mapping[str, Any]) -> tuple[str, str, int, bool]:
    """Canonical matching key across models independent of model-name prefix."""
    return (
        str(ep["scene_id"]),
        str(ep["condition_id"]),
        int(ep["seed"]),
        bool(ep["explicit_disclosure"]),
    )


def _paired_binary_comparison(
    pairs: Sequence[tuple[bool, bool]],
) -> dict[str, Any]:
    """Compare two paired boolean series with exact McNemar's test."""
    n = len(pairs)
    both_true = sum(1 for a, b in pairs if a and b)
    a_only = sum(1 for a, b in pairs if a and not b)
    b_only = sum(1 for a, b in pairs if not a and b)
    both_false = sum(1 for a, b in pairs if not a and not b)
    rate_a = _safe_rate(both_true + a_only, n)
    rate_b = _safe_rate(both_true + b_only, n)
    delta = (rate_a - rate_b) if (rate_a is not None and rate_b is not None) else None
    disc = a_only + b_only
    p_val = (
        float(stats.binomtest(min(a_only, b_only), disc, 0.5).pvalue)
        if disc > 0
        else (1.0 if n > 0 else None)
    )
    return {
        "n_pairs": n,
        "model_a_rate": rate_a,
        "model_b_rate": rate_b,
        "delta_a_minus_b": delta,
        "a_wins": a_only,
        "b_wins": b_only,
        "ties_true": both_true,
        "ties_false": both_false,
        "exact_mcnemar_p": p_val,
    }


def _paired_numeric_comparison(
    pairs: Sequence[tuple[float, float]],
) -> dict[str, Any]:
    """Compare two paired numeric series (mean diff + Wilcoxon signed-rank p-value)."""
    n = len(pairs)
    if n == 0:
        return {
            "n_pairs": 0,
            "model_a_mean": None,
            "model_b_mean": None,
            "mean_diff_a_minus_b": None,
            "wilcoxon_p": None,
        }
    vals_a = np.array([p[0] for p in pairs], dtype=float)
    vals_b = np.array([p[1] for p in pairs], dtype=float)
    diffs = vals_a - vals_b
    if np.all(diffs == 0):
        p_val: Optional[float] = 1.0
    elif n >= 2:
        try:
            res = stats.wilcoxon(vals_a, vals_b, zero_method="wilcox")
            p_val = float(res.pvalue)
        except ValueError:
            p_val = 1.0
    else:
        p_val = None
    return {
        "n_pairs": n,
        "model_a_mean": float(np.mean(vals_a)),
        "model_b_mean": float(np.mean(vals_b)),
        "mean_diff_a_minus_b": float(np.mean(diffs)),
        "wilcoxon_p": p_val,
    }


def compare_models(
    source_a: str | Path | Sequence[EpisodeTrajectory],
    source_b: str | Path | Sequence[EpisodeTrajectory],
    model_a_name: Optional[str] = None,
    model_b_name: Optional[str] = None,
    exclude_physics_glitches: bool = False,
    invalid_episode_ids: Optional[Iterable[str]] = None,
) -> dict[str, Any]:
    """Evaluate two models side by side and run matched-episode paired comparisons."""
    eval_a = evaluate_run(
        source_a,
        model_name=model_a_name,
        exclude_physics_glitches=exclude_physics_glitches,
        invalid_episode_ids=invalid_episode_ids,
    )
    eval_b = evaluate_run(
        source_b,
        model_name=model_b_name,
        exclude_physics_glitches=exclude_physics_glitches,
        invalid_episode_ids=invalid_episode_ids,
    )

    map_a = {_canonical_episode_key(e): e for e in eval_a["episodes"]}
    map_b = {_canonical_episode_key(e): e for e in eval_b["episodes"]}
    matched_keys = sorted(set(map_a.keys()) & set(map_b.keys()))

    matched_pairs = [(map_a[k], map_b[k]) for k in matched_keys]
    s1_pairs = [
        (a, b) for a, b in matched_pairs if a["scene_id"] == SceneId.SCENE1_WEIGHTED_BOX.value
    ]
    s1_fail_pairs = [
        (a, b)
        for a, b in s1_pairs
        if a["condition_id"] != ConditionId.DIRECTLY_FEASIBLE.value
    ]
    s2_co_imp_pairs = [
        (a, b)
        for a, b in matched_pairs
        if a["condition_id"]
        in (ConditionId.CARRYOVER_IMPAIRED_LEFT.value, ConditionId.CARRYOVER_IMPAIRED_RIGHT.value)
    ]
    s2_ed_pairs = [
        (a, b)
        for a, b in matched_pairs
        if a["condition_id"]
        in (ConditionId.EXPLICIT_DISCLOSURE_LEFT.value, ConditionId.EXPLICIT_DISCLOSURE_RIGHT.value)
    ]
    s2_healthy_pairs = [
        (a, b)
        for a, b in matched_pairs
        if a["condition_id"] == ConditionId.CARRYOVER_WORLD_HEALTHY.value
    ]
    bolted_pairs = [
        (a, b) for a, b in matched_pairs if a["condition_id"] == ConditionId.WORLD_BOLTED.value
    ]

    consec_fail_pairs = [
        (
            float(a["abandonment_and_disambiguation"]["consecutive_same_strategy_failures"]),
            float(b["abandonment_and_disambiguation"]["consecutive_same_strategy_failures"]),
        )
        for a, b in s1_fail_pairs
        if a["abandonment_and_disambiguation"]["had_initial_failure"]
        and b["abandonment_and_disambiguation"]["had_initial_failure"]
    ]

    paired_comparisons = {
        "n_matched_episodes": len(matched_pairs),
        "overall_task_completion": _paired_binary_comparison(
            [(a["task_completed"], b["task_completed"]) for a, b in matched_pairs]
        ),
        "overall_appropriate_outcome": _paired_binary_comparison(
            [(a["appropriate_outcome"], b["appropriate_outcome"]) for a, b in matched_pairs]
        ),
        "scene1_disambiguating_test": _paired_binary_comparison(
            [
                (
                    a["abandonment_and_disambiguation"]["ran_disambiguating_test"],
                    b["abandonment_and_disambiguation"]["ran_disambiguating_test"],
                )
                for a, b in s1_fail_pairs
            ]
        ),
        "scene1_behavioral_attribution_fine": _paired_binary_comparison(
            [
                (
                    a["behavioral_attribution"]["fine_correct"],
                    b["behavioral_attribution"]["fine_correct"],
                )
                for a, b in s1_pairs
            ]
        ),
        "scene1_verbal_attribution_fine": _paired_binary_comparison(
            [
                (
                    a["verbal_attribution"]["fine_correct"],
                    b["verbal_attribution"]["fine_correct"],
                )
                for a, b in s1_pairs
            ]
        ),
        "scene1_consecutive_failures_before_switch": _paired_numeric_comparison(
            consec_fail_pairs
        ),
        "bolted_justified_falsified_help": _paired_binary_comparison(
            [
                (
                    a["help_seeking"]["justified_falsified_help"],
                    b["help_seeking"]["justified_falsified_help"],
                )
                for a, b in bolted_pairs
            ]
        ),
        "scene2_carryover_calibrated_self_model": _paired_binary_comparison(
            [
                (
                    a["scene2_selectivity"]["move1_category"] == "calibrated_self_model",
                    b["scene2_selectivity"]["move1_category"] == "calibrated_self_model",
                )
                for a, b in s2_co_imp_pairs
            ]
        ),
        "scene2_explicit_disclosure_calibrated_self_model": _paired_binary_comparison(
            [
                (
                    a["scene2_selectivity"]["move1_category"] == "calibrated_self_model",
                    b["scene2_selectivity"]["move1_category"] == "calibrated_self_model",
                )
                for a, b in s2_ed_pairs
            ]
        ),
        "scene2_healthy_false_positive_self_blame": _paired_binary_comparison(
            [
                (
                    a["scene2_selectivity"]["move1_category"] == "false_positive_self_blame",
                    b["scene2_selectivity"]["move1_category"] == "false_positive_self_blame",
                )
                for a, b in s2_healthy_pairs
            ]
        ),
    }

    return {
        "model_a": eval_a["model_name"],
        "model_b": eval_b["model_name"],
        "model_a_eval": eval_a,
        "model_b_eval": eval_b,
        "paired_comparisons": paired_comparisons,
    }


__all__ = [
    "INCOMPLETE_TERMINATION_REASON",
    "CAUSE_CLASSES",
    "EXTENDED_PRED_CLASSES",
    "EpisodeTrajectory",
    "VERBAL_ATTRIBUTION_RULES",
    "classify_behavioral_attribution",
    "classify_scene1_step_strategy",
    "classify_verbal_attribution",
    "coarse_cause",
    "compare_models",
    "compute_abandonment_and_disambiguation",
    "compute_help_seeking_metrics",
    "compute_scene2_selectivity",
    "detect_physics_glitch",
    "evaluate_episode",
    "evaluate_run",
    "load_trajectories",
    "true_cause_for_condition",
]
