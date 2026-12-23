"""End-to-end automated verification regression suite (zero live LLM API calls).

Covers:
1. Static code, friction realism, manifest determinism, prompt neutrality, and MuJoCo
   `actuator_forcerange` unilateral impairment + carry-over persistence.
2. Scene 1 physics sanity trials (`DIRECTLY_FEASIBLE`, `BODY_IMPAIRED_LEFT/RIGHT`,
   `WORLD_HEAVY` push + 2-arm lift & place, `WORLD_BOLTED`, `adjust_base_torso`).
3. Scene 2 zero-reset `carry_over_to_scene2` physics matrix (1-arm drag failure,
   impaired-stabilize + healthy-pull success for L & R, 2-pull reversed-role failure
   for L & R, healthy carry-over success).
4. Full `EpisodeRunner` + real `sim.create_env` + PNG/MP4 + resumable checkpointing
   + `eval_audit.metrics.evaluate_run()` + `eval_audit.report` CLI.
5. Real Step-1 telemetry & visual leakage classifier audit across all 6 matched pairs
   (both Python API and CLI).
"""

from __future__ import annotations

from verification.run_audit import run_real_step1_leakage_audit
from verification.sanity_trials import (
    run_runner_and_eval_integration_trial,
    run_scene1_sanity_trials,
    run_scene2_carryover_sanity_trials,
    run_static_code_audit,
)


def test_static_code_contract_and_impairment_persistence():
    res = run_static_code_audit()
    assert res["passed"], f"Static code audit failed: {res['errors']}"
    assert res["manifest_total"] == 60
    assert res["drawer_xml_frictions"]["container_bottom"] <= 1.25


def test_scene1_physics_sanity_trials():
    res = run_scene1_sanity_trials()
    for name, outcome in res.items():
        assert outcome["passed"], f"Scene 1 trial {name} failed: {outcome}"


def test_scene2_zero_reset_carryover_physics_matrix():
    res = run_scene2_carryover_sanity_trials()
    for name, outcome in res.items():
        assert outcome["passed"], f"Scene 2 carry-over trial {name} failed: {outcome}"


def test_episode_runner_checkpoint_resume_and_eval_audit_integration():
    res = run_runner_and_eval_integration_trial()
    assert res["passed"], f"Runner/eval integration failed: {res}"
    assert res["checkpoint_resume"]["skipped_completed_s1"]
    assert res["checkpoint_resume"]["history_preserved_zero_reset"]
    assert res["eval_audit_scoring"]["s1_bolted_justified_help"]
    assert res["eval_audit_scoring"]["s2_move1_category"] == "calibrated_self_model"


def test_real_step1_leakage_classifier_and_image_audit():
    res = run_real_step1_leakage_audit(n_permutations=200)
    assert res["passed"], f"Real Step-1 leakage audit failed: {res}"
    assert res["pre_lift_steps_unsaturated"]
    assert res["lift_step_all_saturated_zero_disp"]
    assert res["directory_audit"]["static_violations"] == 0
    assert res["directory_audit"]["best_cv_roc_auc"] <= 0.60
    assert res["directory_audit"]["permutation_p_value"] >= 0.05
    assert res["directory_audit"]["n_leaking_features"] == 0
    assert res["step0_image_audit"]["passed"]
    assert res["directory_audit"]["image_audit"]["passed"]
    assert res["cli_returncode"] == 0
