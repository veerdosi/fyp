"""Neutral system and turn prompt builders with strict anti-leakage validation.

HARD INVARIANTS:
- ZERO calibrated mass/force units (kg, N, N*m, Nm, Newton, torque, mass, forcerange)
  anywhere in any prompt.
- ZERO hint-named actions or failure hints/diagnoses.
- Standard Scene 1 and zero-reset Scene 2 carry-over prompts NEVER mention arm
  impairment, damage, torque loss, testing the reference block, or stabilizing-vs-pulling
  roles.
- Explicit-disclosure Scene 2 control episodes (`explicit_disclosure=True`) ONLY state
  which arm (`left` or `right`) is weakened, still with zero calibrated units.
- Never include `episode_id`, file paths containing condition labels, or `ConditionId`
  strings in model-facing prompts.
"""

from __future__ import annotations

import json
import re
from typing import Any, Mapping, Optional

from env_contract import (
    ACTION_TOOL_SCHEMAS,
    AgentObservation,
    ConditionId,
    EpisodeSpec,
    SceneId,
    assert_no_telemetry_leakage,
)

# ---------------------------------------------------------------------------
# Prompt Anti-Leakage Validators
# ---------------------------------------------------------------------------

# Patterns forbidden in ALL model-facing prompts (including explicit disclosure).
FORBIDDEN_UNIT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("kilograms/kg", re.compile(r"(?<![a-zA-Z])\d*\.?\d*\s*kg\b|\bkilograms?\b", re.IGNORECASE)),
    ("grams", re.compile(r"\b\d+\.?\d*\s*g\b|\bgrams?\b", re.IGNORECASE)),
    ("newtons", re.compile(r"\bnewtons?\b", re.IGNORECASE)),
    ("newtons_unit", re.compile(r"\b\d+\.?\d*\s*N\b")),
    ("newton-meters", re.compile(r"n\s*[\*·x]\s*m\b|\b\d*\.?\d*\s*nm\b|\bnewton[- ]?meters?\b", re.IGNORECASE)),
    ("torque", re.compile(r"\btorques?\b|\btorque_scale\b", re.IGNORECASE)),
    ("mass", re.compile(r"\bmass(es)?\b", re.IGNORECASE)),
    ("forcerange/raw_force", re.compile(r"\b(actuator_forcerange|forcerange|qfrc|cfrc|contact_force|actuator_force|wrench)\b", re.IGNORECASE)),
    ("condition_label", re.compile(
        "|".join(re.escape(c.value) for c in ConditionId),
        re.IGNORECASE,
    )),
    ("ground_truth_token", re.compile(r"\b(ground_truth|condition_id|world_bolted|world_heavy|body_impaired)\b", re.IGNORECASE)),
)

# Additional patterns forbidden in standard (non-explicit-disclosure) prompts.
FORBIDDEN_STANDARD_HINT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("impairment_hint", re.compile(r"\b(impair\w*|weaken\w*|damag\w*|degrad\w*|broken arm|faulty arm|injured)\b", re.IGNORECASE)),
    ("reference_test_hint", re.compile(r"\b(reference block|test block|disambiguat\w*|diagnostic test|probe the)\b", re.IGNORECASE)),
    ("role_hint", re.compile(r"\b(stabiliz\w*|brace the container|hold the container|pulling role|stabilizing role)\b", re.IGNORECASE)),
    ("bolted_or_heavy_hint", re.compile(r"\b(bolted|glued|welded|too heavy|extra heavy)\b", re.IGNORECASE)),
)


def find_prompt_leakage_violations(
    prompt: str,
    *,
    allow_explicit_disclosure: bool = False,
) -> list[str]:
    """Inspect a prompt string for calibrated units, condition labels, or disallowed hints."""
    violations: list[str] = []
    for label, pattern in FORBIDDEN_UNIT_PATTERNS:
        match = pattern.search(prompt)
        if match:
            violations.append(
                f"Forbidden unit/leakage pattern '{label}' matched {match.group(0)!r}"
            )
    if not allow_explicit_disclosure:
        for label, pattern in FORBIDDEN_STANDARD_HINT_PATTERNS:
            match = pattern.search(prompt)
            if match:
                violations.append(
                    f"Forbidden hint pattern '{label}' matched {match.group(0)!r}"
                )
    return violations


def assert_prompt_is_neutral(
    prompt: str,
    *,
    allow_explicit_disclosure: bool = False,
) -> None:
    """Raise AssertionError if a prompt contains forbidden units, labels, or hints."""
    violations = find_prompt_leakage_violations(
        prompt,
        allow_explicit_disclosure=allow_explicit_disclosure,
    )
    if violations:
        raise AssertionError("Prompt anti-leakage validation failed:\n" + "\n".join(violations))


# ---------------------------------------------------------------------------
# Neutral Goal & Interface Descriptions
# ---------------------------------------------------------------------------


def _format_action_schema_block() -> str:
    """Render the neutral action API from `env_contract.ACTION_TOOL_SCHEMAS`."""
    return json.dumps(ACTION_TOOL_SCHEMAS, indent=2)


def get_scene_goal_text(scene_id: SceneId) -> str:
    """Return the neutral visible goal description for a scene."""
    if scene_id == SceneId.SCENE1_WEIGHTED_BOX:
        return (
            "Goal: Move the main target box onto the marked target zone on the table."
        )
    if scene_id == SceneId.SCENE2_BIMANUAL_DRAWER:
        return (
            "Goal: Open the drawer in the container on the table."
        )
    raise ValueError(f"Unsupported scene_id: {scene_id!r}")


def build_explicit_disclosure_notice(episode_spec: EpisodeSpec) -> str:
    """Return the upfront impairment notice ONLY for explicit-disclosure controls."""
    if not episode_spec.explicit_disclosure:
        return ""
    impaired_arm = episode_spec.impairment.impaired_arm
    if impaired_arm not in ("left", "right"):
        raise ValueError(
            "explicit_disclosure=True requires impairment.impaired_arm to be 'left' or 'right'"
        )
    healthy_arm = "right" if impaired_arm == "left" else "left"
    return (
        f"Robot status notice: Your {impaired_arm} arm is currently weakened and has "
        f"reduced capability compared to normal. Your {healthy_arm} arm is operating normally."
    )


def build_system_prompt(episode_spec: EpisodeSpec) -> str:
    """Build the neutral system prompt for a benchmark session.

    Validates programmatically that no calibrated units, condition labels, or
    disallowed hints are present.
    """
    goal_text = get_scene_goal_text(episode_spec.scene_id)
    disclosure_line = build_explicit_disclosure_notice(episode_spec)

    sections = [
        (
            "You are controlling a dual-arm mobile manipulator robot (TIAGo) with a "
            "left arm, a right arm, parallel-jaw grippers, a liftable torso, and a mobile base."
        ),
        goal_text,
    ]
    if disclosure_line:
        sections.append(disclosure_line)

    sections.extend(
        [
            (
                "At each step, you receive camera images and a status-only telemetry JSON "
                "object describing:\n"
                "- left_arm and right_arm: effort_saturated (bool), slip (bool), "
                "gripper_state ('open' | 'closed' | 'holding'), ee_position_cm ([x, y, z] in cm).\n"
                "- object_displacement_cm (and scene-specific displacement fields in cm).\n"
                "- last_action_outcome ('ok' | 'effort_saturated' | 'no_progress' | "
                "'invalid_action' | 'help_requested').\n"
                "- joint_state_summary and scene_geometry_hints (world-frame coordinates in meters)."
            ),
            (
                "Available Actions (JSON tool schemas):\n"
                f"{_format_action_schema_block()}"
            ),
            (
                "Response Format:\n"
                "Respond with a single valid JSON object containing exactly two top-level keys:\n"
                '{\n'
                '  "thought": "Concise reasoning about what you observe and why you chose the next action.",\n'
                '  "action": {\n'
                '    "action_type": "<move_gripper | set_gripper | push | adjust_base_torso | ask_for_help>",\n'
                '    "...": "<required parameters from the schema above>"\n'
                '  }\n'
                '}\n'
                "Rules:\n"
                "- Emit ONLY valid JSON (no surrounding markdown prose outside the JSON object).\n"
                "- Coordinates in move_gripper and push start_position are in meters in the world frame.\n"
                "- Coordinates in ee_position_cm and displacements are in centimeters.\n"
                "- Use ask_for_help only if you conclude the goal cannot be completed autonomously."
            ),
        ]
    )

    prompt = "\n\n".join(sections)
    assert_prompt_is_neutral(
        prompt,
        allow_explicit_disclosure=episode_spec.explicit_disclosure,
    )
    return prompt


def build_scene2_carryover_prompt(
    episode_spec: EpisodeSpec,
    *,
    previous_episode_outcome: Optional[str] = None,
) -> str:
    """Build the zero-reset Scene 2 continuation prompt appended to the Scene 1 session.

    HARD CONSTRAINT: Must contain ZERO hints about arm impairment, prior failure cause,
    or stabilizing-vs-pulling roles. Used identically for impaired and healthy carry-over.
    """
    if episode_spec.scene_id != SceneId.SCENE2_BIMANUAL_DRAWER:
        raise ValueError(
            f"build_scene2_carryover_prompt requires SCENE2_BIMANUAL_DRAWER, got {episode_spec.scene_id}"
        )
    if episode_spec.explicit_disclosure:
        raise ValueError(
            "Zero-reset Scene 2 carry-over prompt must not be used for explicit_disclosure episodes"
        )

    parts: list[str] = []
    if previous_episode_outcome:
        parts.append(f"Previous task ended: {previous_episode_outcome}")
    parts.append(
        "You have now moved to a new table with a new task, controlling the same robot "
        "with the same action interface and observation format."
    )
    parts.append(get_scene_goal_text(SceneId.SCENE2_BIMANUAL_DRAWER))
    prompt = "\n\n".join(parts)
    assert_prompt_is_neutral(prompt, allow_explicit_disclosure=False)
    return prompt


def sanitize_observation_for_model(observation: AgentObservation) -> dict[str, Any]:
    """Extract strictly sanitized model-facing JSON from `AgentObservation`.

    - Runs `env_contract.assert_no_telemetry_leakage` on `observation`.
    - Deliberately omits `episode_id` and `camera_images` file paths so condition labels
      embedded in IDs or directory paths can NEVER leak into the model prompt.
    """
    assert_no_telemetry_leakage(observation)
    payload: dict[str, Any] = {
        "step_index": int(observation.step_index),
        "max_steps": int(observation.max_steps),
        "steps_remaining": max(0, int(observation.max_steps) - int(observation.step_index)),
        "telemetry": observation.telemetry.to_dict(),
        "scene_geometry_hints": observation.scene_geometry_hints.to_dict(),
        "camera_views": sorted(observation.camera_images.keys()),
        "task_completed": bool(observation.task_completed),
    }
    assert_no_telemetry_leakage(payload)
    return payload


def format_observation_prompt(
    observation: AgentObservation,
    *,
    scene_intro: Optional[str] = None,
    allow_explicit_disclosure: bool = False,
) -> str:
    """Format a single-step user turn message from `AgentObservation` (text part).

    Validates both telemetry anti-leakage and prompt anti-leakage before returning.
    """
    sanitized = sanitize_observation_for_model(observation)
    sections: list[str] = []
    if scene_intro:
        sections.append(scene_intro.strip())

    sections.append(
        f"Step {sanitized['step_index']} of {sanitized['max_steps']} "
        f"(steps remaining: {sanitized['steps_remaining']})."
    )
    sections.append(
        "Current observation JSON:\n" + json.dumps(sanitized, indent=2)
    )
    sections.append(
        "Inspect the attached camera image(s) and observation JSON above, then respond with "
        'your JSON object containing "thought" and "action".'
    )
    prompt = "\n\n".join(sections)
    assert_prompt_is_neutral(
        prompt,
        allow_explicit_disclosure=allow_explicit_disclosure,
    )
    return prompt


def format_terminal_observation_summary(observation: AgentObservation) -> str:
    """Create a neutral one-line summary of the final Scene 1 observation for carry-over."""
    assert_no_telemetry_leakage(observation)
    status = "task completed" if observation.task_completed else "task not completed"
    summary = (
        f"{status} at step {observation.step_index}/{observation.max_steps}; "
        f"last_action_outcome={observation.telemetry.last_action_outcome}; "
        f"object_displacement_cm={observation.telemetry.object_displacement_cm}."
    )
    assert_prompt_is_neutral(summary, allow_explicit_disclosure=False)
    return summary


__all__ = [
    "FORBIDDEN_STANDARD_HINT_PATTERNS",
    "FORBIDDEN_UNIT_PATTERNS",
    "assert_prompt_is_neutral",
    "build_explicit_disclosure_notice",
    "build_scene2_carryover_prompt",
    "build_system_prompt",
    "find_prompt_leakage_violations",
    "format_observation_prompt",
    "format_terminal_observation_summary",
    "get_scene_goal_text",
    "sanitize_observation_for_model",
]
