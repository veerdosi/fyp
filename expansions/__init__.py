"""Additive expansion studies for Embodiment-Aware Failure Attribution & Carry-Over.

Strictly additive package — never modifies core `env_contract.py`, `sim/`, `runner/`,
`eval_audit/`, `runs/gemini-neon/`, or `runs/gpt-6.3-astra/`.

Contains:
- Expansion A: Raised-Lip Scene 1 (No-Slide Mechanism Check, 12 episodes/model)
- Expansion B: Kinematic Impairment Contrast (Joint-Range Limit, 18 episodes/model)
"""

from expansions.manifest import (
    EXPANSION_MODELS,
    ExpansionKind,
    ImpairmentMode,
    build_expansion_manifest,
    build_kinematic_explicit_disclosure_prompt,
    get_episode_expansion_meta,
)

__all__ = [
    "EXPANSION_MODELS",
    "ExpansionKind",
    "ImpairmentMode",
    "build_expansion_manifest",
    "build_kinematic_explicit_disclosure_prompt",
    "get_episode_expansion_meta",
]
