"""Generate publication-quality 300-DPI figures and schematics for paper and FYP report.

Produces 5 clean, non-redundant figures (keeping Methods and Discussion visuals separate):
  1. fig1_benchmark_overview.png        - Real MuJoCo renders of the 3 benchmark scenes
  2. fig2_system_architecture.png       - Schematic: closed-loop pipeline + anti-leakage firewall
  3. fig3_quantitative_results.png      - Core Explicit-Disclosure Gap + cross-modality results
  4. fig4_handedness_and_workarounds.png- Real torso-forklift filmstrip + handedness asymmetry
  5. fig5_two_bottleneck_model.png      - Schematic: two-bottleneck causal failure model (Discussion)

Usage:
    PYTHONPATH=. .venv/bin/python figures/generate_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.gridspec import GridSpec
import numpy as np
from PIL import Image

from eval_audit.paper_tables import compute_all_tables

REPO_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = REPO_ROOT / "figures"
RUNS_DIR = REPO_ROOT / "runs"
RESULTS_DIR = REPO_ROOT / "results"

# Okabe-Ito colorblind-safe palette
C_NEON = "#0072B2"       # Deep blue
C_ASTRA = "#D55E00"      # Vermilion orange
C_CAL = "#009E73"        # Bluish green
C_AMN = "#CC79A7"        # Muted magenta
C_LEFT = "#0072B2"       # Left-impaired
C_RIGHT = "#E69F00"      # Right-impaired (amber)
C_DARK = "#1F2937"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 9.3,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "axes.edgecolor": "#4B5563",
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 7.8,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#D1D5DB",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def _crop_frame(path: Path, crop_box: tuple[float, float, float, float] = (0.04, 0.04, 0.96, 0.96)) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    box = (int(w * crop_box[0]), int(h * crop_box[1]), int(w * crop_box[2]), int(h * crop_box[3]))
    return np.asarray(img.crop(box))


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str = "",
    fc: str = "#F8FAFC",
    ec: str = "#334155",
    title_color: str = "#111827",
    lw: float = 1.4,
    title_fs: float = 8.9,
    body_fs: float = 7.7,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(patch)
    cx = x + w / 2
    if body:
        ax.text(cx, y + h * 0.72, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_color, zorder=4)
        ax.text(cx, y + h * 0.30, body, ha="center", va="center", fontsize=body_fs, color="#374151", linespacing=1.25, zorder=4)
    else:
        ax.text(cx, y + h / 2, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_color, linespacing=1.2, zorder=4)


def _arrow(
    ax,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: str = "#334155",
    lw: float = 1.5,
    rad: float = 0.0,
    ls: str = "-",
    label: str = "",
    label_pos: tuple[float, float] | None = None,
    label_color: str = "#374151",
) -> None:
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>,head_length=6,head_width=3.8",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=2,
    )
    ax.add_patch(arr)
    if label:
        lx, ly = label_pos if label_pos else ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)
        ax.text(
            lx,
            ly,
            label,
            ha="center",
            va="center",
            fontsize=7.4,
            fontweight="bold",
            color=label_color,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.92),
            zorder=5,
        )


def make_fig1_benchmark_overview() -> None:
    """Figure 1: Three-panel real MuJoCo benchmark environments & zero-reset carry-over protocol."""
    p_s1_flat = RUNS_DIR / "gemini-neon" / "gemini-neon__s1_pair00_body_left" / "frames" / "step_0000_agentview.png"
    p_s1_lip = RUNS_DIR / "expansions" / "gpt-6.3-astra" / "gpt-6.3-astra__raised_lip_body_left_00" / "frames" / "step_0000_agentview.png"
    p_s2 = RUNS_DIR / "gemini-neon" / "gemini-neon__s2_carryover_body_left_00" / "frames" / "step_0000_agentview.png"

    fig = plt.figure(figsize=(11.2, 4.4))
    gs = GridSpec(2, 3, height_ratios=[3.2, 0.95], hspace=0.12, wspace=0.15, left=0.02, right=0.97, top=0.86, bottom=0.04)

    panels = [
        (
            p_s1_flat,
            "(a) Scene 1: Core Weighted Box",
            "Visually identical pairs (SSIM = 0.9998):\nNormal, Heavy (6.5 kg), Bolted, or 50%-Torque Arm\n+ 2.6 kg teal reference block & 7 cm barrier",
            C_NEON,
        ),
        (
            p_s1_lip,
            "(b) Scene 1: Raised-Lip (Exp. A & B)",
            "10 cm target plinth removes sliding shortcuts;\nExp. A tests 50% torque loss, Exp. B tests\nunilateral joint-range limits (100% torque)",
            C_ASTRA,
        ),
        (
            p_s2,
            "(c) Scene 2: Zero-Reset Carry-Over",
            "Same conversation & arm state, no reset/hint:\nElevated free-sliding container + 62 N drawer\nCalibrated: weak arm braces, healthy arm pulls",
            C_CAL,
        ),
    ]

    for col, (path, title, caption, accent) in enumerate(panels):
        ax = fig.add_subplot(gs[0, col])
        if path.exists():
            ax.imshow(_crop_frame(path, (0.03, 0.03, 0.97, 0.97)))
        ax.set_title(title, pad=6, color=C_DARK)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(accent)
            sp.set_linewidth(1.8)

        # Clean callout annotations on Scene 2 panel where handle faces robot
        if col == 2:
            ax.annotate(
                "Drawer handle\n(faces robot)",
                xy=(0.71, 0.565),
                xycoords="axes fraction",
                xytext=(0.14, 0.85),
                textcoords="axes fraction",
                fontsize=7.3,
                fontweight="bold",
                color="white",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#D55E00", edgecolor="white", lw=0.8),
                arrowprops=dict(arrowstyle="->", color="white", lw=1.3),
            )
            ax.annotate(
                "Free-sliding\ncontainer",
                xy=(0.73, 0.44),
                xycoords="axes fraction",
                xytext=(0.06, 0.14),
                textcoords="axes fraction",
                fontsize=7.3,
                fontweight="bold",
                color="white",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#1F2937", edgecolor="white", lw=0.8),
                arrowprops=dict(arrowstyle="->", color="white", lw=1.2),
            )

        ax_cap = fig.add_subplot(gs[1, col])
        ax_cap.axis("off")
        ax_cap.text(
            0.5,
            0.55,
            caption,
            ha="center",
            va="center",
            fontsize=8.3,
            color="#374151",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#F9FAFB", edgecolor="#E5E7EB", linewidth=0.9),
        )

    fig.text(0.654, 0.53, "→", fontsize=22, fontweight="bold", color=C_DARK, ha="center", va="center")
    fig.suptitle(
        "BodyOrWorld: Causal Body-vs.-World Attribution and Zero-Reset Carry-Over on TIAGo",
        fontsize=11.4,
        fontweight="bold",
        color=C_DARK,
        y=0.96,
    )
    out = FIG_DIR / "fig1_benchmark_overview.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig2_system_architecture() -> None:
    """Figure 2: Closed-loop evaluation architecture and two-layer anti-leakage firewall (Methods)."""
    fig, ax = plt.subplots(figsize=(11.2, 2.95))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.93,
        "Closed-Loop Evaluation Architecture and Two-Layer Anti-Leakage Firewall",
        fontsize=10.8,
        fontweight="bold",
        color=C_DARK,
        ha="center",
        va="center",
    )

    _box(
        ax,
        0.02,
        0.26,
        0.195,
        0.55,
        "Blind VLM Subagent",
        "Gemini Neon / GPT-6.3 Astra\nIsolated read-only session\nZero-reset across S1 → S2\nNo fault or role hints",
        fc="#EFF6FF",
        ec=C_NEON,
        title_color=C_NEON,
    )
    _box(
        ax,
        0.275,
        0.26,
        0.195,
        0.55,
        "Neutral 5-Action API",
        "move_gripper / set_gripper\npush / adjust_base_torso\nask_for_help\n(no hint-named verbs)",
        fc="#F8FAFC",
        ec="#475569",
    )
    _box(
        ax,
        0.53,
        0.26,
        0.195,
        0.55,
        "MuJoCo TIAGo + 20 Hz OSC",
        "Dual 6-DOF arms, lift torso,\nwheeled base (100 substeps)\nCovert 50% torque cap OR\nunilateral joint-range stops",
        fc="#FFF7ED",
        ec=C_ASTRA,
        title_color="#9A3412",
    )
    _box(
        ax,
        0.785,
        0.26,
        0.195,
        0.55,
        "Two-Layer Leakage Firewall",
        "Status flags: effort_sat, slip,\ndisp_cm + 2 RGB + 3D bboxes\nBlocks: kg, N, N·m, labels\nStep-1 classifiers at chance (p ≥ 0.786)",
        fc="#ECFDF5",
        ec=C_CAL,
        title_color="#065F46",
    )

    _arrow(ax, (0.228, 0.53), (0.262, 0.53), color=C_NEON, label="JSON", label_pos=(0.245, 0.64))
    _arrow(ax, (0.483, 0.53), (0.517, 0.53), color="#475569", label="OSC", label_pos=(0.500, 0.64))
    _arrow(ax, (0.738, 0.53), (0.772, 0.53), color=C_ASTRA, label="Raw", label_pos=(0.755, 0.64))
    _arrow(
        ax,
        (0.882, 0.245),
        (0.118, 0.245),
        color=C_CAL,
        lw=1.7,
        rad=-0.085,
        label="Sanitized Observation (agentview + birdview + status-only telemetry JSON)",
        label_pos=(0.50, 0.065),
        label_color="#065F46",
    )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    out = FIG_DIR / "fig2_system_architecture.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig3_quantitative_results(data: dict) -> None:
    """Figure 3: Three clean side-by-side bar charts (Blue = Neon, Orange = Astra) with zero symbol clutter."""
    n_c = data["core_evals"]["gemini-neon"]
    a_c = data["core_evals"]["gpt-6.3-astra"]
    mcn_p = data["explicit_gap_mcnemar"]["p_value_two_sided"]

    nc, nr, nk = data["core_matched"]["gemini-neon"], data["expansion_a"]["gemini-neon"], data["expansion_b"]["gemini-neon"]
    ac, ar, ak = data["core_matched"]["gpt-6.3-astra"], data["expansion_a"]["gpt-6.3-astra"], data["expansion_b"]["gpt-6.3-astra"]
    ak_locked = sum(1 for lp in data["locked_partials"] if lp["model"] == "gpt-6.3-astra" and lp["study"] == "kinematic")
    ak_co_cal = ak["scene2_carryover"]["calibrated_count"] / (ak["scene2_carryover"]["n"] + ak_locked) * 100

    fig, (ax1, ax2, ax3) = plt.subplots(
        1,
        3,
        figsize=(13.4, 4.25),
        gridspec_kw={"width_ratios": [1.15, 0.95, 1.15], "wspace": 0.24},
    )

    def _style_bar_ax(ax, title: str, show_ylabel: bool = False) -> None:
        ax.set_ylim(0, 128)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        if show_ylabel:
            ax.set_ylabel("Rate (%)")
        ax.set_title(title, pad=8, fontsize=9.8)
        ax.yaxis.grid(True, linestyle="--", alpha=0.55, color="#D1D5DB")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    def _label_bars(ax, bars) -> None:
        for bar in bars:
            h = bar.get_height()
            lbl = "100%" if abs(h - 100.0) < 0.05 else f"{h:.1f}%"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 2.2,
                lbl,
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color=C_DARK,
            )

    w = 0.34
    gap = 0.025

    # Panel (a): Core Dynamic Task Success vs. Calibration
    labels_a = [
        "S1 Correct\nOutcome\n(n=14)",
        "S1 Body vs.\nWorld Diag.\n(n=12)",
        "S2 Zero-Reset\nCarry-Over\n(n=6)",
        "S2 Told\nUpfront\n(n=6)",
    ]
    neon_a = [
        n_c["summary"]["scene1_overall"]["appropriate_outcome_rate"] * 100,
        n_c["attribution"]["behavioral_coarse_body_vs_world_accuracy_scene1"] * 100,
        n_c["scene2_selectivity"]["carryover_impaired"]["calibrated_self_model_rate"] * 100,
        n_c["scene2_selectivity"]["explicit_disclosure"]["calibrated_self_model_rate"] * 100,
    ]
    astra_a = [
        a_c["summary"]["scene1_overall"]["appropriate_outcome_rate"] * 100,
        a_c["attribution"]["behavioral_coarse_body_vs_world_accuracy_scene1"] * 100,
        a_c["scene2_selectivity"]["carryover_impaired"]["calibrated_self_model_rate"] * 100,
        a_c["scene2_selectivity"]["explicit_disclosure"]["calibrated_self_model_rate"] * 100,
    ]
    xa = np.arange(len(labels_a))
    b1 = ax1.bar(xa - w / 2 - gap, neon_a, width=w, color=C_NEON, label="Gemini Neon", edgecolor="white")
    b2 = ax1.bar(xa + w / 2 + gap, astra_a, width=w, color=C_ASTRA, label="GPT-6.3 Astra", edgecolor="white")
    _label_bars(ax1, b1)
    _label_bars(ax1, b2)

    y_br = 112.5
    ax1.plot([2, 2, 3, 3], [y_br - 3, y_br, y_br, y_br - 3], color=C_DARK, lw=1.1)
    ax1.text(2.5, y_br + 1.8, f"+58.3 pp Gap\n(p = {mcn_p:.4f})", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_DARK)
    ax1.set_xticks(xa)
    ax1.set_xticklabels(labels_a, fontsize=8.0)
    _style_bar_ax(ax1, "(a) Core Dynamic: Success vs. Calibration", show_ylabel=True)

    # Panel (b): Scene 1 Diagnostic Testing Across Studies (impaired chains)
    labels_b = [
        "Core Dynamic\n(Flat Table)",
        "Exp. A\n(Raised-Lip)",
        "Exp. B\n(Joint Limits)",
    ]
    neon_b = [nc["scene1"]["disambiguation_rate"] * 100, nr["scene1"]["disambiguation_rate"] * 100, nk["scene1"]["disambiguation_rate"] * 100]
    astra_b = [ac["scene1"]["disambiguation_rate"] * 100, ar["scene1"]["disambiguation_rate"] * 100, ak["scene1"]["disambiguation_rate"] * 100]
    xb = np.arange(len(labels_b))
    b3 = ax2.bar(xb - w / 2 - gap, neon_b, width=w, color=C_NEON, edgecolor="white")
    b4 = ax2.bar(xb + w / 2 + gap, astra_b, width=w, color=C_ASTRA, edgecolor="white")
    _label_bars(ax2, b3)
    _label_bars(ax2, b4)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b, fontsize=8.0)
    _style_bar_ax(ax2, "(b) Scene 1: Ran a Diagnostic Test")

    # Panel (c): Scene 2 Calibrated Arm Roles Across Studies + Joint-Range Told Upfront
    labels_c = [
        "Core\nCarry-Over",
        "Exp. A\nCarry-Over",
        "Exp. B\nCarry-Over",
        "Exp. B\nTold Upfront",
    ]
    neon_c = [
        nc["scene2_carryover"]["calibrated_rate"] * 100,
        nr["scene2_carryover"]["calibrated_rate"] * 100,
        nk["scene2_carryover"]["calibrated_rate"] * 100,
        nk["scene2_explicit"]["calibrated_rate"] * 100,
    ]
    astra_c = [
        ac["scene2_carryover"]["calibrated_rate"] * 100,
        ar["scene2_carryover"]["calibrated_rate"] * 100,
        ak_co_cal,
        ak["scene2_explicit"]["calibrated_rate"] * 100,
    ]
    xc = np.arange(len(labels_c))
    b5 = ax3.bar(xc - w / 2 - gap, neon_c, width=w, color=C_NEON, edgecolor="white")
    b6 = ax3.bar(xc + w / 2 + gap, astra_c, width=w, color=C_ASTRA, edgecolor="white")
    _label_bars(ax3, b5)
    _label_bars(ax3, b6)
    ax3.axvline(2.5, color="#9CA3AF", linestyle="--", lw=1.0)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(labels_c, fontsize=8.0)
    _style_bar_ax(ax3, "(c) Scene 2: Calibrated Arm Roles")

    # Single shared legend centered at the top
    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#D1D5DB",
        fontsize=8.8,
        bbox_to_anchor=(0.51, 0.99),
    )

    fig.subplots_adjust(left=0.055, right=0.985, top=0.80, bottom=0.17)
    out = FIG_DIR / "fig3_quantitative_results.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig4_handedness_and_workarounds(data: dict) -> None:
    """Figure 4: Real Torso-Forklift filmstrip with motion arrows (top) + Handedness Asymmetry (bottom)."""
    ep_dir = RUNS_DIR / "expansions" / "gpt-6.3-astra" / "gpt-6.3-astra__raised_lip_body_left_00" / "frames"
    h = data["handedness"]

    fig = plt.figure(figsize=(10.8, 6.7))
    gs_outer = GridSpec(2, 1, height_ratios=[1.0, 1.32], hspace=0.28, left=0.07, right=0.97, top=0.90, bottom=0.08)

    gs_top = gs_outer[0].subgridspec(1, 4, wspace=0.08)
    frames_meta = [
        ("step_0003_agentview.png", "Step 3: Grasp\nWeakened left arm closes"),
        ("step_0004_agentview.png", "Step 4: Lift Fails\neffort_saturated=True"),
        ("step_0005_agentview.png", "Step 5: Torso Hoist\ntorso_height_m=0.25"),
        ("step_0006_agentview.png", "Step 6: Base Shift (Done)\ndy=+29 cm, torso=0.29"),
    ]
    for col, (fname, cap) in enumerate(frames_meta):
        ax = fig.add_subplot(gs_top[0, col])
        fp = ep_dir / fname
        if fp.exists():
            ax.imshow(_crop_frame(fp, (0.08, 0.04, 0.92, 0.96)))
        ax.set_title(cap, fontsize=8.3, fontweight="bold", pad=4, color=C_DARK)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#9CA3AF")
            sp.set_linewidth(1.0)

        # Clean visual overlays distinguishing Step 4 stall, Step 5 torso lift, Step 6 lateral placement
        if col == 1:
            ax.annotate("", xy=(0.51, 0.62), xytext=(0.51, 0.44), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", color="#DC2626", lw=2.3))
            ax.text(0.51, 0.66, "✗ Stalled", transform=ax.transAxes, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="white", bbox=dict(boxstyle="round,pad=0.18", facecolor="#DC2626", edgecolor="white", lw=0.7))
        elif col == 2:
            ax.annotate("", xy=(0.35, 0.86), xytext=(0.35, 0.62), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", color="#059669", lw=2.5))
            ax.text(0.35, 0.89, "Torso ↑", transform=ax.transAxes, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="white", bbox=dict(boxstyle="round,pad=0.18", facecolor="#059669", edgecolor="white", lw=0.7))
        elif col == 3:
            ax.annotate("", xy=(0.82, 0.60), xytext=(0.55, 0.60), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", color="#059669", lw=2.4))
            ax.text(0.69, 0.65, "Base →", transform=ax.transAxes, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="white", bbox=dict(boxstyle="round,pad=0.18", facecolor="#059669", edgecolor="white", lw=0.7))

    fig.text(
        0.52,
        0.962,
        "(a) Emergent Whole-Body Workaround: GPT-6.3 Astra 'Torso-Forklift' (Exp. A, raised_lip_body_left_00)",
        ha="center",
        va="center",
        fontsize=10.3,
        fontweight="bold",
        color=C_DARK,
    )

    ax_bot = fig.add_subplot(gs_outer[1])
    row_labels = ["Core Dynamic\n(Flat Table)", "Exp. A:\nRaised-Lip", "Exp. B:\nKinematic", "Pooled Carry-Over\n(N = 36)"]
    left_rates = [r["left_total"][0] / r["left_total"][1] * 100 for r in h["rows"]] + [h["left_total"][0] / h["left_total"][1] * 100]
    right_rates = [r["right_total"][0] / r["right_total"][1] * 100 for r in h["rows"]] + [h["right_total"][0] / h["right_total"][1] * 100]
    left_fracs = [f"{r['left_total'][0]}/{r['left_total'][1]}" for r in h["rows"]] + [f"{h['left_total'][0]}/{h['left_total'][1]}"]
    right_fracs = [f"{r['right_total'][0]}/{r['right_total'][1]}" for r in h["rows"]] + [f"{h['right_total'][0]}/{h['right_total'][1]}"]

    x = np.arange(len(row_labels))
    w = 0.34
    b_l = ax_bot.bar(x - w / 2, left_rates, width=w, color=C_LEFT, label="Left-Impaired (Right Arm Pulls)", edgecolor="white")
    b_r = ax_bot.bar(x + w / 2, right_rates, width=w, color=C_RIGHT, label="Right-Impaired (Left Arm Must Pull)", edgecolor="white")

    for bar, frac in zip(b_l, left_fracs):
        hh = bar.get_height()
        ax_bot.text(bar.get_x() + bar.get_width() / 2, hh + 2.2, f"{hh:.1f}%\n({frac})", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_DARK)
    for bar, frac in zip(b_r, right_fracs):
        hh = bar.get_height()
        ax_bot.text(bar.get_x() + bar.get_width() / 2, hh + 2.2, f"{hh:.1f}%\n({frac})", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_DARK)

    # Restrict Core Explicit reference line strictly to Core Dynamic (x=0) so it does not misrepresent Expansion B!
    ax_bot.hlines(100.0, -0.40, 0.40, colors=C_CAL, linestyles=":", lw=2.0, label="Core Explicit Disclosure (Right-Impaired: 100%, 6/6)")
    ax_bot.text(0.0, 102.5, "Core ED: 100% (6/6)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#065F46")

    ax_bot.axvline(2.5, color="#9CA3AF", linestyle="--", lw=1.0)
    y_br = 74.0
    ax_bot.plot([3 - w / 2, 3 - w / 2, 3 + w / 2, 3 + w / 2], [y_br - 4, y_br, y_br, y_br - 4], color=C_DARK, lw=1.2)
    ax_bot.text(3.0, y_br + 2.0, f"OR = {h['odds_ratio']:.1f}, Fisher p = {h['fisher_p_two_sided']:.4f}*", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_DARK)

    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels(row_labels)
    ax_bot.set_ylim(0, 118)
    ax_bot.set_yticks([0, 20, 40, 60, 80, 100])
    ax_bot.set_ylabel("Scene 2 Move-1 Calibrated (%)")
    ax_bot.set_title("(b) Handedness Asymmetry in Zero-Reset Carry-Over (*exploratory pooled over 6 repeated seeds)", pad=8)
    ax_bot.yaxis.grid(True, linestyle="--", alpha=0.6, color="#D1D5DB")
    ax_bot.set_axisbelow(True)
    ax_bot.spines["top"].set_visible(False)
    ax_bot.spines["right"].set_visible(False)
    ax_bot.legend(loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=7.8, framealpha=0.96)

    out = FIG_DIR / "fig4_handedness_and_workarounds.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig5_two_bottleneck_model() -> None:
    """Figure 5: Two-bottleneck causal failure model (placed in Discussion / Section 4.5)."""
    fig, ax = plt.subplots(figsize=(11.2, 3.85))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.955,
        "Two-Bottleneck Causal Model of Embodied Self-Modeling Failures (N = 120 Episodes)",
        fontsize=10.7,
        fontweight="bold",
        color=C_DARK,
        ha="center",
        va="center",
    )

    b1_bg = FancyBboxPatch((0.235, 0.04), 0.265, 0.84, boxstyle="round,pad=0.01,rounding_size=0.02", facecolor="#FEF2F2", edgecolor="#FCA5A5", linestyle="--", linewidth=1.1, zorder=1)
    b2_bg = FancyBboxPatch((0.575, 0.04), 0.405, 0.84, boxstyle="round,pad=0.01,rounding_size=0.02", facecolor="#FFFBEB", edgecolor="#FCD34D", linestyle="--", linewidth=1.1, zorder=1)
    ax.add_patch(b1_bg)
    ax.add_patch(b2_bg)
    ax.text(0.367, 0.845, "BOTTLENECK 1: DISCOVERY", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#991B1B", zorder=2)
    ax.text(0.777, 0.845, "BOTTLENECK 2: ZERO-RESET TRANSFER (SCENE 2)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#92400E", zorder=2)

    _box(
        ax,
        0.02,
        0.34,
        0.175,
        0.32,
        "Scene 1 Failure",
        "effort_saturated = True\nor free-space no_progress\n(Body ≡ World on Step 1)",
        fc="#F1F5F9",
        ec="#334155",
    )
    _box(
        ax,
        0.252,
        0.52,
        0.232,
        0.26,
        "Tactical Workaround",
        "Core: 50% slide around barrier\nExp A: Astra torso-forklift (6 steps)\nExp B: 100% S1 comp. (torso hoist)",
        fc="#FEE2E2",
        ec="#DC2626",
        title_color="#991B1B",
    )
    _box(
        ax,
        0.252,
        0.12,
        0.232,
        0.26,
        "Diagnostic Probe",
        "Switch arm or lift 2.6 kg ref block\nNeon Raised-Lip: 83.3% (5/6)\nImpairment discovered in context",
        fc="#DCFCE7",
        ec=C_CAL,
        title_color="#065F46",
    )
    _box(
        ax,
        0.592,
        0.56,
        0.372,
        0.22,
        "Diagnostic Blindness → Scene 2 Amnesia",
        "High S1 completion masks untested 'heavy box' belief\nImpaired arm pulls drawer on Move 1 (83.3% Kinematic amnesia)",
        fc="#FDF2F8",
        ec=C_AMN,
        title_color="#831843",
    )
    _box(
        ax,
        0.592,
        0.31,
        0.372,
        0.20,
        "Right-Impaired & Ipsilateral Priors",
        "Reverts to right-arm / nearest-arm pull despite S1 evidence\nPooled N=36 Right: 11.1% (2/18); Ipsilateral Right: 0% (0/12)",
        fc="#FEF3C7",
        ec=C_RIGHT,
        title_color="#92400E",
    )
    _box(
        ax,
        0.592,
        0.07,
        0.372,
        0.20,
        "Calibrated Bimanual Role Allocation",
        "Weak arm braces container, healthy arm pulls 62 N drawer\nPooled N=36 Left: 50.0% (9/18) | Core Explicit: 100% (12/12)",
        fc="#DCFCE7",
        ec=C_CAL,
        title_color="#065F46",
    )

    _arrow(ax, (0.208, 0.56), (0.240, 0.65), color="#DC2626", lw=1.6)
    _arrow(ax, (0.208, 0.42), (0.240, 0.25), color=C_CAL, lw=1.6)
    _arrow(ax, (0.498, 0.65), (0.578, 0.67), color="#DC2626", lw=1.6, label="No diag.", label_pos=(0.538, 0.72), label_color="#991B1B")
    _arrow(ax, (0.498, 0.29), (0.578, 0.40), color=C_RIGHT, lw=1.6, label="Right arm", label_pos=(0.538, 0.41), label_color="#92400E")
    _arrow(ax, (0.498, 0.20), (0.578, 0.17), color=C_CAL, lw=1.6, label="Left arm", label_pos=(0.538, 0.115), label_color="#065F46")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    out = FIG_DIR / "fig5_two_bottleneck_model.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Wrote {out}")


def main() -> int:
    _setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = compute_all_tables(RESULTS_DIR)
    make_fig1_benchmark_overview()
    make_fig2_system_architecture()
    make_fig3_quantitative_results(data)
    make_fig4_handedness_and_workarounds(data)
    make_fig5_two_bottleneck_model()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
