"""Publication-grade vector diagram generator for AEI Section 1 & 3 (Fig. 1 - Fig. 4).

Reuses the unified Elsevier / AEI typography and color palette from plot_style.py
and exports PDF (fonttype 42), SVG (fonttype 'none'), and 600 DPI PNG to
paper_figures_sec1_3/.

Usage:
    python scripts/generate_sec1_3_figures.py --figs all
    python scripts/generate_sec1_3_figures.py --figs 1 2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from plot_style import (
    WORKSPACE_ROOT,
    apply_aei_style,
    fig_size_mm,
    save_figure,
)

SEC1_3_OUT_DIR = WORKSPACE_ROOT / "paper_figures_sec1_3"

# ---------------------------------------------------------------------------
# Semantic Diagram Box Styles (100% consistent with Section 4 palette)
# ---------------------------------------------------------------------------
BOX_STYLES = {
    "teal": dict(fc="#F0FDFA", ec="#0F766E", lw=1.20, tc="#0F172A"),
    "teal_bold": dict(fc="#CCFBF1", ec="#0F766E", lw=1.45, tc="#0F172A"),
    "slate": dict(fc="#F8FAFC", ec="#334155", lw=0.95, tc="#0F172A"),
    "slate_dark": dict(fc="#E2E8F0", ec="#334155", lw=1.05, tc="#0F172A"),
    "ochre": dict(fc="#FFFBEB", ec="#C28538", lw=1.00, tc="#0F172A"),
    "ochre_dash": dict(fc="#FFFBEB", ec="#B45309", lw=1.05, ls="--", tc="#0F172A"),
    "blue": dict(fc="#F0F9FF", ec="#0284C7", lw=1.00, tc="#0F172A"),
    "blue_bold": dict(fc="#E0F2FE", ec="#0284C7", lw=1.20, tc="#0F172A"),
    "white": dict(fc="#FFFFFF", ec="#94A3B8", lw=0.80, tc="#0F172A"),
}


def setup_canvas(ax: plt.Axes, xlim: tuple[float, float], ylim: tuple[float, float]) -> None:
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    style: str = "slate",
    fontsize: float = 6.8,
    bold: bool = False,
    rounding: float = 1.4,
    zorder: int = 3,
    ha: str = "center",
    va: str = "center",
    linespacing: float = 1.15,
) -> dict[str, Any]:
    """Draw a rounded box at (x, y) bottom-left with width w, height h and return exact anchors."""
    st = BOX_STYLES[style]
    patch = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=st["fc"],
        edgecolor=st["ec"],
        linewidth=st["lw"],
        linestyle=st.get("ls", "-"),
        zorder=zorder,
    )
    ax.add_patch(patch)
    if text:
        tx = x + w / 2.0 if ha == "center" else x + 0.08 * w
        ty = y + h / 2.0
        ax.text(
            tx,
            ty,
            text,
            ha=ha,
            va=va,
            fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            color=st["tc"],
            linespacing=linespacing,
            zorder=zorder + 1,
        )
    return {
        "x0": x,
        "x1": x + w,
        "y0": y,
        "y1": y + h,
        "cx": x + w / 2.0,
        "cy": y + h / 2.0,
        "top": (x + w / 2.0, y + h),
        "bottom": (x + w / 2.0, y),
        "left": (x, y + h / 2.0),
        "right": (x + w, y + h / 2.0),
    }


def draw_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = "#334155",
    lw: float = 1.0,
    ls: str = "-",
    rad: float = 0.0,
    mutation_scale: float = 8.5,
    zorder: int = 4,
    arrowstyle: str = "-|>",
) -> None:
    arr = mpatches.FancyArrowPatch(
        p0,
        p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=arrowstyle,
        mutation_scale=mutation_scale,
        color=color,
        linewidth=lw,
        linestyle=ls,
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=zorder,
    )
    ax.add_patch(arr)


def draw_ortho_arrow(
    ax: plt.Axes,
    pts: list[tuple[float, float]],
    color: str = "#334155",
    lw: float = 1.0,
    ls: str = "-",
    mutation_scale: float = 8.5,
    zorder: int = 4,
) -> None:
    """Draw a clean multi-segment orthogonal polyline ending with a crisp arrowhead."""
    if len(pts) < 2:
        return
    if len(pts) > 2:
        xs = [p[0] for p in pts[:-1]]
        ys = [p[1] for p in pts[:-1]]
        ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, solid_joinstyle="miter", zorder=zorder)
    draw_arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, mutation_scale=mutation_scale, zorder=zorder)


# =============================================================================
# FIG. 1 (Sec 1): Multi-System TBM Thermal Processes & Three Core Challenges
# (Strictly conceptual - ZERO Section 4 numeric values)
# =============================================================================
def build_fig1() -> dict[str, Any]:
    fig = plt.figure(figsize=fig_size_mm(190.0, 98.0))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.16, 1.0], wspace=0.08)

    # -------------------------------------------------------------------------
    # (a) Multi-system TBM thermal processes in advancing tunnels
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0])
    setup_canvas(ax_a, (0, 100), (0, 92))
    ax_a.text(0.5, 90.8, "(a) Multi-system TBM thermal processes", fontsize=8.8, fontweight="bold", va="top", ha="left")

    # Outer dashed tunnel rock-mass envelope
    tunnel = mpatches.FancyBboxPatch(
        (1.5, 16.5),
        97.0,
        68.5,
        boxstyle="round,pad=0.0,rounding_size=2.2",
        facecolor="#F8FAFC",
        edgecolor="#94A3B8",
        linewidth=0.95,
        linestyle="--",
        zorder=1,
    )
    ax_a.add_patch(tunnel)
    ax_a.text(3.5, 83.4, "Excavated tunnel rock mass & ambient thermal boundary", fontsize=6.4, style="italic", color="#475569", va="top", ha="left", zorder=2)

    # Cutterhead (left vertical excitation block)
    b_cut = draw_box(
        ax_a, 3.8, 42.0, 15.2, 31.0,
        "Cutterhead\nFace\n\nTorque &\nThrust",
        style="ochre", fontsize=6.4, bold=True, rounding=1.6,
    )
    # Hydraulic pumps (lower left excitation block)
    b_pump = draw_box(
        ax_a, 3.8, 25.5, 15.2, 13.0,
        "Hydraulic\nPumps &\nPressures",
        style="ochre", fontsize=6.2, bold=True, rounding=1.5,
    )

    # Four core thermal-capacity components (middle column, generous width = 34.0)
    b_m1 = draw_box(ax_a, 27.5, 64.5, 34.0, 10.2, "Main Drive Motor\n(fast thermal response)", style="teal", fontsize=6.3, bold=True)
    b_m3 = draw_box(ax_a, 27.5, 51.5, 34.0, 10.2, "Main Drive Reducer\n(delayed thermal lag)", style="teal", fontsize=6.3, bold=True)
    b_gear = draw_box(ax_a, 27.5, 38.5, 34.0, 10.2, "Gear Oil Tank\n(large oil-sump inertia)", style="teal", fontsize=6.3, bold=True)
    b_hyd = draw_box(ax_a, 27.5, 25.5, 34.0, 10.2, "Hydraulic Oil Tank\n(multi-circuit return)", style="teal", fontsize=6.3, bold=True)

    # Shared cooling circuit (right vertical block)
    b_cool = draw_box(
        ax_a, 72.5, 27.5, 23.8, 45.5,
        "Shared Cooling\nCircuits\n\nInner-loop\nwater supply\n&\nOuter-loop\nheat exchanger\n\n(cooling anchor &\ncross-coupling)",
        style="blue", fontsize=6.2, bold=False, rounding=1.8,
    )

    # 1) Heat generation arrows (warm ochre solid)
    draw_ortho_arrow(ax_a, [(b_cut["x1"], 69.6), b_m1["left"]], color="#C28538", lw=1.2)
    draw_ortho_arrow(ax_a, [(b_cut["x1"], 56.6), b_m3["left"]], color="#C28538", lw=1.2)
    draw_ortho_arrow(ax_a, [(b_cut["x1"], 45.5), (23.2, 45.5), (23.2, 43.6), b_gear["left"]], color="#C28538", lw=1.2)
    draw_ortho_arrow(ax_a, [b_pump["right"], (23.2, b_pump["cy"]), (23.2, b_hyd["cy"]), b_hyd["left"]], color="#C28538", lw=1.2)
    ax_a.text(23.2, 75.5, "Heat\ngen.", fontsize=6.0, color="#B45309", fontweight="bold", ha="center", va="bottom")

    # 2) Shared cooling loops (cerulean blue double-direction arrows)
    for b_comp in (b_m1, b_m3, b_gear, b_hyd):
        cy = b_comp["cy"]
        draw_arrow(ax_a, (b_cool["x0"], cy + 1.5), (b_comp["x1"], cy + 1.5), color="#0284C7", lw=0.95, mutation_scale=7.5)
        draw_arrow(ax_a, (b_comp["x1"], cy - 1.5), (b_cool["x0"], cy - 1.5), color="#0284C7", lw=0.85, ls="--", mutation_scale=7.5)
    ax_a.text(67.0, 75.5, "Supply /\nreturn", fontsize=5.9, color="#0284C7", fontweight="bold", ha="center", va="bottom")

    # Candidate adjacent conduction dashed line between Motor & Reducer
    draw_arrow(ax_a, (b_m1["cx"], b_m1["y0"]), (b_m3["cx"], b_m3["y1"]), color="#B45309", lw=0.95, ls="--", arrowstyle="<->", mutation_scale=6.5)

    # 3) Bottom regime switching strip inside tunnel
    ax_a.text(3.8, 20.5, "Regime:", fontsize=6.3, fontweight="bold", color="#334155", va="center", ha="left", zorder=3)
    strip_x = 16.5
    strip_segs = [
        (17.5, "Excavation", "#FEF3C7", "#C28538"),
        (14.0, "Shutdown", "#E2E8F0", "#64748B"),
        (17.5, "Excavation", "#FEF3C7", "#C28538"),
        (13.0, "Regrip", "#E2E8F0", "#64748B"),
        (17.5, "Excavation", "#FEF3C7", "#C28538"),
    ]
    for sw, slbl, sfc, sec in strip_segs:
        rect = mpatches.FancyBboxPatch((strip_x, 18.2), sw - 0.9, 4.6, boxstyle="round,pad=0.0,rounding_size=0.6", fc=sfc, ec=sec, lw=0.75, zorder=3)
        ax_a.add_patch(rect)
        ax_a.text(strip_x + (sw - 0.9) / 2, 20.5, slbl, fontsize=5.6, ha="center", va="center", color="#1E293B", fontweight="bold", zorder=4)
        strip_x += sw

    # Tunnel advancement arrow well above legend
    draw_arrow(ax_a, (12.0, 12.2), (88.0, 12.2), color="#334155", lw=1.25, mutation_scale=10.0)
    ax_a.text(50.0, 9.6, "Tunnel advancement & seasonal shift (nonstationary boundary)", fontsize=6.4, fontweight="bold", color="#334155", ha="center", va="top")

    # Compact legend cleanly below advancement label
    leg_items = [
        mpatches.Patch(fc="#FFFBEB", ec="#C28538", lw=0.9, label="Heat generation"),
        mpatches.Patch(fc="#F0F9FF", ec="#0284C7", lw=0.9, label="Shared cooling"),
        mpatches.Patch(fc="#F0FDFA", ec="#0F766E", lw=1.0, label="Thermal states"),
    ]
    ax_a.legend(handles=leg_items, loc="lower center", bbox_to_anchor=(0.50, -0.025), ncol=3, fontsize=6.3, frameon=False, handlelength=1.1, columnspacing=0.8)

    # -------------------------------------------------------------------------
    # (b) Core modeling challenges motivating KRTD-Net (3 conceptual cards)
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[1])
    setup_canvas(ax_b, (0, 100), (0, 92))
    ax_b.text(1.5, 90.8, "(b) Core modeling challenges", fontsize=8.8, fontweight="bold", va="top", ha="left")

    # Card 1: Unstructured channels & selective coupling
    draw_box(ax_b, 1.5, 59.5, 97.0, 25.5, "", style="white", rounding=2.0, zorder=1)
    ax_b.text(4.0, 83.2, "Challenge 1: Unstructured channels & selective coupling", fontsize=6.1, fontweight="bold", color="#0F172A", va="top", ha="left", zorder=3)
    for k in range(5):
        rect = mpatches.Rectangle((5.5, 64.5 + k * 2.6), 17.5, 1.5, fc="#CBD5E1", ec="#64748B", lw=0.5, zorder=3)
        ax_b.add_patch(rect)
    ax_b.text(14.2, 61.6, "Flat SCADA\nchannels", fontsize=5.9, color="#475569", ha="center", va="center", zorder=3)
    draw_arrow(ax_b, (25.5, 71.0), (34.5, 71.0), color="#475569", lw=0.95, mutation_scale=8.0)
    ax_b.text(30.0, 73.2, "vs.", fontsize=6.3, fontweight="bold", color="#475569", ha="center")
    n1 = draw_box(ax_b, 37.0, 72.5, 15.5, 5.6, "Load", style="ochre", fontsize=6.1, rounding=1.0, zorder=3)
    n2 = draw_box(ax_b, 37.0, 63.5, 15.5, 5.6, "Aux.", style="ochre_dash", fontsize=6.1, rounding=1.0, zorder=3)
    n3 = draw_box(ax_b, 61.5, 67.8, 19.0, 6.6, "Target\nState", style="teal", fontsize=6.2, bold=True, rounding=1.0, zorder=3)
    draw_arrow(ax_b, n1["right"], (n3["x0"], n3["cy"] + 1.5), color="#334155", lw=1.05, mutation_scale=7.5)
    draw_arrow(ax_b, n2["right"], (n3["x0"], n3["cy"] - 1.5), color="#B45309", lw=0.95, ls="--", mutation_scale=7.5)
    ax_b.text(83.0, 74.5, "Solid:\ndeterm.", fontsize=5.8, color="#334155", ha="left", va="center")
    ax_b.text(83.0, 65.5, "Dashed:\nsparse", fontsize=5.8, color="#B45309", ha="left", va="center")

    # Card 2: Multi-scale lags & regime transitions
    draw_box(ax_b, 1.5, 31.0, 97.0, 25.5, "", style="white", rounding=2.0, zorder=1)
    ax_b.text(4.0, 54.7, "Challenge 2: Multi-scale lags & regime transitions", fontsize=6.1, fontweight="bold", color="#0F172A", va="top", ha="left", zorder=3)
    ax_b.add_patch(mpatches.Rectangle((7.0, 34.5), 25.0, 14.5, fc="#FEF3C7", alpha=0.55, ec="none", zorder=2))
    ax_b.add_patch(mpatches.Rectangle((32.0, 34.5), 25.0, 14.5, fc="#F1F5F9", alpha=0.85, ec="none", zorder=2))
    ax_b.plot([7.0, 57.0], [34.5, 34.5], color="#334155", lw=0.75, zorder=3)
    ax_b.plot([7.0, 7.0], [34.5, 49.0], color="#334155", lw=0.75, zorder=3)
    ax_b.plot([32.0, 32.0], [34.5, 49.0], color="#64748B", lw=0.7, ls=":", zorder=3)
    t_s = np.linspace(0, 1, 80)
    y_fast = np.where(t_s <= 0.5, 36.2 + 9.2 * (1 - np.exp(-7 * t_s)), 36.2 + 8.9 * np.exp(-6.5 * (t_s - 0.5)))
    y_slow = np.where(t_s <= 0.62, 35.8 + 6.0 * (1 - np.exp(-2.8 * np.maximum(t_s - 0.14, 0))), 35.8 + 4.4 * np.exp(-2.0 * (t_s - 0.62)))
    ax_b.plot(7.0 + 50.0 * t_s, y_fast, color="#0F766E", lw=1.35, zorder=4)
    ax_b.plot(7.0 + 50.0 * t_s, y_slow, color="#C28538", lw=1.30, ls="--", zorder=4)
    ax_b.text(19.5, 48.2, "Excav.", fontsize=5.8, color="#92400E", ha="center", va="top", fontweight="bold")
    ax_b.text(44.5, 48.2, "Shutdown", fontsize=5.8, color="#475569", ha="center", va="top", fontweight="bold")
    ax_b.text(32.0, 32.6, "Time", fontsize=5.9, color="#475569", ha="center", va="center")
    ax_b.text(60.5, 47.0, "• Fast motor vs.\n  lagged reducer", fontsize=6.1, color="#0F766E", fontweight="bold", va="top", ha="left")
    ax_b.text(60.5, 39.8, "• Black-box models\n  lack what-if\n  simulation control", fontsize=6.0, color="#475569", va="top", ha="left")

    # Card 3: Nonstationary cross-period baseline drift
    draw_box(ax_b, 1.5, 2.5, 97.0, 25.5, "", style="white", rounding=2.0, zorder=1)
    ax_b.text(4.0, 26.2, "Challenge 3: Nonstationary cross-period baseline drift", fontsize=6.1, fontweight="bold", color="#0F172A", va="top", ha="left", zorder=3)
    ax_b.plot([7.0, 57.0], [6.5, 6.5], color="#334155", lw=0.75, zorder=3)
    xg = np.linspace(0, 1, 100)
    g1 = 6.5 + 11.2 * np.exp(-((xg - 0.34) / 0.14) ** 2)
    g2 = 6.5 + 11.2 * np.exp(-((xg - 0.66) / 0.16) ** 2)
    ax_b.fill_between(7.0 + 50.0 * xg, 6.5, g1, color="#3B6998", alpha=0.45, zorder=2)
    ax_b.plot(7.0 + 50.0 * xg, g1, color="#3B6998", lw=1.15, zorder=3)
    ax_b.fill_between(7.0 + 50.0 * xg, 6.5, g2, color="#C28538", alpha=0.50, zorder=2)
    ax_b.plot(7.0 + 50.0 * xg, g2, color="#C28538", lw=1.15, zorder=3)
    draw_arrow(ax_b, (25.0, 18.8), (39.5, 18.8), color="#B45309", lw=1.15, mutation_scale=8.0)
    ax_b.text(32.2, 20.0, "Baseline drift", fontsize=6.0, fontweight="bold", color="#B45309", ha="center", va="bottom")
    ax_b.text(21.0, 4.5, "Period 1", fontsize=6.0, color="#3B6998", fontweight="bold", ha="center")
    ax_b.text(43.0, 4.5, "Period 2", fontsize=6.0, color="#C28538", fontweight="bold", ha="center")
    ax_b.text(60.5, 18.5, "• Cooling-water &\n  seasonal shift", fontsize=6.1, color="#334155", fontweight="bold", va="top", ha="left")
    ax_b.text(60.5, 11.5, "• Absolute-level\n  mappings degrade\n  across periods", fontsize=6.0, color="#475569", va="top", ha="left")

    paths = save_figure(fig, "Fig01_tbm_thermal_processes_and_challenges", out_dir=SEC1_3_OUT_DIR)
    return {"fig": "Fig. 1", "outputs": {k: str(v) for k, v in paths.items()}}


# =============================================================================
# FIG. 2 (Sec 3.1): Three-Stage KRTD-Net Methodological Framework
# =============================================================================
def build_fig2() -> dict[str, Any]:
    fig, ax = plt.subplots(figsize=fig_size_mm(190.0, 90.0))
    setup_canvas(ax, (0, 190), (0, 90))

    cols = [
        (2.0, 57.5, "Stage I: Knowledge representation", "#334155"),
        (66.2, 57.6, "Stage II: Thermal dynamics learning", "#0F766E"),
        (130.5, 57.5, "Stage III: Multi-system state prediction", "#0284C7"),
    ]
    for cx0, cw, title, col in cols:
        bg = mpatches.FancyBboxPatch(
            (cx0, 12.0), cw, 74.5,
            boxstyle="round,pad=0.0,rounding_size=2.0",
            fc="#FFFFFF", ec="#CBD5E1", lw=0.75, zorder=1,
        )
        ax.add_patch(bg)
        ax.plot([cx0 + 1.5, cx0 + cw - 1.5], [80.4, 80.4], color=col, lw=2.0, zorder=2)
        ax.text(cx0 + cw / 2.0, 83.4, title, fontsize=7.2, fontweight="bold", color=col, ha="center", va="center", zorder=3)

    # --- Stage I boxes ---
    s1_top = draw_box(ax, 8.2, 65.5, 48.8, 11.5, "TBM equipment, sensors &\noperating regimes", style="slate", fontsize=6.9, bold=True)
    s1_mid = draw_box(ax, 8.2, 45.0, 48.8, 13.0, "Deterministic pathways ($\\mathcal{E}_{\\mathrm{det}}$)\nMembership, load, cooling, regime", style="slate", fontsize=6.3)
    s1_bot = draw_box(ax, 8.2, 20.0, 48.8, 13.0, "Candidate relations ($\\mathcal{E}_{\\mathrm{cand}}$)\nAdjacency & shared cooling", style="ochre", fontsize=6.4)

    draw_arrow(ax, s1_top["bottom"], s1_mid["top"], color="#334155", lw=1.05)
    draw_ortho_arrow(
        ax,
        [s1_top["left"], (4.9, s1_top["cy"]), (4.9, s1_bot["cy"]), s1_bot["left"]],
        color="#B45309", lw=1.0, ls="--",
    )

    # --- Stage II boxes ---
    s2_top = draw_box(ax, 69.2, 66.0, 51.6, 11.0, "Role-specific input sets\n$\\{\\mathcal{U}_p,\\; \\mathcal{B}_p,\\; \\mathcal{R}_p\\}$", style="slate", fontsize=6.8, bold=True)
    s2_q = draw_box(ax, 69.2, 49.0, 24.4, 11.5, "Lagged heat\nsource $Q_p(t)$", style="ochre", fontsize=6.4)
    s2_d = draw_box(ax, 96.4, 49.0, 24.4, 11.5, "Cooling dissip.\n$k_p(t),\\; b_p(t)$", style="blue", fontsize=6.4)
    s2_c = draw_box(ax, 69.2, 32.5, 51.6, 11.0, "Increment-centered sparse\nresidual coupling $C_p(t)$", style="ochre_dash", fontsize=6.5)
    s2_zoh = draw_box(ax, 69.2, 15.0, 51.6, 11.5, "Continuous-time ZOH\nstate update $\\mathcal{F}_{\\Theta}$", style="teal_bold", fontsize=6.9, bold=True)

    # Stage I -> Stage II connectors
    draw_ortho_arrow(ax, [s1_mid["right"], (62.8, s1_mid["cy"]), (62.8, s2_top["cy"]), s2_top["left"]], color="#334155", lw=1.1)
    draw_ortho_arrow(ax, [s1_bot["right"], (62.8, s1_bot["cy"]), (62.8, s2_c["cy"]), s2_c["left"]], color="#B45309", lw=1.1, ls="--")
    ax.text(62.8, 22.0, "Prior\n$W$", fontsize=6.0, fontweight="bold", color="#B45309", ha="center", va="top",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.92))

    ymid_2 = 63.2
    ax.plot([s2_top["cx"], s2_top["cx"]], [s2_top["y0"], ymid_2], color="#334155", lw=0.95, zorder=4)
    draw_ortho_arrow(ax, [(s2_top["cx"], ymid_2), (s2_q["cx"], ymid_2), s2_q["top"]], color="#334155", lw=0.95)
    draw_ortho_arrow(ax, [(s2_top["cx"], ymid_2), (s2_d["cx"], ymid_2), s2_d["top"]], color="#334155", lw=0.95)

    draw_ortho_arrow(ax, [s2_q["left"], (67.5, s2_q["cy"]), (67.5, s2_zoh["cy"] + 2.2), (s2_zoh["x0"], s2_zoh["cy"] + 2.2)], color="#C28538", lw=0.95)
    draw_ortho_arrow(ax, [s2_d["right"], (122.5, s2_d["cy"]), (122.5, s2_zoh["cy"] + 2.2), (s2_zoh["x1"], s2_zoh["cy"] + 2.2)], color="#0284C7", lw=0.95)
    draw_arrow(ax, s2_c["bottom"], s2_zoh["top"], color="#B45309", lw=1.0)

    # --- Stage III boxes ---
    s3_top = draw_box(ax, 133.5, 66.0, 51.5, 11.0, "Historical SCADA at anchor $t_0$", style="slate", fontsize=6.9, bold=True)
    s3_pure = draw_box(ax, 133.5, 49.0, 24.4, 11.5, "Pure forecast\nCausal decay $\\rho(m)$", style="slate", fontsize=6.0)
    s3_cond = draw_box(ax, 160.6, 49.0, 24.4, 11.5, "Cond. simulation\nPlanned inputs", style="blue", fontsize=6.0)
    s3_roll = draw_box(ax, 133.5, 32.0, 51.5, 11.5, "Shared autoregressive rollout\n(zero retraining)", style="teal_bold", fontsize=6.8, bold=True)
    s3_out = draw_box(ax, 133.5, 15.0, 51.5, 11.5, "Multi-component temperature\ntrajectories $\\{\\hat{z}_p(t_0+m)\\}$", style="slate_dark", fontsize=6.5, bold=True)

    # Stage II -> Stage III connector
    draw_ortho_arrow(ax, [(s2_zoh["x1"], s2_zoh["cy"] - 1.5), (127.1, s2_zoh["cy"] - 1.5), (127.1, s3_roll["cy"]), s3_roll["left"]], color="#0F766E", lw=1.3)
    ax.text(127.1, 28.2, "$\\mathcal{F}_\\Theta$", fontsize=6.6, fontweight="bold", color="#0F766E", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.95))

    ax.plot([s3_top["cx"], s3_top["cx"]], [s3_top["y0"], ymid_2], color="#334155", lw=0.95, zorder=4)
    draw_ortho_arrow(ax, [(s3_top["cx"], ymid_2), (s3_pure["cx"], ymid_2), s3_pure["top"]], color="#334155", lw=0.95)
    draw_ortho_arrow(ax, [(s3_top["cx"], ymid_2), (s3_cond["cx"], ymid_2), s3_cond["top"]], color="#0284C7", lw=0.95)
    draw_arrow(ax, s3_pure["bottom"], (s3_pure["cx"], s3_roll["y1"]), color="#334155", lw=1.0)
    draw_arrow(ax, s3_cond["bottom"], (s3_cond["cx"], s3_roll["y1"]), color="#0284C7", lw=1.0)
    draw_arrow(ax, s3_roll["bottom"], s3_out["top"], color="#0F766E", lw=1.2)

    # Bottom full-width training bar
    b_train = draw_box(
        ax, 2.0, 1.8, 186.0, 7.6,
        "End-to-end training:  scale-normalized SmoothL1 multi-horizon rollout loss  +  knowledge-weighted $L_1$ sparsity penalty",
        style="slate_dark", fontsize=6.6, bold=True, rounding=1.5,
    )
    draw_arrow(ax, s3_out["bottom"], (s3_out["cx"], b_train["y1"]), color="#475569", lw=0.95, ls=":")
    draw_arrow(ax, (s2_zoh["cx"], b_train["y1"]), s2_zoh["bottom"], color="#0F766E", lw=1.0, ls=":")

    paths = save_figure(fig, "Fig02_krtd_net_framework", out_dir=SEC1_3_OUT_DIR)
    return {"fig": "Fig. 2", "outputs": {k: str(v) for k, v in paths.items()}}


# =============================================================================
# FIG. 3 (Sec 3.2): Four-Tier Knowledge Graph & Target-Centered Compilation
# =============================================================================
def build_fig3() -> dict[str, Any]:
    fig = plt.figure(figsize=fig_size_mm(190.0, 96.0))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.04, 1.0], wspace=0.07)

    # -------------------------------------------------------------------------
    # (a) Four-tier TBM thermal knowledge graph
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0])
    setup_canvas(ax_a, (0, 100), (0, 92))
    ax_a.text(0.5, 90.8, "(a) Four-tier TBM thermal knowledge graph", fontsize=8.5, fontweight="bold", va="top", ha="left")

    tier_rows = [
        (70.0, 14.5, "Tier 1\nSubsystem"),
        (46.5, 16.0, "Tier 2\nComponent"),
        (23.0, 16.0, "Tier 3\nSensor Role"),
        (6.5, 12.0, "Tier 4\nRegime"),
    ]
    for ty, th, tlbl in tier_rows:
        ax_a.add_patch(mpatches.FancyBboxPatch((0.8, ty), 98.2, th, boxstyle="round,pad=0.0,rounding_size=1.5", fc="#F8FAFC", ec="#E2E8F0", lw=0.75, zorder=1))
        ax_a.text(7.8, ty + th / 2.0, tlbl, fontsize=5.9, fontweight="bold", color="#475569", ha="center", va="center", zorder=2)

    # Tier 1: Subsystems
    t1_md = draw_box(ax_a, 16.2, 73.0, 19.0, 8.5, "Main Drive", style="slate", fontsize=6.4, bold=True)
    t1_gl = draw_box(ax_a, 37.2, 73.0, 19.0, 8.5, "Gear Lubr.", style="slate", fontsize=6.4, bold=True)
    t1_hy = draw_box(ax_a, 58.2, 73.0, 19.0, 8.5, "Hydraulic", style="slate", fontsize=6.4, bold=True)
    t1_cl = draw_box(ax_a, 79.2, 73.0, 18.0, 8.5, "Cooling", style="blue", fontsize=6.4, bold=True)

    # Tier 2: Components
    t2_m1 = draw_box(ax_a, 16.2, 50.5, 18.2, 8.5, "M1 Motor", style="teal", fontsize=6.3, bold=True)
    t2_m3 = draw_box(ax_a, 36.8, 50.5, 19.4, 8.5, "M3 Reducer", style="teal", fontsize=6.2, bold=True)
    t2_gr = draw_box(ax_a, 58.2, 50.5, 18.5, 8.5, "Gear Tank", style="teal", fontsize=6.3, bold=True)
    t2_hy = draw_box(ax_a, 78.7, 50.5, 18.5, 8.5, "Hydr. Tank", style="teal", fontsize=6.3, bold=True)

    # Tier 3: Sensor roles
    t3_tmp = draw_box(ax_a, 16.2, 26.5, 24.5, 9.0, "Target Temp.\nSensors ($T_p$)", style="slate", fontsize=6.1)
    t3_ld = draw_box(ax_a, 42.8, 26.5, 26.2, 9.0, "Heat-Source Load\nSensors ($U_p$)", style="ochre", fontsize=6.0)
    t3_cl = draw_box(ax_a, 71.2, 26.5, 26.0, 9.0, "Cooling Water\nVariables ($B_p$)", style="blue", fontsize=6.1)

    # Tier 4: Operating Regime (generous width = 76)
    t4_reg = draw_box(ax_a, 18.0, 8.7, 76.0, 7.6, "Operating Regime ($R_p$):  Excavation  /  Shutdown", style="slate_dark", fontsize=6.4, bold=True)

    # Deterministic edges
    draw_arrow(ax_a, t2_m1["top"], (t1_md["cx"] - 2.0, t1_md["y0"]), color="#334155", lw=0.85, mutation_scale=7.0)
    draw_arrow(ax_a, t2_m3["top"], (t1_md["cx"] + 3.0, t1_md["y0"]), color="#334155", lw=0.85, mutation_scale=7.0)
    draw_arrow(ax_a, t2_gr["top"], t1_gl["bottom"], color="#334155", lw=0.85, mutation_scale=7.0)
    draw_arrow(ax_a, t2_hy["top"], t1_hy["bottom"], color="#334155", lw=0.85, mutation_scale=7.0)
    ax_a.text(20.5, 66.0, "BELONGS_TO", fontsize=5.4, color="#475569", ha="left", va="center", fontweight="bold")

    draw_arrow(ax_a, (t3_tmp["cx"] - 4.0, t3_tmp["y1"]), t2_m1["bottom"], color="#334155", lw=0.85, mutation_scale=7.0)
    draw_arrow(ax_a, (t3_tmp["cx"] + 4.0, t3_tmp["y1"]), (t2_m3["cx"] - 3.0, t2_m3["y0"]), color="#334155", lw=0.85, mutation_scale=7.0)
    draw_arrow(ax_a, (t3_ld["cx"] - 4.0, t3_ld["y1"]), (t2_m3["cx"] + 2.0, t2_m3["y0"]), color="#C28538", lw=0.90, mutation_scale=7.0)
    draw_arrow(ax_a, (t3_ld["cx"] + 4.0, t3_ld["y1"]), (t2_gr["cx"] - 2.0, t2_gr["y0"]), color="#C28538", lw=0.90, mutation_scale=7.0)
    draw_arrow(ax_a, (t3_cl["cx"] - 3.0, t3_cl["y1"]), (t2_gr["cx"] + 3.0, t2_gr["y0"]), color="#0284C7", lw=0.90, mutation_scale=7.0)
    draw_arrow(ax_a, (t3_cl["cx"] + 4.0, t3_cl["y1"]), t2_hy["bottom"], color="#0284C7", lw=0.90, mutation_scale=7.0)
    ax_a.text(55.5, 42.8, "GENERATES_HEAT", fontsize=5.2, color="#B45309", ha="center", va="center", fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.85))
    ax_a.text(84.5, 42.8, "REGULATES_COOLING", fontsize=5.1, color="#0284C7", ha="center", va="center", fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.85))

    draw_arrow(ax_a, (t4_reg["cx"] - 4.0, t4_reg["y1"]), t3_ld["bottom"], color="#334155", lw=0.90, mutation_scale=7.0)
    draw_arrow(ax_a, (t4_reg["cx"] + 14.0, t4_reg["y1"]), (t3_cl["cx"] - 4.0, t3_cl["y0"]), color="#334155", lw=0.90, mutation_scale=7.0)
    ax_a.text(54.0, 20.4, "GOVERNS_REGIME", fontsize=5.3, color="#334155", ha="center", va="center", fontweight="bold")

    # Candidate edges (ochre dashed)
    draw_arrow(ax_a, t2_m1["right"], t2_m3["left"], color="#B45309", lw=1.05, ls="--", arrowstyle="<->", mutation_scale=6.5)
    ax_a.text(35.6, 48.8, "ADJ.", fontsize=5.2, color="#B45309", fontweight="bold", ha="center", va="top")
    draw_arrow(ax_a, (t2_m3["cx"], t2_m3["y1"] + 0.2), (t2_gr["cx"], t2_gr["y1"] + 0.2), color="#B45309", lw=1.0, ls="--", rad=-0.25, arrowstyle="<->", mutation_scale=6.5)
    ax_a.text(57.0, 63.0, "SHARES_COOLING", fontsize=5.3, color="#B45309", fontweight="bold", ha="center", va="bottom",
              bbox=dict(boxstyle="round,pad=0.08", fc="#F8FAFC", ec="none", alpha=0.9))
    draw_arrow(ax_a, t1_cl["bottom"], (t2_hy["cx"] + 4.0, t2_hy["y1"]), color="#0284C7", lw=0.90, ls="--", mutation_scale=7.0)

    l_det = plt.Line2D([0], [0], color="#334155", lw=1.1, ls="-", label="Deterministic ($\\mathcal{E}_{\\mathrm{det}}$)")
    l_cnd = plt.Line2D([0], [0], color="#B45309", lw=1.1, ls="--", label="Candidate ($\\mathcal{E}_{\\mathrm{cand}}$)")
    ax_a.legend(handles=[l_det, l_cnd], loc="lower center", bbox_to_anchor=(0.52, -0.025), ncol=2, fontsize=6.4, frameon=False)

    # -------------------------------------------------------------------------
    # (b) Target-centered knowledge compilation (M3 Reducer example)
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[1])
    setup_canvas(ax_b, (0, 100), (0, 92))
    ax_b.text(0.5, 90.8, "(b) Target-centered compilation (M3 Reducer)", fontsize=8.5, fontweight="bold", va="top", ha="left")

    # Clean non-overlapping column headers
    ax_b.text(13.5, 84.5, "Physical channels", fontsize=6.3, fontweight="bold", color="#475569", ha="center")
    ax_b.text(38.5, 84.5, "KG relation", fontsize=6.3, fontweight="bold", color="#475569", ha="center")
    ax_b.text(63.2, 84.5, "Compiled inputs", fontsize=6.3, fontweight="bold", color="#475569", ha="center")
    ax_b.text(89.5, 84.5, "Target cell", fontsize=6.3, fontweight="bold", color="#0F766E", ha="center")

    row_ys = [68.5, 51.0, 33.5, 16.0]
    bh = 12.2

    # Left column: Physical channels (width = 26.2, x = 0.8..27.0)
    p1 = draw_box(ax_b, 0.8, row_ys[0], 26.2, bh, "M3 torque / current,\nCutterhead torque", style="ochre", fontsize=5.3)
    p2 = draw_box(ax_b, 0.8, row_ys[1], 26.2, bh, "Inner / outer cooling\nwater variables", style="blue", fontsize=5.3)
    p3 = draw_box(ax_b, 0.8, row_ys[2], 26.2, bh, "Operating regime\n(Excav. / Shutdown)", style="slate", fontsize=5.3)
    p4 = draw_box(ax_b, 0.8, row_ys[3], 26.2, bh, "M2 / M4 reducer\ntemp. channels", style="ochre_dash", fontsize=5.3)

    # Third column: Compiled inputs (width = 24.0, x = 51.2..75.2)
    c1 = draw_box(ax_b, 51.2, row_ys[0], 24.0, bh, "Heat-source set\n$U_p \\rightarrow Q_p$", style="ochre", fontsize=6.0)
    c2 = draw_box(ax_b, 51.2, row_ys[1], 24.0, bh, "Cooling set\n$B_p \\rightarrow b_p,\\; k_p$", style="blue", fontsize=6.0)
    c3 = draw_box(ax_b, 51.2, row_ys[2], 24.0, bh, "Regime set\n$R_p \\rightarrow g_p(s)$", style="slate", fontsize=6.0)
    c4 = draw_box(ax_b, 51.2, row_ys[3], 24.0, bh, "Soft prior ($w_{\\mathrm{low}}$)\n$w_{jp} \\rightarrow C_p$", style="ochre_dash", fontsize=5.9)

    # Unidirectional left -> right arrows with 2-line relation labels cleanly centered in x=26.0..51.2
    rel_specs = [
        (p1, c1, "GENERATES_\nHEAT", "#C28538", "-"),
        (p2, c2, "REGULATES_\nCOOLING", "#0284C7", "-"),
        (p3, c3, "GOVERNS_\nREGIME", "#334155", "-"),
        (p4, c4, "ADJACENT_\nTO", "#B45309", "--"),
    ]
    for pb, cb, rlbl, rcol, rls in rel_specs:
        draw_arrow(ax_b, pb["right"], cb["left"], color=rcol, lw=1.1, ls=rls, mutation_scale=8.0)
        ax_b.text((pb["x1"] + cb["x0"]) / 2.0, pb["cy"] + 1.4, rlbl, fontsize=5.2, fontweight="bold", color=rcol, ha="center", va="bottom", linespacing=1.05)

    # Rightmost target dynamics box (x = 80.8..98.8, w = 18.0)
    t_core = draw_box(
        ax_b, 80.8, 22.0, 18.0, 54.0,
        "M3\nReducer\nDynamics\n\n$z_p(t)$",
        style="teal_bold", fontsize=6.6, bold=True, rounding=2.0,
    )
    for cb, rcol, rls in [(c1, "#C28538", "-"), (c2, "#0284C7", "-"), (c3, "#334155", "-"), (c4, "#B45309", "--")]:
        ty_target = max(t_core["y0"] + 3.5, min(t_core["y1"] - 3.5, cb["cy"]))
        draw_ortho_arrow(ax_b, [cb["right"], (78.0, cb["cy"]), (78.0, ty_target), (t_core["x0"], ty_target)], color=rcol, lw=1.05, ls=rls, mutation_scale=8.0)

    # Bottom supervision node
    b_sup = draw_box(ax_b, 76.5, 4.5, 22.5, 9.5, "Observed M3\nTemp. (loss)", style="slate_dark", fontsize=6.0, bold=True)
    draw_arrow(ax_b, (t_core["cx"], t_core["y0"]), (t_core["cx"], b_sup["y1"]), color="#0F766E", lw=1.1, ls=":", mutation_scale=8.0)
    ax_b.text(74.2, 9.2, "Supervision", fontsize=5.7, style="italic", color="#475569", ha="right", va="center")

    paths = save_figure(fig, "Fig03_knowledge_graph_and_compilation", out_dir=SEC1_3_OUT_DIR)
    return {"fig": "Fig. 3", "outputs": {k: str(v) for k, v in paths.items()}}


# =============================================================================
# FIG. 4 (Sec 3.3 - 3.4): Regime-Aware ZOH Dynamics Cell & Dual-Mode Rollout
# =============================================================================
def build_fig4() -> dict[str, Any]:
    fig = plt.figure(figsize=fig_size_mm(190.0, 102.0))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.30, 1.0], wspace=0.06)

    # -------------------------------------------------------------------------
    # (a) Regime-aware ZOH thermal dynamics cell (Eqs. 1-3)
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0])
    setup_canvas(ax_a, (0, 118), (0, 96))
    ax_a.text(0.5, 94.8, "(a) Regime-aware ZOH thermal dynamics cell (Eqs. 1–3)", fontsize=8.5, fontweight="bold", va="top", ha="left")

    # Subtle branch background containers
    ax_a.add_patch(mpatches.FancyBboxPatch((0.8, 67.5), 76.7, 22.5, boxstyle="round,pad=0.0,rounding_size=1.8", fc="#FFFDF5", ec="#FDE68A", lw=0.8, zorder=1))
    ax_a.text(2.2, 88.8, "Branch 1: Lagged heat generation $Q_p(t)$", fontsize=6.2, fontweight="bold", color="#B45309", va="top", ha="left", zorder=2)

    ax_a.add_patch(mpatches.FancyBboxPatch((0.8, 38.0), 76.7, 27.0, boxstyle="round,pad=0.0,rounding_size=1.8", fc="#F7FCFF", ec="#BAE6FD", lw=0.8, zorder=1))
    ax_a.text(2.2, 63.8, "Branch 2: Cooling-anchored dissipation ($b_p, k_p$)", fontsize=6.2, fontweight="bold", color="#0284C7", va="top", ha="left", zorder=2)

    ax_a.add_patch(mpatches.FancyBboxPatch((0.8, 3.0), 76.7, 32.5, boxstyle="round,pad=0.0,rounding_size=1.8", fc="#FFFDF5", ec="#FCD34D", lw=0.8, ls="--", zorder=1))
    ax_a.text(2.2, 34.3, "Branch 3: Increment-centered coupling $C_p(t)$", fontsize=6.2, fontweight="bold", color="#B45309", va="top", ha="left", zorder=2)

    # --- Branch 1: Lagged Heat Generation ---
    b1_u = draw_box(ax_a, 2.2, 72.0, 13.0, 11.8, "Load\ninputs\n$U_p$", style="ochre", fontsize=6.0, bold=True)
    b1_k = draw_box(ax_a, 18.0, 72.0, 23.0, 11.8, "Causal lag kernel\n$\\omega_{p,j,\\ell}$\n(Softmax $0..L_p$)", style="ochre", fontsize=5.6)
    b1_sp = draw_box(ax_a, 43.8, 72.0, 20.5, 11.8, "Shifted-Softplus\n(zero-anchored)", style="ochre", fontsize=5.6)
    mul_x, mul_y = 71.2, 77.9
    ax_a.add_patch(mpatches.Circle((mul_x, mul_y), 3.1, fc="#FFFBEB", ec="#C28538", lw=1.05, zorder=4))
    ax_a.text(mul_x, mul_y, "×", fontsize=8.8, fontweight="bold", color="#B45309", ha="center", va="center", zorder=5)
    ax_a.text(mul_x, 70.1, "$g_p(s)$", fontsize=6.1, fontweight="bold", color="#334155", ha="center", va="center", zorder=5)
    draw_arrow(ax_a, (mul_x, 71.8), (mul_x, mul_y - 3.1), color="#334155", lw=0.90, mutation_scale=7.0)

    draw_arrow(ax_a, b1_u["right"], b1_k["left"], color="#C28538", lw=1.0, mutation_scale=7.5)
    draw_arrow(ax_a, b1_k["right"], b1_sp["left"], color="#C28538", lw=1.0, mutation_scale=7.5)
    draw_arrow(ax_a, b1_sp["right"], (mul_x - 3.1, mul_y), color="#C28538", lw=1.0, mutation_scale=7.5)

    # --- Branch 2: Cooling-Anchored Dissipation ---
    b2_w = draw_box(ax_a, 2.2, 51.5, 22.0, 9.2, "$T_{\\mathrm{in}}(t),\\; T_{\\mathrm{ext}}(t)$", style="blue", fontsize=5.9, bold=True)
    b2_bp = draw_box(ax_a, 27.5, 51.5, 47.8, 9.2, "Linear cooling anchor\n$b_p(t) = \\alpha_p + \\beta_1 T_{\\mathrm{in}}(t) + \\beta_2 T_{\\mathrm{ext}}(t)$", style="blue", fontsize=5.7)

    b2_f = draw_box(ax_a, 2.2, 40.0, 22.0, 9.2, "Flow, $\\Delta T_{\\mathrm{in}},\\; s(t)$", style="blue", fontsize=5.8, bold=True)
    b2_kp = draw_box(ax_a, 27.5, 40.0, 47.8, 9.2, "Positive rate net\n$k_p(t) = 1/\\tau_p(t) > 0$", style="blue", fontsize=5.9)

    draw_arrow(ax_a, b2_w["right"], b2_bp["left"], color="#0284C7", lw=1.0, mutation_scale=7.5)
    draw_arrow(ax_a, b2_f["right"], b2_kp["left"], color="#0284C7", lw=1.0, mutation_scale=7.5)

    # --- Branch 3: Increment-Centered Sparse Coupling ---
    b3_dz = draw_box(ax_a, 2.2, 20.5, 24.5, 9.5, "State difference\n$z_q(t) - z_p(t)$", style="ochre", fontsize=5.8)
    b3_dx = draw_box(ax_a, 2.2, 5.8, 24.5, 10.8, "Anchor increment\n$x_j(t-\\tau) - x_j(t_0)$", style="ochre", fontsize=5.6)
    b3_pi = draw_box(ax_a, 29.5, 5.8, 18.2, 10.8, "Lag softmax\n$\\pi_{jp,\\tau}$", style="ochre", fontsize=5.8)
    b3_sum = draw_box(ax_b if False else ax_a, 52.0, 7.8, 23.3, 13.0, "Weighted sum\n$a_{jp}$", style="ochre_dash", fontsize=6.1, bold=True)
    b3_kg = draw_box(ax_a, 54.0, 24.4, 19.3, 5.6, "KG Prior $W$", style="slate_dark", fontsize=5.7, bold=True)

    draw_arrow(ax_a, b3_dx["right"], b3_pi["left"], color="#B45309", lw=0.95, mutation_scale=7.5)
    draw_ortho_arrow(ax_a, [b3_dz["right"], (49.8, b3_dz["cy"]), (49.8, b3_sum["cy"] + 3.0), (b3_sum["x0"], b3_sum["cy"] + 3.0)], color="#B45309", lw=0.95, mutation_scale=7.5)
    draw_ortho_arrow(ax_a, [b3_pi["right"], (49.8, b3_pi["cy"]), (49.8, b3_sum["cy"] - 3.0), (b3_sum["x0"], b3_sum["cy"] - 3.0)], color="#B45309", lw=0.95, mutation_scale=7.5)
    draw_arrow(ax_a, b3_kg["bottom"], b3_sum["top"], color="#B45309", lw=0.95, ls="--", mutation_scale=7.0)
    ax_a.text(64.8, 22.6, "$w_{jp}|a_{jp}|$", fontsize=5.5, color="#B45309", fontweight="bold", ha="left", va="center")

    # --- Rightmost Core Module: Exact ZOH Update ---
    zoh = draw_box(ax_a, 84.5, 18.0, 32.5, 64.0, "", style="teal_bold", rounding=2.2, zorder=3)
    ax_a.text(zoh["cx"], 77.6, "Exact ZOH Update", fontsize=6.9, fontweight="bold", color="#0F766E", ha="center", va="center", zorder=4)
    ax_a.plot([zoh["x0"] + 2.5, zoh["x1"] - 2.5], [73.6, 73.6], color="#0F766E", lw=0.8, alpha=0.5, zorder=4)

    ax_a.text(zoh["cx"], 66.2, "$z_p(t+\\Delta t) =$", fontsize=6.6, fontweight="bold", color="#0F172A", ha="center", va="center", zorder=4)
    draw_box(ax_a, 86.7, 47.0, 28.1, 14.5, "$e^{-k_p \\Delta t}\\cdot z_p(t)$\n(Thermal memory)", style="white", fontsize=6.0, rounding=1.2, zorder=4)
    ax_a.text(zoh["cx"], 43.2, "+", fontsize=8.0, fontweight="bold", color="#0F766E", ha="center", va="center", zorder=4)
    draw_box(ax_a, 86.7, 22.5, 28.1, 17.0, "$(1 - e^{-k_p \\Delta t})\\cdot$\n$\\left[b_p + \\frac{Q_p + C_p}{k_p}\\right]$\n(Equilibrium pull)", style="white", fontsize=5.9, rounding=1.2, zorder=4)

    # Arrows feeding ZOH Update
    draw_arrow(ax_a, (mul_x + 3.1, mul_y), (zoh["x0"], mul_y), color="#C28538", lw=1.1, mutation_scale=8.0)
    ax_a.text(79.4, mul_y + 1.8, "$Q_p$", fontsize=6.3, fontweight="bold", color="#B45309", ha="center", va="bottom")

    draw_arrow(ax_a, b2_bp["right"], (zoh["x0"], b2_bp["cy"]), color="#0284C7", lw=1.1, mutation_scale=8.0)
    ax_a.text(79.8, b2_bp["cy"] + 1.8, "$b_p$", fontsize=6.3, fontweight="bold", color="#0284C7", ha="center", va="bottom")

    draw_arrow(ax_a, b2_kp["right"], (zoh["x0"], b2_kp["cy"]), color="#0284C7", lw=1.1, mutation_scale=8.0)
    ax_a.text(79.8, b2_kp["cy"] + 1.8, "$k_p$", fontsize=6.3, fontweight="bold", color="#0284C7", ha="center", va="bottom")

    draw_ortho_arrow(ax_a, [b3_sum["right"], (80.0, b3_sum["cy"]), (80.0, 26.0), (zoh["x0"], 26.0)], color="#B45309", lw=1.1, mutation_scale=8.0)
    ax_a.text(80.0, 13.8, "$C_p$", fontsize=6.3, fontweight="bold", color="#B45309", ha="center", va="top")

    ax_a.text(zoh["cx"], 88.8, "State $z_p(t)$", fontsize=6.5, fontweight="bold", color="#0F766E", ha="center", va="center")
    draw_arrow(ax_a, (zoh["cx"], 86.2), zoh["top"], color="#0F766E", lw=1.25, mutation_scale=8.5)
    draw_arrow(ax_a, zoh["bottom"], (zoh["cx"], 9.5), color="#0F766E", lw=1.25, mutation_scale=8.5)
    ax_a.text(zoh["cx"], 6.2, "Next state $z_p(t+\\Delta t)$", fontsize=6.5, fontweight="bold", color="#0F766E", ha="center", va="center")

    # -------------------------------------------------------------------------
    # (b) Shared dual-mode autoregressive rollout & optimization (Eq. 4)
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[1])
    setup_canvas(ax_b, (0, 92), (0, 96))
    ax_b.text(1.0, 94.8, "(b) Dual-mode rollout & optimization (Eq. 4)", fontsize=8.5, fontweight="bold", va="top", ha="left")

    sw_bg = mpatches.FancyBboxPatch((2.0, 68.0), 88.0, 22.0, boxstyle="round,pad=0.0,rounding_size=1.8", fc="#F8FAFC", ec="#94A3B8", lw=0.9, zorder=1)
    ax_b.add_patch(sw_bg)
    ax_b.text(46.0, 88.6, "Zero-Retraining Input Switch (same weights $\\Theta$)", fontsize=6.5, fontweight="bold", color="#1E293B", ha="center", va="top", zorder=2)

    m_pure = draw_box(ax_b, 4.2, 70.5, 40.0, 13.2, "Pure Forecasting\n$\\hat{u}(t_0+m) = \\rho(m)\\cdot u(t_0)$", style="slate", fontsize=6.1)
    m_cond = draw_box(ax_b, 47.8, 70.5, 40.0, 13.2, "Conditional Simulation\nPlanned load & cooling", style="blue_bold", fontsize=6.1)

    # 3 unrolled shared-weight F_Theta cells (wider: w = 21.0)
    cell_y = 40.5
    cell_h = 15.0
    cell_w = 21.0
    c_1 = draw_box(ax_b, 3.0, cell_y, cell_w, cell_h, "$\\mathcal{F}_\\Theta$\nStep $m=1$", style="teal_bold", fontsize=6.4, bold=True)
    c_2 = draw_box(ax_b, 32.0, cell_y, cell_w, cell_h, "$\\mathcal{F}_\\Theta$\nStep $m=2$", style="teal_bold", fontsize=6.4, bold=True)
    c_h = draw_box(ax_b, 68.0, cell_y, cell_w, cell_h, "$\\mathcal{F}_\\Theta$\nStep $m=H$", style="teal_bold", fontsize=6.4, bold=True)

    draw_arrow(ax_b, c_1["right"], c_2["left"], color="#0F766E", lw=1.35, mutation_scale=8.5)
    ax_b.text(28.0, cell_y + cell_h / 2.0 + 2.5, "$\\hat{z}_1$", fontsize=6.4, fontweight="bold", color="#0F766E", ha="center")
    draw_arrow(ax_b, c_2["right"], (57.5, c_2["cy"]), color="#0F766E", lw=1.25, mutation_scale=8.0)
    ax_b.text(60.8, c_2["cy"], "···", fontsize=10.5, fontweight="bold", color="#0F766E", ha="center", va="center")
    draw_arrow(ax_b, (63.8, c_h["cy"]), c_h["left"], color="#0F766E", lw=1.25, mutation_scale=8.0)

    bus_y = 62.5
    ax_b.plot([m_pure["cx"], m_pure["cx"]], [m_pure["y0"], bus_y], color="#475569", lw=0.95, zorder=3)
    ax_b.plot([m_cond["cx"], m_cond["cx"]], [m_cond["y0"], bus_y], color="#0284C7", lw=0.95, zorder=3)
    ax_b.plot([c_1["cx"], c_h["cx"]], [bus_y, bus_y], color="#334155", lw=1.0, ls="--", zorder=3)
    for cell in (c_1, c_2, c_h):
        draw_arrow(ax_b, (cell["cx"], bus_y), cell["top"], color="#334155", lw=0.95, ls="--", mutation_scale=7.5)

    ax_b.text(46.0, 35.6, "Shared weights $\\Theta$ (2,420 params; autoregressive $\\hat{z}$)", fontsize=5.5, fontweight="bold", color="#0F766E", ha="center", va="center",
              bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92))

    br_y = 26.5
    for cell in (c_1, c_2, c_h):
        ax_b.plot([cell["cx"], cell["cx"]], [cell["y0"], br_y], color="#475569", lw=0.9, zorder=3)
    ax_b.plot([c_1["cx"], c_h["cx"]], [br_y, br_y], color="#475569", lw=1.0, zorder=3)
    ax_b.text(46.0, 29.0, "Horizons $m \\in \\{1, 5, 10, 15, 20, 30\\}$ min", fontsize=6.1, color="#334155", ha="center", va="center",
              bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92))

    b_loss = draw_box(
        ax_b, 3.5, 4.5, 85.0, 14.5,
        "Joint Optimization Objective\n$\\mathcal{L}(\\Theta) = \\mathrm{Norm.\\;SmoothL1}(\\hat{z},\\, z) + \\lambda \\sum w_{jp}|a_{jp}|$",
        style="slate_dark", fontsize=6.4, bold=True, rounding=1.8,
    )
    draw_arrow(ax_b, (46.0, br_y), b_loss["top"], color="#334155", lw=1.15, mutation_scale=8.5)

    paths = save_figure(fig, "Fig04_zoh_cell_and_dual_mode_rollout", out_dir=SEC1_3_OUT_DIR)
    return {"fig": "Fig. 4", "outputs": {k: str(v) for k, v in paths.items()}}


BUILDERS = {
    1: build_fig1,
    2: build_fig2,
    3: build_fig3,
    4: build_fig4,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate AEI Section 1 & 3 publication diagrams (Fig. 1 - Fig. 4).")
    parser.add_argument("--figs", nargs="+", default=["all"], help="Figure numbers (1 2 3 4 or all)")
    args = parser.parse_args()
    apply_aei_style()

    fig_nums = sorted(BUILDERS.keys()) if "all" in args.figs else [int(x) for x in args.figs]
    print(f"Output directory: {SEC1_3_OUT_DIR}")
    for num in fig_nums:
        info = BUILDERS[num]()
        print(f"  [{info['fig']}] -> {info['outputs']['png']}")


if __name__ == "__main__":
    main()
