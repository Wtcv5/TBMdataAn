"""Publication-grade vector diagram generator for AEI Section 1 & 3 (Fig. 1 - Fig. 4).

Four distinct visual languages aligned 100% with the audited codebase
(`krtd_exp/models/krtd_net_v3.py`, `krtd_exp/kg/thermal_kg.py`,
`krtd_exp/results/v3/tbm10_thermal_kg.jsonld`, `Fig01_TBM_thermal_processes_integrated.svg`)
and latest manuscript (`paper/manuscripts/KRTD_Net_AEI_Manuscript_v5.docx`):
  - Fig. 1 (Sec 1):       Mechanical Engineering Visualization (lossless real CAD + schematic topology)
  - Fig. 2 (Sec 3.1):     Computational Architecture (miniature data/compute objects + 3-path KG decoupling)
  - Fig. 3 (Sec 3.2):     Semantic Graph Visualization (verified JSON-LD subgraph + unidirectional compilation)
  - Fig. 4 (Sec 3.3-3.4): Neural Computational Graph (LSTM/GRU-style ZOH cell + Training vs. Inference)

Every figure uses an exact 1:1 millimeter coordinate system (190 mm double-column full width)
to guarantee zero text overflow, zero label collisions, and >= 6.8 pt typography at print scale.
Exports PDF (fonttype 42), SVG (fonttype 'none'), and 600 DPI PNG to paper/figures_sec1_3/.

Usage:
    python paper/scripts/generate_sec1_3_figures.py --figs all
    python paper/scripts/generate_sec1_3_figures.py --figs 1 2 3 4
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from plot_style import (
    WORKSPACE_ROOT,
    apply_aei_style,
    fig_size_mm,
    save_figure,
)

SEC1_3_OUT_DIR = WORKSPACE_ROOT / "paper" / "figures_sec1_3"
SVG_CAD_PATH = WORKSPACE_ROOT / "Fig01_TBM_thermal_processes_integrated.svg"
KG_JSONLD_PATH = WORKSPACE_ROOT / "krtd_exp" / "results" / "v3" / "tbm10_thermal_kg.jsonld"
KG_STATS_PATH = WORKSPACE_ROOT / "krtd_exp" / "results" / "v3" / "tbm10_thermal_kg_stats.json"

# ---------------------------------------------------------------------------
# Global Semantic Palette (100% consistent with Section 4 Fig. 5 - Fig. 13)
# ---------------------------------------------------------------------------
C_TEAL = "#0F766E"
C_TEAL_BG = "#F0FDFA"
C_TEAL_HI = "#CCFBF1"

C_SLATE = "#334155"
C_SLATE_LT = "#64748B"
C_SLATE_BG = "#F8FAFC"
C_SLATE_MID = "#E2E8F0"

C_OCHRE = "#C28538"
C_OCHRE_DK = "#B45309"
C_OCHRE_BG = "#FFFBEB"

C_BLUE = "#0284C7"
C_BLUE_BG = "#F0F9FF"
C_BLUE_HI = "#E0F2FE"

C_TEXT = "#1E293B"
C_SUB = "#475569"
C_BORDER = "#CBD5E1"

BOX_STYLES = {
    "teal": dict(fc=C_TEAL_BG, ec=C_TEAL, lw=1.15, tc=C_TEXT),
    "teal_bold": dict(fc=C_TEAL_HI, ec=C_TEAL, lw=1.40, tc=C_TEXT),
    "slate": dict(fc=C_SLATE_BG, ec=C_SLATE, lw=0.95, tc=C_TEXT),
    "slate_dark": dict(fc=C_SLATE_MID, ec=C_SLATE, lw=1.05, tc=C_TEXT),
    "ochre": dict(fc=C_OCHRE_BG, ec=C_OCHRE, lw=1.00, tc=C_TEXT),
    "ochre_dash": dict(fc=C_OCHRE_BG, ec=C_OCHRE_DK, lw=1.05, ls="--", tc=C_TEXT),
    "blue": dict(fc=C_BLUE_BG, ec=C_BLUE, lw=1.00, tc=C_TEXT),
    "blue_bold": dict(fc=C_BLUE_HI, ec=C_BLUE, lw=1.20, tc=C_TEXT),
    "white": dict(fc="#FFFFFF", ec="#94A3B8", lw=0.85, tc=C_TEXT),
}


# ---------------------------------------------------------------------------
# Shared Vector Drawing Primitives (1 data unit == 1.00 mm)
# ---------------------------------------------------------------------------
def make_mm_canvas(width_mm: float, height_mm: float) -> tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=fig_size_mm(width_mm, height_mm))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, width_mm)
    ax.set_ylim(0.0, height_mm)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    style: str = "slate",
    fontsize: float = 7.2,
    bold: bool = False,
    rounding: float = 1.4,
    zorder: int = 3,
    ha: str = "center",
    va: str = "center",
    linespacing: float = 1.15,
    pad_x: float = 1.5,
) -> dict[str, Any]:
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
        tx = x + w / 2.0 if ha == "center" else x + pad_x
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
    color: str = C_SLATE,
    lw: float = 1.05,
    ls: str = "-",
    rad: float = 0.0,
    mutation_scale: float = 8.5,
    zorder: int = 5,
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
    color: str = C_SLATE,
    lw: float = 1.05,
    ls: str = "-",
    mutation_scale: float = 8.5,
    zorder: int = 5,
) -> None:
    if len(pts) < 2:
        return
    if len(pts) > 2:
        xs = [p[0] for p in pts[:-1]]
        ys = [p[1] for p in pts[:-1]]
        ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, solid_joinstyle="miter", zorder=zorder)
    draw_arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, mutation_scale=mutation_scale, zorder=zorder)


def draw_op_circle(
    ax: plt.Axes,
    cx: float,
    cy: float,
    r: float,
    symbol: str,
    fc: str = "#FFFFFF",
    ec: str = C_TEAL,
    tc: str = C_TEAL,
    fontsize: float = 8.2,
    lw: float = 1.15,
    zorder: int = 6,
) -> dict[str, Any]:
    circ = mpatches.Circle((cx, cy), r, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder)
    ax.add_patch(circ)
    ax.text(cx, cy, symbol, fontsize=fontsize, fontweight="bold", color=tc, ha="center", va="center", zorder=zorder + 1)
    return {
        "cx": cx,
        "cy": cy,
        "r": r,
        "top": (cx, cy + r),
        "bottom": (cx, cy - r),
        "left": (cx - r, cy),
        "right": (cx + r, cy),
    }


def extract_cad_images_from_svg(svg_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Losslessly decode the two original CAD PNG renderings from the source SVG."""
    svg_text = svg_path.read_text(encoding="utf-8")
    matches = list(re.finditer(r"data:image/png;base64,([A-Za-z0-9+/=\s]+)", svg_text))
    if len(matches) < 2:
        raise RuntimeError(f"Expected 2 embedded CAD PNGs in {svg_path}, found {len(matches)}")
    imgs = []
    for m in matches[:2]:
        raw = base64.b64decode(m.group(1))
        im = Image.open(io.BytesIO(raw)).convert("RGBA")
        imgs.append(np.asarray(im))
    return imgs[0], imgs[1]


# =============================================================================
# FIG. 1 (Sec 1): Mechanical Engineering Visualization
# - Real lossless TBM CAD assembly as sole hero (full scene + 12-unit inset)
# - Refined schematic functional thermal-process topology below
# - ZERO challenge cards, ZERO large text boxes, ZERO math symbols/Sec-4 values
# =============================================================================
def build_fig1() -> dict[str, Any]:
    cad_main, cad_inset = extract_cad_images_from_svg(SVG_CAD_PATH)
    fig, ax = make_mm_canvas(190.0, 108.0)

    # -------------------------------------------------------------------------
    # (a) Real TBM CAD Scene & Main-Drive Zoomed Detail (y = 50..108 mm)
    # -------------------------------------------------------------------------
    ax.text(1.5, 106.8, "(a)", fontsize=9.5, fontweight="bold", color=C_TEXT, ha="left", va="top")
    ax.text(
        8.2,
        106.6,
        "Open-type hard-rock TBM assembly and main-drive subsystem",
        fontsize=9.0,
        fontweight="bold",
        color=C_TEXT,
        ha="left",
        va="top",
    )

    main_x0, main_w = 4.0, 182.0
    main_h = main_w * (cad_main.shape[0] / cad_main.shape[1])  # 47.07 mm
    main_y0 = 55.8
    ax.imshow(
        cad_main,
        extent=[main_x0, main_x0 + main_w, main_y0, main_y0 + main_h],
        interpolation="lanczos",
        zorder=2,
    )

    ins_x0, ins_w = 8.2, 26.8
    ins_h = ins_w * (cad_inset.shape[0] / cad_inset.shape[1])  # 25.21 mm
    ins_y0 = 78.0
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (ins_x0 - 1.2, ins_y0 - 1.0),
            ins_w + 2.4,
            ins_h + 2.0,
            boxstyle="round,pad=0.0,rounding_size=2.0",
            facecolor="#FFFFFF",
            edgecolor="#CBD5E1",
            linewidth=0.85,
            zorder=2.5,
        )
    )
    ax.imshow(
        cad_inset,
        extent=[ins_x0, ins_x0 + ins_w, ins_y0, ins_y0 + ins_h],
        interpolation="lanczos",
        zorder=3,
    )

    def svg_cad_to_mm(x_svg: float, y_svg: float) -> tuple[float, float]:
        u = (x_svg - 70.0) / 3260.0
        v = (y_svg - 92.0) / 843.13
        return (main_x0 + u * main_w, main_y0 + (1.0 - v) * main_h)

    # Prominent dashed highlight ellipse around main drive behind cutterhead
    el_x, el_y = svg_cad_to_mm(284.0, 733.7)
    ax.add_patch(
        mpatches.Ellipse(
            (el_x, el_y),
            width=6.6,
            height=11.0,
            angle=13.0,
            facecolor="none",
            edgecolor=C_SLATE,
            linewidth=1.0,
            linestyle=(0, (3.0, 2.0)),
            zorder=5,
        )
    )
    el_top_x, el_top_y = svg_cad_to_mm(319.0, 665.7)
    ax.plot(
        [ins_x0 + ins_w * 0.48, ins_x0 + ins_w * 0.48, el_top_x],
        [ins_y0 - 1.0, el_top_y + 2.6, el_top_y],
        color=C_SLATE,
        linewidth=1.0,
        linestyle=(0, (3.0, 2.0)),
        zorder=5,
    )

    # Main drive callout
    ax.text(38.0, 99.4, "Main drive assembly", fontsize=8.4, fontweight="bold", color=C_TEXT, ha="left", va="top", zorder=5)
    ax.text(38.0, 95.1, "12 circumferential drive units", fontsize=7.4, color=C_SUB, ha="left", va="top", zorder=5)
    ax.plot([38.0, 41.2], [90.2, 90.2], color=C_TEAL, linewidth=1.6, zorder=5)
    ax.text(42.4, 90.2, "Motor & reducer thermal states", fontsize=7.4, fontweight="bold", color=C_TEAL, ha="left", va="center", zorder=5)

    # Cutterhead callout
    ch_x, ch_y = svg_cad_to_mm(231.8, 761.6)
    ax.scatter([ch_x], [ch_y], s=24, facecolor=C_OCHRE, edgecolor="#FFFFFF", linewidth=0.9, zorder=6)
    ax.plot([ch_x, 8.2, 3.0], [ch_y, 55.4, 55.4], color=C_OCHRE, linewidth=1.05, zorder=5)
    ax.text(3.0, 54.4, "Cutterhead", fontsize=8.0, fontweight="bold", color=C_TEXT, ha="left", va="top", zorder=5)
    ax.text(3.0, 50.8, "Excavation torque & thrust", fontsize=7.1, color=C_OCHRE_DK, ha="left", va="top", zorder=5)

    # Hydraulic actuators callout
    hy_x, hy_y = svg_cad_to_mm(742.4, 677.9)
    ax.scatter([hy_x], [hy_y], s=24, facecolor=C_SLATE, edgecolor="#FFFFFF", linewidth=0.9, zorder=6)
    ax.plot([hy_x, hy_x + 2.2, 51.5], [hy_y, 61.3, 61.3], color=C_SLATE, linewidth=1.05, zorder=5)
    ax.text(52.5, 61.3, "Hydraulic actuators", fontsize=8.0, fontweight="bold", color=C_TEXT, ha="left", va="center", zorder=5)
    ax.text(52.5, 57.6, "Thrust & gripper actuation", fontsize=7.1, color=C_SUB, ha="left", va="center", zorder=5)

    # Tunnel advancement direction (leftward toward cutterhead face)
    draw_arrow(ax, (176.0, 63.8), (144.0, 63.8), color=C_SLATE, lw=1.15, mutation_scale=9.5, zorder=5)
    ax.text(160.0, 61.5, "Tunnel advancement direction", fontsize=7.3, fontweight="bold", color=C_SLATE, ha="center", va="top", zorder=5)
    ax.text(160.0, 58.0, "(nonstationary rock-mass & seasonal boundary)", fontsize=7.0, style="italic", color=C_SUB, ha="center", va="top", zorder=5)

    # Separator line
    ax.plot([2.0, 188.0], [47.2, 47.2], color="#E2E8F0", linewidth=0.9, zorder=2)

    # -------------------------------------------------------------------------
    # (b) Typical Functional Thermal-Process Topology (Schematic, y = 0..46.5 mm)
    # -------------------------------------------------------------------------
    ax.text(1.5, 45.8, "(b)", fontsize=9.5, fontweight="bold", color=C_TEXT, ha="left", va="top")
    ax.text(
        8.2,
        45.6,
        "Thermal-process relations — Typical functional topology (schematic, not installation piping)",
        fontsize=8.6,
        fontweight="bold",
        color=C_TEXT,
        ha="left",
        va="top",
    )

    xs_nodes = [26.0, 62.5, 99.0, 136.5]
    y_badge = 29.5
    node_meta = [
        ("M1 Motor", "Electrical losses"),
        ("M3 Reducer", "Mechanical losses"),
        ("Gear Oil Tank", "Lubricating oil"),
        ("Hydraulic Oil Tank", "Hydraulic return oil"),
    ]
    r_t = 2.65
    for cx, (title, sub) in zip(xs_nodes, node_meta):
        ax.text(cx, 37.5, title, fontsize=8.0, fontweight="bold", color=C_TEAL, ha="center", va="bottom", zorder=5)
        ax.text(cx, 33.7, sub, fontsize=7.1, color=C_OCHRE_DK, ha="center", va="bottom", zorder=5)
        draw_op_circle(ax, cx, y_badge, r_t, "T", fc=C_TEAL_BG, ec=C_TEAL, tc=C_TEAL, fontsize=7.8, lw=1.25, zorder=6)

    # Horizontal functional associations
    ax.plot([xs_nodes[0] + r_t + 0.5, xs_nodes[1] - r_t - 0.5], [y_badge, y_badge],
            color=C_SLATE_LT, linewidth=1.15, linestyle=(0, (3.2, 2.2)), zorder=4)
    ax.text(0.5 * (xs_nodes[0] + xs_nodes[1]), y_badge + 1.4, "Main-drive system",
            fontsize=7.0, color=C_SUB, ha="center", va="bottom", zorder=5)

    draw_arrow(ax, (xs_nodes[1] + r_t + 0.5, y_badge), (xs_nodes[2] - r_t - 0.5, y_badge),
               color=C_OCHRE, lw=1.25, ls="--", mutation_scale=8.5, zorder=5)
    ax.text(0.5 * (xs_nodes[1] + xs_nodes[2]), y_badge + 1.4, "Lubrication heat",
            fontsize=7.0, color=C_OCHRE_DK, ha="center", va="bottom", zorder=5)

    draw_arrow(ax, (176.5, y_badge), (xs_nodes[3] + r_t + 0.6, y_badge),
               color=C_OCHRE, lw=1.25, ls="--", mutation_scale=8.5, zorder=5)
    ax.text(158.0, y_badge + 1.4, "Pump / valve losses",
            fontsize=7.0, color=C_OCHRE_DK, ha="center", va="bottom", zorder=5)

    # Vertical heat-rejection arrows into inner-loop header
    y_hdr_top = 20.6
    for cx in xs_nodes:
        draw_arrow(ax, (cx, y_badge - r_t - 0.4), (cx, y_hdr_top + 0.5),
                   color=C_BLUE, lw=1.15, ls="--", mutation_scale=8.0, zorder=5)

    hx_x0, hx_y0, hx_w, hx_h = 156.5, 9.6, 22.0, 14.5
    draw_arrow(ax, (xs_nodes[0], y_hdr_top), (hx_x0 - 0.5, y_hdr_top),
               color=C_BLUE, lw=1.65, mutation_scale=9.5, zorder=5)

    ax.add_patch(
        mpatches.FancyBboxPatch(
            (hx_x0, hx_y0), hx_w, hx_h,
            boxstyle="round,pad=0.0,rounding_size=1.2",
            facecolor=C_BLUE_BG, edgecolor=C_BLUE, linewidth=1.25, zorder=4,
        )
    )
    ax.text(hx_x0 + hx_w / 2.0, hx_y0 + hx_h + 1.0, "Heat exchanger",
            fontsize=7.5, fontweight="bold", color=C_BLUE, ha="center", va="bottom", zorder=6)

    y_hx_in = y_hdr_top
    y_hx_out = 13.4
    draw_arrow(ax, (hx_x0 - 0.5, y_hx_in), (hx_x0 + hx_w - 1.5, y_hx_in), color=C_BLUE, lw=1.4, mutation_scale=8.0, zorder=5)
    draw_arrow(ax, (hx_x0 + hx_w - 1.5, y_hx_out), (hx_x0 + 1.5, y_hx_out), color=C_BLUE, lw=1.4, mutation_scale=8.0, zorder=5)
    y_hx_mid = 0.5 * (y_hx_in + y_hx_out)
    ax.plot([hx_x0 + 1.2, hx_x0 + hx_w - 1.2], [y_hx_mid, y_hx_mid],
            color=C_SLATE_LT, linewidth=0.9, linestyle=(0, (2.5, 2.0)), zorder=5)
    for tx in (hx_x0 + 4.8, hx_x0 + 11.0, hx_x0 + 17.2):
        draw_arrow(ax, (tx, y_hx_in - 0.7), (tx, y_hx_out + 0.9), color=C_OCHRE, lw=1.0, ls="--", mutation_scale=6.5, zorder=6)

    y_ret = 8.2
    draw_ortho_arrow(
        ax,
        [(hx_x0 + hx_w, y_hx_in), (184.5, y_hx_in), (184.5, y_ret), (xs_nodes[0], y_ret), (xs_nodes[0], y_hdr_top - 0.3)],
        color=C_BLUE, lw=1.25, mutation_scale=8.5, zorder=4,
    )
    ax.text(74.0, 16.3, "Inner-loop cooling circuit", fontsize=7.8, fontweight="bold", color=C_BLUE, ha="center", va="center", zorder=5)
    ax.text(74.0, 12.4, "Inlet / outlet temperature & water flow", fontsize=7.1, color=C_BLUE, ha="center", va="center", zorder=5)

    draw_arrow(ax, (186.5, y_hx_out), (hx_x0 + hx_w + 0.2, y_hx_out), color=C_BLUE, lw=1.25, mutation_scale=8.0, zorder=5)
    draw_arrow(ax, (hx_x0 - 0.2, y_hx_out), (149.0, y_hx_out), color=C_BLUE, lw=1.25, mutation_scale=8.0, zorder=5)
    ax.text(133.5, 15.0, "Outer-loop water", fontsize=7.6, fontweight="bold", color=C_BLUE, ha="center", va="center", zorder=5)
    ax.text(133.5, 11.4, "External thermal boundary", fontsize=7.0, color=C_SUB, ha="center", va="center", zorder=5)

    # Bottom legend bar
    y_leg = 2.6
    ax.plot([3.0, 9.5], [y_leg, y_leg], color=C_SLATE_LT, lw=1.2, ls=(0, (3.0, 2.2)))
    ax.text(10.8, y_leg, "System association", fontsize=7.2, color=C_TEXT, ha="left", va="center")
    draw_arrow(ax, (42.5, y_leg), (49.5, y_leg), color=C_OCHRE, lw=1.25, ls="--", mutation_scale=7.5)
    ax.text(50.8, y_leg, "Heat generation / transport", fontsize=7.2, color=C_TEXT, ha="left", va="center")
    draw_arrow(ax, (92.0, y_leg), (99.0, y_leg), color=C_BLUE, lw=1.5, ls="-", mutation_scale=7.5)
    ax.text(100.3, y_leg, "Cooling circuit", fontsize=7.2, color=C_TEXT, ha="left", va="center")
    draw_arrow(ax, (124.5, y_leg), (131.5, y_leg), color=C_BLUE, lw=1.2, ls="--", mutation_scale=7.5)
    ax.text(132.8, y_leg, "Heat rejection", fontsize=7.2, color=C_TEXT, ha="left", va="center")
    draw_op_circle(ax, 156.5, y_leg, 1.85, "T", fc=C_TEAL_BG, ec=C_TEAL, tc=C_TEAL, fontsize=6.9, lw=1.05, zorder=6)
    ax.text(159.5, y_leg, "Monitored temp.", fontsize=7.2, color=C_TEXT, ha="left", va="center")

    paths = save_figure(fig, "Fig01_tbm_thermal_processes_and_challenges", out_dir=SEC1_3_OUT_DIR)
    return {"fig": "Fig. 1", "outputs": {k: str(v) for k, v in paths.items()}}


# =============================================================================
# FIG. 2 (Sec 3.1): AI Computational Architecture
# - Miniature data/compute objects (3D SCADA tensor, mini KG, schematic W heatmap,
#   schematic lag kernel, schematic dual-mode forecast curves)
# - Strict 3-path knowledge guidance (ZERO W -> C_p short-circuit)
# =============================================================================
def build_fig2() -> dict[str, Any]:
    fig, ax = make_mm_canvas(190.0, 108.0)

    stages = [
        (1.5, 56.5, "Stage I: Knowledge representation", C_SLATE),
        (63.0, 62.5, "Stage II: Regime-aware ZOH dynamics ($\\mathcal{F}_\\Theta$)", C_TEAL),
        (130.5, 58.0, "Stage III: Decoupled dual-mode prediction", C_BLUE),
    ]
    for sx0, sw, stitle, scol in stages:
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (sx0, 24.5), sw, 81.5,
                boxstyle="round,pad=0.0,rounding_size=2.2",
                facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=0.85, zorder=1,
            )
        )
        ax.plot([sx0 + 1.8, sx0 + sw - 1.8], [99.2, 99.2], color=scol, linewidth=2.0, zorder=2)
        ax.text(sx0 + sw / 2.0, 102.4, stitle, fontsize=7.6, fontweight="bold", color=scol, ha="center", va="center", zorder=3)

    # -------------------------------------------------------------------------
    # STAGE I
    # -------------------------------------------------------------------------
    # 1. Miniature 3D SCADA Tensor Stack
    tx0, ty0 = 4.0, 84.8
    for k, dx, dy, fc in [(2, 2.8, 2.2, "#E2E8F0"), (1, 1.4, 1.1, "#F1F5F9"), (0, 0.0, 0.0, "#FFFFFF")]:
        ax.add_patch(mpatches.Rectangle((tx0 + dx, ty0 + dy), 16.0, 8.8, facecolor=fc, edgecolor=C_SLATE, linewidth=0.85, zorder=3 + (2 - k)))
    for gx in np.linspace(tx0 + 2.6, tx0 + 13.5, 4):
        ax.plot([gx, gx], [ty0, ty0 + 8.8], color="#CBD5E1", lw=0.5, zorder=6)
    for gy in np.linspace(ty0 + 2.2, ty0 + 6.6, 3):
        ax.plot([tx0, tx0 + 16.0], [gy, gy], color="#CBD5E1", lw=0.5, zorder=6)
    ax.text(tx0 + 8.0, ty0 + 4.4, "SCADA\n$L\\times 57$", fontsize=7.0, fontweight="bold", color=C_TEXT, ha="center", va="center", zorder=7)
    ax.text(tx0 + 9.4, ty0 - 1.8, "Window $L=30$ min", fontsize=6.9, color=C_SUB, ha="center", va="top")

    # 2. Miniature Knowledge Graph G_TBM10 (clean separation between mini-nodes & caption)
    kg_box = draw_box(ax, 26.8, 81.2, 29.2, 15.8, "", style="slate", rounding=1.5, zorder=2)
    ax.text(kg_box["cx"], kg_box["y1"] - 1.1, "Formal KG $\\mathcal{G}_{\\mathrm{TBM10}}$", fontsize=7.2, fontweight="bold", color=C_TEXT, ha="center", va="top", zorder=4)
    kg_pts = [(31.5, 90.4, C_SLATE), (41.4, 91.2, C_TEAL), (51.3, 90.4, C_BLUE), (35.8, 86.4, C_OCHRE), (47.0, 86.4, C_TEAL)]
    for (x1, y1, _), (x2, y2, _), ls_e, col_e in [
        (kg_pts[0], kg_pts[1], "-", C_SLATE),
        (kg_pts[2], kg_pts[1], "-", C_BLUE),
        (kg_pts[3], kg_pts[1], "-", C_OCHRE),
        (kg_pts[3], kg_pts[4], "--", C_OCHRE_DK),
        (kg_pts[1], kg_pts[4], "--", C_OCHRE_DK),
    ]:
        ax.plot([x1, x2], [y1, y2], color=col_e, lw=0.95, ls=ls_e, zorder=4)
    for px, py, pc in kg_pts:
        ax.add_patch(mpatches.Circle((px, py), 1.25, fc="#FFFFFF", ec=pc, lw=1.0, zorder=5))
    ax.text(kg_box["cx"], kg_box["y0"] + 1.0, "70 entities, 86 relations", fontsize=6.9, color=C_SUB, ha="center", va="bottom", zorder=5)

    ax.text(29.8, 77.2, "Compiler $\\Phi(\\mathcal{G})$", fontsize=7.1, fontweight="bold", color=C_SLATE, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec=C_BORDER, lw=0.7), zorder=6)

    b_edet = draw_box(
        ax, 3.8, 60.6, 51.4, 12.2,
        "Deterministic pathways ($\\mathcal{E}_{\\mathrm{det}}$, 48)\nRole-typed bindings $\\rightarrow\\{\\mathcal{U}_p, \\mathcal{B}_p, \\mathcal{R}_p\\}$",
        style="slate", fontsize=7.1, rounding=1.5,
    )
    draw_arrow(ax, (34.0, kg_box["y0"]), (34.0, b_edet["y1"]), color=C_SLATE, lw=1.15)

    b_ecand = draw_box(
        ax, 3.8, 45.4, 51.4, 11.0,
        "Candidate associations ($\\mathcal{E}_{\\mathrm{cand}}$, 38)\nAdjacency, lubr. & shared cooling",
        style="ochre", fontsize=7.1, rounding=1.5,
    )
    draw_ortho_arrow(
        ax,
        [(48.0, kg_box["y0"]), (56.6, 77.6), (56.6, b_ecand["cy"]), b_ecand["right"]],
        color=C_OCHRE_DK, lw=1.15, ls="--",
    )

    # Miniature schematic W matrix (title cleanly across top, legend left, heatmap right)
    w_box = draw_box(ax, 3.8, 26.8, 51.4, 14.8, "", style="ochre_dash", rounding=1.5, zorder=2)
    ax.text(w_box["cx"], w_box["y1"] - 1.2, "Knowledge penalty matrix $\\mathbf{W}$", fontsize=7.3, fontweight="bold", color=C_OCHRE_DK, ha="center", va="top", zorder=4)
    ax.text(5.8, 35.6, "$w_{\\mathrm{low}}=1$ (KG)\n$w_{\\mathrm{high}}=5$ (other)", fontsize=6.9, color=C_TEXT, ha="left", va="top", linespacing=1.25, zorder=4)
    gx0, gy0, cw, ch = 31.4, 30.2, 1.85, 1.55
    rng_w = np.array([
        [1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0],
        [0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0],
        [0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1],
    ])
    for r_i in range(4):
        for c_i in range(11):
            fc_c = C_OCHRE if rng_w[r_i, c_i] == 1 else "#FEF3C7"
            ax.add_patch(mpatches.Rectangle((gx0 + c_i * cw, gy0 + (3 - r_i) * ch), cw - 0.16, ch - 0.16,
                                            facecolor=fc_c, edgecolor="#FFFFFF", lw=0.3, zorder=4))
    ax.text(gx0 + 5.5 * cw, gy0 - 0.7, "$4\\times 44$ (schematic)", fontsize=6.9, style="italic", color=C_SUB, ha="center", va="top", zorder=5)
    draw_arrow(ax, b_ecand["bottom"], w_box["top"], color=C_OCHRE_DK, lw=1.15, ls="--")

    # -------------------------------------------------------------------------
    # STAGE II
    # -------------------------------------------------------------------------
    s2_in = draw_box(
        ax, 65.8, 85.8, 56.8, 10.6,
        "Role-specific input sets $\\{\\mathcal{U}_p,\\; \\mathcal{B}_p,\\; \\mathcal{R}_p\\}$",
        style="slate", fontsize=7.4, bold=True, rounding=1.5,
    )
    draw_ortho_arrow(ax, [b_edet["right"], (60.2, b_edet["cy"]), (60.2, s2_in["cy"]), s2_in["left"]], color=C_SLATE, lw=1.25)

    # Lagged heat Q_p with miniature lag-kernel plot (schematic)
    s2_q = draw_box(ax, 65.8, 63.4, 27.4, 17.8, "", style="ochre", rounding=1.5, zorder=2)
    ax.text(s2_q["cx"], s2_q["y1"] - 1.2, "Lagged heat $Q_p(t)$", fontsize=7.4, fontweight="bold", color=C_OCHRE_DK, ha="center", va="top", zorder=4)
    kx = np.linspace(0, 1, 30)
    ky = np.exp(-((kx - 0.28) / 0.18) ** 2) * 0.85 + 0.08 * np.exp(-3 * kx)
    px0, py0, pw, ph = 68.4, 68.8, 22.2, 7.6
    ax.plot([px0, px0 + pw], [py0, py0], color=C_SLATE_LT, lw=0.65, zorder=4)
    ax.fill_between(px0 + pw * kx, py0, py0 + ph * ky, color=C_OCHRE, alpha=0.25, zorder=4)
    ax.plot(px0 + pw * kx, py0 + ph * ky, color=C_OCHRE_DK, lw=1.25, zorder=5)
    ax.text(s2_q["cx"], s2_q["y0"] + 1.2, "Kernel $\\omega_{p,j,\\ell}$ (schematic)", fontsize=6.9, style="italic", color=C_SUB, ha="center", va="bottom", zorder=5)

    s2_d = draw_box(
        ax, 95.4, 63.4, 27.2, 17.8,
        "Cooling dissipation\n$b_p(t),\\; k_p(t) > 0$\n\nWater anchor $T_{\\mathrm{in}}, T_{\\mathrm{ext}}$\n& regime modulation",
        style="blue", fontsize=7.1, rounding=1.5,
    )

    ax.plot([s2_in["cx"], s2_in["cx"]], [s2_in["y0"], 83.4], color=C_SLATE, lw=1.05, zorder=4)
    draw_ortho_arrow(ax, [(s2_in["cx"], 83.4), (s2_q["cx"], 83.4), s2_q["top"]], color=C_SLATE, lw=1.05)
    draw_ortho_arrow(ax, [(s2_in["cx"], 83.4), (s2_d["cx"], 83.4), s2_d["top"]], color=C_SLATE, lw=1.05)

    # Path 3: Learned sparse weights -> C_p (Solid forward!)
    s2_a = draw_box(
        ax, 65.8, 45.0, 22.4, 12.6,
        "Learned sparse\nweights $a_{qp}, a_{jp}$\n(soft-pruned)",
        style="slate", fontsize=7.1, bold=True, rounding=1.5,
    )
    s2_c = draw_box(
        ax, 92.4, 45.0, 30.2, 12.6,
        "Sparse coupling $C_p(t)$\nCausal increments\n$\\Delta_d z,\\; \\Delta_d \\tilde{x}_j$",
        style="teal", fontsize=7.1, rounding=1.5,
    )
    draw_arrow(ax, s2_a["right"], s2_c["left"], color=C_TEAL, lw=1.25)

    s2_zoh = draw_box(
        ax, 65.8, 26.8, 56.8, 12.6,
        "Exact ZOH state update $\\mathcal{F}_\\Theta$ (2,072 params)\n$z_p(t+\\Delta t) = r_p z_p(t) + (1 - r_p)\\,v_p(t)$",
        style="teal_bold", fontsize=7.3, bold=True, rounding=1.6,
    )

    draw_ortho_arrow(ax, [s2_q["left"], (64.3, s2_q["cy"]), (64.3, s2_zoh["cy"] + 1.5), (s2_zoh["x0"], s2_zoh["cy"] + 1.5)], color=C_OCHRE, lw=1.15)
    draw_ortho_arrow(ax, [s2_d["right"], (124.2, s2_d["cy"]), (124.2, s2_zoh["cy"] + 2.5), (s2_zoh["x1"], s2_zoh["cy"] + 2.5)], color=C_BLUE, lw=1.15)
    draw_arrow(ax, (s2_c["cx"], s2_c["y0"]), (s2_c["cx"], s2_zoh["y1"]), color=C_TEAL, lw=1.2)

    # -------------------------------------------------------------------------
    # STAGE III
    # -------------------------------------------------------------------------
    s3_h = draw_box(ax, 133.2, 85.8, 52.6, 10.6, "Causal history $\\mathcal{H}(t_0)$ ($L=30$ min)", style="slate", fontsize=7.4, bold=True, rounding=1.5)
    s3_pure = draw_box(ax, 133.2, 66.2, 25.2, 15.0, "Pure forecasting\nExog. module $\\mathcal{E}_\\psi$\n(3,460 params)", style="slate", fontsize=7.0, rounding=1.5)
    s3_cond = draw_box(ax, 160.6, 66.2, 25.2, 15.0, "Conditional sim.\nPrescribed oper.\ninputs $(u,s,c,w)$", style="blue_bold", fontsize=7.0, rounding=1.5)

    ax.plot([s3_h["cx"], s3_h["cx"]], [s3_h["y0"], 83.4], color=C_SLATE, lw=1.05, zorder=4)
    draw_ortho_arrow(ax, [(s3_h["cx"], 83.4), (s3_pure["cx"], 83.4), s3_pure["top"]], color=C_SLATE, lw=1.05)
    draw_ortho_arrow(ax, [(s3_h["cx"], 83.4), (s3_cond["cx"], 83.4), s3_cond["top"]], color=C_BLUE, lw=1.05)

    s3_roll = draw_box(
        ax, 133.2, 49.6, 52.6, 11.4,
        "Shared 30-step rollout $\\mathcal{F}_\\Theta$\n(zero retraining; aux. $x$ frozen at $t_0$)",
        style="teal_bold", fontsize=7.1, bold=True, rounding=1.5,
    )
    draw_arrow(ax, s3_pure["bottom"], (s3_pure["cx"], s3_roll["y1"]), color=C_SLATE, lw=1.15)
    draw_arrow(ax, s3_cond["bottom"], (s3_cond["cx"], s3_roll["y1"]), color=C_BLUE, lw=1.15)

    draw_ortho_arrow(ax, [(s2_zoh["x1"], s2_zoh["cy"] - 2.0), (128.0, s2_zoh["cy"] - 2.0), (128.0, s3_roll["cy"]), s3_roll["left"]], color=C_TEAL, lw=1.35)
    ax.text(128.0, 42.2, "Shared\n$\\Theta$", fontsize=7.1, fontweight="bold", color=C_TEAL, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="none", alpha=0.95), zorder=6)

    # Miniature temperature trajectory forecast object (zero label overlaps!)
    s3_out = draw_box(ax, 133.2, 26.8, 52.6, 18.6, "", style="white", rounding=1.5, zorder=2)
    ax.text(s3_out["cx"], s3_out["y1"] - 1.1, "Predicted trajectories $\\hat{z}_p(t_0+m)$", fontsize=7.3, fontweight="bold", color=C_TEXT, ha="center", va="top", zorder=4)
    ox0, oy0, ow, oh = 136.5, 31.2, 46.0, 9.6
    ax.plot([ox0, ox0 + ow], [oy0, oy0], color=C_SLATE, lw=0.75, zorder=4)
    ax.plot([ox0, ox0], [oy0, oy0 + oh], color=C_SLATE, lw=0.75, zorder=4)
    ax.plot([ox0 + ow * 0.28, ox0 + ow * 0.28], [oy0, oy0 + oh], color=C_SLATE_LT, lw=0.75, ls=":", zorder=4)
    t_h = np.linspace(0.0, 0.28, 20)
    y_h = 0.28 + 0.44 * (1.0 - np.exp(-6.2 * t_h))
    t_f = np.linspace(0.28, 1.0, 25)
    y_pure = y_h[-1] + 0.08 * (1.0 - np.exp(-2.8 * (t_f - 0.28))) - 0.10 * (t_f - 0.28)
    y_cond = y_h[-1] * np.exp(-2.1 * (t_f - 0.28)) + 0.24 * (1.0 - np.exp(-2.1 * (t_f - 0.28)))
    ax.plot(ox0 + ow * t_h, oy0 + oh * y_h, color=C_TEXT, lw=1.35, zorder=5)
    ax.plot(ox0 + ow * t_f, oy0 + oh * y_pure, color=C_TEAL, lw=1.30, zorder=5)
    ax.plot(ox0 + ow * t_f, oy0 + oh * y_cond, color=C_BLUE, lw=1.30, ls="-.", zorder=5)
    ax.text(ox0 + ow * 0.28, oy0 - 0.6, "$t_0$", fontsize=6.9, fontweight="bold", color=C_SUB, ha="center", va="top")
    ax.text(ox0 + ow * 0.72, oy0 + oh * 0.80, "Pure", fontsize=6.9, fontweight="bold", color=C_TEAL, ha="left", va="bottom")
    ax.text(ox0 + ow * 0.68, oy0 + oh * 0.14, "Cond.", fontsize=6.9, fontweight="bold", color=C_BLUE, ha="left", va="bottom")
    ax.text(ox0 + ow, oy0 - 0.8, "(schematic; $H$=5–30 m)", fontsize=6.8, style="italic", color=C_SUB, ha="right", va="top")
    draw_arrow(ax, s3_roll["bottom"], s3_out["top"], color=C_TEAL, lw=1.2)

    # -------------------------------------------------------------------------
    # BOTTOM TRAINING-TIME OPTIMIZATION & REGULARIZATION BUS (y = 6.2..20.5 mm)
    # Spacious header strip ABOVE both boxes so vertical dashed arrows NEVER hit text!
    # -------------------------------------------------------------------------
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (1.5, 6.4), 187.0, 14.2,
            boxstyle="round,pad=0.0,rounding_size=1.8",
            facecolor="#FFFDF5", edgecolor=C_OCHRE_DK, linewidth=1.05, linestyle="--", zorder=1,
        )
    )
    ax.text(
        95.0, 19.3,
        "Training-time objective (2023 Train only; $H_{\\mathrm{train}} = \\{1, 5, 10, 15, 20, 30\\}$ min)",
        fontsize=7.3, fontweight="bold", color=C_OCHRE_DK, ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.14", fc="#FFFDF5", ec="none", alpha=0.95), zorder=7,
    )

    b_reg = draw_box(
        ax, 8.0, 7.6, 72.0, 7.6,
        "Knowledge-weighted $L_1$ regularization:  $(\\lambda/P)\\sum w_{jp}|a_{jp}|$",
        style="ochre_dash", fontsize=7.1, bold=True, rounding=1.2, zorder=3,
    )
    b_sup = draw_box(
        ax, 88.0, 7.6, 97.0, 7.6,
        "Dual-mode SmoothL1 rollout & exog. loss:  $\\mathcal{L}_{\\mathrm{pure}} + \\alpha_c\\mathcal{L}_{\\mathrm{cond}} + \\alpha_e\\mathcal{L}_{\\mathrm{exog}}$",
        style="slate", fontsize=7.1, bold=True, rounding=1.2, zorder=3,
    )
    ax.text(84.0, 11.4, "+", fontsize=10.2, fontweight="bold", color=C_OCHRE_DK, ha="center", va="center", zorder=4)

    # PATH 2 COMPLETION: W (Stage I) --[Ochre dashed]--> Weighted L1 --[Ochre dashed]--> Learned a_qp, a_jp (Stage II)
    draw_arrow(ax, (29.5, w_box["y0"]), (29.5, b_reg["y1"]), color=C_OCHRE_DK, lw=1.3, ls="--", mutation_scale=8.5, zorder=6)
    ax.text(28.0, 22.8, "Prior $\\mathbf{W}$", fontsize=7.0, fontweight="bold", color=C_OCHRE_DK, ha="right", va="center")

    draw_ortho_arrow(ax, [(60.5, b_reg["y1"]), (60.5, s2_a["cy"]), s2_a["left"]], color=C_OCHRE_DK, lw=1.3, ls="--", mutation_scale=8.5, zorder=6)
    ax.text(60.5, 42.6, "Sparsity\ngrad.", fontsize=6.8, fontweight="bold", color=C_OCHRE_DK, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.10", fc="#FFFFFF", ec="none", alpha=0.95), zorder=7)

    # Stage III outputs --[Ochre dashed]--> Dual-mode loss --[Ochre dashed]--> Updates Theta, psi
    draw_arrow(ax, (s3_out["cx"], s3_out["y0"]), (s3_out["cx"], b_sup["y1"]), color=C_OCHRE_DK, lw=1.15, ls="--", mutation_scale=8.0, zorder=6)
    draw_arrow(ax, (107.0, b_sup["y1"]), (107.0, s2_zoh["y0"]), color=C_OCHRE_DK, lw=1.15, ls="--", mutation_scale=8.0, zorder=6)
    ax.text(108.6, 22.8, "Updates $\\Theta, \\psi$", fontsize=7.0, fontweight="bold", color=C_OCHRE_DK, ha="left", va="center")

    # -------------------------------------------------------------------------
    # GLOBAL LINE-STYLE LEGEND (y = 2.4 mm)
    # -------------------------------------------------------------------------
    y_leg = 2.5
    draw_arrow(ax, (8.0, y_leg), (18.0, y_leg), color=C_SLATE, lw=1.35, ls="-", mutation_scale=8.0)
    ax.text(19.5, y_leg, "Forward computation / inference data flow (deterministic & learned)", fontsize=7.3, fontweight="bold", color=C_TEXT, ha="left", va="center")
    draw_arrow(ax, (109.0, y_leg), (119.0, y_leg), color=C_OCHRE_DK, lw=1.35, ls="--", mutation_scale=8.0)
    ax.text(120.5, y_leg, "Training-time regularization / optimization ($\\mathcal{E}_{\\mathrm{cand}} \\to \\mathbf{W} \\to L_1$)", fontsize=7.3, fontweight="bold", color=C_OCHRE_DK, ha="left", va="center")

    paths = save_figure(fig, "Fig02_krtd_net_framework", out_dir=SEC1_3_OUT_DIR)
    return {"fig": "Fig. 2", "outputs": {k: str(v) for k, v in paths.items()}}


# =============================================================================
# FIG. 3 (Sec 3.2): Engineering Semantic Knowledge Graph & Unidirectional Compilation
# - Exact 1:1 mm canvas (190 mm x 108 mm): Left (a) x=0..98, Right (b) x=101..190
# - 100% verified against tbm10_thermal_kg.jsonld; OperatingRegime cross-tier
# =============================================================================
def _verify_kg_triples() -> tuple[dict[str, Any], set[tuple[str, str, str, str]]]:
    kg = json.loads(KG_JSONLD_PATH.read_text(encoding="utf-8"))
    edge_set = {
        (e["source"], e["relationType"], e["target"], e["category"])
        for e in kg["edges"]
    }
    return kg, edge_set


def build_fig3() -> dict[str, Any]:
    _, edge_set = _verify_kg_triples()
    kg_stats = json.loads(KG_STATS_PATH.read_text(encoding="utf-8"))

    must_exist = [
        ("comp:m1_motor", "BELONGS_TO", "sub:main_drive", "deterministic"),
        ("comp:m3_reducer", "BELONGS_TO", "sub:main_drive", "deterministic"),
        ("comp:gear_oil_tank", "BELONGS_TO", "sub:gear_lubrication", "deterministic"),
        ("comp:hydraulic_oil_tank", "BELONGS_TO", "sub:hydraulic", "deterministic"),
        ("sensor:load:M1电机电流", "GENERATES_HEAT", "comp:m1_motor", "deterministic"),
        ("sensor:load:M3电机扭矩", "GENERATES_HEAT", "comp:m3_reducer", "deterministic"),
        ("sensor:load:刀盘扭矩", "GENERATES_HEAT", "comp:m3_reducer", "deterministic"),
        ("sensor:load:推力", "GENERATES_HEAT", "comp:gear_oil_tank", "deterministic"),
        ("sensor:load:推进泵压力", "GENERATES_HEAT", "comp:hydraulic_oil_tank", "deterministic"),
        ("sensor:cool:内循环进水温度", "REGULATES_COOLING", "comp:m3_reducer", "deterministic"),
        ("sensor:cool:外水进水温度", "REGULATES_COOLING", "comp:hydraulic_oil_tank", "deterministic"),
        ("regime:excavation", "GOVERNS_REGIME", "comp:m1_motor", "deterministic"),
        ("regime:excavation", "GOVERNS_REGIME", "comp:m3_reducer", "deterministic"),
        ("regime:shutdown", "GOVERNS_REGIME", "comp:gear_oil_tank", "deterministic"),
        ("regime:shutdown", "GOVERNS_REGIME", "comp:hydraulic_oil_tank", "deterministic"),
        ("sensor:aux:M1减速机温度", "CO_MOUNTED_WITH", "comp:m1_motor", "candidate"),
        ("sensor:aux:M2减速机温度", "ADJACENT_TO", "comp:m3_reducer", "candidate"),
        ("sensor:aux:M4减速机温度", "ADJACENT_TO", "comp:m3_reducer", "candidate"),
        ("comp:gear_oil_tank", "SHARES_LUBRICATION", "comp:m3_reducer", "candidate"),
        ("comp:m3_reducer", "SHARES_LUBRICATION", "comp:gear_oil_tank", "candidate"),
        ("sensor:aux:回油流量", "SHARES_LUBRICATION", "comp:m3_reducer", "candidate"),
        ("sensor:aux:齿轮1#油泵压力", "SHARES_LUBRICATION", "comp:gear_oil_tank", "candidate"),
        ("sensor:aux:内循环出水温度", "SHARES_COOLING", "comp:m3_reducer", "candidate"),
        ("sensor:aux:L1区锚杆油箱温度", "SHARES_HYDRAULIC_LOOP", "comp:hydraulic_oil_tank", "candidate"),
    ]
    for triple in must_exist:
        assert triple in edge_set, f"Missing verified KG triple: {triple}"

    fig, ax = make_mm_canvas(190.0, 108.0)

    # =========================================================================
    # (a) Representative Instantiated Semantic Subgraph (x = 1..97 mm)
    # =========================================================================
    ax.text(1.0, 106.8, "(a)", fontsize=9.5, fontweight="bold", color=C_TEXT, ha="left", va="top")
    ax.text(
        7.6, 106.6,
        f"Verified subgraph of $\\mathcal{{G}}_{{\\mathrm{{TBM10}}}}$ ({kg_stats['n_entities']} entities, {kg_stats['n_relations']} rels.)",
        fontsize=8.3, fontweight="bold", color=C_TEXT, ha="left", va="top",
    )

    ax.add_patch(
        mpatches.FancyBboxPatch(
            (1.0, 16.5), 96.0, 84.5,
            boxstyle="round,pad=0.0,rounding_size=2.0",
            facecolor="#FCFDFE", edgecolor="#CBD5E1", linewidth=0.85, zorder=0,
        )
    )

    # --- Tier 1: Subsystems (y = 89..98.5) ---
    s_md = draw_box(ax, 6.0, 89.5, 24.5, 8.8, "Main Drive\nSubsystem", style="slate", fontsize=7.1, bold=True, rounding=3.2, zorder=4)
    s_gl = draw_box(ax, 36.5, 89.5, 24.5, 8.8, "Gear Lubr.\nSubsystem", style="slate", fontsize=7.1, bold=True, rounding=3.2, zorder=4)
    s_hy = draw_box(ax, 67.0, 89.5, 24.5, 8.8, "Hydraulic\nSubsystem", style="slate", fontsize=7.1, bold=True, rounding=3.2, zorder=4)

    # --- Cross-Tier Operating Regime Semantic Ribbon (spans above/across Component tier!) ---
    b_reg = draw_box(
        ax, 4.0, 74.2, 90.0, 6.6,
        "Operating Regime (cross-tier):  Excavation / Shutdown  (GOVERNS_REGIME)",
        style="slate_dark", fontsize=6.9, bold=True, rounding=3.0, zorder=4,
    )

    # --- Tier 2: Target Components (y = 57.5, spacious circles r=6.6 mm) ---
    r_c = 6.6
    cy_c = 57.5
    c_pos = {
        "m1": (13.0, "M1\nMotor"),
        "m3": (35.5, "M3\nReducer"),
        "gear": (60.5, "Gear Oil\nTank"),
        "hydr": (83.5, "Hydr. Oil\nTank"),
    }
    for k, (cx, lbl) in c_pos.items():
        ax.add_patch(mpatches.Circle((cx, cy_c), r_c + 0.8, fc=C_TEAL_BG, ec="none", zorder=3))
        ax.add_patch(mpatches.Circle((cx, cy_c), r_c, fc=C_TEAL_HI, ec=C_TEAL, lw=1.45, zorder=4))
        ax.text(cx, cy_c, lbl, fontsize=7.2, fontweight="bold", color=C_TEXT, ha="center", va="center", zorder=5)

    # Deterministic BELONGS_TO arrows (Component -> Subsystem, passing cleanly behind Regime ribbon)
    draw_arrow(ax, (13.0, cy_c + r_c), (s_md["cx"] - 4.0, s_md["y0"]), color=C_SLATE, lw=0.95, mutation_scale=7.5, zorder=2)
    draw_arrow(ax, (35.5, cy_c + r_c), (s_md["cx"] + 4.5, s_md["y0"]), color=C_SLATE, lw=0.95, mutation_scale=7.5, zorder=2)
    draw_arrow(ax, (60.5, cy_c + r_c), (s_gl["cx"] + 2.5, s_gl["y0"]), color=C_SLATE, lw=0.95, mutation_scale=7.5, zorder=2)
    draw_arrow(ax, (83.5, cy_c + r_c), (s_hy["cx"] + 1.5, s_hy["y0"]), color=C_SLATE, lw=0.95, mutation_scale=7.5, zorder=2)
    ax.text(28.5, 85.0, "BELONGS_TO", fontsize=6.9, fontweight="bold", color=C_SLATE, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.10", fc="#FFFFFF", ec="none", alpha=0.94), zorder=6)

    # Cross-tier GOVERNS_REGIME arrows (Operating Regime ribbon -> every Target Component)
    for k, (cx, _) in c_pos.items():
        draw_arrow(ax, (cx, b_reg["y0"]), (cx, cy_c + r_c + 0.3), color=C_SLATE, lw=1.05, mutation_scale=7.2, zorder=5)

    # Real bidirectional candidate edge M3 Reducer <-> Gear Oil Tank (both directions in JSON-LD!)
    draw_arrow(ax, (35.5 + r_c + 0.4, cy_c), (60.5 - r_c - 0.4, cy_c),
               color=C_OCHRE_DK, lw=1.2, ls="--", arrowstyle="<->", mutation_scale=7.5, zorder=5)
    ax.text(48.0, cy_c + 1.8, "SHARES_\nLUBR.", fontsize=6.8, fontweight="bold", color=C_OCHRE_DK, ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.06", fc="#FCFDFE", ec="none", alpha=0.90), zorder=6)

    # --- Tier 3a: Deterministic Load & Cooling Sensors (3 spacious boxes, y = 35.0..44.2) ---
    b_ld1 = draw_box(ax, 3.0, 34.8, 30.0, 9.2, "Main-Drive Loads\nM1/M3 Curr., Trq., Cutter.", style="ochre", fontsize=6.9, rounding=1.8)
    b_ld2 = draw_box(ax, 35.5, 34.8, 28.5, 9.2, "Oil-Tank Loads\nThrust, Pump Pressures", style="ochre", fontsize=6.9, rounding=1.8)
    b_cl = draw_box(ax, 66.5, 34.8, 28.5, 9.2, "Cooling Water (5 ch)\n$T_{\\mathrm{in}}, T_{\\mathrm{ext}}, T_{\\mathrm{out}}$, Flows", style="blue", fontsize=6.9, bold=True, rounding=1.8)

    # GENERATES_HEAT (Load -> Component)
    draw_arrow(ax, (b_ld1["cx"] - 4.5, b_ld1["y1"]), (13.0, cy_c - r_c - 0.2), color=C_OCHRE, lw=1.05, mutation_scale=7.5)
    draw_arrow(ax, (b_ld1["cx"] + 6.5, b_ld1["y1"]), (35.5 - 1.5, cy_c - r_c - 0.2), color=C_OCHRE, lw=1.05, mutation_scale=7.5)
    draw_arrow(ax, (b_ld2["cx"] + 3.0, b_ld2["y1"]), (60.5 - 1.5, cy_c - r_c - 0.2), color=C_OCHRE, lw=1.05, mutation_scale=7.5)
    draw_arrow(ax, (b_ld2["x1"] - 3.0, b_ld2["y1"]), (83.5 - 3.5, cy_c - r_c - 0.2), color=C_OCHRE, lw=1.05, mutation_scale=7.5)
    ax.text(24.5, 47.4, "GENERATES_HEAT", fontsize=6.8, fontweight="bold", color=C_OCHRE_DK, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.08", fc="#FFFFFF", ec="none", alpha=0.92), zorder=6)

    # REGULATES_COOLING (Cooling -> Components)
    draw_arrow(ax, (b_cl["cx"] + 2.0, b_cl["y1"]), (83.5 + 1.5, cy_c - r_c - 0.2), color=C_BLUE, lw=1.05, mutation_scale=7.5)
    draw_arrow(ax, (b_cl["x0"] + 4.0, b_cl["y1"]), (60.5 + 3.0, cy_c - r_c - 0.2), color=C_BLUE, lw=1.0, mutation_scale=7.2)
    ax.text(84.2, 47.4, "REGULATES_\nCOOLING", fontsize=6.8, fontweight="bold", color=C_BLUE, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.08", fc="#FFFFFF", ec="none", alpha=0.92), zorder=6)

    # --- Tier 3b: Candidate Auxiliary Sensors (3 spacious Warm Ochre dashed boxes, y = 18.2..28.6) ---
    b_ax1 = draw_box(ax, 3.0, 18.0, 30.0, 10.6, "Adjacent Drive Units\nM1/M2/M4 Reducers,\nM2/M4 Motors", style="ochre_dash", fontsize=6.8, rounding=1.8, linespacing=1.12)
    b_ax2 = draw_box(ax, 35.5, 18.0, 28.5, 10.6, "Lubr. & VFD Aux.\nReturn Oil Flow,\nPump #1, VFD Cool.", style="ochre_dash", fontsize=6.8, rounding=1.8, linespacing=1.12)
    b_ax3 = draw_box(ax, 66.5, 18.0, 28.5, 10.6, "Auxiliary Hydr. Bay\nL1/L2 Bolter &\nErector Oil Tanks", style="ochre_dash", fontsize=6.8, rounding=1.8, linespacing=1.12)

    # Candidate dashed arrows (routed cleanly through gutters between upper boxes!)
    draw_ortho_arrow(ax, [(b_ax1["x0"] + 3.0, b_ax1["y1"]), (2.2, 31.0), (2.2, cy_c), (13.0 - r_c - 0.3, cy_c)],
                     color=C_OCHRE_DK, lw=1.0, ls="--", mutation_scale=7.0, zorder=4)
    draw_ortho_arrow(ax, [(b_ax1["x1"] - 1.0, b_ax1["y1"]), (34.2, 31.5), (34.2, 48.0), (35.5, cy_c - r_c - 0.3)],
                     color=C_OCHRE_DK, lw=1.0, ls="--", mutation_scale=7.0, zorder=4)
    draw_ortho_arrow(ax, [(b_ax2["x1"] - 1.5, b_ax2["y1"]), (65.2, 31.5), (65.2, 48.5), (60.5 + 1.0, cy_c - r_c - 0.3)],
                     color=C_OCHRE_DK, lw=1.0, ls="--", mutation_scale=7.0, zorder=4)
    draw_ortho_arrow(ax, [(b_ax3["x1"] - 1.0, b_ax3["y1"]), (95.8, 31.0), (95.8, cy_c), (83.5 + r_c + 0.3, cy_c)],
                     color=C_OCHRE_DK, lw=1.0, ls="--", mutation_scale=7.0, zorder=4)

    ax.text(49.0, 31.4, "Candidate $\\mathcal{E}_{\\mathrm{cand}}$: ADJACENT / CO_MOUNTED / LUBR. / HYDR.",
            fontsize=6.8, fontweight="bold", color=C_OCHRE_DK, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.10", fc="#FFFFFF", ec="none", alpha=0.95), zorder=7)

    # --- Clean 2-Row Legend for Panel (a) (y = 2.0..14.0, exact mm coordinates, ZERO overlap) ---
    # Row 1: Entities
    ax.text(1.5, 11.8, "Entities:", fontsize=7.0, fontweight="bold", color=C_TEXT, ha="left", va="center")
    ax.add_patch(mpatches.FancyBboxPatch((15.5, 10.0), 5.8, 3.6, boxstyle="round,pad=0,rounding_size=1.2", fc=C_SLATE_BG, ec=C_SLATE, lw=0.9))
    ax.text(22.5, 11.8, "Subsystem (5)", fontsize=7.0, color=C_TEXT, ha="left", va="center")
    ax.add_patch(mpatches.Circle((48.0, 11.8), 1.85, fc=C_TEAL_HI, ec=C_TEAL, lw=1.1))
    ax.text(51.0, 11.8, "Component (4)", fontsize=7.0, color=C_TEXT, ha="left", va="center")
    ax.add_patch(mpatches.FancyBboxPatch((75.0, 10.0), 5.6, 3.6, boxstyle="round,pad=0,rounding_size=0.9", fc=C_OCHRE_BG, ec=C_OCHRE, lw=0.9))
    ax.text(81.8, 11.8, "Sensor (59)", fontsize=7.0, color=C_TEXT, ha="left", va="center")

    # Row 2: Regime + Relation styles
    ax.add_patch(mpatches.FancyBboxPatch((15.5, 3.4), 5.8, 3.6, boxstyle="round,pad=0,rounding_size=1.2", fc=C_SLATE_MID, ec=C_SLATE, lw=0.9))
    ax.text(22.5, 5.2, "Regime (2)", fontsize=7.0, color=C_TEXT, ha="left", va="center")
    draw_arrow(ax, (42.5, 5.2), (49.5, 5.2), color=C_SLATE, lw=1.2, ls="-", mutation_scale=7.0)
    ax.text(50.8, 5.2, "$\\mathcal{E}_{\\mathrm{det}}$ (48, solid)", fontsize=7.0, color=C_TEXT, ha="left", va="center")
    draw_arrow(ax, (73.5, 5.2), (80.5, 5.2), color=C_OCHRE_DK, lw=1.2, ls="--", mutation_scale=7.0)
    ax.text(81.8, 5.2, "$\\mathcal{E}_{\\mathrm{cand}}$ (38)", fontsize=7.0, color=C_OCHRE_DK, ha="left", va="center")

    # =========================================================================
    # (b) Independent Unidirectional Compilation Phi(G) — M3 Reducer (x = 100..189 mm)
    # =========================================================================
    ax.text(100.5, 106.8, "(b)", fontsize=9.5, fontweight="bold", color=C_TEXT, ha="left", va="top")
    ax.text(107.2, 106.6, "Unidirectional compilation $\\Phi(\\mathcal{G})$: M3 Reducer",
            fontsize=8.3, fontweight="bold", color=C_TEXT, ha="left", va="top")

    # Column labels neatly aligned over exact columns
    ax.text(116.5, 99.2, "Real M3 triples", fontsize=7.1, fontweight="bold", color=C_SUB, ha="center", va="center")
    ax.text(141.0, 99.2, "Relation", fontsize=7.1, fontweight="bold", color=C_SUB, ha="center", va="center")
    ax.text(169.0, 99.2, "Compiled target & destination", fontsize=7.1, fontweight="bold", color=C_TEAL, ha="center", va="center")

    # --- Upper block: Deterministic Forward Compilation (y = 46.5..96.5) ---
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (100.5, 46.5), 88.5, 50.0,
            boxstyle="round,pad=0.0,rounding_size=1.8",
            facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.85, zorder=1,
        )
    )
    ax.text(102.5, 95.1, "Deterministic ($\\mathcal{E}_{\\mathrm{det}} \\rightarrow$ Forward physics $\\mathcal{F}_\\Theta$)",
            fontsize=7.1, fontweight="bold", color=C_SLATE, ha="left", va="top", zorder=2)

    det_rows = [
        (78.6, 12.6, "M3 Motor Torque,\nM3 Motor Current,\nCutterhead Torque", "GENERATES_\nHEAT", "Heat-source set $\\mathcal{U}_p$ (3 ch)\n$\\rightarrow$ Forward $Q_p(t)$", "ochre", C_OCHRE),
        (63.2, 12.4, "$T_{\\mathrm{in}}, T_{\\mathrm{ext}}, T_{\\mathrm{out}}$,\nInner / Outer Flow", "REGULATES_\nCOOLING", "Cooling set $\\mathcal{B}_p$ (5 ch)\n$\\rightarrow$ Forward $b_p(t), k_p(t)$", "blue", C_BLUE),
        (48.6, 11.6, "Excavation /\nShutdown $s(t)$", "GOVERNS_\nREGIME", "Regime set $\\mathcal{R}_p$\n$\\rightarrow$ Forward $g_p(s), k_p(t)$", "slate", C_SLATE),
    ]
    for ry, rh, src_txt, rel_txt, dst_txt, st_name, col in det_rows:
        b_src = draw_box(ax, 102.2, ry, 29.0, rh, src_txt, style=st_name, fontsize=6.8, rounding=1.3)
        b_dst = draw_box(ax, 151.0, ry, 36.2, rh, dst_txt, style="teal" if st_name == "slate" else st_name, fontsize=6.9, rounding=1.3)
        draw_arrow(ax, b_src["right"], b_dst["left"], color=col, lw=1.2, mutation_scale=8.0)
        ax.text(0.5 * (b_src["x1"] + b_dst["x0"]), b_src["cy"] + 1.0, rel_txt,
                fontsize=6.8, fontweight="bold", color=col, ha="center", va="bottom", linespacing=1.02)

    # --- Lower block: Candidate Prior Compilation (y = 3.0..43.2) ---
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (100.5, 3.0), 88.5, 40.2,
            boxstyle="round,pad=0.0,rounding_size=1.8",
            facecolor="#FFFDF5", edgecolor=C_OCHRE_DK, linewidth=1.05, linestyle="--", zorder=1,
        )
    )
    ax.text(102.5, 41.8, "Candidate ($\\mathcal{E}_{\\mathrm{cand}} \\rightarrow$ Training-time regularization ONLY)",
            fontsize=7.1, fontweight="bold", color=C_OCHRE_DK, ha="left", va="top", zorder=2)

    b_csrc = draw_box(
        ax, 102.2, 5.2, 33.8, 32.0,
        "11 verified M3 neighbors:\n\n• ADJACENT_TO (5):\n  M1/M2/M4 Red.,\n  M2/M4 Motors\n• SHARES_LUBR. (4):\n  Gear Tank, M12 Red.,\n  Ret. Flow, Pump #1\n• SHARES_COOL. (2):\n  $T_{\\mathrm{out}}$, Outer Flow",
        style="ochre_dash", fontsize=6.8, rounding=1.4, ha="left", pad_x=1.8, linespacing=1.18,
    )

    # Prior row vector w_p (44 exact cells: 11 dark ochre w_low=1.0 + 33 light cream w_high=5.0)
    b_wp = draw_box(ax, 143.2, 22.8, 44.0, 14.4, "", style="ochre_dash", rounding=1.4, zorder=2)
    ax.text(b_wp["cx"], b_wp["y1"] - 1.2, "Prior row $\\mathbf{w}_p \\in \\mathbb{R}^{44}$ ($11/44$, $\\bar{w}_p\\!=\\!4.0$)",
            fontsize=6.9, fontweight="bold", color=C_OCHRE_DK, ha="center", va="top", zorder=4)
    bar_x0, bar_y0, bar_w, bar_h = 145.0, 27.6, 40.4, 3.6
    cell_w = bar_w / 44.0
    low_idx = {1, 3, 4, 5, 11, 14, 15, 29, 34, 38, 40}
    for idx_c in range(44):
        fc_v = C_OCHRE if idx_c in low_idx else "#FEF3C7"
        ax.add_patch(mpatches.Rectangle((bar_x0 + idx_c * cell_w, bar_y0), cell_w - 0.12, bar_h,
                                        facecolor=fc_v, edgecolor="#FFFFFF", lw=0.25, zorder=4))
    ax.text(bar_x0, bar_y0 - 0.8, "$w_{\\mathrm{low}}=1$ (11)", fontsize=6.8, color=C_OCHRE_DK, ha="left", va="top", zorder=5)
    ax.text(bar_x0 + bar_w, bar_y0 - 0.8, "$w_{\\mathrm{high}}=5$ (33)", fontsize=6.8, color=C_SUB, ha="right", va="top", zorder=5)

    draw_arrow(ax, (b_csrc["x1"], b_wp["cy"]), b_wp["left"], color=C_OCHRE_DK, lw=1.2, ls="--", mutation_scale=8.0)
    ax.text(139.6, b_wp["cy"] + 1.2, "$\\mathcal{E}_{\\mathrm{cand}}$", fontsize=6.9, fontweight="bold", color=C_OCHRE_DK, ha="center", va="bottom")

    # Destination: Training Loss ONLY (strictly decoupled from forward ZOH!)
    b_loss = draw_box(
        ax, 143.2, 5.2, 44.0, 12.6,
        "Training loss: Weighted $L_1$\n$(\\lambda/P)\\sum_j w_{jp}|a_{jp}|$\n(not wired to forward ZOH)",
        style="slate_dark", fontsize=6.8, bold=True, rounding=1.4, linespacing=1.15,
    )
    draw_arrow(ax, b_wp["bottom"], b_loss["top"], color=C_OCHRE_DK, lw=1.25, ls="--", mutation_scale=8.0)
    ax.text(166.8, 20.3, "Train-time only", fontsize=6.8, style="italic", color=C_OCHRE_DK, ha="left", va="center")

    paths = save_figure(fig, "Fig03_knowledge_graph_and_compilation", out_dir=SEC1_3_OUT_DIR)
    return {"fig": "Fig. 3", "outputs": {k: str(v) for k, v in paths.items()}}


# =============================================================================
# FIG. 4 (Sec 3.3 - 3.4): Neural Computational Graph (LSTM/GRU Style)
# - Exact 1:1 mm canvas (190 mm x 110 mm): Left (a) x=1..108, Right (b) x=111..189
# - Compact ZOH bus z_p(t+dt) = r_p*z_p(t) + (1-r_p)*v_p(t) with SINGLE k_p & SINGLE exp
# - Code-verified computation order; W strictly outside forward cell in Training Loss
# - Clear Training paths vs. Inference paths with exact parameter counts (2,072 / 3,460)
# =============================================================================
def build_fig4() -> dict[str, Any]:
    fig, ax = make_mm_canvas(190.0, 110.0)

    # =========================================================================
    # (a) Regime-Aware ZOH Thermal Dynamics Cell F_Theta (x = 1..108 mm)
    # =========================================================================
    ax.text(1.0, 108.8, "(a)", fontsize=9.5, fontweight="bold", color=C_TEXT, ha="left", va="top")
    ax.text(7.8, 108.6, "Regime-aware ZOH dynamics cell $\\mathcal{F}_\\Theta$ ($\\Delta t = 1$ min)",
            fontsize=8.5, fontweight="bold", color=C_TEXT, ha="left", va="top")

    # Outer LSTM/GRU-style Rounded Cell Container (x=2.5..106.5, y=24.0..101.5)
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (2.5, 24.0), 104.0, 77.5,
            boxstyle="round,pad=0.0,rounding_size=3.0",
            facecolor="#F8FCFB", edgecolor=C_TEAL, linewidth=1.35, zorder=1,
        )
    )

    # Compact ZOH equation banner cleanly centered at very top inside cell
    ax.text(
        54.5, 98.2,
        "$z_p(t+\\Delta t) = r_p(t)\\,z_p(t) + (1 - r_p(t))\\,v_p(t)$",
        fontsize=7.3, fontweight="bold", color=C_TEAL, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec=C_TEAL_HI, lw=0.8), zorder=6,
    )

    # --- TOP STATE HIGHWAY (y = 90.0) ---
    y_rail = 90.0
    op_mul_r = draw_op_circle(ax, 44.5, y_rail, 2.8, "×", fc="#FFFFFF", ec=C_TEAL, tc=C_TEAL, fontsize=9.0, lw=1.3)
    op_add_z = draw_op_circle(ax, 82.0, y_rail, 2.8, "+", fc="#FFFFFF", ec=C_TEAL, tc=C_TEAL, fontsize=9.0, lw=1.3)

    draw_arrow(ax, (0.5, y_rail), op_mul_r["left"], color=C_TEAL, lw=2.0, mutation_scale=9.5, zorder=5)
    draw_arrow(ax, op_mul_r["right"], op_add_z["left"], color=C_TEAL, lw=2.0, mutation_scale=9.5, zorder=5)
    draw_arrow(ax, op_add_z["right"], (108.5, y_rail), color=C_TEAL, lw=2.0, mutation_scale=9.5, zorder=5)

    ax.text(4.2, y_rail + 2.6, "$z_p(t)$", fontsize=7.8, fontweight="bold", color=C_TEAL, ha="left", va="bottom", zorder=6)
    ax.text(105.0, y_rail + 2.6, "$z_p(t+\\Delta t)$", fontsize=7.6, fontweight="bold", color=C_TEAL, ha="right", va="bottom", zorder=6)

    # --- SINGLE THERMAL MEMORY r_p = exp(-k_p * dt) & (1 - r_p) ---
    b_exp = draw_box(ax, 30.5, 74.8, 28.0, 7.8, "$r_p = \\exp(-k_p\\Delta t)$", style="teal", fontsize=7.0, bold=True, rounding=1.4, zorder=4)
    op_1mr = draw_op_circle(ax, 66.5, 78.7, 2.8, "$1-$", fc=C_TEAL_BG, ec=C_TEAL, tc=C_TEAL, fontsize=7.0, lw=1.15)
    op_mul_v = draw_op_circle(ax, 82.0, 78.7, 2.8, "×", fc="#FFFFFF", ec=C_TEAL, tc=C_TEAL, fontsize=9.0, lw=1.25)

    draw_arrow(ax, b_exp["top"], op_mul_r["bottom"], color=C_TEAL, lw=1.15, mutation_scale=7.8)
    draw_arrow(ax, b_exp["right"], op_1mr["left"], color=C_TEAL, lw=1.15, mutation_scale=7.8)
    draw_arrow(ax, op_1mr["right"], op_mul_v["left"], color=C_TEAL, lw=1.15, mutation_scale=7.8)
    draw_arrow(ax, op_mul_v["top"], op_add_z["bottom"], color=C_TEAL, lw=1.3, mutation_scale=8.0)

    # --- EQUILIBRIUM STATE v_p(t) = b_p(t) + (Q_p + C_p) / k_p (SINGLE DIVISION!) ---
    op_add_v = draw_op_circle(ax, 82.0, 65.8, 2.7, "+", fc=C_TEAL_BG, ec=C_TEAL, tc=C_TEAL, fontsize=8.8, lw=1.2)
    op_div_k = draw_op_circle(ax, 82.0, 52.8, 2.7, "÷", fc=C_BLUE_BG, ec=C_BLUE, tc=C_BLUE, fontsize=8.8, lw=1.2)
    op_add_qc = draw_op_circle(ax, 71.0, 52.8, 2.7, "+", fc=C_OCHRE_BG, ec=C_OCHRE_DK, tc=C_OCHRE_DK, fontsize=8.8, lw=1.2)

    draw_arrow(ax, op_add_v["top"], op_mul_v["bottom"], color=C_TEAL, lw=1.2, mutation_scale=7.8)
    ax.text(80.2, 72.4, "$v_p(t)$", fontsize=7.4, fontweight="bold", color=C_TEAL, ha="right", va="center")
    draw_arrow(ax, op_div_k["top"], op_add_v["bottom"], color=C_TEAL, lw=1.15, mutation_scale=7.8)
    draw_arrow(ax, op_add_qc["right"], op_div_k["left"], color=C_OCHRE_DK, lw=1.15, mutation_scale=7.8)

    # --- BRANCH 1 (Code-Verified Order): Lagged Heat Generation Q_p(t) ---
    b_u = draw_box(ax, 4.2, 58.6, 15.8, 9.6, "$U_p$ lag\nSoftmax", style="ochre", fontsize=6.9, bold=True, rounding=1.3)
    b_mlp = draw_box(ax, 22.0, 58.6, 16.5, 9.6, "ResMLP\nzero-at-0", style="ochre", fontsize=6.9, rounding=1.3)
    b_sp = draw_box(ax, 40.5, 58.6, 16.5, 9.6, "Shifted-SP\n$Q_p(0)\\!=\\!0$", style="ochre", fontsize=6.9, rounding=1.3)
    op_gate = draw_op_circle(ax, 63.0, 63.4, 2.6, "×", fc=C_OCHRE_BG, ec=C_OCHRE_DK, tc=C_OCHRE_DK, fontsize=8.5, lw=1.15)
    ax.text(63.0, 70.6, "$g_p(s)$", fontsize=7.0, fontweight="bold", color=C_SLATE, ha="center", va="center")
    draw_arrow(ax, (63.0, 69.0), op_gate["top"], color=C_SLATE, lw=0.95, mutation_scale=6.8)

    draw_arrow(ax, b_u["right"], b_mlp["left"], color=C_OCHRE, lw=1.05, mutation_scale=7.2)
    draw_arrow(ax, b_mlp["right"], b_sp["left"], color=C_OCHRE, lw=1.05, mutation_scale=7.2)
    draw_arrow(ax, b_sp["right"], op_gate["left"], color=C_OCHRE, lw=1.05, mutation_scale=7.2)
    draw_ortho_arrow(ax, [op_gate["right"], (71.0, op_gate["cy"]), op_add_qc["top"]], color=C_OCHRE_DK, lw=1.15, mutation_scale=7.5)
    ax.text(72.4, 60.4, "$Q_p$", fontsize=7.2, fontweight="bold", color=C_OCHRE_DK, ha="left", va="center")

    # --- BRANCH 2: Cooling Anchor b_p(t) & Single Positive Rate k_p(t) ---
    b_bp = draw_box(ax, 88.2, 60.0, 16.6, 11.6, "$b_p(t)$\n$T_{\\mathrm{in}}, T_{\\mathrm{ext}}$\n($\\beta>0$)", style="blue", fontsize=6.9, bold=True, rounding=1.3)
    draw_arrow(ax, b_bp["left"], op_add_v["right"], color=C_BLUE, lw=1.15, mutation_scale=7.8)

    b_kp = draw_box(
        ax, 4.2, 43.8, 52.8, 10.8,
        "Cooling rate $k_p(t) > 0$\n$k_{\\mathrm{base}}\\exp(0.7\\tanh(\\mathrm{MLP}(c_p, s)))$",
        style="blue", fontsize=6.9, bold=True, rounding=1.3, linespacing=1.18,
    )
    # Single k_p splits cleanly:
    # (1) Up along left-side clean corridor x=21.0 (between b_u & b_mlp!) to b_exp left edge
    draw_ortho_arrow(ax, [(21.0, b_kp["y1"]), (21.0, 78.7), b_exp["left"]], color=C_BLUE, lw=1.1, mutation_scale=7.5, zorder=4)
    # (2) Right along y=45.6 cleanly under op_add_qc to single [÷] operator
    draw_ortho_arrow(ax, [(b_kp["x1"], 45.8), (82.0, 45.8), op_div_k["bottom"]], color=C_BLUE, lw=1.15, mutation_scale=7.8, zorder=4)
    ax.text(92.5, 45.8, "$k_p$ (single)", fontsize=6.9, fontweight="bold", color=C_BLUE, ha="center", va="center")

    # --- BRANCH 3: Sign-Consistent Causal-Increment Coupling C_p(t) ---
    b_dz = draw_box(
        ax, 4.2, 26.8, 37.8, 12.2,
        "Causal increments ($d\\in\\mathcal{D}$)\n$(\\Delta_d z_q - \\Delta_d z_p)/S_T$,  $\\Delta_d \\tilde{x}_j$",
        style="slate", fontsize=6.8, rounding=1.3,
    )
    b_pi = draw_box(ax, 43.8, 26.8, 13.4, 12.2, "Softmax\n$\\pi_{*,d}$", style="slate", fontsize=6.9, rounding=1.3)
    b_apar = draw_box(
        ax, 59.5, 26.8, 23.0, 12.2,
        "Weighted sum\n$a_{qp},\\; a_{jp}$\n(forward only)",
        style="teal", fontsize=6.9, bold=True, rounding=1.3,
    )
    draw_arrow(ax, b_dz["right"], b_pi["left"], color=C_SLATE, lw=1.05, mutation_scale=7.2)
    draw_arrow(ax, b_pi["right"], b_apar["left"], color=C_SLATE, lw=1.05, mutation_scale=7.2)
    draw_arrow(ax, (71.0, b_apar["y1"]), op_add_qc["bottom"], color=C_TEAL, lw=1.15, mutation_scale=7.8)
    ax.text(72.4, 41.6, "$C_p$", fontsize=7.2, fontweight="bold", color=C_TEAL, ha="left", va="center")

    # --- EXTERNAL TRAINING-TIME REGULARIZATION (STRICTLY OUTSIDE FORWARD CELL!) ---
    b_wloss = draw_box(
        ax, 18.0, 9.6, 86.0, 9.8,
        "Training Loss: KG-weighted $L_1$  $(\\lambda/P)\\sum w_{jp}|a_{jp}|$\n(constrains $a_{qp}, a_{jp}$ in training; $\\mathbf{W}$ never enters forward)",
        style="ochre_dash", fontsize=6.9, bold=True, rounding=1.4,
    )
    draw_arrow(ax, (71.0, b_wloss["y1"]), (71.0, b_apar["y0"]), color=C_OCHRE_DK, lw=1.3, ls="--", mutation_scale=8.2, zorder=6)

    # --- OPERATOR & LINE-STYLE LEGEND (y = 3.6 mm, exact mm spacing) ---
    yl = 3.6
    draw_op_circle(ax, 5.2, yl, 1.85, "×", fc="#FFFFFF", ec=C_TEAL, tc=C_TEAL, fontsize=7.4, lw=1.0)
    ax.text(8.0, yl, "Mul.", fontsize=6.9, color=C_TEXT, ha="left", va="center")
    draw_op_circle(ax, 19.5, yl, 1.85, "+", fc="#FFFFFF", ec=C_TEAL, tc=C_TEAL, fontsize=7.4, lw=1.0)
    ax.text(22.3, yl, "Add", fontsize=6.9, color=C_TEXT, ha="left", va="center")
    draw_op_circle(ax, 33.8, yl, 1.85, "÷", fc=C_BLUE_BG, ec=C_BLUE, tc=C_BLUE, fontsize=7.4, lw=1.0)
    ax.text(36.6, yl, "Div.", fontsize=6.9, color=C_TEXT, ha="left", va="center")
    draw_op_circle(ax, 48.0, yl, 1.85, "$1-$", fc=C_TEAL_BG, ec=C_TEAL, tc=C_TEAL, fontsize=6.2, lw=1.0)
    ax.text(50.8, yl, "Compl.", fontsize=6.9, color=C_TEXT, ha="left", va="center")
    draw_arrow(ax, (65.0, yl), (71.2, yl), color=C_TEAL, lw=1.3, ls="-", mutation_scale=6.8)
    ax.text(72.4, yl, "Forward", fontsize=6.9, color=C_TEXT, ha="left", va="center")
    draw_arrow(ax, (87.5, yl), (93.7, yl), color=C_OCHRE_DK, lw=1.3, ls="--", mutation_scale=6.8)
    ax.text(94.9, yl, "Train reg.", fontsize=6.9, color=C_OCHRE_DK, ha="left", va="center")

    # =========================================================================
    # (b) Shared-Parameter Rollout: Training vs. Inference (x = 110..189 mm)
    # =========================================================================
    ax.text(110.5, 108.8, "(b)", fontsize=9.5, fontweight="bold", color=C_TEXT, ha="left", va="top")
    ax.text(117.2, 108.6, "Shared-parameter rollout: Training vs. Inference",
            fontsize=8.3, fontweight="bold", color=C_TEXT, ha="left", va="top")

    # Shared parameter count badge cleanly within x = 111..188.5
    ax.text(
        149.8, 101.8,
        "Shared $\\mathcal{F}_\\Theta$: 2,072  |  Causal $\\mathcal{E}_\\psi$: 3,460  (Total: 5,532)",
        fontsize=6.9, fontweight="bold", color=C_TEAL, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc=C_TEAL_BG, ec=C_TEAL, lw=0.8), zorder=4,
    )

    # --- TOP BAND: TRAINING PATHS (y = 54.0..97.6) ---
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (110.8, 54.0), 78.2, 43.6,
            boxstyle="round,pad=0.0,rounding_size=2.0",
            facecolor="#FFFDF5", edgecolor=C_OCHRE_DK, linewidth=1.05, linestyle="--", zorder=1,
        )
    )
    ax.text(112.6, 96.2, "Training (2023 Train; $H_{\\mathrm{train}} = \\{1,5,10,15,20,30\\}$)",
            fontsize=7.1, fontweight="bold", color=C_OCHRE_DK, ha="left", va="top", zorder=3)

    t_p = draw_box(ax, 112.4, 80.2, 29.8, 11.4, "Pure: $\\mathcal{H}(t_0)\\!\\to\\!\\mathcal{E}_\\psi$\n$(\\hat{u},\\hat{s},\\hat{w},\\hat{c})$; $x$ frozen", style="slate", fontsize=6.8, rounding=1.3)
    t_c = draw_box(ax, 112.4, 66.2, 29.8, 11.4, "Cond.: 2023 $(u,s,c,w)$\n(bypass $\\mathcal{E}_\\psi$); $x$ frozen", style="blue", fontsize=6.8, rounding=1.3)

    t_f = draw_box(ax, 146.4, 71.2, 14.4, 15.6, "Shared\n$\\mathcal{F}_\\Theta$\n30-step", style="teal_bold", fontsize=7.0, bold=True, rounding=1.4)
    t_l = draw_box(ax, 164.6, 71.2, 22.8, 15.6, "Norm. SmoothL1\n$\\mathcal{L}_{\\mathrm{pure}}+0.7\\mathcal{L}_{\\mathrm{cond}}$\n$+0.25\\mathcal{L}_{\\mathrm{exog}}$", style="slate", fontsize=6.8, bold=True, rounding=1.4)

    draw_ortho_arrow(ax, [t_p["right"], (144.2, t_p["cy"]), (144.2, t_f["cy"] + 3.0), (t_f["x0"], t_f["cy"] + 3.0)], color=C_SLATE, lw=1.05, mutation_scale=7.2)
    draw_ortho_arrow(ax, [t_c["right"], (144.2, t_c["cy"]), (144.2, t_f["cy"] - 3.0), (t_f["x0"], t_f["cy"] - 3.0)], color=C_BLUE, lw=1.05, mutation_scale=7.2)
    draw_arrow(ax, t_f["right"], t_l["left"], color=C_TEAL, lw=1.15, mutation_scale=7.5)

    t_w = draw_box(ax, 112.4, 55.6, 40.6, 8.2, "$\\mathbf{W} \\to$ Weighted $L_1$ ($\\lambda\\!=\\!0.025$)", style="ochre_dash", fontsize=6.8, bold=True, rounding=1.2)
    t_opt = draw_box(ax, 156.8, 55.6, 30.6, 8.2, "AdamW $\\Theta,\\psi$ (Val: $\\mathcal{L}_{\\mathrm{pure}}$)", style="slate_dark", fontsize=6.8, bold=True, rounding=1.2)
    draw_arrow(ax, t_w["right"], t_opt["left"], color=C_OCHRE_DK, lw=1.15, ls="--", mutation_scale=7.2)
    draw_arrow(ax, (t_l["cx"], t_l["y0"]), (t_l["cx"], t_opt["y1"]), color=C_OCHRE_DK, lw=1.15, ls="--", mutation_scale=7.2)
    draw_arrow(ax, (t_opt["x0"] + 3.0, t_opt["y1"]), (t_f["cx"] + 2.0, t_f["y0"]), color=C_OCHRE_DK, lw=1.1, ls="--", mutation_scale=7.2)

    # --- BOTTOM BAND: INFERENCE PATHS (y = 2.4..50.6) ---
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (110.8, 2.4), 78.2, 48.2,
            boxstyle="round,pad=0.0,rounding_size=2.0",
            facecolor="#F8FCFB", edgecolor=C_TEAL, linewidth=1.15, zorder=1,
        )
    )
    ax.text(112.6, 49.1, "Inference (zero retraining; shared frozen $\\Theta$)",
            fontsize=7.1, fontweight="bold", color=C_TEAL, ha="left", va="top", zorder=3)

    i_pure = draw_box(
        ax, 112.4, 32.8, 36.4, 12.6,
        "Pure forecasting\n$\\mathcal{H}(t_0) \\to \\mathcal{E}_\\psi(\\hat{u},\\hat{s},\\hat{w},\\hat{c})$\nAux. $x$ frozen at $t_0$",
        style="slate", fontsize=6.8, rounding=1.3,
    )
    i_cond = draw_box(
        ax, 150.8, 32.8, 36.6, 12.6,
        "Conditional simulation\nPrescribed operational\ninputs $(u,s,c,w)$; $x$ frozen",
        style="blue_bold", fontsize=6.8, rounding=1.3,
    )

    cy_u, ch_u, cw_u = 13.8, 11.4, 19.0
    u1 = draw_box(ax, 112.8, cy_u, cw_u, ch_u, "$\\mathcal{F}_\\Theta$\nStep $m=1$", style="teal_bold", fontsize=7.0, bold=True, rounding=1.3)
    u2 = draw_box(ax, 138.2, cy_u, cw_u, ch_u, "$\\mathcal{F}_\\Theta$\nStep $m=2$", style="teal_bold", fontsize=7.0, bold=True, rounding=1.3)
    u3 = draw_box(ax, 168.0, cy_u, cw_u, ch_u, "$\\mathcal{F}_\\Theta$\nStep $m=30$", style="teal_bold", fontsize=7.0, bold=True, rounding=1.3)

    y_bus = 29.0
    ax.plot([i_pure["cx"], i_pure["cx"]], [i_pure["y0"], y_bus], color=C_SLATE, lw=1.05, zorder=4)
    ax.plot([i_cond["cx"], i_cond["cx"]], [i_cond["y0"], y_bus], color=C_BLUE, lw=1.05, zorder=4)
    ax.plot([u1["cx"], u3["cx"]], [y_bus, y_bus], color=C_SLATE, lw=1.05, zorder=4)
    for cell in (u1, u2, u3):
        draw_arrow(ax, (cell["cx"], y_bus), cell["top"], color=C_SLATE, lw=1.0, mutation_scale=7.2)

    draw_arrow(ax, u1["right"], u2["left"], color=C_TEAL, lw=1.4, mutation_scale=8.0)
    ax.text(135.0, cy_u + ch_u * 0.68, "$\\hat{z}_1$", fontsize=7.1, fontweight="bold", color=C_TEAL, ha="center")
    draw_arrow(ax, u2["right"], (160.8, u2["cy"]), color=C_TEAL, lw=1.3, mutation_scale=7.5)
    ax.text(162.7, u2["cy"], "···", fontsize=10.0, fontweight="bold", color=C_TEAL, ha="center", va="center")
    draw_arrow(ax, (164.6, u3["cy"]), u3["left"], color=C_TEAL, lw=1.3, mutation_scale=7.5)

    ax.text(
        149.8, 7.2,
        "Outputs $\\{\\hat{z}_p(t_0+m)\\}_{m=1}^{30}$  (eval. $H \\in \\{5, 15, 30\\}$ min)",
        fontsize=6.9, fontweight="bold", color=C_TEXT, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.20", fc="#FFFFFF", ec=C_BORDER, lw=0.8), zorder=4,
    )

    paths = save_figure(fig, "Fig04_zoh_cell_and_dual_mode_rollout", out_dir=SEC1_3_OUT_DIR)
    return {"fig": "Fig. 4", "outputs": {k: str(v) for k, v in paths.items()}}


# =============================================================================
# CLI Entrypoint
# =============================================================================
BUILDERS = {
    "1": build_fig1,
    "2": build_fig2,
    "3": build_fig3,
    "4": build_fig4,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate AEI Section 1 & 3 publication figures (Fig. 1 - Fig. 4).")
    parser.add_argument(
        "--figs",
        nargs="+",
        default=["all"],
        help="Figure numbers to generate: 'all' or subset of 1 2 3 4.",
    )
    args = parser.parse_args()

    apply_aei_style()
    selected = list(BUILDERS.keys()) if "all" in args.figs else [f for f in args.figs if f in BUILDERS]
    if not selected:
        raise ValueError(f"No valid figures selected from {args.figs}. Choose from {list(BUILDERS.keys())} or 'all'.")

    print(f"Output directory: {SEC1_3_OUT_DIR}")
    for fid in selected:
        res = BUILDERS[fid]()
        print(f"  [OK] {res['fig']} -> {res['outputs']['png']}")


if __name__ == "__main__":
    main()
