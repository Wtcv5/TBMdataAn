"""Unified Elsevier / Advanced Engineering Informatics (AEI) publication style.

Provides:
- Global matplotlib rcParams (Arial / DejaVu Sans, PDF fonttype 42, SVG none, 600 DPI PNG)
- Consistent colorblind-safe academic palette across Fig. 5 - Fig. 12
- Canonical English model, component, and sensor channel mappings (zero code-level names)
- Standardized axis styling, panel labeling, and multi-format figure export helpers
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Workspace paths (portable relative to repo root)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = REPO_ROOT
DATA_ROOT = REPO_ROOT
KRTD_EXP_DIR = REPO_ROOT / "krtd_exp"
KRTD_RESULTS_DIR = KRTD_EXP_DIR / "results"
KRTD_V3_DIR = KRTD_RESULTS_DIR / "v3"
PILOT_RESULTS_DIR = REPO_ROOT / "pilot_krtd" / "results"
OUT_DIR = REPO_ROOT / "paper" / "figures_sec4"

# ---------------------------------------------------------------------------
# Physical dimensions (Elsevier double-column full width = 190 mm)
# ---------------------------------------------------------------------------
MM_PER_INCH = 25.4
DOUBLE_COL_MM = 190.0


def mm_to_in(mm: float) -> float:
    return mm / MM_PER_INCH


def fig_size_mm(width_mm: float = DOUBLE_COL_MM, height_mm: float = 88.0) -> tuple[float, float]:
    return (mm_to_in(width_mm), mm_to_in(height_mm))


# ---------------------------------------------------------------------------
# Unified Academic Color Palette (colorblind-friendly, low-saturation)
# ---------------------------------------------------------------------------
COLORS = {
    # Primary series
    "GT": "#1E293B",                # Charcoal (Ground Truth)
    "KRTD-Net": "#0F766E",          # Deep Teal (Proposed Pure)
    "KRTD-Net-Cond": "#0284C7",     # Bright Cerulean (Conditional / Scenario)
    "HGB": "#C28538",               # Warm Ochre
    "GRU": "#7FA1B8",               # Steel Blue
    "Persistence": "#64748B",       # Slate Gray
    # Ablation variants
    "M0": "#94A3B8",                # Light Slate
    "M1": "#64748B",                # Medium Slate
    "M2": "#475569",                # Dark Slate
    "M3": "#D97706",                # Amber
    "M5": "#B45309",                # Deep Ochre
    # Splits / Years
    "Train": "#33658A",             # Steel Navy (2023 Train)
    "Val": "#86BBD8",               # Soft Sky Blue (2023 Val)
    "Test": "#0F766E",              # Deep Teal (2024 Blind Test)
    "Y2023": "#3B6998",             # 2023 Blue
    "Y2024": "#C28538",             # 2024 Warm Ochre
    # Operating regimes
    "Excavation": "#FEF3C7",        # Pale Warm Amber
    "Shutdown": "#F1F5F9",          # Pale Cool Gray
    "ExcavBar": "#D97706",          # Excavation accent
    "ShutBar": "#94A3B8",           # Shutdown accent
    # Pilot comparisons
    "Ridge": "#B94A48",             # Muted Brick Red
    "Lasso": "#0F766E",             # Deep Teal
    # Neutral structural colors
    "Grid": "#CBD5E1",
    "Spine": "#334155",
    "Text": "#0F172A",
    "Subtext": "#475569",
    "Highlight": "#CCFBF1",         # Light Teal band
}

# ---------------------------------------------------------------------------
# Canonical Label Mappings (zero raw code names or Chinese strings in plots)
# ---------------------------------------------------------------------------
MODEL_LABELS = {
    "B0_Persistence": "Persistence",
    "B1_HGB": "HGB",
    "B2_GRU": "GRU",
    "M0_v2_BaseLumped": "M0",
    "M1_v2_LaggedThermal": "M1",
    "M2_v2_RegimeDecay": "M2",
    "M3_v2_NoKG_Coupling": "M3",
    "M4_v2_KRTD_Net": "KRTD-Net",
    "M5_v2_Mismatched_KG": "M5",
    "M0_v2_BaseLumped_Oracle": "M0 (Cond.)",
    "M2_v2_RegimeDecay_Oracle": "M2 (Cond.)",
    "M4_v2_KRTD_Net_Oracle": "KRTD-Net (Cond.)",
}

COMP_ORDER = ["m1_motor", "m3_reducer", "gear_oil_tank", "hydraulic_oil_tank"]

COMP_LABELS = {
    "m1_motor": "M1 Motor",
    "m3_reducer": "M3 Reducer",
    "gear_oil_tank": "Gear Tank",
    "hydraulic_oil_tank": "Hydr. Tank",
}

COMP_COLORS = {
    "m1_motor": "#0F766E",
    "m3_reducer": "#3B6998",
    "gear_oil_tank": "#C28538",
    "hydraulic_oil_tank": "#64748B",
}

CHANNEL_EN = {
    # Targets
    "M1电机温度": "M1 Motor Temp.",
    "M3减速机温度": "M3 Reducer Temp.",
    "齿轮油箱温度": "Gear Tank Temp.",
    "液压油箱温度": "Hydr. Tank Temp.",
    # Cooling water
    "内循环进水温度": "Inner Water Inlet",
    "外水进水温度": "Outer Water Inlet",
    "内循环出水温度": "Inner Water Outlet",
    "内循环流量": "Inner Water Flow",
    "内循环压力": "Inner Water Press.",
    "外水进水流量": "Outer Water Flow",
    # Local loads
    "M1电机电流": "M1 Motor Curr.",
    "M1电机扭矩": "M1 Motor Torque",
    "刀盘扭矩": "Cutterhead Torque",
    "刀盘实际转速": "Cutterhead RPM",
    "M3电机扭矩": "M3 Motor Torque",
    "M3电机电流": "M3 Motor Curr.",
    "推力": "Thrust Force",
    "推进速度": "Advance Rate",
    "推进泵压力": "Thrust Pump Press.",
    "辅助系统压力": "Aux. System Press.",
    "撑靴泵压力": "Gripper Pump Press.",
    "钢拱架泵压力": "Arch Pump Press.",
    # Cross-system retained sensors
    "M11电机温度": "M11 Motor Temp.",
    "M4减速机温度": "M4 Reducer Temp.",
    "M2减速机温度": "M2 Reducer Temp.",
    "M12减速机温度": "M12 Reducer Temp.",
    "齿轮1#油泵压力": "Gear Pump #1 Press.",
    "回油流量": "Return Oil Flow",
    "冷水箱温度": "Cold Water Tank",
    "热水箱温度": "Hot Water Tank",
    "机械手泵油箱温度": "Erector Pump Tank",
    "1#变频柜内部水温度": "VFD #1 Water Temp.",
}


def tr_channel(name: str) -> str:
    return CHANNEL_EN.get(name, name)


# ---------------------------------------------------------------------------
# Global rcParams Setup
# ---------------------------------------------------------------------------
def apply_aei_style() -> None:
    """Apply Elsevier / AEI publication typography and vector export defaults."""
    plt.rcParams.update(
        {
            # Font family
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "axes.unicode_minus": False,
            # Font sizes (at final print dimensions)
            "font.size": 8.0,
            "axes.titlesize": 9.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "axes.labelweight": "normal",
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "legend.fontsize": 7.5,
            "legend.title_fontsize": 7.5,
            # Lines & borders
            "axes.linewidth": 0.8,
            "axes.edgecolor": COLORS["Spine"],
            "axes.labelcolor": COLORS["Text"],
            "xtick.color": COLORS["Text"],
            "ytick.color": COLORS["Text"],
            "text.color": COLORS["Text"],
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "lines.linewidth": 1.4,
            "patch.linewidth": 0.7,
            # Grid
            "grid.color": COLORS["Grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.5,
            "grid.alpha": 0.6,
            # Legend
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
            "legend.framealpha": 0.92,
            "legend.borderpad": 0.35,
            "legend.handlelength": 1.6,
            "legend.handletextpad": 0.45,
            "legend.columnspacing": 0.9,
            # Vector export (editable text in PDF/SVG)
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": 600,
            "figure.dpi": 150,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def style_axis(ax: mpl.axes.Axes, grid_axis: str = "y", hide_top_right: bool = True) -> None:
    """Apply clean Elsevier axis spines and subtle grid."""
    if hide_top_right:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    for sp in ax.spines.values():
        sp.set_linewidth(0.8)
        sp.set_color(COLORS["Spine"])
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.5, color=COLORS["Grid"], alpha=0.6)
        ax.set_axisbelow(True)
    else:
        ax.grid(False)


def set_panel_title(ax: mpl.axes.Axes, label: str, title: str, pad: float = 5.5) -> None:
    """Consistent bold left-aligned '(a) Title' header across all panels."""
    ax.set_title(f"{label} {title}", loc="left", fontsize=9.0, fontweight="bold", pad=pad, color=COLORS["Text"])


def add_panel_tag(ax: mpl.axes.Axes, label: str, x: float = -0.14, y: float = 1.06) -> None:
    """Place a standalone bold panel tag '(a)' when a sub-grid shares a header."""
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=9.5,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=COLORS["Text"],
    )


def save_figure(fig: mpl.figure.Figure, stem: str, out_dir: Path = OUT_DIR) -> dict[str, Path]:
    """Export figure to PDF (fonttype 42), SVG (none), and 600 DPI PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for ext in ("pdf", "svg", "png"):
        p = out_dir / f"{stem}.{ext}"
        kwargs = {"bbox_inches": "tight", "pad_inches": 0.04}
        if ext == "png":
            kwargs["dpi"] = 600
        fig.savefig(p, **kwargs)
        paths[ext] = p
    plt.close(fig)
    return paths
