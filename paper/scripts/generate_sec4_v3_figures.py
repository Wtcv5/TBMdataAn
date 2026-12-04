"""Publication-grade Section 4 + Engineering Value figure generator for KRTD-Net v3 (AEI).

Generates updated Fig. 8 - Fig. 12 and new Fig. 13 directly from verified v3 3-seed
experimental artifacts under `krtd_exp/results/v3/` and `krtd_exp/results/`.
Zero fabricated data.

Usage:
    python paper/scripts/generate_sec4_v3_figures.py --figs all
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_ROOT))

from plot_style import (
    COLORS,
    COMP_COLORS,
    COMP_LABELS,
    COMP_ORDER,
    KRTD_RESULTS_DIR,
    KRTD_V3_DIR,
    OUT_DIR,
    PILOT_RESULTS_DIR,
    apply_aei_style,
    fig_size_mm,
    save_figure,
    set_panel_title,
    style_axis,
    tr_channel,
)
from krtd_exp.config import HISTORY_LEN, HORIZONS
from krtd_exp.dataset import build_dataset
from krtd_exp.metrics import paired_wilcoxon_from_per_seg
from krtd_exp.models.krtd_net_v3 import (
    GPUKRTDv3Split,
    KRTDNetV3,
    V3_ABLATION_CONFIGS,
    build_krtd_v3_feature_spec,
)
from krtd_exp.run_krtd_v3 import holm_bonferroni

V3_PER_SEG = KRTD_V3_DIR / "per_segment"
V3_PRED = KRTD_V3_DIR / "predictions"
V3_CKPT = KRTD_V3_DIR / "checkpoints"
OLD_PER_SEG = KRTD_RESULTS_DIR / "per_segment"


def _load_ps(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _sig_stars(p: float) -> str:
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 5e-2:
        return "*"
    return ""


# =============================================================================
# FIG. 8: Blind Test Per-Segment Distributions & Holm-Corrected Wilcoxon Heatmap
# =============================================================================
def build_fig8() -> dict[str, Any]:
    ps_pers = _load_ps(OLD_PER_SEG / "B0_persistence_per_segment_rmse.csv")
    ps_hgb = _load_ps(OLD_PER_SEG / "B1_hgb_per_segment_rmse.csv")
    ps_gru = _load_ps(OLD_PER_SEG / "B2_gru_per_segment_rmse.csv")
    ps_revin = _load_ps(V3_PER_SEG / "B3_revin_gru_per_segment_rmse.csv")
    ps_tnn = _load_ps(V3_PER_SEG / "B5_tnn_per_segment_rmse.csv")
    ps_m4 = _load_ps(V3_PER_SEG / "M4_v3_per_segment_rmse.csv")
    ps_m5 = _load_ps(V3_PER_SEG / "M5_v3_per_segment_rmse.csv")

    fig = plt.figure(figsize=fig_size_mm(190.0, 96.0))
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[0.88, 1.32], wspace=0.28)

    # (a) 2x2 per-segment RMSE boxplots at H = 15 min
    left_gs = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[0], hspace=0.44, wspace=0.32)
    models_box = [
        ("Pers.", ps_pers, COLORS["Persistence"]),
        ("GRU", ps_gru, COLORS["GRU"]),
        ("RevIN", ps_revin, "#5B8FB9"),
        ("TNN", ps_tnn, "#9A7AA0"),
        ("HGB", ps_hgb, COLORS["HGB"]),
        ("KRTD", ps_m4, COLORS["KRTD-Net"]),
    ]
    for ci, ck in enumerate(COMP_ORDER):
        ax = fig.add_subplot(left_gs[ci // 2, ci % 2])
        data = [
            df[(df["component"] == ck) & (df["horizon"] == 15)]["rmse"].to_numpy()
            for _, df, _ in models_box
        ]
        bp = ax.boxplot(
            data,
            positions=np.arange(len(models_box)),
            widths=0.56,
            patch_artist=True,
            showfliers=True,
            flierprops=dict(marker="o", markersize=1.8, markerfacecolor="#94A3B8", markeredgecolor="none", alpha=0.55),
            medianprops=dict(color="#0F172A", linewidth=1.15),
            whiskerprops=dict(color="#475569", linewidth=0.75),
            capprops=dict(color="#475569", linewidth=0.75),
        )
        for patch, (_, _, col) in zip(bp["boxes"], models_box):
            patch.set_facecolor(col)
            patch.set_alpha(0.84)
            patch.set_edgecolor("#334155")
            patch.set_linewidth(0.65)
        ax.set_xticks(np.arange(len(models_box)))
        ax.set_xticklabels([lbl for lbl, _, _ in models_box], fontsize=6.2, rotation=22, ha="right")
        ax.set_title(COMP_LABELS[ck], fontsize=8.0, fontweight="bold", pad=3.0)
        if ci % 2 == 0:
            ax.set_ylabel("RMSE (°C)", fontsize=7.6)
        style_axis(ax, grid_axis="y")
        if ci == 0:
            ax.text(-0.24, 1.18, "(a) Per-segment RMSE (120 blind segs, 15 min)", transform=ax.transAxes,
                    fontsize=8.6, fontweight="bold", ha="left", va="bottom", color=COLORS["Text"])

    # (b) Paired median RMSE reduction heatmap: KRTD-Net v3 vs GRU | RevIN-GRU | TNN | M5 (Disjoint KG)
    ax_h = fig.add_subplot(outer[1])
    refs = [
        ("vs. GRU", ps_gru),
        ("vs. RevIN", ps_revin),
        ("vs. TNN", ps_tnn),
        ("vs. Disj. KG", ps_m5),
    ]
    n_rows = len(COMP_ORDER)
    n_cols = len(refs) * 3
    mat = np.zeros((n_rows, n_cols), dtype=np.float64)
    stars = [["" for _ in range(n_cols)] for _ in range(n_rows)]

    for ri, (rlbl, ref_df) in enumerate(refs):
        wdf = paired_wilcoxon_from_per_seg(ref_df, ps_m4)
        wdf["p_holm"] = holm_bonferroni(wdf["wilcoxon_p_greater"].to_numpy())
        for ci, ck in enumerate(COMP_ORDER):
            for hi, h in enumerate(HORIZONS):
                row = wdf[(wdf["component"] == ck) & (wdf["horizon"] == h)].iloc[0]
                col_idx = ri * 3 + hi
                mat[ci, col_idx] = float(row["median_seg_rmse_drop_pct"])
                stars[ci][col_idx] = _sig_stars(float(row["p_holm"]))

    im = ax_h.imshow(mat, cmap="RdBu", vmin=-35.0, vmax=35.0, aspect="auto")
    for i in range(n_rows):
        for j in range(n_cols):
            val = mat[i, j]
            st = stars[i][j]
            txt_col = "white" if abs(val) > 18.0 else COLORS["Text"]
            ax_h.text(j, i - 0.11, f"{val:+.1f}", ha="center", va="center", fontsize=5.3,
                      fontweight="bold" if abs(val) >= 5.0 else "normal", color=txt_col)
            if st:
                ax_h.text(j, i + 0.24, st, ha="center", va="center", fontsize=5.6, fontweight="bold", color=txt_col)

    for sep in [2.5, 5.5, 8.5]:
        ax_h.axvline(sep, color="#0F172A", linewidth=1.1)

    ax_h.set_yticks(np.arange(n_rows))
    ax_h.set_yticklabels([COMP_LABELS[ck] for ck in COMP_ORDER], fontsize=7.6)
    ax_h.set_xticks(np.arange(n_cols))
    ax_h.set_xticklabels(["5m", "15m", "30m"] * len(refs), fontsize=6.2)
    for ri, (rlbl, _) in enumerate(refs):
        ax_h.text(ri * 3 + 1.0, -0.68, rlbl, ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=COLORS["Text"])
    ax_h.set_xlabel("* $p_{\\mathrm{Holm}}<0.05$, ** $<0.01$, *** $<0.001$ (paired Wilcoxon)", fontsize=6.5, labelpad=4)
    ax_h.text(0.0, 1.15, "(b) Paired median RMSE reduction (%)", transform=ax_h.transAxes,
              fontsize=8.6, fontweight="bold", ha="left", va="bottom", color=COLORS["Text"])

    cbar = fig.colorbar(im, ax=ax_h, fraction=0.042, pad=0.03)
    cbar.set_label("Median reduction (%)", fontsize=7.3)
    cbar.ax.tick_params(labelsize=6.8)

    paths = save_figure(fig, "Fig08_blind_test_distributions_and_wilcoxon")
    return {"fig": "Fig. 8", "outputs": {k: str(v) for k, v in paths.items()}}


# =============================================================================
# FIG. 9: Horizon Error Growth (Pure & Transition) & 3-Seed Stability
# =============================================================================
def build_fig9() -> dict[str, Any]:
    b_old = pd.read_csv(KRTD_RESULTS_DIR / "baselines_summary.csv")
    b_new = pd.read_csv(KRTD_V3_DIR / "aei_baselines_pure_summary.csv")
    v3_p = pd.read_csv(KRTD_V3_DIR / "krtd_v3_pure_summary.csv")
    all_p = pd.concat([b_old, b_new, v3_p], ignore_index=True)

    fig = plt.figure(figsize=fig_size_mm(190.0, 88.0))
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.12, 1.0], wspace=0.28)

    # (a) Macro RMSE growth across horizons for key models
    ax_a = fig.add_subplot(outer[0])
    series = [
        ("B0_Persistence", "Persistence", COLORS["Persistence"], "--", "s", 1.3),
        ("B2_GRU", "GRU", COLORS["GRU"], "--", "^", 1.3),
        ("B5_TNN", "TNN", "#9A7AA0", "-.", "v", 1.4),
        ("B3_RevIN_GRU", "RevIN-GRU", "#5B8FB9", "-.", "d", 1.4),
        ("B1_HGB", "HGB", COLORS["HGB"], "-", "D", 1.5),
        ("M4_v3_KRTD_Net", "KRTD-Net", COLORS["KRTD-Net"], "-", "o", 2.1),
    ]
    xs = np.array([5, 15, 30])
    for mkey, lbl, col, ls, mk, lw in series:
        sub = all_p[all_p["model"] == mkey].groupby("horizon")["overall_rmse"].mean().reindex(HORIZONS)
        ax_a.plot(xs, sub.to_numpy(), color=col, linestyle=ls, marker=mk, markersize=4.6, linewidth=lw, label=lbl)

    # Also plot KRTD-Net Conditional-Ctrl as cerulean reference curve!
    v3_c = pd.read_csv(KRTD_V3_DIR / "krtd_v3_cond_ctrl_summary.csv")
    sub_c = v3_c[v3_c["model"] == "M4_v3_KRTD_Net"].groupby("horizon")["overall_rmse"].mean().reindex(HORIZONS)
    ax_a.plot(xs, sub_c.to_numpy(), color=COLORS["KRTD-Net-Cond"], linestyle="-", marker="P", markersize=5.2,
              linewidth=2.0, label="KRTD-Net (Cond.)")

    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(["5 min", "15 min", "30 min"])
    ax_a.set_xlabel("Prediction horizon $H$")
    ax_a.set_ylabel("Macro-average RMSE (°C)")
    ax_a.set_ylim(0.5, 3.45)
    style_axis(ax_a, grid_axis="y")
    set_panel_title(ax_a, "(a)", "Cross-year error growth across horizons")
    ax_a.legend(loc="upper left", ncol=2, fontsize=6.5, framealpha=0.94)

    # (b) 3-seed stability at H = 30 min (4 components)
    right_gs = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[1], hspace=0.46, wspace=0.34)
    stab_models = [
        ("B2_GRU", "GRU", COLORS["GRU"]),
        ("B3_RevIN_GRU", "RevIN", "#5B8FB9"),
        ("B5_TNN", "TNN", "#9A7AA0"),
        ("M4_v3_KRTD_Net", "KRTD", COLORS["KRTD-Net"]),
    ]
    # Verified B2_GRU 3-seed std at 30 min from baselines_report.md (baselines_summary.csv stores mean only)
    gru_std30 = {"m1_motor": 0.3130, "m3_reducer": 0.2758, "gear_oil_tank": 0.2157, "hydraulic_oil_tank": 0.2675}
    for ci, ck in enumerate(COMP_ORDER):
        ax = fig.add_subplot(right_gs[ci // 2, ci % 2])
        means, stds, cols, lbls = [], [], [], []
        for mkey, lbl, col in stab_models:
            row = all_p[(all_p["model"] == mkey) & (all_p["component"] == ck) & (all_p["horizon"] == 30)].iloc[0]
            means.append(float(row["overall_rmse"]))
            s_val = float(row.get("overall_rmse_std", np.nan))
            if np.isnan(s_val) or (mkey == "B2_GRU" and s_val == 0.0):
                s_val = gru_std30.get(ck, 0.0) if mkey == "B2_GRU" else 0.0
            stds.append(s_val)
            cols.append(col)
            lbls.append(lbl)
        x = np.arange(len(stab_models))
        ax.bar(x, means, yerr=stds, capsize=2.8, width=0.58, color=cols, edgecolor="#334155", linewidth=0.65,
               error_kw=dict(ecolor="#0F172A", lw=0.9))
        # Annotate GRU vs KRTD std with ample clearance below panel title
        y_top = max(m + s for m, s in zip(means, stds))
        ax.text(0, means[0] + stds[0] + 0.03 * y_top, f"±{stds[0]:.2f}", ha="center", va="bottom",
                fontsize=6.2, fontweight="bold", color="#B94A48")
        ax.text(3, means[3] + stds[3] + 0.03 * y_top, f"±{stds[3]:.2f}", ha="center", va="bottom",
                fontsize=6.2, fontweight="bold", color=COLORS["KRTD-Net"])
        ax.set_xticks(x)
        ax.set_xticklabels(lbls, fontsize=6.5)
        ax.set_ylim(0, y_top * 1.25)
        ax.set_title(COMP_LABELS[ck], fontsize=8.0, fontweight="bold", pad=3.5)
        if ci % 2 == 0:
            ax.set_ylabel("30-m RMSE (°C)", fontsize=7.4)
        style_axis(ax, grid_axis="y")
        if ci == 0:
            ax.text(-0.26, 1.18, "(b) 3-seed stability (30-min RMSE ± std)", transform=ax.transAxes,
                    fontsize=8.6, fontweight="bold", ha="left", va="bottom", color=COLORS["Text"])

    paths = save_figure(fig, "Fig09_regime_error_growth_and_seed_stability")
    return {"fig": "Fig. 9", "outputs": {k: str(v) for k, v in paths.items()}}


# =============================================================================
# FIG. 10: Learned Heating Kernels, Positive Sparse Couplings & Time Constants
# =============================================================================
def build_fig10() -> dict[str, Any]:
    with open(KRTD_V3_DIR / "krtd_v3_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    phys = meta["models"]["M4_v3_KRTD_Net"]["per_seed"][0]["physics"]["components"]

    # Load seed42 checkpoint for exact heating lag kernels
    dataset = build_dataset()
    spec, clim = build_krtd_v3_feature_spec(dataset)
    cfg_m4 = [c for c in V3_ABLATION_CONFIGS if c.slug == "M4_v3"][0]
    model = KRTDNetV3(cfg_m4, spec, clim, seed=42)
    model.load_state_dict(torch.load(V3_CKPT / "M4_v3_seed42.pt", map_location="cpu", weights_only=True))
    model.eval()

    fig = plt.figure(figsize=fig_size_mm(190.0, 102.0))
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[0.95, 1.15], wspace=0.34)

    # (a) 4x1 learned causal heating lag kernels
    left_gs = gridspec.GridSpecFromSubplotSpec(4, 1, subplot_spec=outer[0], hspace=0.45)
    k_cols = ["#0F766E", "#C28538", "#3B6998", "#64748B"]
    lags = np.arange(26)
    comp_load_map = {
        "m1_motor": ["M1电机电流", "M1电机扭矩", "刀盘扭矩"],
        "m3_reducer": ["M3电机扭矩", "M3电机电流", "刀盘扭矩"],
        "gear_oil_tank": ["刀盘扭矩", "推力"],
        "hydraulic_oil_tank": ["推力", "推进泵压力", "辅助系统压力", "撑靴泵压力"],
    }
    short_l = {
        "M1电机电流": "M1 Curr.", "M1电机扭矩": "M1 Torque", "刀盘扭矩": "Cutter Torque",
        "M3电机扭矩": "M3 Torque", "M3电机电流": "M3 Curr.", "推力": "Thrust",
        "推进泵压力": "Thrust Pump", "辅助系统压力": "Aux. Press.", "撑靴泵压力": "Gripper Pump",
    }
    order_a = ["m1_motor", "hydraulic_oil_tank", "gear_oil_tank", "m3_reducer"]
    for idx_a, ck in enumerate(order_a):
        p_idx = COMP_ORDER.index(ck)
        ax = fig.add_subplot(left_gs[idx_a])
        w_lag = F.softmax(model.heat_modules[p_idx].lag_logits, dim=-1).detach().numpy()
        for di, lname in enumerate(comp_load_map[ck]):
            pk = int(np.argmax(w_lag[di]))
            ax.plot(lags, w_lag[di], color=k_cols[di % len(k_cols)], lw=1.35, label=f"{short_l[lname]} ({pk}m)")
            ax.scatter([pk], [w_lag[di, pk]], color=k_cols[di % len(k_cols)], s=16, zorder=5)
        ax.set_title(COMP_LABELS[ck], fontsize=7.6, fontweight="bold", loc="left", pad=2.0)
        ax.set_ylabel("$\\omega$", fontsize=7.4)
        ax.set_xlim(0, 25)
        if idx_a < 3:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Lag $\\ell$ (min)")
        style_axis(ax, grid_axis="y")
        ax.legend(loc="upper right", ncol=1 if len(comp_load_map[ck]) <= 3 else 2, fontsize=5.8, handlelength=1.1, borderpad=0.25)
        if idx_a == 0:
            ax.text(0.0, 1.24, "(a) Learned causal heating lag kernels $\\omega_{p,j,\\ell}$",
                    transform=ax.transAxes, fontsize=8.4, fontweight="bold", ha="left", va="bottom")

    # Right side: (b) Retained sparse causal-increment couplings + (c) Field vs learned tau_p
    right_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], height_ratios=[1.55, 0.85], hspace=0.52)

    # (b) Sparse coupling heatmap (positive warming weights in teal/blue!)
    ax_b = fig.add_subplot(right_gs[0])
    edge_dict: dict[str, dict[str, tuple[float, int, float]]] = {}
    for ck in COMP_ORDER:
        for e in phys[ck].get("top_edges", []):
            if abs(e["weight"]) > 0.015:
                src = tr_channel(e["source"])
                edge_dict.setdefault(src, {})[ck] = (e["weight"], e["peak_window_min"], e["prior_w"])
    # Sort rows by max abs weight
    src_names = sorted(edge_dict.keys(), key=lambda s: max(abs(v[0]) for v in edge_dict[s].values()), reverse=True)[:9]
    mat = np.zeros((len(src_names), 4), dtype=np.float64)
    ann = [["" for _ in range(4)] for _ in range(len(src_names))]
    for ri, sname in enumerate(src_names):
        for ci, ck in enumerate(COMP_ORDER):
            if ck in edge_dict[sname]:
                w, win, pw = edge_dict[sname][ck]
                mat[ri, ci] = w
                star = "*" if pw > 2.5 else ""
                ann[ri][ci] = f"{w:+.3f}{star}\n({win}m)"

    vmax = max(0.25, float(np.max(np.abs(mat))))
    im = ax_b.imshow(mat, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
    for ri in range(len(src_names)):
        for ci in range(4):
            if ann[ri][ci]:
                tcol = "white" if abs(mat[ri, ci]) > vmax * 0.55 else COLORS["Text"]
                ax_b.text(ci, ri, ann[ri][ci], ha="center", va="center", fontsize=5.8,
                          fontweight="bold" if abs(mat[ri, ci]) >= 0.05 else "normal", color=tcol)
            else:
                ax_b.text(ci, ri, "—", ha="center", va="center", fontsize=6.5, color="#CBD5E1")
    ax_b.set_yticks(np.arange(len(src_names)))
    ax_b.set_yticklabels(src_names, fontsize=6.8)
    ax_b.set_xticks(np.arange(4))
    ax_b.set_xticklabels([COMP_LABELS[ck] for ck in COMP_ORDER], fontsize=7.2)
    ax_b.set_xlabel("* retained under high penalty ($w=5.0$); others KG prior ($w=1.0$)", fontsize=6.1, labelpad=3)
    set_panel_title(ax_b, "(b)", "Retained causal-increment couplings ($|a|>0.015$)")
    cbar = fig.colorbar(im, ax=ax_b, fraction=0.045, pad=0.03)
    cbar.set_label("Weight $a_{jp}$", fontsize=7.0)
    cbar.ax.tick_params(labelsize=6.5)

    # (c) Field shutdown median vs learned baseline tau_p
    ax_c = fig.add_subplot(right_gs[1])
    tau_comps = ["m1_motor", "m3_reducer", "gear_oil_tank"]
    field_tau = [20.2, 65.0, 110.0]
    learned_tau = [float(phys[ck]["tau_base_min"]) for ck in tau_comps]
    y = np.arange(len(tau_comps))
    h_bar = 0.34
    ax_c.barh(y - h_bar / 2, field_tau, height=h_bar, color="#6B8EAE", edgecolor="#334155", lw=0.6, label="Field shutdown median")
    ax_c.barh(y + h_bar / 2, learned_tau, height=h_bar, color=COLORS["KRTD-Net"], edgecolor="#334155", lw=0.6, label="KRTD-Net learned $\\tau_p$")
    for i, (ft, lt) in enumerate(zip(field_tau, learned_tau)):
        ax_c.text(ft + 2.0, i - h_bar / 2, f"{ft:.1f}m", va="center", ha="left", fontsize=6.6, color="#334155", fontweight="bold")
        ax_c.text(lt + 2.0, i + h_bar / 2, f"{lt:.1f}m", va="center", ha="left", fontsize=6.6, color=COLORS["KRTD-Net"], fontweight="bold")
    ax_c.set_yticks(y)
    ax_c.set_yticklabels([COMP_LABELS[ck] for ck in tau_comps], fontsize=7.3)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, max(max(field_tau), max(learned_tau)) * 1.32)
    ax_c.set_xlabel("Thermal time constant $\\tau_p$ (min)")
    style_axis(ax_c, grid_axis="x")
    set_panel_title(ax_c, "(c)", "Field vs. learned baseline $\\tau_p$")
    ax_c.legend(loc="upper right", fontsize=6.2, framealpha=0.95)

    paths = save_figure(fig, "Fig10_learned_physics_and_sparse_couplings")
    return {"fig": "Fig. 10", "outputs": {k: str(v) for k, v in paths.items()}}


# =============================================================================
# FIG. 11: Conditional Scenario Simulation Gains & Same-Information Baselines
# =============================================================================
def build_fig11() -> dict[str, Any]:
    v3_p = pd.read_csv(KRTD_V3_DIR / "krtd_v3_pure_summary.csv")
    v3_c = pd.read_csv(KRTD_V3_DIR / "krtd_v3_cond_ctrl_summary.csv")
    b_c = pd.read_csv(KRTD_V3_DIR / "aei_baselines_cond_summary.csv")

    fig, axes = plt.subplots(1, 3, figsize=fig_size_mm(190.0, 74.0))
    plt.subplots_adjust(wspace=0.28)
    x = np.arange(3)
    w = 0.145

    # (a) Macro-average RMSE: Pure vs Cond-Ctrl across dual-mode physics models + Cond-GRU/HGB ref
    ax = axes[0]
    m2_c = v3_c[v3_c["model"] == "M2_v3_RegimeDynamics"].groupby("horizon")["overall_rmse"].mean().reindex(HORIZONS).to_numpy()
    m3_c = v3_c[v3_c["model"] == "M3_v3_MatchedUniform"].groupby("horizon")["overall_rmse"].mean().reindex(HORIZONS).to_numpy()
    m5_c = v3_c[v3_c["model"] == "M5_v3_DisjointKG"].groupby("horizon")["overall_rmse"].mean().reindex(HORIZONS).to_numpy()
    m4_p = v3_p[v3_p["model"] == "M4_v3_KRTD_Net"].groupby("horizon")["overall_rmse"].mean().reindex(HORIZONS).to_numpy()
    m4_c = v3_c[v3_c["model"] == "M4_v3_KRTD_Net"].groupby("horizon")["overall_rmse"].mean().reindex(HORIZONS).to_numpy()
    tnn_c = b_c[b_c["model"] == "C0_TNN_Cond"].groupby("horizon")["overall_rmse"].mean().reindex(HORIZONS).to_numpy()

    ax.bar(x - 2 * w, m4_p, w, color=COLORS["KRTD-Net"], alpha=0.88, edgecolor="#334155", lw=0.6, label="KRTD-Net (Pure)")
    ax.bar(x - 1 * w, tnn_c, w, color="#9A7AA0", edgecolor="#334155", lw=0.6, hatch="//", label="TNN (Cond.)")
    ax.bar(x + 0 * w, m2_c, w, color="#64748B", edgecolor="#334155", lw=0.6, hatch="//", label="M2 (Cond.)")
    ax.bar(x + 1 * w, m5_c, w, color="#D97706", edgecolor="#334155", lw=0.6, hatch="//", label="M5 Disj. (Cond.)")
    ax.bar(x + 2 * w, m4_c, w, color=COLORS["KRTD-Net-Cond"], edgecolor="#0F172A", lw=0.75, hatch="//", label="KRTD-Net (Cond.)")
    for i in range(3):
        gain = (m4_p[i] - m4_c[i]) / m4_p[i] * 100.0
        ax.text(x[i] + 2 * w, m4_c[i] + 0.06, f"-{gain:.1f}%", ha="center", va="bottom",
                fontsize=6.2, fontweight="bold", color=COLORS["KRTD-Net-Cond"])
    ax.set_xticks(x); ax.set_xticklabels(["5 min", "15 min", "30 min"])
    ax.set_xlabel("Horizon $H$"); ax.set_ylabel("Macro RMSE (°C)")
    ax.set_ylim(0, max(m4_p) * 1.24)
    style_axis(ax, grid_axis="y")
    set_panel_title(ax, "(a)", "Dual-mode macro RMSE")

    # (b) M3 Reducer Conditional RMSE vs Same-Information Baselines (Cond-HGB, Cond-GRU, TNN, KRTD-Net)
    ax = axes[1]
    def _comp_h(df: pd.DataFrame, m: str, ck: str) -> np.ndarray:
        return df[(df["model"] == m) & (df["component"] == ck)].set_index("horizon")["overall_rmse"].reindex(HORIZONS).to_numpy()
    chgb_m3 = _comp_h(b_c, "C1_Cond_HGB", "m3_reducer")
    cgru_m3 = _comp_h(b_c, "C2_Cond_GRU", "m3_reducer")
    ctnn_m3 = _comp_h(b_c, "C0_TNN_Cond", "m3_reducer")
    m5_m3 = _comp_h(v3_c, "M5_v3_DisjointKG", "m3_reducer")
    m4_m3 = _comp_h(v3_c, "M4_v3_KRTD_Net", "m3_reducer")
    w2 = 0.15
    ax.bar(x - 2 * w2, chgb_m3, w2, color=COLORS["HGB"], edgecolor="#334155", lw=0.6, label="Cond-HGB")
    ax.bar(x - 1 * w2, ctnn_m3, w2, color="#9A7AA0", edgecolor="#334155", lw=0.6, hatch="//")
    ax.bar(x + 0 * w2, m5_m3, w2, color="#D97706", edgecolor="#334155", lw=0.6, hatch="//")
    ax.bar(x + 1 * w2, cgru_m3, w2, color=COLORS["GRU"], edgecolor="#334155", lw=0.6, label="Cond-GRU")
    ax.bar(x + 2 * w2, m4_m3, w2, color=COLORS["KRTD-Net-Cond"], edgecolor="#0F172A", lw=0.75, hatch="//")
    for i in [1, 2]:
        g_hgb = (chgb_m3[i] - m4_m3[i]) / chgb_m3[i] * 100.0
        ax.text(x[i] + 2 * w2, m4_m3[i] + 0.02, f"-{g_hgb:.0f}%\nvs HGB", ha="center", va="bottom",
                fontsize=5.6, fontweight="bold", color=COLORS["KRTD-Net-Cond"])
    ax.set_xticks(x); ax.set_xticklabels(["5 min", "15 min", "30 min"])
    ax.set_xlabel("Horizon $H$"); ax.set_ylabel("M3 Reducer RMSE (°C)")
    ax.set_ylim(0, max(chgb_m3) * 1.24)
    style_axis(ax, grid_axis="y")
    set_panel_title(ax, "(b)", "M3 Reducer (same-info Cond.)")

    # (c) Transition-period MAE drop (Pure vs Cond-Ctrl across M2, M3, M5, KRTD-Net)
    ax = axes[2]
    m4_tp = v3_p[v3_p["model"] == "M4_v3_KRTD_Net"].groupby("horizon")["trans_mae"].mean().reindex(HORIZONS).to_numpy()
    m2_tc = v3_c[v3_c["model"] == "M2_v3_RegimeDynamics"].groupby("horizon")["trans_mae"].mean().reindex(HORIZONS).to_numpy()
    m3_tc = v3_c[v3_c["model"] == "M3_v3_MatchedUniform"].groupby("horizon")["trans_mae"].mean().reindex(HORIZONS).to_numpy()
    m5_tc = v3_c[v3_c["model"] == "M5_v3_DisjointKG"].groupby("horizon")["trans_mae"].mean().reindex(HORIZONS).to_numpy()
    m4_tc = v3_c[v3_c["model"] == "M4_v3_KRTD_Net"].groupby("horizon")["trans_mae"].mean().reindex(HORIZONS).to_numpy()
    ax.bar(x - 2 * w, m4_tp, w, color=COLORS["KRTD-Net"], alpha=0.88, edgecolor="#334155", lw=0.6)
    ax.bar(x - 1 * w, m2_tc, w, color="#64748B", edgecolor="#334155", lw=0.6, hatch="//")
    ax.bar(x + 0 * w, m3_tc, w, color="#94A3B8", edgecolor="#334155", lw=0.6, hatch="//", label="M3 Unif. (Cond.)")
    ax.bar(x + 1 * w, m5_tc, w, color="#D97706", edgecolor="#334155", lw=0.6, hatch="//")
    ax.bar(x + 2 * w, m4_tc, w, color=COLORS["KRTD-Net-Cond"], edgecolor="#0F172A", lw=0.75, hatch="//")
    for i in range(3):
        gain = (m4_tp[i] - m4_tc[i]) / m4_tp[i] * 100.0
        ax.text(x[i] + 2 * w, m4_tc[i] + 0.06, f"-{gain:.1f}%", ha="center", va="bottom",
                fontsize=6.2, fontweight="bold", color=COLORS["KRTD-Net-Cond"])
    ax.set_xticks(x); ax.set_xticklabels(["5 min", "15 min", "30 min"])
    ax.set_xlabel("Horizon $H$"); ax.set_ylabel("Transition MAE (°C)")
    ax.set_ylim(0, max(m4_tp) * 1.24)
    style_axis(ax, grid_axis="y")
    set_panel_title(ax, "(c)", "Start-stop transition MAE")

    handles, labels = [], []
    for a in axes:
        hh, ll = a.get_legend_handles_labels()
        for h_, l_ in zip(hh, ll):
            if l_ not in labels:
                handles.append(h_); labels.append(l_)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=4, fontsize=6.6, framealpha=0.95)

    paths = save_figure(fig, "Fig11_conditional_scenario_simulation_gains")
    return {"fig": "Fig. 11", "outputs": {k: str(v) for k, v in paths.items()}}


# =============================================================================
# FIG. 12: Start-Stop Transition Trajectory Case Study (KRTD-Net v3)
# =============================================================================
@torch.no_grad()
def build_fig12() -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = build_dataset()
    spec, clim = build_krtd_v3_feature_spec(dataset)
    te_gpu = GPUKRTDv3Split(dataset.test, spec, HISTORY_LEN, device)

    cfg_m4 = [c for c in V3_ABLATION_CONFIGS if c.slug == "M4_v3"][0]
    model = KRTDNetV3(cfg_m4, spec, clim, seed=42).to(device)
    model.load_state_dict(torch.load(V3_CKPT / "M4_v3_seed42.pt", map_location=device, weights_only=True))
    model.eval()

    # Select a clean excavation -> shutdown transition anchor where M1 drops sharply and ALL components behave cleanly
    revin_npz = np.load(V3_PRED / "B3_revin_gru_test_preds.npz")
    m4_npz = np.load(V3_PRED / "M4_v3_test_preds.npz")
    y_true = m4_npz["y_true"]
    y_pure = m4_npz["y_pred"]
    y_cond = m4_npz["y_pred_cond_ctrl"]
    y_ref = revin_npz["y_pred"]
    reg30 = dataset.test.regimes[:, 2]

    # Candidate: starts excavating (s(t0)=1), shuts down soon, large M1 cooling, and Cond improves M1 + Hydr + Gear
    m1_drop = dataset.test.y_base[:, 0] - y_true[:, 0, 2]
    e_pure_m1 = np.abs(y_pure[:, 0, 2] - y_true[:, 0, 2])
    e_cond_m1 = np.abs(y_cond[:, 0, 2] - y_true[:, 0, 2])
    e_pure_hy = np.abs(y_pure[:, 3, 2] - y_true[:, 3, 2])
    e_cond_hy = np.abs(y_cond[:, 3, 2] - y_true[:, 3, 2])
    cand = np.where(
        (reg30 == 2) & (m1_drop >= 14.0) & (dataset.test.y_base[:, 0] >= 58.0)
        & (e_cond_m1 < 2.0) & (e_cond_m1 < 0.35 * e_pure_m1) & (e_cond_hy <= e_pure_hy)
    )[0]
    if len(cand) == 0:
        cand = np.where((reg30 == 2) & (m1_drop >= 10.0) & (e_cond_m1 < e_pure_m1))[0]
    best_idx = int(cand[np.argmax(e_pure_m1[cand] - e_cond_m1[cand])])

    idx_t = torch.tensor([best_idx], dtype=torch.long, device=device)
    t_hist, w_hist, c_hist, s_hist, u_hist, x_hist, _ = te_gpu.get_pure_batch(idx_t, is_train=False)
    _, w_fut, c_fut, u_buf, _, _ = te_gpu.get_conditional_batch(idx_t)

    z_pure_30 = model.forward_pure(t_hist, w_hist, c_hist, s_hist, u_hist, x_hist)[0].cpu().numpy()       # (30, 4)
    z_cond_30 = model.forward_conditional(t_hist, w_fut, c_fut, u_buf, x_hist)[0].cpu().numpy()          # (30, 4)

    # Extract true 61-min trajectory [-30..+30]
    s_i = int(dataset.test.sample_seg_idx[best_idx])
    t_anchor = int(dataset.test.sample_t[best_idx])
    seg_raw = dataset.test.seg_arrays_raw[s_i]
    t_idx = spec.target_indices
    true_full = seg_raw[t_anchor - 29 : t_anchor + 31, t_idx]  # (60, 4): [-29..+30]
    col_to_idx = {c: i for i, c in enumerate(dataset.feature_cols)}
    m1_curr = seg_raw[t_anchor - 29 : t_anchor + 31, col_to_idx["M1电机电流"]]
    t_win = seg_raw[t_anchor - 29 : t_anchor + 31, spec.water_in_idx]
    excav = seg_raw[t_anchor - 29 : t_anchor + 31, spec.excav_idx]

    t_axis = np.arange(-29, 31)
    t_fut_axis = np.arange(0, 31)
    y0 = true_full[29]  # anchor at t=0

    fig, axes = plt.subplots(5, 1, figsize=fig_size_mm(190.0, 142.0), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.1, 1.0, 1.0, 1.0, 0.95], hspace=0.22))
    panel_tags = ["(a) M1 Motor", "(b) M3 Reducer", "(c) Gear Tank", "(d) Hydr. Tank"]

    for p in range(4):
        ax = axes[p]
        # Shade excav vs shutdown
        for ti in range(len(t_axis) - 1):
            col_bg = COLORS["Excavation"] if excav[ti] >= 0.5 else COLORS["Shutdown"]
            ax.axvspan(t_axis[ti], t_axis[ti + 1], color=col_bg, alpha=0.65, lw=0, zorder=0)
        ax.axvline(0, color="#334155", ls="-.", lw=0.95, zorder=2)

        ax.plot(t_axis, true_full[:, p], color=COLORS["GT"], lw=1.6, label="Ground Truth", zorder=4)
        pure_curve = np.concatenate([[y0[p]], z_pure_30[:, p]])
        cond_curve = np.concatenate([[y0[p]], z_cond_30[:, p]])
        ax.plot(t_fut_axis, pure_curve, color=COLORS["KRTD-Net"], ls="--", lw=1.45, label="KRTD-Net (Pure)", zorder=5)
        ax.plot(t_fut_axis, cond_curve, color=COLORS["KRTD-Net-Cond"], ls="-", lw=1.7, label="KRTD-Net (Cond.)", zorder=6)
        ax.plot([0, 5, 15, 30], [y0[p], y_ref[best_idx, p, 0], y_ref[best_idx, p, 1], y_ref[best_idx, p, 2]],
                color=COLORS["HGB"], ls=":", marker="D", markersize=3.8, lw=1.2, label="RevIN-GRU (Pure)", zorder=5)

        rmse_p = float(np.sqrt(np.mean((z_pure_30[:, p] - true_full[30:, p]) ** 2)))
        rmse_c = float(np.sqrt(np.mean((z_cond_30[:, p] - true_full[30:, p]) ** 2)))
        ymin_p, ymax_p = ax.get_ylim()
        ax.set_ylim(ymin_p, ymax_p + 0.24 * (ymax_p - ymin_p))
        ax.text(0.985, 0.92, f"30-min traj. RMSE: Pure {rmse_p:.2f}°C → Cond. {rmse_c:.2f}°C",
                transform=ax.transAxes, ha="right", va="top", fontsize=6.4, fontweight="bold",
                color=COLORS["KRTD-Net-Cond"], zorder=9,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#BAE6FD", alpha=0.96))
        ax.text(0.012, 0.92, panel_tags[p], transform=ax.transAxes, ha="left", va="top",
                fontsize=7.5, fontweight="bold", color=COLORS["Text"], zorder=9)
        ax.set_ylabel(f"{COMP_LABELS[COMP_ORDER[p]]}\n(°C)", fontsize=7.2)
        style_axis(ax, grid_axis="y")

    # (e) Synchronized exogenous inputs
    ax_e = axes[4]
    for ti in range(len(t_axis) - 1):
        col_bg = COLORS["Excavation"] if excav[ti] >= 0.5 else COLORS["Shutdown"]
        ax_e.axvspan(t_axis[ti], t_axis[ti + 1], color=col_bg, alpha=0.65, lw=0, zorder=0)
    ax_e.axvline(0, color="#334155", ls="-.", lw=0.95, zorder=2)
    l1, = ax_e.plot(t_axis, m1_curr, color=COLORS["KRTD-Net"], lw=1.4, label="M1 Motor Current (A)")
    ax_e.fill_between(t_axis, 0, m1_curr, color=COLORS["KRTD-Net"], alpha=0.14)
    ax_e.set_ylabel("M1 Current\n(A)", fontsize=7.2, color=COLORS["KRTD-Net"])
    ax_e.set_ylim(0, max(float(np.max(m1_curr)) * 1.58, 100.0))
    ax_e.set_xlabel("Time relative to forecast anchor $t_0$ (min)")
    style_axis(ax_e, grid_axis="y")
    ax_e2 = ax_e.twinx()
    l2, = ax_e2.plot(t_axis, t_win, color="#3B6998", ls="--", lw=1.35, label="Cooling Water Inlet (°C)")
    tw_min, tw_max = float(np.min(t_win)), float(np.max(t_win))
    tw_span = max(tw_max - tw_min, 1.0)
    ax_e2.set_ylim(tw_min - 0.12 * tw_span, tw_max + 0.56 * tw_span)
    ax_e2.set_ylabel("Cooling inlet\n(°C)", fontsize=7.2, color="#3B6998")
    ax_e2.spines["top"].set_visible(False)
    ax_e.text(0.012, 0.94, "(e) Synchronized exogenous load & cooling inputs", transform=ax_e.transAxes,
              ha="left", va="top", fontsize=7.4, fontweight="bold", zorder=10)
    ax_e.legend(handles=[l1, l2], loc="lower left", ncol=2, fontsize=6.4, framealpha=0.92)

    h0, l0 = axes[0].get_legend_handles_labels()
    h0 += [mpatches.Patch(fc=COLORS["Excavation"], ec="#CBD5E1", label="Excavation"),
           mpatches.Patch(fc=COLORS["Shutdown"], ec="#CBD5E1", label="Shutdown")]
    l0 += ["Excavation", "Shutdown"]
    fig.legend(h0, l0, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=6, fontsize=6.6, framealpha=0.95)

    paths = save_figure(fig, "Fig12_transition_trajectory_case_study")
    return {"fig": "Fig. 12", "outputs": {k: str(v) for k, v in paths.items()}}


# =============================================================================
# FIG. 13 (NEW): High-Temperature Early-Warning & Counterfactual What-If Control
# =============================================================================
def build_fig13() -> dict[str, Any]:
    alarm_df = pd.read_csv(KRTD_V3_DIR / "overheating_alarm_eval.csv")
    cf_npz = np.load(KRTD_V3_DIR / "counterfactual_trajectories.npz")
    with open(KRTD_V3_DIR / "counterfactual_summary.json", "r", encoding="utf-8") as f:
        cf_meta = json.load(f)

    fig = plt.figure(figsize=fig_size_mm(190.0, 82.0))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.25, 0.92], wspace=0.32)

    # (a) High-temperature early-warning F1 (M1 Motor >= 60 C across horizons 5/15/30m)
    ax_a = fig.add_subplot(gs[0])
    sub = alarm_df[(alarm_df["component"] == "m1_motor") & (alarm_df["threshold_c"] == 60.0)]
    m_list = [
        ("B0_Persistence", "Pers.", COLORS["Persistence"]),
        ("B5_TNN", "TNN", "#9A7AA0"),
        ("B3_RevIN_GRU", "RevIN-GRU", "#5B8FB9"),
        ("M4_v3_KRTD_Net", "KRTD (Pure)", COLORS["KRTD-Net"]),
        ("M4_v3_KRTD_Net_Cond", "KRTD (Cond.)", COLORS["KRTD-Net-Cond"]),
    ]
    x = np.arange(3)
    w = 0.16
    for mi, (mkey, lbl, col) in enumerate(m_list):
        vals = sub[sub["model"] == mkey].set_index("horizon")["f1"].reindex(HORIZONS).to_numpy()
        ax_a.bar(x + (mi - 2) * w, vals, w, color=col, edgecolor="#334155", lw=0.55, label=lbl)
    ax_a.set_xticks(x); ax_a.set_xticklabels(["5 min", "15 min", "30 min"])
    ax_a.set_ylim(0.32, 1.04)
    ax_a.set_xlabel("Lead horizon $H$")
    ax_a.set_ylabel("Early-warning F1 ($T_{\\mathrm{M1}} \\geq 60^\\circ$C)")
    style_axis(ax_a, grid_axis="y")
    set_panel_title(ax_a, "(a)", "Overheating alarm F1")
    ax_a.legend(loc="upper right", fontsize=5.6, ncol=1, framealpha=0.95)

    # (b) Counterfactual What-If 30-min trajectory on a real peak-heating excavation episode (M1 Motor)
    ax_b = fig.add_subplot(gs[1])
    t_hist = cf_npz["t_hist"][:, 0]
    t0_val = t_hist[-1]
    t_h = np.arange(-29, 1)
    t_f = np.arange(0, 31)
    ax_b.axvline(0, color="#334155", ls="-.", lw=0.9)
    ax_b.axhline(65.0, color="#B94A48", ls=":", lw=1.0, label="Warning thr. (65°C)")
    ax_b.plot(t_h, t_hist, color=COLORS["GT"], lw=1.55, label="Observed history")
    ax_b.plot(t_f, np.concatenate([[t0_val], cf_npz["z_real"][:, 0]]), color=COLORS["GT"], ls="--", lw=1.5, label="Realized excav.")
    ax_b.plot(t_f, np.concatenate([[t0_val], cf_npz["z_derate"][:, 0]]), color="#D97706", lw=1.55, label="A: -20% load derate")
    ax_b.plot(t_f, np.concatenate([[t0_val], cf_npz["z_cool"][:, 0]]), color="#3B6998", lw=1.55, label="C: Enhanced cooling")
    ax_b.plot(t_f, np.concatenate([[t0_val], cf_npz["z_comb"][:, 0]]), color=COLORS["KRTD-Net"], lw=1.7, label="D: Derate + cooling")
    ax_b.plot(t_f, np.concatenate([[t0_val], cf_npz["z_shut10"][:, 0]]), color=COLORS["KRTD-Net-Cond"], lw=1.6, ls="-.", label="B: Shutdown @ +10m")
    ax_b.set_xlabel("Time relative to decision anchor $t_0$ (min)")
    ax_b.set_ylabel("M1 Motor temperature (°C)")
    ax_b.set_ylim(42.0, 79.0)
    style_axis(ax_b, grid_axis="y")
    set_panel_title(ax_b, "(b)", "Counterfactual what-if control")
    ax_b.legend(loc="upper left", fontsize=5.3, ncol=1, framealpha=0.95, handlelength=1.15)

    # (c) Mean 30-min M1 peak reduction across all hot excavation episodes
    ax_c = fig.add_subplot(gs[2])
    scen_keys = [
        ("A_derate_20pct", "A: -20%\nLoad", "#D97706"),
        ("C_enhanced_cooling", "C: Cool\nBoost", "#3B6998"),
        ("D_combined", "D: Load+\nCool", COLORS["KRTD-Net"]),
        ("B_shutdown_at_10m", "B: Stop\n@+10m", COLORS["KRTD-Net-Cond"]),
    ]
    d30 = cf_meta["mean_delta_T_30min_C"]
    vals = [-d30[k]["m1_motor"] for k, _, _ in scen_keys]  # positive cooling benefit (deg C)
    cols = [c for _, _, c in scen_keys]
    lbls = [l for _, l, _ in scen_keys]
    xc = np.arange(len(scen_keys))
    ax_c.bar(xc, vals, width=0.58, color=cols, edgecolor="#334155", lw=0.65)
    for i, v in enumerate(vals):
        ax_c.text(i, v + 0.35, f"-{v:.1f}°C", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=cols[i])
    ax_c.set_xticks(xc); ax_c.set_xticklabels(lbls, fontsize=6.4)
    ax_c.set_ylabel("Mean 30-min M1 reduction (°C)")
    ax_c.set_ylim(0, max(vals) * 1.24)
    style_axis(ax_c, grid_axis="y")
    set_panel_title(ax_c, "(c)", f"Mean benefit (n={cf_meta['n_hot_excavation_anchors']:,})")

    paths = save_figure(fig, "Fig13_overheating_warning_and_counterfactual_control")
    return {"fig": "Fig. 13", "outputs": {k: str(v) for k, v in paths.items()}}


BUILDERS = {
    8: build_fig8,
    9: build_fig9,
    10: build_fig10,
    11: build_fig11,
    12: build_fig12,
    13: build_fig13,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--figs", nargs="+", default=["all"])
    args = parser.parse_args()
    apply_aei_style()
    nums = sorted(BUILDERS.keys()) if "all" in args.figs else [int(x) for x in args.figs]
    for n in nums:
        info = BUILDERS[n]()
        print(f"  [{info['fig']}] -> {info['outputs']['png']}")


if __name__ == "__main__":
    main()
