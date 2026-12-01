"""Publication-grade figure generator for AEI Section 4 (Fig. 5 - Fig. 12).

Strictly loads verified experimental outputs from TBMdataAn/pilot_krtd/results/
and TBMdataAn/krtd_exp/results/ (plus trained checkpoints for exact kernel and
conditional trajectory extraction). Zero fabricated data.

Usage:
    python scripts/generate_sec4_figures.py --figs all
    python scripts/generate_sec4_figures.py --figs 5 6 7
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent / "TBMdataAn"))

from plot_style import (
    COLORS,
    COMP_COLORS,
    COMP_LABELS,
    COMP_ORDER,
    KRTD_EXP_DIR,
    KRTD_RESULTS_DIR,
    MODEL_LABELS,
    OUT_DIR,
    PILOT_RESULTS_DIR,
    add_panel_tag,
    apply_aei_style,
    fig_size_mm,
    save_figure,
    set_panel_title,
    style_axis,
    tr_channel,
)

# Lazy cache for active_segments_233.pkl
_CACHE: dict[str, Any] = {}


def load_active_segments() -> dict[str, Any]:
    if "active_segs" not in _CACHE:
        p = KRTD_EXP_DIR / "cache" / "active_segments_233.pkl"
        with open(p, "rb") as f:
            _CACHE["active_segs"] = pickle.load(f)
    return _CACHE["active_segs"]


# =============================================================================
# FIG. 5: 14-Month Chronological Split & Cross-Year Thermal Baseline Shift
# =============================================================================
def build_fig5() -> dict[str, Any]:
    split_path = KRTD_RESULTS_DIR / "split_manifest.csv"
    segs_path = KRTD_EXP_DIR / "cache" / "active_segments_233.pkl"

    sm = pd.read_csv(split_path)
    sm["start_dt"] = pd.to_datetime(sm["start_time"])
    sm["end_dt"] = pd.to_datetime(sm["end_time"])
    sm["mid_dt"] = sm["start_dt"] + (sm["end_dt"] - sm["start_dt"]) / 2
    sm["dur_hr"] = sm["n_min"] / 60.0

    pkl = load_active_segments()
    segments = pkl["segments"]

    # Aggregate 1-min observations by year for the 6 thermal channels
    channels = [
        ("M1电机温度", "M1 Motor"),
        ("M3减速机温度", "M3 Reducer"),
        ("齿轮油箱温度", "Gear Tank"),
        ("液压油箱温度", "Hydr. Tank"),
        ("内循环进水温度", "Inner Water\nInlet"),
        ("外水进水温度", "Outer Water\nInlet"),
    ]
    vals_2023 = {c: [] for c, _ in channels}
    vals_2024 = {c: [] for c, _ in channels}
    for s in segments:
        yr = int(s["year"])
        df = s["df"]
        target_dict = vals_2023 if yr == 2023 else vals_2024
        for col, _ in channels:
            arr = df[col].dropna().to_numpy(dtype=np.float64)
            target_dict[col].append(arr)

    vals_2023 = {c: np.concatenate(v) for c, v in vals_2023.items()}
    vals_2024 = {c: np.concatenate(v) for c, v in vals_2024.items()}

    # Build figure: 190 mm x 92 mm, left/right = 1.15 : 1
    fig = plt.figure(figsize=fig_size_mm(190.0, 92.0))
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.15, 1.0], wspace=0.30)

    # Left: (a) top timeline + bottom stacked regime composition
    left_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[2.25, 0.95], hspace=0.66)
    ax_tl = fig.add_subplot(left_gs[0])
    ax_reg = fig.add_subplot(left_gs[1])

    split_meta = [
        ("train", "Train (2023, n=96)", COLORS["Train"]),
        ("val", "Val (2023, n=17)", COLORS["Val"]),
        ("test", "Blind Test (2024, n=120)", COLORS["Test"]),
    ]

    # Year shading
    ax_tl.axvspan(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-11-30"), color="#F0FDFA", alpha=0.65, zorder=0)
    ax_tl.axvline(pd.Timestamp("2024-01-01"), color=COLORS["Spine"], linestyle="--", linewidth=0.8, alpha=0.7, zorder=1)

    for sp_key, sp_lbl, col in split_meta:
        sub = sm[sm["split"] == sp_key]
        ax_tl.vlines(sub["mid_dt"], 0, sub["dur_hr"], color=col, linewidth=1.15, alpha=0.88, label=sp_lbl, zorder=3)
        ax_tl.scatter(sub["mid_dt"], sub["dur_hr"], color=col, s=7, zorder=4, edgecolors="none")

    ax_tl.set_ylabel("Segment duration (h)")
    ax_tl.set_ylim(0, sm["dur_hr"].max() * 1.28)
    ax_tl.set_xlim(pd.Timestamp("2023-09-01"), pd.Timestamp("2024-11-25"))
    ax_tl.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax_tl.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.setp(ax_tl.get_xticklabels(), rotation=20, ha="right")
    style_axis(ax_tl, grid_axis="y")
    set_panel_title(ax_tl, "(a)", "Chronological split & regime composition")
    ax_tl.legend(loc="upper right", ncol=1, fontsize=6.7, framealpha=0.94, handlelength=1.15)
    ax_tl.text(
        pd.Timestamp("2024-01-12"),
        34.0,
        "2024 Blind Test",
        fontsize=6.8,
        color=COLORS["Test"],
        fontweight="bold",
        ha="left",
        va="center",
    )

    # Bottom stacked horizontal bar: Excavation vs Shutdown share per split
    y_pos = np.arange(3)
    y_labels = ["Train\n(2023)", "Val\n(2023)", "Test\n(2024)"]
    excav_pcts = []
    for sp_key in ["train", "val", "test"]:
        sub = sm[sm["split"] == sp_key]
        pct = 100.0 * (sub["n_min"] * sub["excav_ratio"]).sum() / sub["n_min"].sum()
        excav_pcts.append(pct)
    shut_pcts = [100.0 - p for p in excav_pcts]

    ax_reg.barh(y_pos, excav_pcts, height=0.58, color=COLORS["ExcavBar"], alpha=0.85, label="Excavation")
    ax_reg.barh(y_pos, shut_pcts, left=excav_pcts, height=0.58, color=COLORS["ShutBar"], alpha=0.75, label="Shutdown")
    for i, (ep, sp) in enumerate(zip(excav_pcts, shut_pcts)):
        ax_reg.text(ep / 2, i, f"{ep:.1f}%", va="center", ha="center", fontsize=7.0, color="white", fontweight="bold")
        ax_reg.text(ep + sp / 2, i, f"{sp:.1f}%", va="center", ha="center", fontsize=7.0, color=COLORS["Text"])
    ax_reg.set_yticks(y_pos)
    ax_reg.set_yticklabels(y_labels, fontsize=7.3)
    ax_reg.invert_yaxis()
    ax_reg.set_xlim(0, 100)
    ax_reg.set_xlabel("Operating regime share (%)")
    style_axis(ax_reg, grid_axis="x")
    ax_reg.legend(loc="upper center", bbox_to_anchor=(0.5, 1.36), ncol=2, fontsize=7.0, frameon=False)

    # Right: (b) Horizontal Split-Violin / KDE comparing 2023 vs 2024
    ax_r = fig.add_subplot(outer[1])
    x_grid = np.linspace(5, 78, 300)
    shifts = {}
    y_positions = np.arange(len(channels))
    half_h = 0.36

    for idx, (col, lbl) in enumerate(channels):
        v23 = vals_2023[col]
        v24 = vals_2024[col]
        # Subsample for fast smooth KDE
        rng = np.random.default_rng(42 + idx)
        s23 = rng.choice(v23, size=min(8000, len(v23)), replace=False)
        s24 = rng.choice(v24, size=min(8000, len(v24)), replace=False)
        lo = min(np.percentile(v23, 0.5), np.percentile(v24, 0.5)) - 1.5
        hi = max(np.percentile(v23, 99.5), np.percentile(v24, 99.5)) + 1.5
        xg = np.linspace(lo, hi, 220)

        kde23 = stats.gaussian_kde(s23)(xg)
        kde24 = stats.gaussian_kde(s24)(xg)
        scale = max(kde23.max(), kde24.max())
        kde23 = kde23 / scale * half_h
        kde24 = kde24 / scale * half_h

        # Upper half = 2023 (blue), Lower half = 2024 (warm ochre)
        ax_r.fill_between(xg, idx, idx - kde23, color=COLORS["Y2023"], alpha=0.72, linewidth=0)
        ax_r.plot(xg, idx - kde23, color=COLORS["Y2023"], linewidth=0.75)
        ax_r.fill_between(xg, idx, idx + kde24, color=COLORS["Y2024"], alpha=0.78, linewidth=0)
        ax_r.plot(xg, idx + kde24, color=COLORS["Y2024"], linewidth=0.75)
        ax_r.plot([lo, hi], [idx, idx], color=COLORS["Spine"], linewidth=0.45, alpha=0.5)

        med23 = float(np.median(v23))
        med24 = float(np.median(v24))
        delta = med24 - med23
        shifts[lbl.replace("\n", " ")] = (med23, med24, delta)

        # Median ticks
        ax_r.plot([med23, med23], [idx - half_h * 0.85, idx], color="white", linewidth=1.3, zorder=5)
        ax_r.plot([med23, med23], [idx - half_h * 0.85, idx], color="#0F172A", linewidth=0.8, zorder=6)
        ax_r.plot([med24, med24], [idx, idx + half_h * 0.85], color="white", linewidth=1.3, zorder=5)
        ax_r.plot([med24, med24], [idx, idx + half_h * 0.85], color="#0F172A", linewidth=0.8, zorder=6)

        ax_r.text(
            82.5,
            idx,
            f"Δ={delta:+.1f}°C",
            va="center",
            ha="right",
            fontsize=7.0,
            fontweight="bold",
            color=COLORS["Y2024"] if delta > 0 else COLORS["Y2023"],
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.85),
        )

    ax_r.set_yticks(y_positions)
    ax_r.set_yticklabels([lbl for _, lbl in channels], fontsize=7.5)
    ax_r.invert_yaxis()
    ax_r.set_xlim(4, 84)
    ax_r.set_ylim(len(channels) + 0.35, -0.78)
    ax_r.set_xlabel("Temperature (°C)")
    style_axis(ax_r, grid_axis="x")
    set_panel_title(ax_r, "(b)", "Cross-year thermal baseline shift")

    p23 = mpatches.Patch(facecolor=COLORS["Y2023"], alpha=0.75, label="2023 (Train/Val)")
    p24 = mpatches.Patch(facecolor=COLORS["Y2024"], alpha=0.80, label="2024 (Blind Test)")
    ax_r.legend(handles=[p23, p24], loc="lower right", bbox_to_anchor=(0.99, 0.01), ncol=2, fontsize=6.6, framealpha=0.94, handlelength=1.1, columnspacing=0.8)

    paths = save_figure(fig, "Fig05_dataset_split_and_baseline_shift")
    return {
        "fig": "Fig. 5",
        "sources": [str(split_path), str(segs_path)],
        "counts": f"233 segments (Train=96, Val=17, Test=120); 1-min obs: 2023={len(vals_2023['M1电机温度']):,}, 2024={len(vals_2024['M1电机温度']):,}",
        "key_values": {k: f"2023={v[0]:.2f}, 2024={v[1]:.2f}, Δ={v[2]:+.2f}°C" for k, v in shifts.items()},
        "outputs": {k: str(v) for k, v in paths.items()},
    }


# =============================================================================
# FIG. 6: Modeling Assumption Verification (I) - Shutdown Relaxation & Cooling
# =============================================================================
def build_fig6() -> dict[str, Any]:
    e1_csv = PILOT_RESULTS_DIR / "exp01_segments.csv"
    e1_json = PILOT_RESULTS_DIR / "exp01_summary.json"
    segs_path = KRTD_EXP_DIR / "cache" / "active_segments_233.pkl"

    e1 = pd.read_csv(e1_csv)
    e1["start_dt"] = pd.to_datetime(e1["start_time"])
    e1["end_dt"] = pd.to_datetime(e1["end_time"])
    with open(e1_json, "r", encoding="utf-8") as f:
        e1_sum = json.load(f)

    segs = load_active_segments()["segments"]

    # Pick representative well-identified shutdown segment per component in active_segments_233.pkl
    target_tau = {"m1_motor": 20.2, "m3_reducer": 65.0, "gear_oil_tank": 110.0, "hydraulic_oil_tank": 22.0}
    col_map = {
        "m1_motor": "M1电机温度",
        "m3_reducer": "M3减速机温度",
        "gear_oil_tank": "齿轮油箱温度",
        "hydraulic_oil_tank": "液压油箱温度",
    }
    rep_trajs = {}
    for comp in COMP_ORDER:
        sub = e1[(e1["component"] == comp) & (e1["well_identified"] == True) & (e1["r2"] >= 0.90)].copy()
        sub["tau_dist"] = (np.log(sub["tau_p_min"]) - np.log(target_tau[comp])).abs()
        sub = sub.sort_values(["tau_dist", "r2"], ascending=[True, False])
        chosen = None
        for _, row in sub.iterrows():
            for s in segs:
                if s["start_time"] <= row["start_dt"] and s["end_time"] >= row["end_dt"]:
                    df_sub = s["df"].loc[row["start_dt"] : row["end_dt"], col_map[comp]].dropna()
                    if len(df_sub) >= 45:
                        t_min = (df_sub.index - df_sub.index[0]).total_seconds().to_numpy() / 60.0
                        y_obs = df_sub.to_numpy(dtype=np.float64)
                        chosen = (row, t_min, y_obs, s["seg_id"])
                        break
            if chosen is not None:
                break
        rep_trajs[comp] = chosen

    # Layout: 190 mm x 94 mm; Left 2x2 (a), Right top (b) + bottom (c)
    fig = plt.figure(figsize=fig_size_mm(190.0, 94.0))
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.22, 1.0], wspace=0.28)
    left_gs = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[0], wspace=0.28, hspace=0.40)
    right_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], height_ratios=[1.0, 1.08], hspace=0.44)

    # (a) 2x2 representative shutdown cooling fits
    for idx, comp in enumerate(COMP_ORDER):
        ax = fig.add_subplot(left_gs[idx // 2, idx % 2])
        row, t_min, y_obs, seg_id = rep_trajs[comp]
        t_dense = np.linspace(0, t_min[-1], 200)
        y_fit = row["b_p"] + (row["T0_fit"] - row["b_p"]) * np.exp(-t_dense / row["tau_p_min"])

        # Plot every 2nd or 3rd point for crispness
        step = max(1, len(t_min) // 35)
        ax.scatter(t_min[::step], y_obs[::step], s=9, color=COLORS["GT"], alpha=0.55, edgecolors="none", label="Observed", zorder=3)
        ax.plot(t_dense, y_fit, color=COLORS["KRTD-Net"], linewidth=1.45, label="1st-order fit", zorder=4)
        ax.axhline(row["b_p"], color=COLORS["HGB"], linestyle=":", linewidth=0.95, alpha=0.85, label="Asymptote $b_p$", zorder=2)

        ax.set_title(COMP_LABELS[comp], loc="left", fontsize=8.2, fontweight="bold", pad=3.0)
        med_r2 = e1_sum["components"][comp]["well_identified_segments"]["r2"]["p50"]
        ax.text(
            0.97,
            0.94,
            f"$\\tau_p$={row['tau_p_min']:.1f}m\n$R^2$={row['r2']:.3f}\n(med {med_r2:.2f})",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=6.6,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#CBD5E1", alpha=0.88),
        )
        if idx // 2 == 1:
            ax.set_xlabel("Elapsed shutdown time (min)", fontsize=7.8)
        if idx % 2 == 0:
            ax.set_ylabel("Temp. (°C)", fontsize=7.8)
        style_axis(ax, grid_axis="y")
        if idx == 0:
            add_panel_tag(ax, "(a) Representative shutdown relaxation fits", x=-0.18, y=1.18)
            ax.legend(loc="lower left", fontsize=6.4, handlelength=1.2, borderpad=0.25, framealpha=0.88)

    # (b) Thermal time-constant hierarchy (M1 < M3 < Gear Tank)
    ax_b = fig.add_subplot(right_gs[0])
    hier_comps = ["m1_motor", "m3_reducer", "gear_oil_tank"]
    tau_data = []
    tau_meds = []
    tau_ns = []
    for c in hier_comps:
        arr = e1[(e1["component"] == c) & (e1["well_identified"] == True)]["tau_p_min"].to_numpy()
        tau_data.append(arr)
        tau_meds.append(float(np.median(arr)))
        tau_ns.append(len(arr))

    bp = ax_b.boxplot(
        tau_data,
        positions=[0, 1, 2],
        widths=0.48,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#0F172A", linewidth=1.4),
        whiskerprops=dict(color=COLORS["Spine"], linewidth=0.85),
        capprops=dict(color=COLORS["Spine"], linewidth=0.85),
    )
    box_cols = [COLORS["KRTD-Net"], COLORS["Y2023"], COLORS["HGB"]]
    for patch, col in zip(bp["boxes"], box_cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.72)
        patch.set_edgecolor(COLORS["Spine"])
        patch.set_linewidth(0.8)

    ax_b.set_yscale("log")
    ax_b.set_ylim(4.5, 2200)
    ax_b.set_xticks([0, 1, 2])
    ax_b.set_xticklabels([f"{COMP_LABELS[c]}\n(n={n})" for c, n in zip(hier_comps, tau_ns)], fontsize=7.3)
    ax_b.set_ylabel("Time constant $\\tau_p$ (min)")
    for i, med in enumerate(tau_meds):
        whisker_top = float(bp["whiskers"][2 * i + 1].get_ydata()[1])
        ax_b.text(i, whisker_top * 1.18, f"{med:.1f} min", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=box_cols[i])
    style_axis(ax_b, grid_axis="y")
    set_panel_title(ax_b, "(b)", "Thermal time-constant hierarchy")

    # (c) M1 Motor equilibrium asymptote vs inner cooling-water inlet temp
    ax_c = fig.add_subplot(right_gs[1])
    m1_w = e1[(e1["component"] == "m1_motor") & (e1["well_identified"] == True)].dropna(subset=["b_p", "inner_inlet_temp_mean"])
    for yr, col, lbl in [(2023, COLORS["Y2023"], "2023"), (2024, COLORS["Y2024"], "2024")]:
        sub = m1_w[m1_w["year"] == yr]
        ax_c.scatter(sub["inner_inlet_temp_mean"], sub["b_p"], s=11, color=col, alpha=0.55, edgecolors="none", label=f"{lbl} (n={len(sub)})")

    x_all = m1_w["inner_inlet_temp_mean"].to_numpy()
    y_all = m1_w["b_p"].to_numpy()
    slope, intercept = np.polyfit(x_all, y_all, 1)
    xs = np.linspace(x_all.min(), x_all.max(), 100)
    ax_c.plot(xs, slope * xs + intercept, color=COLORS["GT"], linewidth=1.35, linestyle="--", label="Linear trend")

    rho, pval = stats.spearmanr(x_all, y_all)
    ax_c.text(
        0.04,
        0.93,
        f"Spearman $\\rho$ = {rho:.3f}\n($p < 10^{{-170}}$, $n$ = {len(m1_w)})",
        transform=ax_c.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", alpha=0.9),
    )
    ax_c.set_xlabel("Inner cooling-water inlet temp. (°C)")
    ax_c.set_ylabel("Asymptote $b_p$ (°C)")
    style_axis(ax_c, grid_axis="both")
    set_panel_title(ax_c, "(c)", "M1 Motor $b_p$ vs. cooling-water inlet")
    ax_c.legend(loc="lower right", fontsize=6.8, framealpha=0.9, handletextpad=0.3)

    paths = save_figure(fig, "Fig06_shutdown_relaxation_and_cooling_anchor")
    return {
        "fig": "Fig. 6",
        "sources": [str(e1_csv), str(e1_json), str(segs_path)],
        "counts": f"1,054 total shutdowns; well-identified: M1={tau_ns[0]}, M3={tau_ns[1]}, Gear={tau_ns[2]}; M1 scatter n={len(m1_w)}",
        "key_values": {
            "tau_p_medians_min": {COMP_LABELS[c]: round(m, 2) for c, m in zip(hier_comps, tau_meds)},
            "M1_bp_vs_inner_spearman": round(float(rho), 4),
        },
        "outputs": {k: str(v) for k, v in paths.items()},
    }


# =============================================================================
# FIG. 7: Modeling Assumption Verification (II & III) - Lag Spectra & Sparsity
# =============================================================================
def build_fig7() -> dict[str, Any]:
    e2_csv = PILOT_RESULTS_DIR / "exp02_lags.csv"
    e3_json = PILOT_RESULTS_DIR / "exp03_summary.json"

    e2 = pd.read_csv(e2_csv)
    e2 = e2[e2["lag_min"] <= 25].copy()
    with open(e3_json, "r", encoding="utf-8") as f:
        e3 = json.load(f)

    # Layout: 190 mm x 84 mm, width ratio 1.24 : 1 with generous gutter between (a) and (b)
    fig = plt.figure(figsize=fig_size_mm(190.0, 84.0))
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.24, 1.0], wspace=0.44)
    left_gs = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[0], wspace=0.28, hspace=0.42)

    # (a) 2x2 cross-year partial correlation lag spectra
    lag_specs = [
        ("m1_motor", [("M1电机电流", "M1 Curr.", COLORS["KRTD-Net"])], [(0, 1.4)], "0–1m"),
        ("hydraulic_oil_tank", [("推力", "Thrust", COLORS["KRTD-Net"]), ("辅助系统压力", "Aux. Press.", COLORS["HGB"])], [(0, 1.2), (2.5, 3.6)], "0–1m & 3m"),
        ("gear_oil_tank", [("刀盘扭矩", "Cutter Torque", COLORS["KRTD-Net"])], [(5.0, 8.0)], "5–8m"),
        ("m3_reducer", [("M3电机扭矩", "M3 Torque", COLORS["KRTD-Net"])], [(16.0, 20.0)], "16–20m"),
    ]

    for idx, (comp, load_list, bands, band_lbl) in enumerate(lag_specs):
        ax = fig.add_subplot(left_gs[idx // 2, idx % 2])
        for b0, b1 in bands:
            ax.axvspan(b0, b1, color=COLORS["Highlight"], alpha=0.75, zorder=0)

        for load_col, short_lbl, col in load_list:
            sub = e2[(e2["component_key"] == comp) & (e2["load_col"] == load_col)].sort_values("lag_min")
            lags = sub["lag_min"].to_numpy()
            r23 = sub["pooled_r_2023"].to_numpy()
            r24 = sub["pooled_r_2024"].to_numpy()
            ax.plot(lags, r23, color=col, linestyle="-", linewidth=1.35, label=f"{short_lbl} (2023)")
            ax.plot(lags, r24, color=col, linestyle="--", linewidth=1.15, alpha=0.88, label=f"{short_lbl} (2024)")

        ax.axhline(0, color=COLORS["Spine"], linewidth=0.6, linestyle=":", alpha=0.6)
        ax.set_xlim(0, 25)
        ax.set_xticks([0, 5, 10, 15, 20, 25])
        ax.set_title(f"{COMP_LABELS[comp]} (peak: {band_lbl})", loc="left", fontsize=7.9, fontweight="bold", pad=3.0)
        if idx // 2 == 1:
            ax.set_xlabel("Lag $\\tau$ (min)", fontsize=7.8)
        if idx % 2 == 0:
            ax.set_ylabel("Partial corr. $r$", fontsize=7.8)
        style_axis(ax, grid_axis="y")
        ax.legend(loc="upper right" if comp != "m3_reducer" else "lower right", fontsize=5.9, framealpha=0.88, handlelength=1.3, borderpad=0.22)
        if idx == 0:
            add_panel_tag(ax, "(a) Cross-year load–temp. partial-corr. spectra (233 segs)", x=-0.18, y=1.18)

    # (b) Cross-year residual predictability: Dense Ridge vs Sparse Lasso (1-min, 2023->2024, 120 segs)
    ax_b = fig.add_subplot(outer[1])
    x = np.arange(len(COMP_ORDER))
    w = 0.34

    ridge_med, ridge_p25, ridge_p75, ridge_frac = [], [], [], []
    lasso_med, lasso_p25, lasso_p75, lasso_frac = [], [], [], []
    for comp in COMP_ORDER:
        t = e3["components"][comp]["horizons"]["h1min"]["temporal_2023_to_2024"]
        rr = t["ridge_local_plus_cross"]["paired_segments"]["rmse_paired"]
        ll = t["lasso_local_plus_cross"]["paired_segments"]["rmse_paired"]
        ridge_med.append(rr["median_rel_reduction_pct"])
        ridge_p25.append(rr["p25_rel_reduction_pct"])
        ridge_p75.append(rr["p75_rel_reduction_pct"])
        ridge_frac.append(rr["frac_improved"] * 100.0)

        lasso_med.append(ll["median_rel_reduction_pct"])
        lasso_p25.append(ll["p25_rel_reduction_pct"])
        lasso_p75.append(ll["p75_rel_reduction_pct"])
        lasso_frac.append(ll["frac_improved"] * 100.0)

    # Plot bars for median paired RMSE reduction + IQR error bars
    ridge_err = [np.array(ridge_med) - np.array(ridge_p25), np.array(ridge_p75) - np.array(ridge_med)]
    lasso_err = [np.array(lasso_med) - np.array(lasso_p25), np.array(lasso_p75) - np.array(lasso_med)]

    ax_b.axhline(0, color=COLORS["Spine"], linestyle="--", linewidth=0.9, zorder=1)
    ax_b.bar(
        x - w / 2,
        ridge_med,
        width=w,
        color=COLORS["Ridge"],
        alpha=0.78,
        edgecolor=COLORS["Spine"],
        linewidth=0.6,
        label="Dense Ridge (176-dim)",
        zorder=3,
    )
    ax_b.errorbar(
        x - w / 2,
        ridge_med,
        yerr=ridge_err,
        fmt="none",
        ecolor=COLORS["Spine"],
        elinewidth=0.85,
        capsize=2.5,
        zorder=4,
    )

    ax_b.bar(
        x + w / 2,
        lasso_med,
        width=w,
        color=COLORS["Lasso"],
        alpha=0.88,
        edgecolor=COLORS["Spine"],
        linewidth=0.6,
        label="Sparse Lasso ($L_1$)",
        zorder=3,
    )
    ax_b.errorbar(
        x + w / 2,
        lasso_med,
        yerr=lasso_err,
        fmt="none",
        ecolor=COLORS["Spine"],
        elinewidth=0.85,
        capsize=2.5,
        zorder=4,
    )

    # Annotate % of 120 test segments improved for Lasso & Ridge
    for i in range(len(COMP_ORDER)):
        extra_l = 4.0 if i == 2 else 0.0  # stagger Gear Tank labels vertically
        dx_l = 0.05 if i == 2 else 0.0
        dx_r = -0.06 if i == 2 else 0.0
        top_l = max(lasso_p75[i], lasso_med[i]) + 2.2 + extra_l
        ax_b.text(
            x[i] + w / 2 + dx_l,
            top_l,
            f"{lasso_frac[i]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.7,
            fontweight="bold",
            color=COLORS["Lasso"],
        )
        # Annotate Ridge improved % neatly
        if ridge_med[i] < 0:
            bot_r = min(ridge_p25[i], ridge_med[i]) - 2.0
            ax_b.text(x[i] - w / 2 + dx_r, bot_r, f"{ridge_frac[i]:.1f}%", ha="center", va="top", fontsize=6.4, color=COLORS["Ridge"])
        else:
            top_r = max(ridge_p75[i], ridge_med[i]) + 2.2
            ax_b.text(x[i] - w / 2 + dx_r, top_r, f"{ridge_frac[i]:.1f}%", ha="center", va="bottom", fontsize=6.4, color=COLORS["Ridge"])

    ax_b.set_xticks(x)
    ax_b.set_xticklabels([COMP_LABELS[c].replace(" ", "\n") for c in COMP_ORDER], fontsize=7.4)
    ax_b.set_ylabel("Paired segment RMSE reduction (%)\n[median & IQR, 2023→2024]")
    ax_b.set_ylim(-44, 86)
    style_axis(ax_b, grid_axis="y")
    set_panel_title(ax_b, "(b)", "Cross-year gain: Ridge vs. Lasso")
    ax_b.legend(loc="upper right", fontsize=6.7, framealpha=0.94, handlelength=1.2)
    ax_b.set_xlabel("% labels = share of 120 blind 2024 segments improved", fontsize=6.4, color=COLORS["Subtext"], labelpad=4)

    paths = save_figure(fig, "Fig07_lag_spectra_and_cross_year_sparsity")
    return {
        "fig": "Fig. 7",
        "sources": [str(e2_csv), str(e3_json)],
        "counts": "233 excavation segments (lag spectra); 120 blind 2024 segments (Ridge vs Lasso 1-min)",
        "key_values": {
            "lasso_improved_pct": {COMP_LABELS[c]: round(f, 1) for c, f in zip(COMP_ORDER, lasso_frac)},
            "lasso_median_drop_pct": {COMP_LABELS[c]: round(m, 2) for c, m in zip(COMP_ORDER, lasso_med)},
            "ridge_median_drop_pct": {COMP_LABELS[c]: round(m, 2) for c, m in zip(COMP_ORDER, ridge_med)},
        },
        "outputs": {k: str(v) for k, v in paths.items()},
    }


# =============================================================================
# FIG. 8: 120-Segment Blind Test Error Distributions & Paired Significance
# =============================================================================
def build_fig8() -> dict[str, Any]:
    ps_dir = KRTD_RESULTS_DIR / "per_segment"
    model_files = {
        "Persistence": ps_dir / "B0_persistence_per_segment_rmse.csv",
        "HGB": ps_dir / "B1_hgb_per_segment_rmse.csv",
        "GRU": ps_dir / "B2_gru_per_segment_rmse.csv",
        "M3": ps_dir / "M3_v2_per_segment_rmse.csv",
        "KRTD-Net": ps_dir / "M4_v2_per_segment_rmse.csv",
    }
    dfs = {name: pd.read_csv(p) for name, p in model_files.items()}

    # Layout: 190 mm x 88 mm, width ratio 1.25 : 1
    fig = plt.figure(figsize=fig_size_mm(190.0, 88.0))
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.25, 1.0], wspace=0.28)
    left_gs = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[0], wspace=0.30, hspace=0.40)

    # (a) 2x2 per-segment RMSE boxplots across 120 blind test segments (15-min horizon)
    horizon_box = 15
    box_models = ["Persistence", "HGB", "GRU", "M3", "KRTD-Net"]
    box_colors = [COLORS["Persistence"], COLORS["HGB"], COLORS["GRU"], COLORS["M3"], COLORS["KRTD-Net"]]

    for idx, comp in enumerate(COMP_ORDER):
        ax = fig.add_subplot(left_gs[idx // 2, idx % 2])
        data = []
        for m in box_models:
            sub = dfs[m][(dfs[m]["component"] == comp) & (dfs[m]["horizon"] == horizon_box)].sort_values("seg_id")
            data.append(sub["rmse"].to_numpy())

        bp = ax.boxplot(
            data,
            positions=np.arange(len(box_models)),
            widths=0.55,
            patch_artist=True,
            showfliers=True,
            flierprops=dict(marker="o", markersize=1.9, markerfacecolor="#64748B", markeredgecolor="none", alpha=0.35),
            medianprops=dict(color="#0F172A", linewidth=1.25),
            whiskerprops=dict(color=COLORS["Spine"], linewidth=0.75),
            capprops=dict(color=COLORS["Spine"], linewidth=0.75),
        )
        for patch, col in zip(bp["boxes"], box_colors):
            patch.set_facecolor(col)
            patch.set_alpha(0.78)
            patch.set_edgecolor(COLORS["Spine"])
            patch.set_linewidth(0.7)

        ax.set_xticks(np.arange(len(box_models)))
        if idx // 2 == 1:
            ax.set_xticklabels(["Pers.", "HGB", "GRU", "M3", "KRTD-\nNet"], fontsize=6.6)
        else:
            ax.set_xticklabels([])
        ax.set_title(COMP_LABELS[comp], loc="left", fontsize=8.1, fontweight="bold", pad=3.0)
        if idx % 2 == 0:
            ax.set_ylabel("RMSE (°C)", fontsize=7.8)
        style_axis(ax, grid_axis="y")
        if idx == 0:
            add_panel_tag(ax, f"(a) Per-segment RMSE (120 blind segs, {horizon_box} min)", x=-0.18, y=1.18)

    # (b) Diverging heatmap: Median paired RMSE reduction (%) of KRTD-Net vs GRU & HGB
    ax_h = fig.add_subplot(outer[1])
    horizons = [5, 15, 30]
    refs = ["GRU", "HGB"]
    mat = np.zeros((len(COMP_ORDER), 6), dtype=np.float64)
    pmat = np.ones((len(COMP_ORDER), 6), dtype=np.float64)
    col_labels = ["5m", "15m", "30m", "5m", "15m", "30m"]

    df_m4 = dfs["KRTD-Net"]
    for r_i, comp in enumerate(COMP_ORDER):
        c_i = 0
        for ref_name in refs:
            df_ref = dfs[ref_name]
            for h in horizons:
                a = df_m4[(df_m4["component"] == comp) & (df_m4["horizon"] == h)].sort_values("seg_id")
                b = df_ref[(df_ref["component"] == comp) & (df_ref["horizon"] == h)].sort_values("seg_id")
                merged = pd.merge(a[["seg_id", "rmse"]], b[["seg_id", "rmse"]], on="seg_id", suffixes=("_m4", "_ref"))
                rel_drop = (1.0 - merged["rmse_m4"] / merged["rmse_ref"]) * 100.0
                med_drop = float(np.median(rel_drop))
                diff = merged["rmse_ref"] - merged["rmse_m4"]
                _, p_two = stats.wilcoxon(diff, alternative="two-sided")
                mat[r_i, c_i] = med_drop
                pmat[r_i, c_i] = float(p_two)
                c_i += 1

    # RdBu: positive = deep blue/teal (KRTD-Net better), negative = brick red
    im = ax_h.imshow(mat, cmap="RdBu", vmin=-55, vmax=55, aspect="auto")
    ax_h.axvline(2.5, color="#0F172A", linewidth=1.35)

    for r_i in range(len(COMP_ORDER)):
        for c_i in range(6):
            val = mat[r_i, c_i]
            pv = pmat[r_i, c_i]
            stars = "***" if pv < 1e-3 else ("**" if pv < 1e-2 else ("*" if pv < 0.05 else ""))
            txt_col = "white" if abs(val) >= 26.0 else "#0F172A"
            ax_h.text(
                c_i,
                r_i,
                f"{val:+.1f}%\n{stars}" if stars else f"{val:+.1f}%",
                ha="center",
                va="center",
                fontsize=6.5,
                fontweight="bold" if abs(val) >= 10 else "normal",
                color=txt_col,
                linespacing=0.95,
            )

    ax_h.set_xticks(np.arange(6))
    ax_h.set_xticklabels(col_labels, fontsize=7.4)
    ax_h.set_yticks(np.arange(len(COMP_ORDER)))
    ax_h.set_yticklabels([COMP_LABELS[c] for c in COMP_ORDER], fontsize=7.6)
    ax_h.text(1.0, -0.60, "vs. GRU", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=COLORS["Text"])
    ax_h.text(4.0, -0.60, "vs. HGB", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=COLORS["Text"])
    ax_h.set_ylim(len(COMP_ORDER) - 0.5, -0.5)
    for sp in ax_h.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.7)
        sp.set_color(COLORS["Spine"])
    set_panel_title(ax_h, "(b)", "Paired RMSE reduction (%)", pad=22.0)

    cbar = fig.colorbar(im, ax=ax_h, fraction=0.048, pad=0.03)
    cbar.set_label("Median reduction (%)", fontsize=7.4)
    cbar.ax.tick_params(labelsize=7.0)
    ax_h.set_xlabel("* p<0.05, ** p<0.01, *** p<0.001 (Wilcoxon)", fontsize=6.6, color=COLORS["Subtext"], labelpad=4)

    paths = save_figure(fig, "Fig08_blind_test_distributions_and_wilcoxon")
    return {
        "fig": "Fig. 8",
        "sources": [str(p) for p in model_files.values()],
        "counts": "120 blind 2024 segments x 4 components x 3 horizons",
        "key_values": {
            "vs_GRU_30m_M3": f"{mat[1, 2]:+.2f}% (p={pmat[1, 2]:.2e})",
            "vs_HGB_15m_M3": f"{mat[1, 4]:+.2f}% (p={pmat[1, 4]:.2e})",
            "vs_HGB_5m_Hydr": f"{mat[3, 3]:+.2f}% (p={pmat[3, 3]:.2e})",
        },
        "outputs": {k: str(v) for k, v in paths.items()},
    }


# =============================================================================
# FIG. 9: Regime-Specific Error Growth & Multi-Seed Robustness
# =============================================================================
def build_fig9() -> dict[str, Any]:
    base_sum_p = KRTD_RESULTS_DIR / "baselines_summary.csv"
    v2_sum_p = KRTD_RESULTS_DIR / "krtd_v2_summary.csv"
    comb = pd.concat([pd.read_csv(base_sum_p), pd.read_csv(v2_sum_p)], ignore_index=True)

    # Layout: 190 mm x 80 mm, width ratio 1.12 : 1
    fig = plt.figure(figsize=fig_size_mm(190.0, 80.0))
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.12, 1.0], wspace=0.28)

    # (a) Macro-average Excavation MAE (solid) vs Transition MAE (dashed) across 5/15/30 min
    ax_a = fig.add_subplot(outer[0])
    horizons = [5, 15, 30]
    plot_models = [
        ("B0_Persistence", "Persistence", COLORS["Persistence"], "s"),
        ("B1_HGB", "HGB", COLORS["HGB"], "D"),
        ("B2_GRU", "GRU", COLORS["GRU"], "^"),
        ("M0_v2_BaseLumped", "M0", COLORS["M0"], "v"),
        ("M4_v2_KRTD_Net", "KRTD-Net", COLORS["KRTD-Net"], "o"),
    ]
    krtd_excav, krtd_trans = [], []
    for m_code, m_lbl, col, mk in plot_models:
        exc_vals, trn_vals = [], []
        for h in horizons:
            sub = comb[(comb["model"] == m_code) & (comb["horizon"] == h)]
            exc_vals.append(float(sub["excav_mae"].mean()))
            trn_vals.append(float(sub["trans_mae"].mean()))
        lw = 1.85 if m_lbl == "KRTD-Net" else 1.25
        ms = 4.6 if m_lbl == "KRTD-Net" else 3.6
        z = 5 if m_lbl == "KRTD-Net" else 3
        ax_a.plot(horizons, exc_vals, color=col, linestyle="-", marker=mk, linewidth=lw, markersize=ms, label=m_lbl, zorder=z)
        ax_a.plot(horizons, trn_vals, color=col, linestyle="--", marker=mk, linewidth=lw * 0.9, markersize=ms * 0.9, alpha=0.88, zorder=z)
        if m_lbl == "KRTD-Net":
            krtd_excav, krtd_trans = exc_vals, trn_vals

    # Annotate the transition gap at 30 min for KRTD-Net
    gap30 = krtd_trans[-1] - krtd_excav[-1]
    ax_a.annotate(
        "",
        xy=(30.7, krtd_trans[-1]),
        xytext=(30.7, krtd_excav[-1]),
        arrowprops=dict(arrowstyle="<->", color=COLORS["KRTD-Net"], lw=1.1),
    )
    ax_a.text(
        31.2,
        (krtd_trans[-1] + krtd_excav[-1]) / 2,
        f"Transition\ngap\n+{gap30:.2f}°C",
        va="center",
        ha="left",
        fontsize=6.7,
        fontweight="bold",
        color=COLORS["KRTD-Net"],
    )

    ax_a.set_xlim(3.5, 36.5)
    ax_a.set_xticks(horizons)
    ax_a.set_xticklabels(["5 min", "15 min", "30 min"])
    ax_a.set_xlabel("Prediction horizon $H$")
    ax_a.set_ylabel("Macro-average MAE (°C)")
    style_axis(ax_a, grid_axis="y")
    set_panel_title(ax_a, "(a)", "Regime-specific error growth")

    # Legend for models + style key
    leg1 = ax_a.legend(loc="upper left", fontsize=6.9, ncol=2, framealpha=0.92, handlelength=1.4)
    ax_a.add_artist(leg1)
    h_solid = plt.Line2D([0], [0], color=COLORS["Spine"], linestyle="-", lw=1.3, label="Excavation")
    h_dash = plt.Line2D([0], [0], color=COLORS["Spine"], linestyle="--", lw=1.3, label="Transition")
    ax_a.legend(handles=[h_solid, h_dash], loc="lower right", fontsize=6.8, framealpha=0.92)

    # (b) 2x2 multi-seed stability (30-min RMSE mean +/- std across 3 seeds)
    right_gs = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[1], wspace=0.34, hspace=0.44)
    seed_models = [
        ("B2_GRU", "GRU", COLORS["GRU"]),
        ("M2_v2_RegimeDecay", "M2", COLORS["M2"]),
        ("M3_v2_NoKG_Coupling", "M3", COLORS["M3"]),
        ("M4_v2_KRTD_Net", "KRTD-Net", COLORS["KRTD-Net"]),
    ]
    std_summary = {}
    for idx, comp in enumerate(COMP_ORDER):
        ax = fig.add_subplot(right_gs[idx // 2, idx % 2])
        means, stds, cols, lbls = [], [], [], []
        for m_code, m_lbl, col in seed_models:
            row = comb[(comb["model"] == m_code) & (comb["component"] == comp) & (comb["horizon"] == 30)].iloc[0]
            means.append(float(row["overall_rmse"]))
            stds.append(float(row["overall_rmse_seed_std"]))
            cols.append(col)
            lbls.append(m_lbl)
        std_summary[COMP_LABELS[comp]] = {"GRU_std": round(stds[0], 4), "KRTD_std": round(stds[-1], 4)}

        xp = np.arange(len(seed_models))
        ax.bar(xp, means, width=0.56, color=cols, alpha=0.82, edgecolor=COLORS["Spine"], linewidth=0.65, zorder=3)
        ax.errorbar(xp, means, yerr=stds, fmt="none", ecolor="#0F172A", elinewidth=1.05, capsize=2.8, zorder=4)

        # Annotate ±std for GRU vs KRTD-Net directly above bars
        ymax = max(m + s for m, s in zip(means, stds))
        ax.set_ylim(0, ymax * 1.24)
        ax.text(0, means[0] + stds[0] + ymax * 0.03, f"±{stds[0]:.2f}", ha="center", va="bottom", fontsize=6.3, color=COLORS["Ridge"], fontweight="bold")
        ax.text(3, means[3] + stds[3] + ymax * 0.03, f"±{stds[3]:.2f}", ha="center", va="bottom", fontsize=6.3, color=COLORS["KRTD-Net"], fontweight="bold")

        ax.set_xlim(-0.62, 3.62)
        ax.set_xticks(xp)
        if idx // 2 == 1:
            ax.set_xticklabels(["GRU", "M2", "M3", "KRTD-\nNet"], fontsize=6.7)
        else:
            ax.set_xticklabels([])
        ax.set_title(COMP_LABELS[comp], loc="left", fontsize=8.0, fontweight="bold", pad=2.5)
        if idx % 2 == 0:
            ax.set_ylabel("30-m RMSE (°C)", fontsize=7.5)
        style_axis(ax, grid_axis="y")
        if idx == 0:
            add_panel_tag(ax, "(b) 3-seed stability (30-min RMSE ± std)", x=-0.22, y=1.20)

    paths = save_figure(fig, "Fig09_regime_error_growth_and_seed_stability")
    return {
        "fig": "Fig. 9",
        "sources": [str(base_sum_p), str(v2_sum_p)],
        "counts": "3 seeds [42, 1024, 2025] across 120 blind 2024 test segments",
        "key_values": {"KRTD_30m_transition_gap_C": round(gap30, 3), "seed_stds_30m": std_summary},
        "outputs": {k: str(v) for k, v in paths.items()},
    }


# =============================================================================
# FIG. 10: Learned Physical Dynamics & Sparse Residual Coupling Interpretability
# =============================================================================
def build_fig10() -> dict[str, Any]:
    import torch
    from krtd_exp.config import COMPONENT_CONFIG

    ckpt_path = KRTD_RESULTS_DIR / "checkpoints_v2_final" / "M4_v2_seed42.pt"
    meta_path = KRTD_RESULTS_DIR / "krtd_v2_meta.json"
    e1_csv = PILOT_RESULTS_DIR / "exp01_segments.csv"

    ckpt = torch.load(ckpt_path, map_location="cpu")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    e1 = pd.read_csv(e1_csv)

    m4_phys = meta["models"]["M4_v2_KRTD_Net"]["per_seed"][0]["physics"]["components"]

    # Layout: 190 mm x 110 mm; Left = 4 stacked lag kernels (a), Right = top heatmap (b) + bottom tau bars (c)
    fig = plt.figure(figsize=fig_size_mm(190.0, 110.0))
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.15], wspace=0.58)
    left_gs = gridspec.GridSpecFromSubplotSpec(4, 1, subplot_spec=outer[0], hspace=0.42)
    right_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], height_ratios=[1.65, 1.0], hspace=0.46)

    # (a) Learned causal heating lag kernels omega_{p,j,l}
    # Display order: M1 Motor, Hydr. Tank, Gear Tank, M3 Reducer (short -> long lag progression!)
    kernel_order = ["m1_motor", "hydraulic_oil_tank", "gear_oil_tank", "m3_reducer"]
    comp_to_p = {ck: i for i, ck in enumerate(COMP_ORDER)}
    line_palette = [COLORS["KRTD-Net"], COLORS["HGB"], COLORS["Y2023"], COLORS["Persistence"]]
    lags = np.arange(26)
    short_load_en = {
        "M1电机电流": "M1 Curr.",
        "M1电机扭矩": "M1 Torque",
        "刀盘扭矩": "Cutter Torque",
        "M3电机扭矩": "M3 Torque",
        "M3电机电流": "M3 Curr.",
        "推力": "Thrust",
        "推进泵压力": "Thrust Pump",
        "辅助系统压力": "Aux. Press.",
        "撑靴泵压力": "Gripper Pump",
    }

    for row_i, ck in enumerate(kernel_order):
        ax = fig.add_subplot(left_gs[row_i])
        p_idx = comp_to_p[ck]
        loads = COMPONENT_CONFIG[ck]["local_load_cols"]
        logits = ckpt[f"heat_modules.{p_idx}.lag_logits"]
        weights = torch.softmax(logits, dim=-1).numpy()

        for j, lcol in enumerate(loads):
            w_j = weights[j]
            pk = int(w_j.argmax())
            ax.plot(
                lags,
                w_j,
                color=line_palette[j % len(line_palette)],
                linewidth=1.3,
                label=f"{short_load_en.get(lcol, tr_channel(lcol))} ({pk}m)",
            )
            ax.scatter([pk], [w_j[pk]], color=line_palette[j % len(line_palette)], s=14, zorder=5)

        ax.set_xlim(0, 25)
        ax.set_xticks([0, 5, 10, 15, 20, 25])
        if row_i < 3:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Lag $\\ell$ (min)", fontsize=8.0)
        ax.set_ylabel("$\\omega$", fontsize=8.0)
        ax.set_title(COMP_LABELS[ck], loc="left", fontsize=7.9, fontweight="bold", pad=2.0)
        style_axis(ax, grid_axis="y")
        ax.legend(
            loc="upper right" if ck != "m3_reducer" else "upper left",
            fontsize=5.7,
            framealpha=0.90,
            handlelength=1.05,
            columnspacing=0.6,
            borderpad=0.18,
            ncol=1 if len(loads) <= 3 else 2,
        )
        if row_i == 0:
            add_panel_tag(ax, "(a) Learned causal heating lag kernels $\\omega_{p,j,\\ell}$", x=-0.16, y=1.22)

    # (b) Retained sparse residual associations (|a| > 0.01, seed 42)
    ax_b = fig.add_subplot(right_gs[0])
    # Collect all active edges with |weight| > 0.01
    active_sources = []
    edge_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for ck in COMP_ORDER:
        for e in m4_phys[ck]["top_edges"]:
            if abs(e["weight"]) > 0.01:
                src = e["source"]
                if src not in active_sources:
                    active_sources.append(src)
                edge_lookup[(src, ck)] = e

    # Sort auxiliary sources by max |weight| descending
    active_sources.sort(key=lambda s: max(abs(edge_lookup[(s, c)]["weight"]) for c in COMP_ORDER if (s, c) in edge_lookup), reverse=True)

    mat = np.full((len(active_sources), len(COMP_ORDER)), np.nan)
    for r_i, src in enumerate(active_sources):
        for c_i, ck in enumerate(COMP_ORDER):
            if (src, ck) in edge_lookup:
                mat[r_i, c_i] = edge_lookup[(src, ck)]["weight"]

    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad(color="#F8FAFC")
    im = ax_b.imshow(mat, cmap=cmap, vmin=-0.25, vmax=0.25, aspect="auto")

    for r_i, src in enumerate(active_sources):
        for c_i, ck in enumerate(COMP_ORDER):
            if (src, ck) in edge_lookup:
                e = edge_lookup[(src, ck)]
                w_val = e["weight"]
                lag_v = e["peak_lag_min"]
                star = "*" if e["prior_w"] >= 5.0 else ""
                txt_col = "white" if abs(w_val) >= 0.13 else "#0F172A"
                ax_b.text(
                    c_i,
                    r_i,
                    f"{w_val:+.3f}{star}\n({lag_v}m)",
                    ha="center",
                    va="center",
                    fontsize=6.2,
                    fontweight="bold" if abs(w_val) >= 0.05 else "normal",
                    color=txt_col,
                    linespacing=0.92,
                )
            else:
                ax_b.text(c_i, r_i, "—", ha="center", va="center", fontsize=6.5, color="#CBD5E1")

    ax_b.set_xticks(np.arange(len(COMP_ORDER)))
    ax_b.set_xticklabels([COMP_LABELS[c] for c in COMP_ORDER], fontsize=7.3)
    ax_b.set_yticks(np.arange(len(active_sources)))
    ax_b.set_yticklabels([tr_channel(s) for s in active_sources], fontsize=7.1)
    for sp in ax_b.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.7)
        sp.set_color(COLORS["Spine"])
    set_panel_title(ax_b, "(b)", "Retained sparse couplings ($|a|>0.01$)")
    cbar = fig.colorbar(im, ax=ax_b, fraction=0.045, pad=0.03)
    cbar.set_label("Weight $a_{jp}$", fontsize=7.3)
    cbar.ax.tick_params(labelsize=6.8)
    ax_b.set_xlabel("* retained under high prior penalty ($w=5.0$)", fontsize=6.4, color=COLORS["Subtext"], labelpad=3)

    # (c) Consistency between field relaxation tau_p and learned baseline tau_p
    ax_c = fig.add_subplot(right_gs[1])
    tau_comps = ["m1_motor", "m3_reducer", "gear_oil_tank"]
    field_taus = [
        float(e1[(e1["component"] == c) & (e1["well_identified"] == True)]["tau_p_min"].median())
        for c in tau_comps
    ]
    learned_taus = [float(m4_phys[c]["tau_base_min"]) for c in tau_comps]

    yp = np.arange(len(tau_comps))
    bh = 0.34
    ax_c.barh(yp - bh / 2, field_taus, height=bh, color=COLORS["Y2023"], alpha=0.82, edgecolor=COLORS["Spine"], linewidth=0.6, label="Field shutdown median")
    ax_c.barh(yp + bh / 2, learned_taus, height=bh, color=COLORS["KRTD-Net"], alpha=0.88, edgecolor=COLORS["Spine"], linewidth=0.6, label="Learned baseline $\\tau_p$")

    for i, (ft, lt) in enumerate(zip(field_taus, learned_taus)):
        ax_c.text(ft + 2.2, i - bh / 2, f"{ft:.1f}m", va="center", ha="left", fontsize=7.0, color=COLORS["Y2023"], fontweight="bold")
        ax_c.text(lt + 2.2, i + bh / 2, f"{lt:.1f}m", va="center", ha="left", fontsize=7.0, color=COLORS["KRTD-Net"], fontweight="bold")

    ax_c.set_yticks(yp)
    ax_c.set_yticklabels([COMP_LABELS[c] for c in tau_comps], fontsize=7.5)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 152)
    ax_c.set_xlabel("Thermal time constant $\\tau_p$ (min)")
    style_axis(ax_c, grid_axis="x")
    set_panel_title(ax_c, "(c)", "Field vs. learned baseline $\\tau_p$")
    ax_c.legend(loc="upper right", fontsize=6.6, framealpha=0.92)

    paths = save_figure(fig, "Fig10_learned_physics_and_sparse_couplings")
    return {
        "fig": "Fig. 10",
        "sources": [str(ckpt_path), str(meta_path), str(e1_csv)],
        "counts": f"4 lag kernel modules (26 lags each); {len(active_sources)} retained auxiliary channels ({len(edge_lookup)} edges); 3 tau_p pairs",
        "key_values": {
            "field_tau_p": {COMP_LABELS[c]: round(v, 1) for c, v in zip(tau_comps, field_taus)},
            "learned_tau_p": {COMP_LABELS[c]: round(v, 1) for c, v in zip(tau_comps, learned_taus)},
        },
        "outputs": {k: str(v) for k, v in paths.items()},
    }


# =============================================================================
# FIG. 11: Zero-Retraining Conditional Scenario Simulation Quantitative Gains
# =============================================================================
def build_fig11() -> dict[str, Any]:
    base_sum_p = KRTD_RESULTS_DIR / "baselines_summary.csv"
    v2_sum_p = KRTD_RESULTS_DIR / "krtd_v2_summary.csv"
    orc_sum_p = KRTD_RESULTS_DIR / "krtd_v2_oracle_summary.csv"

    base_df = pd.read_csv(base_sum_p)
    v2_df = pd.read_csv(v2_sum_p)
    orc_df = pd.read_csv(orc_sum_p)

    horizons = [5, 15, 30]
    models = [
        ("M0_v2_BaseLumped", "M0", COLORS["M0"], "#64748B"),
        ("M2_v2_RegimeDecay", "M2", "#94A3B8", "#334155"),
        ("M4_v2_KRTD_Net", "KRTD-Net", COLORS["KRTD-Net"], COLORS["KRTD-Net-Cond"]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=fig_size_mm(190.0, 78.0))
    fig.subplots_adjust(wspace=0.30, top=0.79, bottom=0.16)

    panels = [
        ("(a)", "Macro-average RMSE", "overall_rmse", None, "RMSE (°C)"),
        ("(b)", "M1 Motor RMSE", "overall_rmse", "m1_motor", "RMSE (°C)"),
        ("(c)", "Transition-period MAE", "trans_mae", None, "MAE (°C)"),
    ]

    key_drops = {}
    x = np.arange(len(horizons))
    w = 0.125
    offsets = [-2.5 * w, -1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w, 2.5 * w]

    for ax, (tag, title, metric, comp_filter, ylabel) in zip(axes, panels):
        def _get_val(df: pd.DataFrame, m_name: str, h: int) -> float:
            sub = df[(df["model"] == m_name) & (df["horizon"] == h)]
            if comp_filter is not None:
                sub = sub[sub["component"] == comp_filter]
            return float(sub[metric].mean())

        ymax = 0.0
        hgb_vals = [_get_val(base_df, "B1_HGB", h) for h in horizons]
        ymax = max(ymax, max(hgb_vals))

        for m_i, (m_code, m_lbl, col_pure, col_cond) in enumerate(models):
            pure_v = [_get_val(v2_df, m_code, h) for h in horizons]
            cond_v = [_get_val(orc_df, f"{m_code}_Oracle", h) for h in horizons]
            ymax = max(ymax, max(pure_v), max(cond_v))

            off_p = offsets[2 * m_i]
            off_c = offsets[2 * m_i + 1]
            ax.bar(
                x + off_p,
                pure_v,
                width=w * 0.92,
                color=col_pure,
                alpha=0.55 if m_lbl != "KRTD-Net" else 0.78,
                edgecolor=COLORS["Spine"],
                linewidth=0.55,
                label=f"{m_lbl} (Pure)" if ax is axes[0] else None,
                zorder=3,
            )
            ax.bar(
                x + off_c,
                cond_v,
                width=w * 0.92,
                color=col_cond,
                alpha=0.92,
                edgecolor=COLORS["Spine"],
                linewidth=0.55,
                hatch="///",
                label=f"{m_lbl} (Cond.)" if ax is axes[0] else None,
                zorder=3,
            )

            if m_lbl == "KRTD-Net":
                drops = [(1.0 - c / p) * 100.0 for p, c in zip(pure_v, cond_v)]
                key_drops[title] = [round(-d, 1) for d in drops]
                for hi, (pv, cv, dr) in enumerate(zip(pure_v, cond_v, drops)):
                    ax.text(
                        x[hi] + off_c,
                        max(pv, cv, hgb_vals[hi]) + ymax * 0.04,
                        f"−{dr:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=6.5,
                        fontweight="bold",
                        color=COLORS["KRTD-Net-Cond"],
                    )

        # Reference marker + dashed segment for Pure HGB per horizon
        for hi, hv in enumerate(hgb_vals):
            ax.plot(
                [x[hi] - 3.1 * w, x[hi] + 3.1 * w],
                [hv, hv],
                color=COLORS["HGB"],
                linestyle="--",
                linewidth=1.15,
                zorder=5,
                label="HGB (Pure ref.)" if (ax is axes[0] and hi == 0) else None,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(["5 min", "15 min", "30 min"], fontsize=7.6)
        ax.set_xlabel("Horizon $H$", fontsize=8.0)
        ax.set_ylabel(ylabel, fontsize=8.0)
        ax.set_ylim(0, ymax * 1.24)
        style_axis(ax, grid_axis="y")
        set_panel_title(ax, tag, title, pad=5.0)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=4,
        fontsize=6.9,
        frameon=True,
        columnspacing=0.9,
        handlelength=1.4,
    )

    paths = save_figure(fig, "Fig11_conditional_scenario_simulation_gains")
    return {
        "fig": "Fig. 11",
        "sources": [str(base_sum_p), str(v2_sum_p), str(orc_sum_p)],
        "counts": "3 seeds [42, 1024, 2025] x 120 blind 2024 segments (Pure vs Conditional zero-retraining)",
        "key_values": {"KRTD_cond_drops_pct": key_drops},
        "outputs": {k: str(v) for k, v in paths.items()},
    }


# =============================================================================
# FIG. 12: Typical 2024 Transition Segment 30-min Real Trajectory (Climax)
# =============================================================================
def build_fig12() -> dict[str, Any]:
    import torch
    from krtd_exp.config import GRU_SEEDS, HISTORY_LEN
    from krtd_exp.dataset import build_dataset
    from krtd_exp.models.krtd_net_v2 import (
        V2_FINAL_CONFIGS,
        GPUKRTDv2Split,
        KRTDNetV2,
        build_krtd_v2_feature_spec,
        forward_v2_oracle,
    )

    ds = build_dataset()
    spec = build_krtd_v2_feature_spec(ds)
    device = torch.device("cpu")
    gpu_test = GPUKRTDv2Split(ds.test, spec, HISTORY_LEN, device=device)

    # Verified real 2024 blind test transition anchor: seg_id=1524, ti=863 (sample_idx=49734)
    sample_idx = 49734
    si = int(ds.test.sample_seg_idx[sample_idx])
    ti = int(ds.test.sample_t[sample_idx])
    seg_id = int(ds.test.seg_ids[si])
    arr_raw = ds.test.seg_arrays_raw[si]

    # Run 3-seed average Pure & Conditional 30-step rollouts directly from trained checkpoints
    m4_cfg = [c for c in V2_FINAL_CONFIGS if c.name == "M4_v2_KRTD_Net"][0]
    idx_t = torch.tensor([sample_idx], dtype=torch.long)
    batch_p = gpu_test.get_pure_batch(idx_t, is_train=False)
    t_h, w_a, c_c, s_h, u_h, x_e = batch_p[:6]
    t_h2, w_f, c_f, u_b, x_b = gpu_test.get_oracle_batch(idx_t)

    z_pure_seeds, z_cond_seeds = [], []
    ckpt_paths = []
    for seed in GRU_SEEDS:
        cp = KRTD_RESULTS_DIR / "checkpoints_v2_final" / f"M4_v2_seed{seed}.pt"
        ckpt_paths.append(str(cp))
        model = KRTDNetV2(m4_cfg, spec).to(device)
        model.load_state_dict(torch.load(cp, map_location=device))
        model.eval()
        with torch.no_grad():
            z_pure_seeds.append(model(t_h, w_a, c_c, s_h, u_h, x_e)[0].numpy())
            z_cond_seeds.append(forward_v2_oracle(model, t_h2, w_f, c_f, u_b, x_b)[0].numpy())

    z_pure = np.mean(z_pure_seeds, axis=0)  # (30, 4)
    z_cond = np.mean(z_cond_seeds, axis=0)  # (30, 4)

    # Load HGB Pure predictions at H = 5, 15, 30 min
    hgb_path = KRTD_RESULTS_DIR / "predictions" / "B1_hgb_test_preds.npz"
    hgb_pred = np.load(hgb_path)["y_pred"][sample_idx]  # (4, 3)

    # Window: [-30, +30] min relative to forecast anchor t0
    pre_len = 30
    post_len = 30
    t_rel = np.arange(-pre_len, post_len + 1)
    t_fut = np.arange(0, post_len + 1)
    t_hgb = np.array([0, 5, 15, 30])

    gt_win = arr_raw[ti - pre_len : ti + post_len + 1, :4]  # (61, 4)
    excav_col = ds.feature_cols.index("掘进状态")
    curr_col = ds.feature_cols.index("M1电机电流")
    inlet_col = ds.feature_cols.index("内循环进水温度")

    excav_win = arr_raw[ti - pre_len : ti + post_len + 1, excav_col]
    curr_win = arr_raw[ti - pre_len : ti + post_len + 1, curr_col]
    inlet_win = arr_raw[ti - pre_len : ti + post_len + 1, inlet_col]

    # Figure: 190 mm x 134 mm, 5 shared-x rows (1 : 1 : 1 : 1 : 0.88)
    fig = plt.figure(figsize=fig_size_mm(190.0, 134.0))
    gs = gridspec.GridSpec(5, 1, figure=fig, height_ratios=[1.0, 1.0, 1.0, 1.0, 0.88], hspace=0.16)
    axes = [fig.add_subplot(gs[i]) for i in range(5)]

    # Helper to shade Excavation vs Shutdown cleanly
    def _shade_regimes(ax):
        in_exc = excav_win >= 0.5
        start = 0
        for k in range(1, len(t_rel) + 1):
            if k == len(t_rel) or in_exc[k] != in_exc[start]:
                x0 = t_rel[start] - 0.5 if start > 0 else t_rel[0]
                x1 = t_rel[k - 1] + 0.5 if k < len(t_rel) else t_rel[-1]
                col = COLORS["Excavation"] if in_exc[start] else COLORS["Shutdown"]
                alp = 0.48 if in_exc[start] else 0.72
                ax.axvspan(x0, x1, color=col, alpha=alp, zorder=0, linewidth=0)
                start = k
        ax.axvline(0, color="#334155", linestyle="-.", linewidth=1.05, zorder=2)

    panel_tags = ["(a)", "(b)", "(c)", "(d)", "(e)"]
    rmses_report = {}

    for p_i, comp in enumerate(COMP_ORDER):
        ax = axes[p_i]
        _shade_regimes(ax)

        y_gt = gt_win[:, p_i]
        y_t0 = y_gt[pre_len]
        y_pure_curve = np.concatenate([[y_t0], z_pure[:, p_i]])
        y_cond_curve = np.concatenate([[y_t0], z_cond[:, p_i]])
        y_hgb_pts = np.concatenate([[y_t0], hgb_pred[p_i]])

        rmse_p = float(np.sqrt(np.mean((z_pure[:, p_i] - y_gt[pre_len + 1 :]) ** 2)))
        rmse_c = float(np.sqrt(np.mean((z_cond[:, p_i] - y_gt[pre_len + 1 :]) ** 2)))
        rmses_report[COMP_LABELS[comp]] = {"pure_30m_traj_rmse": round(rmse_p, 2), "cond_30m_traj_rmse": round(rmse_c, 2)}

        ax.plot(t_rel, y_gt, color=COLORS["GT"], linewidth=1.6, linestyle="-", label="Ground Truth", zorder=4)
        ax.plot(t_hgb, y_hgb_pts, color=COLORS["HGB"], linewidth=1.25, linestyle="--", marker="D", markersize=3.8, label="HGB (Pure)", zorder=5)
        ax.plot(t_fut, y_pure_curve, color=COLORS["KRTD-Net"], linewidth=1.35, linestyle="--", label="KRTD-Net (Pure)", zorder=6)
        ax.plot(t_fut, y_cond_curve, color=COLORS["KRTD-Net-Cond"], linewidth=1.75, linestyle="-", label="KRTD-Net (Conditional)", zorder=7)

        ax.set_ylabel(f"{COMP_LABELS[comp]}\n(°C)", fontsize=7.6)
        ax.set_xlim(-pre_len, post_len)
        all_y = np.concatenate([y_gt, y_pure_curve, y_cond_curve, y_hgb_pts])
        ylo, yhi = float(np.min(all_y)), float(np.max(all_y))
        yspan = max(yhi - ylo, 0.3)
        ax.set_ylim(ylo - 0.14 * yspan, yhi + 0.34 * yspan)
        ax.tick_params(axis="x", labelbottom=False)
        style_axis(ax, grid_axis="y")

        # Compact inline panel tag + trajectory RMSE annotation in clean headroom
        ax.text(0.012, 0.92, f"{panel_tags[p_i]} {COMP_LABELS[comp]}", transform=ax.transAxes, fontsize=8.0, fontweight="bold", va="top", ha="left")
        ax.text(
            0.988,
            0.92,
            f"30-min traj. RMSE: Pure {rmse_p:.2f}°C → Cond. {rmse_c:.2f}°C",
            transform=ax.transAxes,
            fontsize=6.8,
            va="top",
            ha="right",
            color=COLORS["KRTD-Net-Cond"],
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
        )

        if p_i == 0:
            y0_lim, y1_lim = ax.get_ylim()
            ax.text(-15, y0_lim + (y1_lim - y0_lim) * 0.07, "Excavation", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#92400E")
            ax.text(17, y0_lim + (y1_lim - y0_lim) * 0.07, "Shutdown", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#475569")
            ax.text(-0.9, y0_lim + (y1_lim - y0_lim) * 0.07, "Anchor $t_0$", ha="right", va="bottom", fontsize=6.8, color="#334155", fontweight="bold")

    # Row 5: Exogenous inputs (M1 Motor Current + Inner Water Inlet Temp)
    ax5 = axes[4]
    _shade_regimes(ax5)
    l1 = ax5.plot(t_rel, curr_win, color=COLORS["KRTD-Net"], linewidth=1.4, label="M1 Motor Current (A)", zorder=4)
    ax5.fill_between(t_rel, 0, curr_win, color=COLORS["KRTD-Net"], alpha=0.12, zorder=2)
    ax5.set_ylim(-10, float(np.max(curr_win)) * 1.38)
    ax5.set_ylabel("M1 Current\n(A)", fontsize=7.5, color=COLORS["KRTD-Net"])
    ax5.tick_params(axis="y", labelcolor=COLORS["KRTD-Net"])
    ax5.set_xlim(-pre_len, post_len)
    ax5.set_xlabel("Time relative to forecast anchor $t_0$ (min)", fontsize=8.3)
    style_axis(ax5, grid_axis="y", hide_top_right=False)
    ax5.spines["top"].set_visible(False)

    ax5_r = ax5.twinx()
    l2 = ax5_r.plot(t_rel, inlet_win, color=COLORS["Y2023"], linewidth=1.35, linestyle="--", label="Inner Water Inlet (°C)", zorder=5)
    in_lo, in_hi = float(np.min(inlet_win)), float(np.max(inlet_win))
    in_sp = max(in_hi - in_lo, 1.0)
    ax5_r.set_ylim(in_lo - 0.15 * in_sp, in_hi + 0.36 * in_sp)
    ax5_r.set_ylabel("Cooling inlet\n(°C)", fontsize=7.5, color=COLORS["Y2023"])
    ax5_r.tick_params(axis="y", labelcolor=COLORS["Y2023"])
    ax5_r.spines["top"].set_visible(False)
    ax5_r.spines["right"].set_linewidth(0.8)
    ax5_r.spines["right"].set_color(COLORS["Y2023"])

    ax5.text(0.012, 0.92, "(e) Synchronized exogenous load & cooling inputs", transform=ax5.transAxes, fontsize=8.0, fontweight="bold", va="top", ha="left")
    lines_5 = l1 + l2
    ax5.legend(lines_5, [ln.get_label() for ln in lines_5], loc="lower left", fontsize=6.6, framealpha=0.92, ncol=2)

    # Top figure-level legend for rows 1-4
    handles, labels = axes[0].get_legend_handles_labels()
    p_exc = mpatches.Patch(facecolor=COLORS["Excavation"], alpha=0.65, edgecolor="#CBD5E1", label="Excavation")
    p_shu = mpatches.Patch(facecolor=COLORS["Shutdown"], alpha=0.9, edgecolor="#CBD5E1", label="Shutdown")
    fig.legend(
        handles + [p_exc, p_shu],
        labels + ["Excavation", "Shutdown"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.992),
        ncol=6,
        fontsize=6.9,
        frameon=True,
        columnspacing=0.8,
        handlelength=1.4,
    )
    fig.subplots_adjust(top=0.935, bottom=0.065)

    paths = save_figure(fig, "Fig12_transition_trajectory_case_study")
    return {
        "fig": "Fig. 12",
        "sources": ckpt_paths + [str(hgb_path), str(KRTD_EXP_DIR / "cache" / "active_segments_233.pkl")],
        "counts": f"2024 blind test seg_id={seg_id}, anchor t_idx={ti} (sample_idx={sample_idx}), 61-min window [-30, +30], 3-seed avg",
        "key_values": rmses_report,
        "outputs": {k: str(v) for k, v in paths.items()},
    }


BUILDERS = {
    5: build_fig5,
    6: build_fig6,
    7: build_fig7,
    8: build_fig8,
    9: build_fig9,
    10: build_fig10,
    11: build_fig11,
    12: build_fig12,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate AEI Section 4 publication figures (Fig. 5 - Fig. 12).")
    parser.add_argument(
        "--figs",
        nargs="+",
        default=["all"],
        help="Figure numbers to generate (e.g. --figs 5 6 7 or --figs all)",
    )
    args = parser.parse_args()
    apply_aei_style()

    if "all" in args.figs:
        fig_nums = sorted(BUILDERS.keys())
    else:
        fig_nums = [int(x) for x in args.figs]

    print(f"Output directory: {OUT_DIR}")
    for num in fig_nums:
        if num not in BUILDERS:
            print(f"[SKIP] Fig. {num} not yet implemented.")
            continue
        info = BUILDERS[num]()
        print(f"\n=== {info['fig']} ===")
        print(f"  Sources : {info['sources']}")
        print(f"  Counts  : {info['counts']}")
        print(f"  Values  : {info['key_values']}")
        print(f"  Outputs : {info['outputs']['png']}")


if __name__ == "__main__":
    main()
