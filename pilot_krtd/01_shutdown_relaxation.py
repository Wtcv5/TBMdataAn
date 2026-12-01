"""Experiment 01: Shutdown Thermal Dynamics Identification on TBM10.

Extracts continuous shutdown cooling segments (>= 60 min, delta_T >= 2.0 C,
no interpolation across >60s gaps), fits first-order exponential relaxation
T(t) = b_p + (T_0 - b_p) * exp(-t / tau_p) using true elapsed time t (minutes),
and evaluates parameter distributions, fit quality, cooling-regime stratification,
and correlations between fitted equilibrium b_p and cooling water temperatures.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import mannwhitneyu, pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = REPO_ROOT / "TBMData" / "TBMData"
OUT_DIR = Path(__file__).resolve().parent / "results"

QUARANTINED_FILES = {
    ("TBM10-2023-6f-伯舒拉岭左线", "tbm_data (31).csv"),
    ("TBM10-2023-6f-伯舒拉岭左线", "tbm_data (32).csv"),
}

TARGET_COMPONENTS = {
    "hydraulic_oil_tank": "液压油箱温度",
    "gear_oil_tank": "齿轮油箱温度",
    "m1_motor": "M1电机温度",
    "m3_reducer": "M3减速机温度",
}

REQUIRED_COLS = [
    "运行时间-time",
    "掘进状态",
    "刀盘实际转速",
    "刀盘扭矩",
    "推力",
    "推进速度",
    "M1电机电流",
    "M3电机电流",
    "液压油箱温度",
    "齿轮油箱温度",
    "M1电机温度",
    "M3减速机温度",
    "内循环水泵运行",
    "内循环流量",
    "外水进水流量",
    "内循环进水温度",
    "外水进水温度",
]

MAX_GAP_SECONDS = 60.0
MIN_DURATION_MIN = 60.0
MIN_TEMP_DROP_C = 2.0
MIN_POINTS = 30
TAU_MIN_MIN = 1.0
TAU_MAX_MIN = 2000.0


def load_tbm10_data() -> pd.DataFrame:
    """Load required columns from all non-quarantined TBM10 CSV files."""
    tbm10_dirs = sorted(p for p in RAW_ROOT.glob("TBM10*") if p.is_dir())
    req_set = set(REQUIRED_COLS)
    frames = []
    skipped = 0
    loaded = 0

    for d in tbm10_dirs:
        for csv_path in sorted(d.glob("*.csv")):
            if (d.name, csv_path.name) in QUARANTINED_FILES:
                skipped += 1
                continue
            df = pd.read_csv(
                csv_path,
                usecols=lambda c: str(c).strip() in req_set,
                low_memory=False,
            )
            df.columns = [str(c).strip() for c in df.columns]
            for col in REQUIRED_COLS:
                if col not in df.columns:
                    df[col] = np.nan
            df["source_dir"] = d.name
            frames.append(df[REQUIRED_COLS + ["source_dir"]])
            loaded += 1

    print(f"Loaded {loaded} CSV files (excluded {skipped} quarantined files).")
    full = pd.concat(frames, ignore_index=True)

    full["timestamp"] = pd.to_datetime(full["运行时间-time"], errors="coerce")
    full = full.dropna(subset=["timestamp"]).sort_values("timestamp")
    before_dedup = len(full)
    full = full.drop_duplicates(subset=["timestamp"], keep="first").reset_index(drop=True)
    print(f"Total rows: {len(full)} (dropped {before_dedup - len(full)} duplicate timestamps).")

    for col in REQUIRED_COLS:
        if col != "运行时间-time":
            full[col] = pd.to_numeric(full[col], errors="coerce")

    return full


def fit_exponential_relaxation(t_min: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Fit T(t) = b + (T0 - b) * exp(-t / tau) with nonlinear least squares."""
    y_start = float(y[0])
    y_end = float(y[-1])
    y_min = float(np.min(y))
    dur = float(t_min[-1])

    # Bounds: b in [0, y_start - 0.5], T0 in [y_start - 5, y_start + 5], tau in [1, 2000] min
    b_low = 0.0
    b_high = max(1.0, y_start - 0.5)
    t0_low = y_start - 5.0
    t0_high = y_start + 5.0

    # Multi-start initializations for tau to avoid local minima
    b_init = float(np.clip(y_end - 1.0, b_low + 0.1, b_high - 0.1))
    t0_init = float(np.clip(y_start, t0_low + 0.01, t0_high - 0.01))

    best_res = None
    for tau_init in (20.0, 60.0, 180.0, 500.0):
        x0 = np.array([b_init, t0_init, tau_init], dtype=float)

        def residuals(params: np.ndarray) -> np.ndarray:
            b, t0, tau = params
            return (b + (t0 - b) * np.exp(-t_min / tau)) - y

        res = least_squares(
            residuals,
            x0=x0,
            bounds=([b_low, t0_low, TAU_MIN_MIN], [b_high, t0_high, TAU_MAX_MIN]),
            method="trf",
            max_nfev=2000,
        )
        if best_res is None or res.cost < best_res.cost:
            best_res = res

    b_hat, t0_hat, tau_hat = [float(v) for v in best_res.x]
    y_pred = b_hat + (t0_hat - b_hat) * np.exp(-t_min / tau_hat)
    err = y - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else np.nan

    at_tau_bound = (tau_hat <= TAU_MIN_MIN + 0.5) or (tau_hat >= TAU_MAX_MIN - 10.0)
    at_b_bound = (b_hat <= b_low + 0.05) or (b_hat >= b_high - 0.05)

    return {
        "b_p": round(b_hat, 4),
        "T0_fit": round(t0_hat, 4),
        "tau_p_min": round(tau_hat, 4),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4) if not np.isnan(r2) else None,
        "at_tau_bound": bool(at_tau_bound),
        "at_b_bound": bool(at_b_bound),
        "well_identified": bool((not at_tau_bound) and (not at_b_bound)),
        "duration_over_tau": round(dur / tau_hat, 4),
    }


def summarize_quantiles(values: pd.Series) -> dict[str, Any]:
    s = values.dropna()
    if len(s) == 0:
        return {"count": 0}
    p25 = float(s.quantile(0.25))
    p50 = float(s.quantile(0.50))
    p75 = float(s.quantile(0.75))
    iqr = p75 - p25
    return {
        "count": int(len(s)),
        "mean": round(float(s.mean()), 4),
        "std": round(float(s.std(ddof=1)), 4) if len(s) > 1 else 0.0,
        "min": round(float(s.min()), 4),
        "p10": round(float(s.quantile(0.10)), 4),
        "p25": round(p25, 4),
        "p50": round(p50, 4),
        "p75": round(p75, 4),
        "p90": round(float(s.quantile(0.90)), 4),
        "max": round(float(s.max()), 4),
        "iqr": round(iqr, 4),
        "iqr_over_p50": round(iqr / p50, 4) if abs(p50) > 1e-9 else None,
    }


def safe_corr(x: pd.Series, y: pd.Series) -> dict[str, Any]:
    df = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(df) < 5 or df["x"].nunique() < 2 or df["y"].nunique() < 2:
        return {"n": int(len(df)), "pearson_r": None, "pearson_p": None, "spearman_rho": None, "spearman_p": None}
    pr, pp = pearsonr(df["x"], df["y"])
    sr, sp = spearmanr(df["x"], df["y"])
    return {
        "n": int(len(df)),
        "pearson_r": round(float(pr), 4),
        "pearson_p": float(f"{pp:.3e}"),
        "spearman_rho": round(float(sr), 4),
        "spearman_p": float(f"{sp:.3e}"),
    }


def run_experiment_01() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_tbm10_data()

    # Compute true delta_t and split continuous blocks at >60s gaps
    dt_s = df["timestamp"].diff().dt.total_seconds()
    df["dt_s"] = dt_s
    df["gap_break"] = (dt_s > MAX_GAP_SECONDS) | dt_s.isna()

    # Composite shutdown condition
    is_shutdown = (
        (df["掘进状态"] == 0)
        & (df["刀盘实际转速"] <= 0.1)
        & (df["刀盘扭矩"] <= 10.0)
        & (df["推力"] <= 10.0)
        & (df["推进速度"] <= 0.5)
        & (df["M1电机电流"] <= 5.0)
        & (df["M3电机电流"] <= 5.0)
    )
    df["is_shutdown"] = is_shutdown

    # Assign contiguous shutdown run IDs (broken by non-shutdown OR >60s gap)
    run_start = df["is_shutdown"] & ((~df["is_shutdown"].shift(1, fill_value=False)) | df["gap_break"])
    df["shutdown_run_id"] = np.where(df["is_shutdown"], run_start.cumsum(), 0)

    shutdown_df = df[df["shutdown_run_id"] > 0].copy()
    total_shutdown_runs = int(shutdown_df["shutdown_run_id"].nunique())
    print(f"Total contiguous shutdown runs (any duration): {total_shutdown_runs}")

    segment_records: list[dict[str, Any]] = []

    # Group by shutdown run
    for run_id, grp in shutdown_df.groupby("shutdown_run_id", sort=True):
        if len(grp) < MIN_POINTS:
            continue
        run_dur_min = (grp["timestamp"].iloc[-1] - grp["timestamp"].iloc[0]).total_seconds() / 60.0
        if run_dur_min < MIN_DURATION_MIN:
            continue

        for comp_key, col_name in TARGET_COMPONENTS.items():
            # Keep only valid target temperatures within this shutdown run
            sub = grp[grp[col_name].notna() & (grp[col_name] > -50.0) & (grp[col_name] < 200.0)].copy()
            if len(sub) < MIN_POINTS:
                continue

            # Ensure no >60s gap introduced by missing target temp values
            sub_dt = sub["timestamp"].diff().dt.total_seconds()
            sub_break = (sub_dt > MAX_GAP_SECONDS) | sub_dt.isna()
            sub["sub_id"] = sub_break.cumsum()

            for sub_id, seg in sub.groupby("sub_id", sort=True):
                if len(seg) < MIN_POINTS:
                    continue
                t0_ts = seg["timestamp"].iloc[0]
                t1_ts = seg["timestamp"].iloc[-1]
                dur_min = (t1_ts - t0_ts).total_seconds() / 60.0
                if dur_min < MIN_DURATION_MIN:
                    continue

                y = seg[col_name].to_numpy(dtype=float)
                t_start_val = float(y[0])
                t_end_val = float(y[-1])
                delta_t = t_start_val - t_end_val
                if delta_t < MIN_TEMP_DROP_C:
                    continue

                t_min = (seg["timestamp"] - t0_ts).dt.total_seconds().to_numpy(dtype=float) / 60.0
                fit = fit_exponential_relaxation(t_min, y)

                # Cooling & water temperature diagnostics for this segment
                inner_pump_ratio = float((seg["内循环水泵运行"] > 0).mean()) if seg["内循环水泵运行"].notna().any() else np.nan
                outer_water_ratio = float((seg["外水进水流量"] > 0).mean()) if seg["外水进水流量"].notna().any() else np.nan
                inner_flow_mean = float(seg["内循环流量"].mean()) if seg["内循环流量"].notna().any() else np.nan
                outer_flow_mean = float(seg["外水进水流量"].mean()) if seg["外水进水流量"].notna().any() else np.nan
                inner_inlet_temp_mean = float(seg["内循环进水温度"].mean()) if seg["内循环进水温度"].notna().any() else np.nan
                outer_inlet_temp_mean = float(seg["外水进水温度"].mean()) if seg["外水进水温度"].notna().any() else np.nan

                # Cooling stratum label
                if pd.isna(inner_pump_ratio) or pd.isna(outer_water_ratio):
                    cooling_stratum = "unknown"
                elif inner_pump_ratio >= 0.9 and outer_water_ratio >= 0.5:
                    cooling_stratum = "inner_ON_outer_ON"
                elif inner_pump_ratio >= 0.9 and outer_water_ratio < 0.1:
                    cooling_stratum = "inner_ON_outer_OFF"
                elif inner_pump_ratio >= 0.9:
                    cooling_stratum = "inner_ON_outer_MIX"
                elif inner_pump_ratio < 0.1:
                    cooling_stratum = "inner_OFF"
                else:
                    cooling_stratum = "inner_MIX"

                segment_records.append(
                    {
                        "component": comp_key,
                        "column": col_name,
                        "shutdown_run_id": int(run_id),
                        "sub_id": int(sub_id),
                        "year": int(t0_ts.year),
                        "start_time": t0_ts.strftime("%Y-%m-%d %H:%M:%S"),
                        "end_time": t1_ts.strftime("%Y-%m-%d %H:%M:%S"),
                        "duration_min": round(dur_min, 2),
                        "n_points": int(len(seg)),
                        "T_start": round(t_start_val, 4),
                        "T_end": round(t_end_val, 4),
                        "delta_T": round(delta_t, 4),
                        **fit,
                        "inner_pump_on_ratio": round(inner_pump_ratio, 4) if not np.isnan(inner_pump_ratio) else None,
                        "outer_water_on_ratio": round(outer_water_ratio, 4) if not np.isnan(outer_water_ratio) else None,
                        "inner_flow_mean": round(inner_flow_mean, 4) if not np.isnan(inner_flow_mean) else None,
                        "outer_flow_mean": round(outer_flow_mean, 4) if not np.isnan(outer_flow_mean) else None,
                        "inner_inlet_temp_mean": round(inner_inlet_temp_mean, 4) if not np.isnan(inner_inlet_temp_mean) else None,
                        "outer_inlet_temp_mean": round(outer_inlet_temp_mean, 4) if not np.isnan(outer_inlet_temp_mean) else None,
                        "cooling_stratum": cooling_stratum,
                    }
                )

    seg_df = pd.DataFrame(segment_records)
    seg_csv = OUT_DIR / "exp01_segments.csv"
    seg_df.to_csv(seg_csv, index=False, encoding="utf-8-sig")
    print(f"Saved {len(seg_df)} fitted cooling segments to {seg_csv}")

    # Build structured summary JSON
    summary: dict[str, Any] = {
        "config": {
            "excluded_files": [f"{d}/{f}" for d, f in sorted(QUARANTINED_FILES)],
            "max_gap_seconds": MAX_GAP_SECONDS,
            "min_duration_min": MIN_DURATION_MIN,
            "min_temp_drop_c": MIN_TEMP_DROP_C,
            "shutdown_rule": "掘进状态==0 & 刀盘实际转速<=0.1 & 刀盘扭矩<=10 & 推力<=10 & 推进速度<=0.5 & M1电机电流<=5 & M3电机电流<=5",
            "model": "T(t) = b_p + (T_0 - b_p) * exp(-t / tau_p), t in minutes",
            "tau_bounds_min": [TAU_MIN_MIN, TAU_MAX_MIN],
        },
        "dataset_stats": {
            "total_rows_after_clean": int(len(df)),
            "shutdown_rows": int(len(shutdown_df)),
            "shutdown_row_ratio_pct": round(100.0 * len(shutdown_df) / max(1, len(df)), 2),
            "total_contiguous_shutdown_runs": total_shutdown_runs,
        },
        "components": {},
    }

    for comp_key, col_name in TARGET_COMPONENTS.items():
        cdf = seg_df[seg_df["component"] == comp_key].copy()
        wdf = cdf[cdf["well_identified"]].copy()

        # Stratified comparison by cooling_stratum
        strata_stats = {}
        for stratum, sgrp in cdf.groupby("cooling_stratum"):
            s_well = sgrp[sgrp["well_identified"]]
            strata_stats[stratum] = {
                "n_all": int(len(sgrp)),
                "n_well_identified": int(len(s_well)),
                "tau_p_all": summarize_quantiles(sgrp["tau_p_min"]),
                "tau_p_well_identified": summarize_quantiles(s_well["tau_p_min"]),
                "b_p_all": summarize_quantiles(sgrp["b_p"]),
                "mae_p50": round(float(sgrp["mae"].median()), 4),
                "r2_p50": round(float(sgrp["r2"].median()), 4),
            }

        # Mann-Whitney U test: inner_ON_outer_ON vs inner_ON_outer_OFF on well-identified tau_p
        g_on = wdf[wdf["cooling_stratum"] == "inner_ON_outer_ON"]["tau_p_min"].dropna()
        g_off = wdf[wdf["cooling_stratum"] == "inner_ON_outer_OFF"]["tau_p_min"].dropna()
        mw_outer = None
        if len(g_on) >= 5 and len(g_off) >= 5:
            stat, pval = mannwhitneyu(g_on, g_off, alternative="two-sided")
            mw_outer = {
                "n_outer_ON": int(len(g_on)),
                "n_outer_OFF": int(len(g_off)),
                "median_tau_outer_ON": round(float(g_on.median()), 4),
                "median_tau_outer_OFF": round(float(g_off.median()), 4),
                "u_stat": round(float(stat), 2),
                "p_value": float(f"{pval:.3e}"),
            }

        # Cross-year stability (2023 vs 2024)
        by_year = {}
        for yr, ygrp in wdf.groupby("year"):
            by_year[str(yr)] = {
                "n_well_identified": int(len(ygrp)),
                "tau_p_p50": round(float(ygrp["tau_p_min"].median()), 4),
                "tau_p_iqr": round(float(ygrp["tau_p_min"].quantile(0.75) - ygrp["tau_p_min"].quantile(0.25)), 4),
                "b_p_p50": round(float(ygrp["b_p"].median()), 4),
            }

        # Diagnostic (b): correlations of b_p with inner/outer inlet water temperature
        corr_all = {
            "b_p_vs_inner_inlet_temp": safe_corr(cdf["b_p"], cdf["inner_inlet_temp_mean"]),
            "b_p_vs_outer_inlet_temp": safe_corr(cdf["b_p"], cdf["outer_inlet_temp_mean"]),
        }
        corr_well = {
            "b_p_vs_inner_inlet_temp": safe_corr(wdf["b_p"], wdf["inner_inlet_temp_mean"]),
            "b_p_vs_outer_inlet_temp": safe_corr(wdf["b_p"], wdf["outer_inlet_temp_mean"]),
        }

        summary["components"][comp_key] = {
            "column": col_name,
            "n_segments_all": int(len(cdf)),
            "n_segments_well_identified": int(len(wdf)),
            "well_identified_rate_pct": round(100.0 * len(wdf) / max(1, len(cdf)), 2),
            "duration_min": summarize_quantiles(cdf["duration_min"]),
            "delta_T": summarize_quantiles(cdf["delta_T"]),
            "all_segments": {
                "tau_p_min": summarize_quantiles(cdf["tau_p_min"]),
                "b_p": summarize_quantiles(cdf["b_p"]),
                "mae": summarize_quantiles(cdf["mae"]),
                "rmse": summarize_quantiles(cdf["rmse"]),
                "r2": summarize_quantiles(cdf["r2"]),
            },
            "well_identified_segments": {
                "tau_p_min": summarize_quantiles(wdf["tau_p_min"]),
                "b_p": summarize_quantiles(wdf["b_p"]),
                "mae": summarize_quantiles(wdf["mae"]),
                "rmse": summarize_quantiles(wdf["rmse"]),
                "r2": summarize_quantiles(wdf["r2"]),
            },
            "cross_year_stability_well_identified": by_year,
            "cooling_stratification": strata_stats,
            "mann_whitney_outer_water_tau": mw_outer,
            "b_p_water_temp_correlations_all": corr_all,
            "b_p_water_temp_correlations_well_identified": corr_well,
        }

    summary_json = OUT_DIR / "exp01_summary.json"
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Saved summary to {summary_json}")


if __name__ == "__main__":
    run_experiment_01()
