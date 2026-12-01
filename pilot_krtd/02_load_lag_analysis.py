"""Experiment 02: Load-to-Temperature Lag Response Identification on TBM10.

Resamples continuous TBM10 segments (broken at >60s gaps, never interpolating
across gaps) onto a uniform 1-minute grid, filters active excavation / switching
segments (>= 60 min, excavation ratio >= 20%, meaningful load variation), and
performs conditional lag analysis (partial correlation controlling for T_p(t-1),
inner cooling water inlet temp(t-1), and outer cooling water inlet temp(t-1))
for lags tau in {0, 1, ..., 30} minutes.

Outputs (saved to pilot_krtd/results/):
  - exp02_lags.csv: per-(component, load_proxy, lag_min) pooled & cross-segment stats
  - exp02_summary.json: structured summary including peak lags, cross-segment
    consistency, and 2023 vs 2024 stability
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = REPO_ROOT / "TBMData" / "TBMData"
OUT_DIR = Path(__file__).resolve().parent / "results"

QUARANTINED_FILES = {
    ("TBM10-2023-6f-伯舒拉岭左线", "tbm_data (31).csv"),
    ("TBM10-2023-6f-伯舒拉岭左线", "tbm_data (32).csv"),
}

COMPONENT_LOAD_MAP: dict[str, dict[str, Any]] = {
    "m1_motor": {
        "target_col": "M1电机温度",
        "label_cn": "M1 电机",
        "load_cols": ["M1电机电流", "M1电机扭矩", "刀盘扭矩", "刀盘实际转速"],
    },
    "m3_reducer": {
        "target_col": "M3减速机温度",
        "label_cn": "M3 减速机",
        "load_cols": ["M3电机电流", "M3电机扭矩", "刀盘扭矩", "刀盘实际转速"],
    },
    "gear_oil_tank": {
        "target_col": "齿轮油箱温度",
        "label_cn": "齿轮油箱",
        "load_cols": ["刀盘扭矩", "刀盘实际转速", "推力", "推进速度"],
    },
    "hydraulic_oil_tank": {
        "target_col": "液压油箱温度",
        "label_cn": "液压油箱",
        "load_cols": ["推进泵压力", "撑靴泵压力", "辅助系统压力", "钢拱架泵压力", "推力"],
    },
}

CONTROL_WATER_COLS = ["内循环进水温度", "外水进水温度"]

REQUIRED_COLS = sorted(
    set(
        [
            "运行时间-time",
            "掘进状态",
            "内循环进水温度",
            "外水进水温度",
        ]
        + [cfg["target_col"] for cfg in COMPONENT_LOAD_MAP.values()]
        + [col for cfg in COMPONENT_LOAD_MAP.values() for col in cfg["load_cols"]]
    )
)

MAX_GAP_SECONDS = 60.0
MIN_SEG_MINUTES = 60
MIN_EXCAV_RATIO = 0.20
MAX_LAG_MIN = 30
MIN_SEG_VALID_OBS = 30  # minimum valid (t, t-tau) pairs within a segment for per-segment partial corr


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

    # Guard temperature columns against gross sensor sentinel values
    temp_cols = [cfg["target_col"] for cfg in COMPONENT_LOAD_MAP.values()] + CONTROL_WATER_COLS
    for tcol in temp_cols:
        bad = (full[tcol] <= -50.0) | (full[tcol] >= 200.0)
        if bad.any():
            print(f"  Masked {int(bad.sum())} out-of-range temperature values in {tcol}.")
            full.loc[bad, tcol] = np.nan

    # Guard load columns against extreme sentinel values (< -1000 or > 1e6)
    load_cols = sorted(set(c for cfg in COMPONENT_LOAD_MAP.values() for c in cfg["load_cols"]))
    for lcol in load_cols:
        bad = (full[lcol] < -1000.0) | (full[lcol] > 1e6)
        if bad.any():
            print(f"  Masked {int(bad.sum())} sentinel load values in {lcol}.")
            full.loc[bad, lcol] = np.nan

    return full


def build_1min_active_segments(df: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Split at >60s gaps, resample each block to 1-min grid (no cross-gap interpolation),
    and filter active segments (>=60 min, excavation ratio >=20%, meaningful load variation).
    """
    dt_s = df["timestamp"].diff().dt.total_seconds()
    gap_break = (dt_s > MAX_GAP_SECONDS) | dt_s.isna()
    df["block_id"] = gap_break.cumsum()

    numeric_cols = [c for c in REQUIRED_COLS if c != "运行时间-time"]
    total_blocks = int(df["block_id"].nunique())

    segments: list[dict[str, Any]] = []
    stats_filter = {
        "total_continuous_blocks": total_blocks,
        "blocks_ge_60min": 0,
        "blocks_ge_60min_and_excav_ge_20pct": 0,
        "qualified_active_segments": 0,
        "qualified_2023": 0,
        "qualified_2024": 0,
        "total_1min_rows_qualified": 0,
    }

    for block_id, grp in df.groupby("block_id", sort=True):
        dur_min = (grp["timestamp"].iloc[-1] - grp["timestamp"].iloc[0]).total_seconds() / 60.0
        if dur_min < MIN_SEG_MINUTES:
            continue

        # Resample strictly inside this continuous block onto uniform 1-minute grid
        # Using mean within each 1-min bin; no interpolation across gaps
        g_idx = grp.set_index("timestamp")[numeric_cols]
        res = g_idx.resample("1min").mean()

        # Verify no empty bins; if any exist (should not for dt<=60s), split on them
        if len(res) < MIN_SEG_MINUTES:
            continue
        stats_filter["blocks_ge_60min"] += 1

        excav_ratio = float((res["掘进状态"] >= 0.5).mean())
        if excav_ratio < MIN_EXCAV_RATIO:
            continue
        stats_filter["blocks_ge_60min_and_excav_ge_20pct"] += 1

        # Require meaningful load variation (at least cutterhead torque or thrust varies)
        torque_std = float(res["刀盘扭矩"].std(skipna=True)) if res["刀盘扭矩"].notna().sum() > 5 else 0.0
        thrust_std = float(res["推力"].std(skipna=True)) if res["推力"].notna().sum() > 5 else 0.0
        if torque_std < 50.0 and thrust_std < 200.0:
            continue

        year = int(res.index[0].year)
        seg_info = {
            "seg_id": int(block_id),
            "year": year,
            "start_time": res.index[0],
            "end_time": res.index[-1],
            "n_min": int(len(res)),
            "excav_ratio": round(excav_ratio, 4),
            "df": res,
        }
        segments.append(seg_info)
        stats_filter["qualified_active_segments"] += 1
        stats_filter["total_1min_rows_qualified"] += int(len(res))
        if year == 2023:
            stats_filter["qualified_2023"] += 1
        elif year == 2024:
            stats_filter["qualified_2024"] += 1

    return segments, stats_filter


def partial_corr_fwl(
    y: np.ndarray,
    x: np.ndarray,
    Z: np.ndarray,
) -> tuple[float, float, float, int]:
    """Compute partial Pearson correlation between y and x controlling for Z
    via Frisch-Waugh-Lovell OLS residualization.

    Returns: (partial_r, p_value, std_beta, n_obs)
      where std_beta is the conditional standardized regression coefficient of x
      in predicting y (in SD units of y per SD unit of x, controlling for Z).
    """
    n = len(y)
    k = Z.shape[1]  # number of covariates (excluding intercept)
    if n < k + 5:
        return np.nan, np.nan, np.nan, n

    if np.std(y) < 1e-10 or np.std(x) < 1e-10:
        return np.nan, np.nan, np.nan, n

    # Design matrix with intercept
    X_ctrl = np.column_stack([np.ones(n, dtype=np.float64), Z])
    # Solve OLS for both y and x simultaneously: X_ctrl @ B = [y, x]
    Y_mat = np.column_stack([y, x])
    coef, _, _, _ = np.linalg.lstsq(X_ctrl, Y_mat, rcond=None)
    resid = Y_mat - X_ctrl @ coef
    ey = resid[:, 0]
    ex = resid[:, 1]

    ss_ey = float(np.dot(ey, ey))
    ss_ex = float(np.dot(ex, ex))
    if ss_ey < 1e-12 or ss_ex < 1e-12:
        return np.nan, np.nan, np.nan, n

    r = float(np.dot(ey, ex) / np.sqrt(ss_ey * ss_ex))
    r = float(np.clip(r, -1.0, 1.0))

    df_dof = n - k - 2
    if df_dof <= 0:
        p_val = np.nan
    elif abs(r) >= 1.0 - 1e-12:
        p_val = 0.0
    else:
        t_stat = r * np.sqrt(df_dof / (1.0 - r * r))
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df_dof))

    # Conditional standardized beta: slope of ey on ex, scaled by std(x)/std(y)
    beta_raw = float(np.dot(ey, ex) / ss_ex)
    std_beta = float(beta_raw * (np.std(x, ddof=1) / np.std(y, ddof=1)))

    return r, p_val, std_beta, n


def summarize_quantiles(vals: list[float] | np.ndarray) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return {"count": 0}
    p25, p50, p75 = np.percentile(arr, [25, 50, 75])
    return {
        "count": int(len(arr)),
        "mean": round(float(np.mean(arr)), 3),
        "std": round(float(np.std(arr, ddof=1)), 3) if len(arr) > 1 else 0.0,
        "min": round(float(np.min(arr)), 3),
        "p25": round(float(p25), 3),
        "p50": round(float(p50), 3),
        "p75": round(float(p75), 3),
        "max": round(float(np.max(arr)), 3),
        "iqr": round(float(p75 - p25), 3),
    }


def run_experiment_02() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_tbm10_data()

    segments, filter_stats = build_1min_active_segments(df)
    print(f"Segment filtering summary: {json.dumps(filter_stats, ensure_ascii=False)}")

    seg_lengths = [s["n_min"] for s in segments]
    seg_excav = [s["excav_ratio"] for s in segments]

    lag_rows: list[dict[str, Any]] = []
    pair_summaries: dict[str, Any] = {}

    lags = list(range(0, MAX_LAG_MIN + 1))

    for comp_key, cfg in COMPONENT_LOAD_MAP.items():
        target_col = cfg["target_col"]
        comp_label = cfg["label_cn"]
        pair_summaries[comp_key] = {
            "target_col": target_col,
            "label_cn": comp_label,
            "load_proxies": {},
        }

        for load_col in cfg["load_cols"]:
            print(f"Analyzing [{comp_label}] {target_col}  <--  {load_col} ...")

            # Pre-extract per-segment arrays once for this (target, load) pair
            # For each segment, prepare arrays indexed by time t = 1 .. N-1:
            #   dT(t) = T(t) - T(t-1)
            #   Z(t-1) = [T(t-1), Tin(t-1), Text(t-1)]
            #   u(t - tau) for tau in 0..30
            seg_data_cache: list[dict[str, Any]] = []
            for seg in segments:
                sdf = seg["df"]
                T = sdf[target_col].to_numpy(dtype=np.float64)
                Tin = sdf["内循环进水温度"].to_numpy(dtype=np.float64)
                Text = sdf["外水进水温度"].to_numpy(dtype=np.float64)
                U = sdf[load_col].to_numpy(dtype=np.float64)
                if len(T) <= MAX_LAG_MIN + 5:
                    continue
                seg_data_cache.append(
                    {
                        "seg_id": seg["seg_id"],
                        "year": seg["year"],
                        "T": T,
                        "Tin": Tin,
                        "Text": Text,
                        "U": U,
                    }
                )

            # Storage for per-segment lag curves: seg_id -> array of length 31
            per_seg_r: dict[int, np.ndarray] = {}
            per_seg_p: dict[int, np.ndarray] = {}
            per_seg_year: dict[int, int] = {}

            for sd in seg_data_cache:
                sid = sd["seg_id"]
                T, Tin, Text, U = sd["T"], sd["Tin"], sd["Text"], sd["U"]
                N = len(T)
                r_vec = np.full(len(lags), np.nan, dtype=np.float64)
                p_vec = np.full(len(lags), np.nan, dtype=np.float64)

                # Base arrays for t >= 1
                dT_full = T[1:] - T[:-1]  # index i corresponds to t = i + 1
                Z_full = np.column_stack([T[:-1], Tin[:-1], Text[:-1]])

                # Require non-trivial load variation in this segment
                if np.nanstd(U) < 1e-6:
                    continue

                valid_any = False
                for tau in lags:
                    # t ranges from max(1, tau) to N - 1
                    t_start = max(1, tau)
                    y_slice = dT_full[t_start - 1 :]
                    Z_slice = Z_full[t_start - 1 :, :]
                    x_slice = U[t_start - tau : N - tau]

                    mask = (
                        np.isfinite(y_slice)
                        & np.isfinite(x_slice)
                        & np.all(np.isfinite(Z_slice), axis=1)
                    )
                    if int(mask.sum()) < MIN_SEG_VALID_OBS:
                        continue
                    r_val, p_val, _, _ = partial_corr_fwl(
                        y_slice[mask], x_slice[mask], Z_slice[mask]
                    )
                    r_vec[tau] = r_val
                    p_vec[tau] = p_val
                    if np.isfinite(r_val):
                        valid_any = True

                # Keep segment if at least 80% of lags are finite
                if valid_any and int(np.isfinite(r_vec).sum()) >= int(0.8 * len(lags)):
                    per_seg_r[sid] = r_vec
                    per_seg_p[sid] = p_vec
                    per_seg_year[sid] = sd["year"]

            # Convert per-segment matrix: shape (n_segs, 31)
            seg_ids = sorted(per_seg_r.keys())
            if seg_ids:
                R_mat = np.vstack([per_seg_r[sid] for sid in seg_ids])
                P_mat = np.vstack([per_seg_p[sid] for sid in seg_ids])
                years_arr = np.array([per_seg_year[sid] for sid in seg_ids], dtype=int)
            else:
                R_mat = np.empty((0, len(lags)))
                P_mat = np.empty((0, len(lags)))
                years_arr = np.empty(0, dtype=int)

            # Pooled partial correlation at each lag (all, 2023, 2024)
            pooled_r_all = np.full(len(lags), np.nan)
            pooled_p_all = np.full(len(lags), np.nan)
            pooled_beta_all = np.full(len(lags), np.nan)
            pooled_n_all = np.zeros(len(lags), dtype=int)

            pooled_r_2023 = np.full(len(lags), np.nan)
            pooled_r_2024 = np.full(len(lags), np.nan)
            pooled_n_2023 = np.zeros(len(lags), dtype=int)
            pooled_n_2024 = np.zeros(len(lags), dtype=int)

            for tau in lags:
                ys_all, xs_all, zs_all = [], [], []
                ys_23, xs_23, zs_23 = [], [], []
                ys_24, xs_24, zs_24 = [], [], []

                for sd in seg_data_cache:
                    T, Tin, Text, U = sd["T"], sd["Tin"], sd["Text"], sd["U"]
                    N = len(T)
                    t_start = max(1, tau)
                    y_slice = T[t_start:] - T[t_start - 1 : N - 1]
                    Z_slice = np.column_stack(
                        [
                            T[t_start - 1 : N - 1],
                            Tin[t_start - 1 : N - 1],
                            Text[t_start - 1 : N - 1],
                        ]
                    )
                    x_slice = U[t_start - tau : N - tau]
                    mask = (
                        np.isfinite(y_slice)
                        & np.isfinite(x_slice)
                        & np.all(np.isfinite(Z_slice), axis=1)
                    )
                    if not mask.any():
                        continue
                    ym, xm, zm = y_slice[mask], x_slice[mask], Z_slice[mask]
                    ys_all.append(ym)
                    xs_all.append(xm)
                    zs_all.append(zm)
                    if sd["year"] == 2023:
                        ys_23.append(ym)
                        xs_23.append(xm)
                        zs_23.append(zm)
                    elif sd["year"] == 2024:
                        ys_24.append(ym)
                        xs_24.append(xm)
                        zs_24.append(zm)

                if ys_all:
                    r_a, p_a, b_a, n_a = partial_corr_fwl(
                        np.concatenate(ys_all),
                        np.concatenate(xs_all),
                        np.vstack(zs_all),
                    )
                    pooled_r_all[tau] = r_a
                    pooled_p_all[tau] = p_a
                    pooled_beta_all[tau] = b_a
                    pooled_n_all[tau] = n_a

                if ys_23:
                    r_23, _, _, n_23 = partial_corr_fwl(
                        np.concatenate(ys_23),
                        np.concatenate(xs_23),
                        np.vstack(zs_23),
                    )
                    pooled_r_2023[tau] = r_23
                    pooled_n_2023[tau] = n_23

                if ys_24:
                    r_24, _, _, n_24 = partial_corr_fwl(
                        np.concatenate(ys_24),
                        np.concatenate(xs_24),
                        np.vstack(zs_24),
                    )
                    pooled_r_2024[tau] = r_24
                    pooled_n_2024[tau] = n_24

                # Cross-segment stats at this lag
                if R_mat.shape[0] > 0:
                    col_r = R_mat[:, tau]
                    col_p = P_mat[:, tau]
                    valid_m = np.isfinite(col_r)
                    n_seg_v = int(valid_m.sum())
                    if n_seg_v > 0:
                        cr = col_r[valid_m]
                        cp = col_p[valid_m]
                        seg_r_p25, seg_r_p50, seg_r_p75 = np.percentile(cr, [25, 50, 75])
                        seg_r_mean = float(np.mean(cr))
                        frac_pos = float(np.mean(cr > 0))
                        frac_sig_pos = float(np.mean((cr > 0) & (cp < 0.05)))
                    else:
                        seg_r_p25 = seg_r_p50 = seg_r_p75 = seg_r_mean = frac_pos = frac_sig_pos = np.nan
                else:
                    n_seg_v = 0
                    seg_r_p25 = seg_r_p50 = seg_r_p75 = seg_r_mean = frac_pos = frac_sig_pos = np.nan

                lag_rows.append(
                    {
                        "component_key": comp_key,
                        "target_col": target_col,
                        "load_col": load_col,
                        "lag_min": tau,
                        "pooled_n": int(pooled_n_all[tau]),
                        "pooled_partial_r": round(float(pooled_r_all[tau]), 5) if np.isfinite(pooled_r_all[tau]) else None,
                        "pooled_p_value": float(f"{pooled_p_all[tau]:.3e}") if np.isfinite(pooled_p_all[tau]) else None,
                        "pooled_std_beta": round(float(pooled_beta_all[tau]), 5) if np.isfinite(pooled_beta_all[tau]) else None,
                        "pooled_r_2023": round(float(pooled_r_2023[tau]), 5) if np.isfinite(pooled_r_2023[tau]) else None,
                        "pooled_r_2024": round(float(pooled_r_2024[tau]), 5) if np.isfinite(pooled_r_2024[tau]) else None,
                        "n_segments_valid": n_seg_v,
                        "seg_r_mean": round(seg_r_mean, 5) if np.isfinite(seg_r_mean) else None,
                        "seg_r_p25": round(float(seg_r_p25), 5) if np.isfinite(seg_r_p25) else None,
                        "seg_r_p50": round(float(seg_r_p50), 5) if np.isfinite(seg_r_p50) else None,
                        "seg_r_p75": round(float(seg_r_p75), 5) if np.isfinite(seg_r_p75) else None,
                        "frac_pos_segments": round(frac_pos, 4) if np.isfinite(frac_pos) else None,
                        "frac_sig_pos_segments": round(frac_sig_pos, 4) if np.isfinite(frac_sig_pos) else None,
                    }
                )

            # Summarize peak lags for this (component, load_proxy) pair
            def peak_info(r_arr: np.ndarray) -> dict[str, Any]:
                if not np.any(np.isfinite(r_arr)):
                    return {"peak_lag_min": None, "peak_r": None, "r_at_lag0": None}
                idx = int(np.nanargmax(r_arr))
                return {
                    "peak_lag_min": idx,
                    "peak_r": round(float(r_arr[idx]), 4),
                    "r_at_lag0": round(float(r_arr[0]), 4) if np.isfinite(r_arr[0]) else None,
                }

            pooled_peak_all = peak_info(pooled_r_all)
            pooled_peak_2023 = peak_info(pooled_r_2023)
            pooled_peak_2024 = peak_info(pooled_r_2024)

            # Cross-year lag curve correlation
            valid_yr = np.isfinite(pooled_r_2023) & np.isfinite(pooled_r_2024)
            if int(valid_yr.sum()) >= 5:
                yr_curve_corr = round(float(np.corrcoef(pooled_r_2023[valid_yr], pooled_r_2024[valid_yr])[0, 1]), 4)
            else:
                yr_curve_corr = None

            # Per-segment peak lag tau*_s distribution
            seg_peak_lags_all: list[float] = []
            seg_peak_rs_all: list[float] = []
            seg_peak_lags_sig: list[float] = []
            seg_peak_lags_2023: list[float] = []
            seg_peak_lags_2024: list[float] = []
            seg_peak_lags_sig_2023: list[float] = []
            seg_peak_lags_sig_2024: list[float] = []

            for i in range(R_mat.shape[0]):
                row_r = R_mat[i, :]
                row_p = P_mat[i, :]
                if not np.any(np.isfinite(row_r)):
                    continue
                pk_idx = int(np.nanargmax(row_r))
                pk_r = float(row_r[pk_idx])
                pk_p = float(row_p[pk_idx]) if np.isfinite(row_p[pk_idx]) else 1.0
                yr = int(years_arr[i])

                seg_peak_lags_all.append(float(pk_idx))
                seg_peak_rs_all.append(pk_r)
                if yr == 2023:
                    seg_peak_lags_2023.append(float(pk_idx))
                elif yr == 2024:
                    seg_peak_lags_2024.append(float(pk_idx))

                if pk_r > 0 and pk_p < 0.05:
                    seg_peak_lags_sig.append(float(pk_idx))
                    if yr == 2023:
                        seg_peak_lags_sig_2023.append(float(pk_idx))
                    elif yr == 2024:
                        seg_peak_lags_sig_2024.append(float(pk_idx))

            # At the pooled peak lag, what is the fraction of positive / sig-positive segments?
            pk_tau = pooled_peak_all["peak_lag_min"]
            if pk_tau is not None and R_mat.shape[0] > 0:
                at_pk_r = R_mat[:, pk_tau]
                at_pk_p = P_mat[:, pk_tau]
                vm = np.isfinite(at_pk_r)
                frac_pos_at_peak = round(float(np.mean(at_pk_r[vm] > 0)), 4) if vm.any() else None
                frac_sig_pos_at_peak = round(float(np.mean((at_pk_r[vm] > 0) & (at_pk_p[vm] < 0.05))), 4) if vm.any() else None
                seg_r_p50_at_peak = round(float(np.median(at_pk_r[vm])), 4) if vm.any() else None
            else:
                frac_pos_at_peak = None
                frac_sig_pos_at_peak = None
                seg_r_p50_at_peak = None

            # Segment-median lag curve peak
            if R_mat.shape[0] > 0:
                seg_median_curve = np.nanmedian(R_mat, axis=0)
                seg_median_peak = peak_info(seg_median_curve)
            else:
                seg_median_peak = {"peak_lag_min": None, "peak_r": None, "r_at_lag0": None}

            pair_summaries[comp_key]["load_proxies"][load_col] = {
                "pooled_all": {
                    **pooled_peak_all,
                    "peak_std_beta": round(float(pooled_beta_all[pk_tau]), 4) if pk_tau is not None and np.isfinite(pooled_beta_all[pk_tau]) else None,
                    "peak_p_value": float(f"{pooled_p_all[pk_tau]:.3e}") if pk_tau is not None and np.isfinite(pooled_p_all[pk_tau]) else None,
                    "n_obs_at_peak": int(pooled_n_all[pk_tau]) if pk_tau is not None else 0,
                },
                "pooled_2023": {
                    **pooled_peak_2023,
                    "n_obs_at_peak": int(pooled_n_2023[pooled_peak_2023["peak_lag_min"]]) if pooled_peak_2023["peak_lag_min"] is not None else 0,
                },
                "pooled_2024": {
                    **pooled_peak_2024,
                    "n_obs_at_peak": int(pooled_n_2024[pooled_peak_2024["peak_lag_min"]]) if pooled_peak_2024["peak_lag_min"] is not None else 0,
                },
                "cross_year_curve_corr": yr_curve_corr,
                "seg_median_curve_peak": seg_median_peak,
                "at_pooled_peak_cross_seg": {
                    "n_segments": int(R_mat.shape[0]),
                    "seg_r_p50": seg_r_p50_at_peak,
                    "frac_pos_segments": frac_pos_at_peak,
                    "frac_sig_pos_segments": frac_sig_pos_at_peak,
                },
                "per_seg_peak_lag_all": summarize_quantiles(seg_peak_lags_all),
                "per_seg_peak_r_all": summarize_quantiles(seg_peak_rs_all),
                "per_seg_peak_lag_sig_pos": summarize_quantiles(seg_peak_lags_sig),
                "per_seg_peak_lag_2023_all": summarize_quantiles(seg_peak_lags_2023),
                "per_seg_peak_lag_2024_all": summarize_quantiles(seg_peak_lags_2024),
                "per_seg_peak_lag_2023_sig_pos": summarize_quantiles(seg_peak_lags_sig_2023),
                "per_seg_peak_lag_2024_sig_pos": summarize_quantiles(seg_peak_lags_sig_2024),
            }

    # Save exp02_lags.csv
    lags_df = pd.DataFrame(lag_rows)
    lags_csv_path = OUT_DIR / "exp02_lags.csv"
    lags_df.to_csv(lags_csv_path, index=False, encoding="utf-8-sig")
    print(f"Saved {lags_csv_path} ({len(lags_df)} rows).")

    # Save exp02_summary.json
    summary = {
        "experiment": "exp02_load_lag_analysis",
        "config": {
            "max_gap_seconds": MAX_GAP_SECONDS,
            "resample_grid": "1min (mean within continuous block, no cross-gap interpolation)",
            "min_segment_minutes": MIN_SEG_MINUTES,
            "min_excavation_ratio": MIN_EXCAV_RATIO,
            "max_lag_min": MAX_LAG_MIN,
            "min_seg_valid_obs": MIN_SEG_VALID_OBS,
            "dependent_variable": "dT_p(t) = T_p(t) - T_p(t-1)",
            "lag_convention": "u_j(t - tau) for tau in {0, 1, ..., 30} minutes",
            "control_variables": ["T_p(t-1)", "内循环进水温度(t-1)", "外水进水温度(t-1)"],
            "method": "Frisch-Waugh-Lovell OLS residualization partial Pearson correlation",
            "quarantined_files": [f"{d}/{f}" for d, f in sorted(QUARANTINED_FILES)],
        },
        "segment_filter_stats": filter_stats,
        "qualified_segment_duration_min": summarize_quantiles(seg_lengths),
        "qualified_segment_excav_ratio": summarize_quantiles(seg_excav),
        "components": pair_summaries,
    }

    summary_path = OUT_DIR / "exp02_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Saved {summary_path}.")


if __name__ == "__main__":
    run_experiment_02()
