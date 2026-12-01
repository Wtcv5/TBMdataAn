"""Experiment 03: Cross-System Thermal Dynamics Residual Analysis on TBM10.

Reuses Experiment 02's 233 qualified active 1-minute resampled segments (broken at >60s gaps,
never interpolating across gaps) and masks known sensor faults / sentinel values.

For each of the 4 target components (M1 motor, M3 reducer, gear oil tank, hydraulic oil tank)
and two prediction horizons:
  - Primary:  1-min temperature rise  dT_p^(1)(t)  = T_p(t) - T_p(t-1)
  - Extended: 15-min temperature rise dT_p^(15)(t) = T_p(t+15) - T_p(t)

Steps:
  1. Fit regularized local baseline (Ridge) using X_local:
     T_p, inner cooling water inlet temp, outer cooling water inlet temp, and
     Exp 02 confirmed priority load proxies at lags tau in {0, 1, 3, 5, 8, 12, 18, 24} min.
  2. Construct a clean cross-system candidate pool X_cross at lags tau in {1, 5, 10, 20} min:
     other target temps, healthy main-drive motor/reducer temps, cooling/water/inverter/oil
     circulation states, and healthy auxiliary/seal temps (excluding target itself & faulty cols).
     Also evaluate a "strict cross-subsystem" pool X_cross_strict (excluding parallel sensors
     of the same component type, e.g., other M2-M14 motors for M1 motor, other reducers for M3 reducer).
  3. Compare out-of-sample MAE, RMSE, R^2 between X_local vs X_local + X_cross (Ridge & Lasso)
     under TWO strict segment-grouped protocols:
       (a) Temporal split: 2023 segments train -> 2024 segments test
       (b) 5-fold GroupKFold by independent segment (covering all 233 segments)
     Compute per-segment paired error reduction rates and Wilcoxon signed-rank p-values.
  4. Rank Top-10 cross-system (variable, lag) contributors to local-baseline residuals e_p(t),
     and inspect cross-year (2023 vs 2024) consistency in residual correlation & standardized weights.

Outputs (saved to pilot_krtd/results/):
  - exp03_summary.json
  - exp03_top_cross_features.csv
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Lasso
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = REPO_ROOT / "TBMData" / "TBMData"
OUT_DIR = Path(__file__).resolve().parent / "results"

QUARANTINED_FILES = {
    ("TBM10-2023-6f-伯舒拉岭左线", "tbm_data (31).csv"),
    ("TBM10-2023-6f-伯舒拉岭左线", "tbm_data (32).csv"),
}

# Target components and their Exp 02 confirmed priority load proxies
COMPONENT_CONFIG: dict[str, dict[str, Any]] = {
    "m1_motor": {
        "target_col": "M1电机温度",
        "label_cn": "M1 电机",
        "subsystem_group": "main_drive_motor",
        "local_load_cols": ["M1电机电流", "M1电机扭矩", "刀盘扭矩"],
    },
    "m3_reducer": {
        "target_col": "M3减速机温度",
        "label_cn": "M3 减速机",
        "subsystem_group": "main_drive_reducer",
        "local_load_cols": ["M3电机扭矩", "M3电机电流", "刀盘扭矩"],
    },
    "gear_oil_tank": {
        "target_col": "齿轮油箱温度",
        "label_cn": "齿轮油箱",
        "subsystem_group": "gear_oil",
        "local_load_cols": ["刀盘扭矩", "推力"],
    },
    "hydraulic_oil_tank": {
        "target_col": "液压油箱温度",
        "label_cn": "液压油箱",
        "subsystem_group": "hydraulic_oil",
        "local_load_cols": ["推力", "推进泵压力", "辅助系统压力", "撑靴泵压力"],
    },
}

CONTROL_WATER_COLS = ["内循环进水温度", "外水进水温度"]
LOCAL_LAGS = [0, 1, 3, 5, 8, 12, 18, 24]
CROSS_LAGS = [1, 5, 10, 20]

# Candidate cross-system variables grouped by physical subsystem
# Known faulty sensors (M3电机温度=655.34, 回油温度=-9999, 内密封5#/6#温度=-9999) are explicitly audited/excluded
CROSS_CANDIDATE_GROUPS: dict[str, list[str]] = {
    "main_drive_motor": [f"M{i}电机温度" for i in range(1, 15)],
    "main_drive_reducer": [f"M{i}减速机温度" for i in range(1, 15)],
    "oil_tank_target": ["齿轮油箱温度", "液压油箱温度"],
    "cooling_water": [
        "内循环出水温度",
        "内循环流量",
        "内循环压力",
        "外水进水流量",
        "冷水箱温度",
        "冷水泵进水温度",
        "热水箱温度",
    ],
    "inverter_cooling": [
        "变频器出水温度",
        "变频器流量",
        "1#变频柜内部水温度",
        "2#变频柜内部水温度",
    ],
    "oil_circulation": [
        "回油流量",
        "回油温度",
        "齿轮1#油泵压力",
    ],
    "seal_and_aux_tank": [
        "内密封1#温度",
        "内密封2#温度",
        "内密封3#温度",
        "内密封4#温度",
        "内密封5#温度",
        "内密封6#温度",
        "L1区锚杆油箱温度",
        "L2区锚杆油箱温度",
        "机械手泵油箱温度",
    ],
}

# Build reverse map: col -> group
COL_TO_GROUP: dict[str, str] = {}
for _grp, _cols in CROSS_CANDIDATE_GROUPS.items():
    for _c in _cols:
        COL_TO_GROUP[_c] = _grp

ALL_CROSS_CANDIDATES = list(COL_TO_GROUP.keys())

TEMP_LIKE_COLS = {
    c for c in ALL_CROSS_CANDIDATES + CONTROL_WATER_COLS if "温度" in c
}

# Known faulty columns to always exclude after documenting audit stats
HARD_EXCLUDED_COLS = {
    "M3电机温度",       # 655.34 full-scale sensor fault
    "回油温度",         # -9999.0 sentinel fault
    "内密封5#温度",     # -9999.0 sentinel fault
    "内密封6#温度",     # -9999.0 sentinel fault
}

REQUIRED_COLS = sorted(
    set(
        [
            "运行时间-time",
            "掘进状态",
            "刀盘扭矩",
            "推力",
            "推进速度",
        ]
        + CONTROL_WATER_COLS
        + [cfg["target_col"] for cfg in COMPONENT_CONFIG.values()]
        + [c for cfg in COMPONENT_CONFIG.values() for c in cfg["local_load_cols"]]
        + ALL_CROSS_CANDIDATES
    )
)

MAX_GAP_SECONDS = 60.0
MIN_SEG_MINUTES = 60
MIN_EXCAV_RATIO = 0.20
MIN_SEG_EVAL_OBS = 15

RIDGE_ALPHAS = [1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0]


def load_tbm10_data() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load required columns from all non-quarantined TBM10 CSV files and mask anomalies."""
    t0 = time.time()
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
            frames.append(df[REQUIRED_COLS])
            loaded += 1

    print(f"Loaded {loaded} CSV files (excluded {skipped} quarantined) in {time.time() - t0:.1f}s.")
    full = pd.concat(frames, ignore_index=True)

    full["timestamp"] = pd.to_datetime(full["运行时间-time"], errors="coerce")
    full = full.dropna(subset=["timestamp"]).sort_values("timestamp")
    before_dedup = len(full)
    full = full.drop_duplicates(subset=["timestamp"], keep="first").reset_index(drop=True)
    print(f"Total rows: {len(full)} (dropped {before_dedup - len(full)} duplicate timestamps).")

    for col in REQUIRED_COLS:
        if col != "运行时间-time":
            full[col] = pd.to_numeric(full[col], errors="coerce")

    mask_report: dict[str, int] = {}

    # 1. Mask temperature sensor sentinel / out-of-range values
    for tcol in sorted(TEMP_LIKE_COLS):
        bad = (full[tcol] <= -50.0) | (full[tcol] >= 200.0)
        n_bad = int(bad.sum())
        if n_bad > 0:
            mask_report[tcol] = n_bad
            full.loc[bad, tcol] = np.nan

    # 2. Mask load / flow / pressure sentinel spikes
    non_temp_cols = [
        c for c in REQUIRED_COLS if c not in TEMP_LIKE_COLS and c not in ("运行时间-time", "掘进状态")
    ]
    for lcol in non_temp_cols:
        if lcol == "推进速度":
            bad = (full[lcol] < -10.0) | (full[lcol] > 200.0)
        else:
            bad = (full[lcol] < -1000.0) | (full[lcol] > 1e6)
        n_bad = int(bad.sum())
        if n_bad > 0:
            mask_report[lcol] = n_bad
            full.loc[bad, lcol] = np.nan

    print(f"Masked sentinel/out-of-range values in {len(mask_report)} columns.")
    return full, mask_report


def build_1min_active_segments(df: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Reproduce Experiment 02's exact 233 qualified active 1-minute segments."""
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

        g_idx = grp.set_index("timestamp")[numeric_cols]
        res = g_idx.resample("1min").mean()
        if len(res) < MIN_SEG_MINUTES:
            continue
        stats_filter["blocks_ge_60min"] += 1

        excav_ratio = float((res["掘进状态"] >= 0.5).mean())
        if excav_ratio < MIN_EXCAV_RATIO:
            continue
        stats_filter["blocks_ge_60min_and_excav_ge_20pct"] += 1

        torque_std = float(res["刀盘扭矩"].std(skipna=True)) if res["刀盘扭矩"].notna().sum() > 5 else 0.0
        thrust_std = float(res["推力"].std(skipna=True)) if res["推力"].notna().sum() > 5 else 0.0
        if torque_std < 50.0 and thrust_std < 200.0:
            continue

        year = int(res.index[0].year)
        segments.append(
            {
                "seg_id": int(block_id),
                "year": year,
                "start_time": res.index[0],
                "end_time": res.index[-1],
                "n_min": int(len(res)),
                "excav_ratio": round(excav_ratio, 4),
                "df": res,
            }
        )
        stats_filter["qualified_active_segments"] += 1
        stats_filter["total_1min_rows_qualified"] += int(len(res))
        if year == 2023:
            stats_filter["qualified_2023"] += 1
        elif year == 2024:
            stats_filter["qualified_2024"] += 1

    return segments, stats_filter


def audit_cross_candidates(segments: list[dict[str, Any]]) -> tuple[list[str], dict[str, Any]]:
    """Audit all candidate cross-system columns on the 233 active segments.
    Exclude hard-faulty columns, columns with >5% missing, temperature columns with >3% exact zeros
    (sensor dropout sentinel such as M5/M13/M14 reducers), or near-constant columns.
    """
    concat_df = pd.concat([s["df"][ALL_CROSS_CANDIDATES] for s in segments], ignore_index=True)
    n_total = len(concat_df)

    healthy_cols: list[str] = []
    excluded_cols: dict[str, str] = {}
    audit_details: dict[str, Any] = {}

    for col in ALL_CROSS_CANDIDATES:
        s = concat_df[col]
        na_rate = float(s.isna().mean())
        valid = s.dropna()
        zero_rate = float((valid == 0.0).mean()) if len(valid) > 0 else 1.0
        std_val = float(valid.std()) if len(valid) > 1 else 0.0
        p05 = float(np.percentile(valid, 5)) if len(valid) > 0 else np.nan
        p50 = float(np.percentile(valid, 50)) if len(valid) > 0 else np.nan
        p95 = float(np.percentile(valid, 95)) if len(valid) > 0 else np.nan

        reason = None
        if col in HARD_EXCLUDED_COLS:
            reason = "known_sensor_fault_or_sentinel"
        elif na_rate > 0.05:
            reason = f"high_missing_rate ({na_rate:.3f})"
        elif col in TEMP_LIKE_COLS and zero_rate > 0.03:
            reason = f"temp_zero_dropout ({zero_rate:.3f})"
        elif std_val < 1e-6:
            reason = "near_constant"

        audit_details[col] = {
            "group": COL_TO_GROUP[col],
            "na_rate": round(na_rate, 5),
            "zero_rate": round(zero_rate, 5),
            "std": round(std_val, 4),
            "p05": round(p05, 3) if np.isfinite(p05) else None,
            "p50": round(p50, 3) if np.isfinite(p50) else None,
            "p95": round(p95, 3) if np.isfinite(p95) else None,
            "status": "excluded" if reason else "healthy",
            "exclude_reason": reason,
        }

        if reason:
            excluded_cols[col] = reason
        else:
            healthy_cols.append(col)

    print(f"Cross-system pool audit ({n_total} 1-min rows): {len(healthy_cols)} healthy, {len(excluded_cols)} excluded.")
    for c, r in excluded_cols.items():
        print(f"  Excluded {c}: {r}")

    return healthy_cols, {
        "n_healthy": len(healthy_cols),
        "n_excluded": len(excluded_cols),
        "healthy_cols": healthy_cols,
        "excluded_cols": excluded_cols,
        "details": audit_details,
    }


def build_feature_dataset(
    segments: list[dict[str, Any]],
    comp_key: str,
    healthy_cross_cols: list[str],
    horizon_min: int,
) -> dict[str, Any]:
    """Construct aligned (X_local, X_cross, y, seg_ids, years) strictly within each segment.

    For horizon_min == 1:
      y(t) = T_p(t) - T_p(t-1)
      base state at t-1: T_p(t-1), Tin(t-1), Text(t-1)
      local load lags: u(t - tau) for tau in {0, 1, 3, 5, 8, 12, 18, 24}
      cross-system lags: x(t - tau) for tau in {1, 5, 10, 20} (strictly tau >= 1)

    For horizon_min == 15:
      y(t) = T_p(t + 15) - T_p(t)
      base state at t: T_p(t), Tin(t), Text(t)
      local load lags: u(t - tau) for tau in {0, 1, 3, 5, 8, 12, 18, 24}
      cross-system lags: x(t - tau) for tau in {1, 5, 10, 20} (strictly <= t-1)
    """
    cfg = COMPONENT_CONFIG[comp_key]
    target_col = cfg["target_col"]
    local_load_cols = cfg["local_load_cols"]
    comp_sub_group = cfg["subsystem_group"]

    # Exclude target itself from cross pool
    cross_cols = [c for c in healthy_cross_cols if c != target_col]

    # Feature names
    local_names = [f"{target_col}_base", "内循环进水温度_base", "外水进水温度_base"]
    for lc in local_load_cols:
        for tau in LOCAL_LAGS:
            local_names.append(f"{lc}_lag{tau}")

    cross_names: list[str] = []
    cross_meta: list[dict[str, Any]] = []
    strict_cross_indices: list[int] = []

    idx_c = 0
    for cc in cross_cols:
        grp = COL_TO_GROUP[cc]
        # Strict cross-subsystem excludes parallel sensors of the exact same subsystem type
        is_parallel_same = (
            (comp_sub_group == "main_drive_motor" and grp == "main_drive_motor")
            or (comp_sub_group == "main_drive_reducer" and grp == "main_drive_reducer")
        )
        for tau in CROSS_LAGS:
            fname = f"{cc}_lag{tau}"
            cross_names.append(fname)
            cross_meta.append(
                {
                    "feature_name": fname,
                    "variable": cc,
                    "lag_min": tau,
                    "group": grp,
                    "is_strict_cross": not is_parallel_same,
                }
            )
            if not is_parallel_same:
                strict_cross_indices.append(idx_c)
            idx_c += 1

    max_lag = max(max(LOCAL_LAGS), max(CROSS_LAGS))

    X_loc_list, X_crs_list, y_list, seg_list, year_list = [], [], [], [], []

    for seg in segments:
        sdf = seg["df"]
        N = len(sdf)
        if horizon_min == 1:
            t_start = max_lag
            t_end = N  # exclusive, so max index is N - 1
            if t_end <= t_start + 5:
                continue
            T = sdf[target_col].to_numpy(dtype=np.float64)
            y_seg = T[t_start:t_end] - T[t_start - 1 : t_end - 1]
            base_idx_start = t_start - 1
            base_idx_end = t_end - 1
        else:
            t_start = max_lag
            t_end = N - horizon_min  # exclusive, so max t + h is N - 1
            if t_end <= t_start + 5:
                continue
            T = sdf[target_col].to_numpy(dtype=np.float64)
            y_seg = T[t_start + horizon_min : t_end + horizon_min] - T[t_start:t_end]
            base_idx_start = t_start
            base_idx_end = t_end

        n_rows = t_end - t_start
        Tin = sdf["内循环进水温度"].to_numpy(dtype=np.float64)
        Text = sdf["外水进水温度"].to_numpy(dtype=np.float64)

        loc_cols_arr = [
            T[base_idx_start:base_idx_end],
            Tin[base_idx_start:base_idx_end],
            Text[base_idx_start:base_idx_end],
        ]
        for lc in local_load_cols:
            arr = sdf[lc].to_numpy(dtype=np.float64)
            for tau in LOCAL_LAGS:
                loc_cols_arr.append(arr[t_start - tau : t_end - tau])
        X_loc_seg = np.column_stack(loc_cols_arr)

        crs_cols_arr = []
        for cc in cross_cols:
            arr = sdf[cc].to_numpy(dtype=np.float64)
            for tau in CROSS_LAGS:
                crs_cols_arr.append(arr[t_start - tau : t_end - tau])
        X_crs_seg = np.column_stack(crs_cols_arr)

        # Keep rows where y and X_local are completely finite (same rows for local & cross models)
        valid_mask = np.isfinite(y_seg) & np.all(np.isfinite(X_loc_seg), axis=1)
        if int(valid_mask.sum()) < MIN_SEG_EVAL_OBS:
            continue

        X_loc_list.append(X_loc_seg[valid_mask])
        X_crs_list.append(X_crs_seg[valid_mask])
        y_list.append(y_seg[valid_mask])
        seg_list.append(np.full(int(valid_mask.sum()), seg["seg_id"], dtype=np.int64))
        year_list.append(np.full(int(valid_mask.sum()), seg["year"], dtype=np.int64))

    return {
        "X_local": np.vstack(X_loc_list),
        "X_cross": np.vstack(X_crs_list),
        "y": np.concatenate(y_list),
        "seg_ids": np.concatenate(seg_list),
        "years": np.concatenate(year_list),
        "local_names": local_names,
        "cross_names": cross_names,
        "cross_meta": cross_meta,
        "strict_cross_indices": np.array(strict_cross_indices, dtype=int),
    }


def standardize_fit_transform(
    X_tr: np.ndarray,
    X_te: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Zero-leakage standardization fitted only on X_tr, imputing occasional NaNs with 0 (train mean)."""
    mean = np.nanmean(X_tr, axis=0)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    std = np.nanstd(X_tr, axis=0)
    std = np.where(np.isfinite(std) & (std > 1e-10), std, 1.0)

    Z_tr = (X_tr - mean) / std
    Z_te = (X_te - mean) / std
    Z_tr = np.where(np.isfinite(Z_tr), Z_tr, 0.0)
    Z_te = np.where(np.isfinite(Z_te), Z_te, 0.0)
    return Z_tr, Z_te, mean, std


def fit_ridge_closed_form(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[float, np.ndarray]:
    """Fast closed-form Ridge regression with unpenalized intercept."""
    y_mean = float(np.mean(y))
    yc = y - y_mean
    # X is already zero-mean on train (or nearly zero-mean after imputation)
    x_mean = np.mean(X, axis=0)
    Xc = X - x_mean
    d = Xc.shape[1]
    XtX = Xc.T @ Xc
    XtX[np.diag_indices(d)] += alpha
    Xty = Xc.T @ yc
    beta = np.linalg.solve(XtX, Xty)
    intercept = y_mean - float(x_mean @ beta)
    return intercept, beta


def select_ridge_alpha_cv(
    X_tr_raw: np.ndarray,
    y_tr: np.ndarray,
    seg_tr: np.ndarray,
    alphas: list[float] = RIDGE_ALPHAS,
    n_splits: int = 3,
) -> float:
    """Select Ridge alpha via internal GroupKFold on training segments."""
    gkf = GroupKFold(n_splits=n_splits)
    alpha_mse = {a: [] for a in alphas}
    for itr, iva in gkf.split(X_tr_raw, y_tr, groups=seg_tr):
        Z_itr, Z_iva, _, _ = standardize_fit_transform(X_tr_raw[itr], X_tr_raw[iva])
        y_itr, y_iva = y_tr[itr], y_tr[iva]
        # Precompute XtX and Xty once per fold
        y_mean = float(np.mean(y_itr))
        yc = y_itr - y_mean
        x_mean = np.mean(Z_itr, axis=0)
        Xc = Z_itr - x_mean
        XtX_base = Xc.T @ Xc
        Xty = Xc.T @ yc
        d = Xc.shape[1]
        diag_idx = np.diag_indices(d)

        for a in alphas:
            XtX = XtX_base.copy()
            XtX[diag_idx] += a
            beta = np.linalg.solve(XtX, Xty)
            intercept = y_mean - float(x_mean @ beta)
            pred = intercept + Z_iva @ beta
            alpha_mse[a].append(float(np.mean((y_iva - pred) ** 2)))

    best_a = min(alphas, key=lambda a: float(np.mean(alpha_mse[a])))
    return best_a


def fit_predict_ridge(
    X_tr_raw: np.ndarray,
    y_tr: np.ndarray,
    seg_tr: np.ndarray,
    X_te_raw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit Ridge with internal GroupKFold alpha selection and predict on X_te_raw."""
    best_alpha = select_ridge_alpha_cv(X_tr_raw, y_tr, seg_tr)
    Z_tr, Z_te, _, _ = standardize_fit_transform(X_tr_raw, X_te_raw)
    intercept, beta = fit_ridge_closed_form(Z_tr, y_tr, best_alpha)
    pred = intercept + Z_te @ beta
    return pred, beta, best_alpha


def fit_predict_lasso(
    X_tr_raw: np.ndarray,
    y_tr: np.ndarray,
    seg_tr: np.ndarray,
    X_te_raw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit L1-regularized Lasso with alpha selected on an internal segment holdout split."""
    gkf = GroupKFold(n_splits=4)
    itr, iva = next(gkf.split(X_tr_raw, y_tr, groups=seg_tr))
    Z_itr, Z_iva, _, _ = standardize_fit_transform(X_tr_raw[itr], X_tr_raw[iva])
    y_itr, y_iva = y_tr[itr], y_tr[iva]

    y_std = float(np.std(y_itr))
    # Scale alpha grid relative to target std; precompute=True uses Gram matrix for fast exact CD
    alpha_grid = [y_std * f for f in (0.002, 0.005, 0.01, 0.02, 0.05)]
    best_a = alpha_grid[0]
    best_mse = np.inf
    for a in alpha_grid:
        mdl = Lasso(alpha=a, precompute=True, max_iter=5000, tol=1e-4, selection="cyclic")
        mdl.fit(Z_itr, y_itr)
        pred_va = mdl.predict(Z_iva)
        mse = float(np.mean((y_iva - pred_va) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_a = a

    Z_tr, Z_te, _, _ = standardize_fit_transform(X_tr_raw, X_te_raw)
    mdl_final = Lasso(alpha=best_a, precompute=True, max_iter=5000, tol=1e-4, selection="cyclic")
    mdl_final.fit(Z_tr, y_tr)
    pred_te = mdl_final.predict(Z_te)
    return pred_te, mdl_final.coef_.copy(), best_a


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err * err)))
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else np.nan
    return {
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "r2": round(r2, 5) if np.isfinite(r2) else None,
        "n_obs": int(len(y_true)),
    }


def paired_segment_evaluation(
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_full: np.ndarray,
    seg_ids: np.ndarray,
    years: np.ndarray,
) -> dict[str, Any]:
    """Compute per-segment paired MAE/RMSE/R2 differences and Wilcoxon signed-rank tests."""
    uniq_segs = np.unique(seg_ids)
    d_rmse_all, d_mae_all, d_r2_all = [], [], []
    rel_rmse_all, rel_mae_all = [], []
    seg_years = []

    for sid in uniq_segs:
        m = seg_ids == sid
        if int(m.sum()) < MIN_SEG_EVAL_OBS:
            continue
        yt = y_true[m]
        pb = pred_base[m]
        pf = pred_full[m]

        eb = yt - pb
        ef = yt - pf
        rmse_b = float(np.sqrt(np.mean(eb * eb)))
        rmse_f = float(np.sqrt(np.mean(ef * ef)))
        mae_b = float(np.mean(np.abs(eb)))
        mae_f = float(np.mean(np.abs(ef)))

        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        if ss_tot > 1e-10:
            r2_b = 1.0 - float(np.sum(eb * eb)) / ss_tot
            r2_f = 1.0 - float(np.sum(ef * ef)) / ss_tot
            d_r2_all.append(r2_f - r2_b)

        # Positive reduction means full model improved over base
        d_rmse_all.append(rmse_b - rmse_f)
        d_mae_all.append(mae_b - mae_f)
        rel_rmse_all.append((rmse_b - rmse_f) / rmse_b if rmse_b > 1e-10 else 0.0)
        rel_mae_all.append((mae_b - mae_f) / mae_b if mae_b > 1e-10 else 0.0)
        seg_years.append(int(years[m][0]))

    def summarize_paired(diffs: list[float], rels: list[float]) -> dict[str, Any]:
        arr = np.asarray(diffs, dtype=float)
        rarr = np.asarray(rels, dtype=float)
        n = len(arr)
        if n == 0:
            return {"n_segments": 0}
        frac_imp = float(np.mean(arr > 0))
        med_diff = float(np.median(arr))
        med_rel_pct = float(np.median(rarr) * 100.0)
        p25_rel_pct, p75_rel_pct = np.percentile(rarr * 100.0, [25, 75])
        try:
            stat_w, p_two = stats.wilcoxon(arr, zero_method="wilcox", alternative="two-sided")
            _, p_greater = stats.wilcoxon(arr, zero_method="wilcox", alternative="greater")
        except Exception:
            stat_w, p_two, p_greater = np.nan, np.nan, np.nan
        return {
            "n_segments": n,
            "frac_improved": round(frac_imp, 4),
            "median_reduction": round(med_diff, 6),
            "median_rel_reduction_pct": round(med_rel_pct, 3),
            "p25_rel_reduction_pct": round(float(p25_rel_pct), 3),
            "p75_rel_reduction_pct": round(float(p75_rel_pct), 3),
            "wilcoxon_p_two_sided": float(f"{p_two:.3e}") if np.isfinite(p_two) else None,
            "wilcoxon_p_greater": float(f"{p_greater:.3e}") if np.isfinite(p_greater) else None,
        }

    res: dict[str, Any] = {
        "rmse_paired": summarize_paired(d_rmse_all, rel_rmse_all),
        "mae_paired": summarize_paired(d_mae_all, rel_mae_all),
        "median_delta_r2": round(float(np.median(d_r2_all)), 5) if d_r2_all else None,
    }

    # Year breakdown if both 2023 and 2024 are present
    seg_years_arr = np.asarray(seg_years)
    for yr in (2023, 2024):
        ym = seg_years_arr == yr
        if int(ym.sum()) >= 5:
            res[f"year_{yr}_rmse_paired"] = summarize_paired(
                [d_rmse_all[i] for i in range(len(d_rmse_all)) if ym[i]],
                [rel_rmse_all[i] for i in range(len(rel_rmse_all)) if ym[i]],
            )

    return res


def analyze_top_cross_features(
    data: dict[str, Any],
    resid_oos: np.ndarray,
    beta_2023: np.ndarray,
    beta_2024: np.ndarray,
    beta_lasso_2023: np.ndarray,
    n_local: int,
    comp_key: str,
    horizon_min: int,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Rank cross-system features by out-of-sample residual correlation and cross-year stability."""
    X_cross = data["X_cross"]
    years = data["years"]
    cross_meta = data["cross_meta"]
    n_cross = X_cross.shape[1]

    # Slice cross-system standardized weights from full Ridge/Lasso models
    w23 = beta_2023[n_local:]
    w24 = beta_2024[n_local:]
    wl23 = beta_lasso_2023[n_local:]

    m23 = years == 2023
    m24 = years == 2024

    def safe_corr(x: np.ndarray, e: np.ndarray) -> float:
        vm = np.isfinite(x) & np.isfinite(e)
        if int(vm.sum()) < 50:
            return np.nan
        xv, ev = x[vm], e[vm]
        if np.std(xv) < 1e-10 or np.std(ev) < 1e-10:
            return np.nan
        return float(np.corrcoef(xv, ev)[0, 1])

    rows = []
    for j in range(n_cross):
        xj = X_cross[:, j]
        r_all = safe_corr(xj, resid_oos)
        r_23 = safe_corr(xj[m23], resid_oos[m23])
        r_24 = safe_corr(xj[m24], resid_oos[m24])
        sign_consistent_r = (
            bool(np.sign(r_23) == np.sign(r_24))
            if (np.isfinite(r_23) and np.isfinite(r_24) and r_23 != 0 and r_24 != 0)
            else False
        )
        sign_consistent_w = bool(np.sign(w23[j]) == np.sign(w24[j])) if (w23[j] != 0 and w24[j] != 0) else False

        meta = cross_meta[j]
        rows.append(
            {
                "component_key": comp_key,
                "target_col": COMPONENT_CONFIG[comp_key]["target_col"],
                "horizon_min": horizon_min,
                "variable": meta["variable"],
                "lag_min": meta["lag_min"],
                "group": meta["group"],
                "is_strict_cross": meta["is_strict_cross"],
                "resid_corr_all": round(r_all, 5) if np.isfinite(r_all) else None,
                "abs_resid_corr_all": abs(r_all) if np.isfinite(r_all) else -1.0,
                "resid_corr_2023": round(r_23, 5) if np.isfinite(r_23) else None,
                "resid_corr_2024": round(r_24, 5) if np.isfinite(r_24) else None,
                "cross_year_r_sign_match": sign_consistent_r,
                "ridge_std_beta_2023": round(float(w23[j]), 6),
                "ridge_std_beta_2024": round(float(w24[j]), 6),
                "cross_year_beta_sign_match": sign_consistent_w,
                "lasso_std_beta_2023": round(float(wl23[j]), 6),
            }
        )

    # Sort by |resid_corr_all| descending; keep Top-K overall + Top-5 strict cross if not already in Top-K
    rows.sort(key=lambda r: r["abs_resid_corr_all"], reverse=True)
    top_rows = []
    seen = set()
    for rank_idx, r in enumerate(rows[:top_k], start=1):
        rec = {k: v for k, v in r.items() if k != "abs_resid_corr_all"}
        rec["rank_type"] = "top10_all_cross"
        rec["rank"] = rank_idx
        top_rows.append(rec)
        seen.add((r["variable"], r["lag_min"]))

    # Also record Top-5 strict cross-subsystem features (especially informative for M1 motor & M3 reducer)
    strict_only = [r for r in rows if r["is_strict_cross"]]
    for rank_idx, r in enumerate(strict_only[:5], start=1):
        rec = {k: v for k, v in r.items() if k != "abs_resid_corr_all"}
        rec["rank_type"] = "top5_strict_cross"
        rec["rank"] = rank_idx
        top_rows.append(rec)

    return top_rows


def evaluate_component_horizon(
    segments: list[dict[str, Any]],
    comp_key: str,
    healthy_cross_cols: list[str],
    horizon_min: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run full local vs cross-system evaluation for one (component, horizon)."""
    cfg = COMPONENT_CONFIG[comp_key]
    data = build_feature_dataset(segments, comp_key, healthy_cross_cols, horizon_min)

    X_loc = data["X_local"]
    X_crs = data["X_cross"]
    X_full = np.hstack([X_loc, X_crs])
    strict_idx = data["strict_cross_indices"]
    X_strict = np.hstack([X_loc, X_crs[:, strict_idx]])

    y = data["y"]
    seg_ids = data["seg_ids"]
    years = data["years"]

    n_local = X_loc.shape[1]
    n_cross = X_crs.shape[1]
    n_strict = len(strict_idx)
    n_segs = int(len(np.unique(seg_ids)))

    print(
        f"  [{cfg['label_cn']}] horizon={horizon_min}min | rows={len(y)}, segs={n_segs}, "
        f"d_local={n_local}, d_cross={n_cross} (strict={n_strict})"
    )

    # -------------------------------------------------------------------------
    # Protocol A: Temporal Split (2023 Train -> 2024 Test)
    # -------------------------------------------------------------------------
    m23 = years == 2023
    m24 = years == 2024

    pred_loc_24, beta_loc_23, a_loc_23 = fit_predict_ridge(X_loc[m23], y[m23], seg_ids[m23], X_loc[m24])
    pred_full_24, beta_full_23, a_full_23 = fit_predict_ridge(X_full[m23], y[m23], seg_ids[m23], X_full[m24])
    pred_strict_24, _, a_strict_23 = fit_predict_ridge(X_strict[m23], y[m23], seg_ids[m23], X_strict[m24])
    pred_lasso_24, beta_lasso_23, a_lasso_23 = fit_predict_lasso(X_full[m23], y[m23], seg_ids[m23], X_full[m24])

    # Also fit 2024 Ridge (just to compare standardized cross-system beta signs across 2023 vs 2024)
    _, beta_full_24, _ = fit_predict_ridge(X_full[m24], y[m24], seg_ids[m24], X_full[m23])

    m_loc_24 = compute_metrics(y[m24], pred_loc_24)
    m_full_24 = compute_metrics(y[m24], pred_full_24)
    m_strict_24 = compute_metrics(y[m24], pred_strict_24)
    m_lasso_24 = compute_metrics(y[m24], pred_lasso_24)

    paired_full_24 = paired_segment_evaluation(y[m24], pred_loc_24, pred_full_24, seg_ids[m24], years[m24])
    paired_strict_24 = paired_segment_evaluation(y[m24], pred_loc_24, pred_strict_24, seg_ids[m24], years[m24])
    paired_lasso_24 = paired_segment_evaluation(y[m24], pred_loc_24, pred_lasso_24, seg_ids[m24], years[m24])

    # -------------------------------------------------------------------------
    # Protocol B: 5-Fold GroupKFold by Independent Segment (all 233 segments)
    # -------------------------------------------------------------------------
    gkf = GroupKFold(n_splits=5)
    oof_loc = np.zeros_like(y)
    oof_full = np.zeros_like(y)
    oof_strict = np.zeros_like(y)
    oof_lasso = np.zeros_like(y)

    for itr, ite in gkf.split(X_loc, y, groups=seg_ids):
        p_l, _, _ = fit_predict_ridge(X_loc[itr], y[itr], seg_ids[itr], X_loc[ite])
        p_f, _, _ = fit_predict_ridge(X_full[itr], y[itr], seg_ids[itr], X_full[ite])
        p_s, _, _ = fit_predict_ridge(X_strict[itr], y[itr], seg_ids[itr], X_strict[ite])
        p_la, _, _ = fit_predict_lasso(X_full[itr], y[itr], seg_ids[itr], X_full[ite])

        oof_loc[ite] = p_l
        oof_full[ite] = p_f
        oof_strict[ite] = p_s
        oof_lasso[ite] = p_la

    m_loc_cv = compute_metrics(y, oof_loc)
    m_full_cv = compute_metrics(y, oof_full)
    m_strict_cv = compute_metrics(y, oof_strict)
    m_lasso_cv = compute_metrics(y, oof_lasso)

    paired_full_cv = paired_segment_evaluation(y, oof_loc, oof_full, seg_ids, years)
    paired_strict_cv = paired_segment_evaluation(y, oof_loc, oof_strict, seg_ids, years)
    paired_lasso_cv = paired_segment_evaluation(y, oof_loc, oof_lasso, seg_ids, years)

    # Out-of-sample local baseline residual across all 233 segments
    resid_oos = y - oof_loc

    # Top cross-system features contributing to OOS local residuals
    top_features = analyze_top_cross_features(
        data=data,
        resid_oos=resid_oos,
        beta_2023=beta_full_23,
        beta_2024=beta_full_24,
        beta_lasso_2023=beta_lasso_23,
        n_local=n_local,
        comp_key=comp_key,
        horizon_min=horizon_min,
        top_k=10,
    )

    # Helper for delta summary
    def delta_block(base_m: dict[str, Any], new_m: dict[str, Any]) -> dict[str, Any]:
        d_mae = base_m["mae"] - new_m["mae"]
        d_rmse = base_m["rmse"] - new_m["rmse"]
        d_r2 = (new_m["r2"] - base_m["r2"]) if (new_m["r2"] is not None and base_m["r2"] is not None) else None
        return {
            "mae_reduction": round(d_mae, 6),
            "mae_rel_reduction_pct": round(100.0 * d_mae / base_m["mae"], 3) if base_m["mae"] > 0 else 0.0,
            "rmse_reduction": round(d_rmse, 6),
            "rmse_rel_reduction_pct": round(100.0 * d_rmse / base_m["rmse"], 3) if base_m["rmse"] > 0 else 0.0,
            "r2_gain": round(d_r2, 5) if d_r2 is not None else None,
        }

    # Count Lasso non-zero cross-system features
    n_lasso_nz_cross = int(np.sum(np.abs(beta_lasso_23[n_local:]) > 1e-6))

    summary_h = {
        "horizon_min": horizon_min,
        "n_rows_total": int(len(y)),
        "n_rows_2023": int(m23.sum()),
        "n_rows_2024": int(m24.sum()),
        "n_segments_total": n_segs,
        "n_local_features": n_local,
        "n_cross_features": n_cross,
        "n_strict_cross_features": n_strict,
        "temporal_2023_to_2024": {
            "ridge_local": {**m_loc_24, "alpha": a_loc_23},
            "ridge_local_plus_cross": {
                **m_full_24,
                "alpha": a_full_23,
                "gain_vs_local": delta_block(m_loc_24, m_full_24),
                "paired_segments": paired_full_24,
            },
            "ridge_local_plus_strict_cross": {
                **m_strict_24,
                "alpha": a_strict_23,
                "gain_vs_local": delta_block(m_loc_24, m_strict_24),
                "paired_segments": paired_strict_24,
            },
            "lasso_local_plus_cross": {
                **m_lasso_24,
                "alpha": round(a_lasso_23, 6),
                "n_nonzero_cross_features": n_lasso_nz_cross,
                "gain_vs_local": delta_block(m_loc_24, m_lasso_24),
                "paired_segments": paired_lasso_24,
            },
        },
        "group_5fold_cv_all_233_segs": {
            "ridge_local": m_loc_cv,
            "ridge_local_plus_cross": {
                **m_full_cv,
                "gain_vs_local": delta_block(m_loc_cv, m_full_cv),
                "paired_segments": paired_full_cv,
            },
            "ridge_local_plus_strict_cross": {
                **m_strict_cv,
                "gain_vs_local": delta_block(m_loc_cv, m_strict_cv),
                "paired_segments": paired_strict_cv,
            },
            "lasso_local_plus_cross": {
                **m_lasso_cv,
                "gain_vs_local": delta_block(m_loc_cv, m_lasso_cv),
                "paired_segments": paired_lasso_cv,
            },
        },
        "top5_all_cross_preview": [
            {
                "variable": r["variable"],
                "lag_min": r["lag_min"],
                "group": r["group"],
                "resid_corr_all": r["resid_corr_all"],
                "resid_corr_2023": r["resid_corr_2023"],
                "resid_corr_2024": r["resid_corr_2024"],
                "cross_year_r_sign_match": r["cross_year_r_sign_match"],
            }
            for r in top_features
            if r["rank_type"] == "top10_all_cross"
        ][:5],
    }

    return summary_h, top_features


def run_experiment_03() -> None:
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df, mask_report = load_tbm10_data()
    segments, filter_stats = build_1min_active_segments(df)
    print(f"Segment filtering summary: {json.dumps(filter_stats, ensure_ascii=False)}")

    healthy_cross_cols, pool_audit = audit_cross_candidates(segments)

    comp_results: dict[str, Any] = {}
    all_top_rows: list[dict[str, Any]] = []

    for comp_key, cfg in COMPONENT_CONFIG.items():
        print(f"\n=== Component: {cfg['label_cn']} ({cfg['target_col']}) ===")
        comp_results[comp_key] = {
            "target_col": cfg["target_col"],
            "label_cn": cfg["label_cn"],
            "local_load_cols": cfg["local_load_cols"],
            "horizons": {},
        }
        for h in (1, 15):
            h_res, top_rows = evaluate_component_horizon(
                segments=segments,
                comp_key=comp_key,
                healthy_cross_cols=healthy_cross_cols,
                horizon_min=h,
            )
            comp_results[comp_key]["horizons"][f"h{h}min"] = h_res
            all_top_rows.extend(top_rows)

            # Quick console summary
            t_gain = h_res["temporal_2023_to_2024"]["ridge_local_plus_cross"]["gain_vs_local"]
            t_pair = h_res["temporal_2023_to_2024"]["ridge_local_plus_cross"]["paired_segments"]["rmse_paired"]
            cv_gain = h_res["group_5fold_cv_all_233_segs"]["ridge_local_plus_cross"]["gain_vs_local"]
            cv_pair = h_res["group_5fold_cv_all_233_segs"]["ridge_local_plus_cross"]["paired_segments"]["rmse_paired"]
            print(
                f"    -> Temporal 23->24: R2 {h_res['temporal_2023_to_2024']['ridge_local']['r2']} -> "
                f"{h_res['temporal_2023_to_2024']['ridge_local_plus_cross']['r2']} "
                f"(RMSE {t_gain['rmse_rel_reduction_pct']:+.2f}%, seg_imp={t_pair['frac_improved']*100:.1f}%, p={t_pair['wilcoxon_p_greater']})"
            )
            print(
                f"    -> 5-Fold GroupCV : R2 {h_res['group_5fold_cv_all_233_segs']['ridge_local']['r2']} -> "
                f"{h_res['group_5fold_cv_all_233_segs']['ridge_local_plus_cross']['r2']} "
                f"(RMSE {cv_gain['rmse_rel_reduction_pct']:+.2f}%, seg_imp={cv_pair['frac_improved']*100:.1f}%, p={cv_pair['wilcoxon_p_greater']})"
            )

    # Save exp03_top_cross_features.csv
    top_df = pd.DataFrame(all_top_rows)
    top_csv_path = OUT_DIR / "exp03_top_cross_features.csv"
    top_df.to_csv(top_csv_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved {top_csv_path} ({len(top_df)} rows).")

    # Save exp03_summary.json
    summary = {
        "experiment": "exp03_cross_system_residuals",
        "elapsed_seconds": round(time.time() - t_start, 2),
        "config": {
            "max_gap_seconds": MAX_GAP_SECONDS,
            "resample_grid": "1min (mean within continuous block, no cross-gap interpolation)",
            "min_segment_minutes": MIN_SEG_MINUTES,
            "min_excavation_ratio": MIN_EXCAV_RATIO,
            "local_lags_min": LOCAL_LAGS,
            "cross_lags_min": CROSS_LAGS,
            "horizons_min": [1, 15],
            "control_water_cols": CONTROL_WATER_COLS,
            "ridge_alpha_grid": RIDGE_ALPHAS,
            "quarantined_files": [f"{d}/{f}" for d, f in sorted(QUARANTINED_FILES)],
            "hard_excluded_faulty_cols": sorted(HARD_EXCLUDED_COLS),
        },
        "sentinel_masking_counts": mask_report,
        "segment_filter_stats": filter_stats,
        "cross_pool_audit": pool_audit,
        "components": comp_results,
    }

    summary_path = OUT_DIR / "exp03_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Saved {summary_path} in {time.time() - t_start:.1f}s.")


if __name__ == "__main__":
    run_experiment_03()
