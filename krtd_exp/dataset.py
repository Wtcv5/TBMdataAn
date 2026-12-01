"""Unified TBM10 dataset, strict temporal split, and pure-forecasting windowing.

Strict guarantees:
1. Reproduces Exp 02/03's exact 233 active 1-minute resampled segments
   (2023: 113 segments, 2024: 120 segments), broken at >60s gaps without interpolation.
2. Masks out-of-range temperature/load sentinels and excludes the 8 audited faulty columns.
3. Temporal extrapolation split:
   - Train: first 85% of 2023 segments (96 segments, chronological)
   - Val:   last  15% of 2023 segments (17 segments, chronological)
   - Test:  all 120 segments of 2024 (strictly blind, never used for scaling/imputation/tuning)
4. Pure Forecasting Mode:
   - Input window strictly in [t - L + 1, t] (L = 30 min)
   - Targets at t + h for h in {5, 15, 30} min
   - Strictly causal within-segment forward-fill + Train-only median fallback (no bfill!)
"""

from __future__ import annotations

import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from krtd_exp.config import (
    CACHE_DIR,
    COMPONENT_ORDER,
    EXCLUDED_FAULT_COLS,
    HISTORY_LEN,
    HORIZONS,
    MAX_GAP_SECONDS,
    MAX_HORIZON,
    MIN_EXCAV_RATIO,
    MIN_SEG_MINUTES,
    MIN_THRUST_STD,
    MIN_TORQUE_STD,
    MODEL_FEATURE_COLS,
    QUARANTINED_FILES,
    RAW_REQUIRED_COLS,
    RAW_ROOT,
    REGIME_EXCAVATING,
    REGIME_SHUTDOWN,
    REGIME_TRANSITION,
    RESULTS_DIR,
    TARGET_COLS,
    TEMP_LIKE_COLS,
    TRAIN_RATIO_2023,
)

CACHE_FILE = CACHE_DIR / "active_segments_233.pkl"


def _load_raw_tbm10() -> tuple[pd.DataFrame, dict[str, int]]:
    """Load required columns from all non-quarantined TBM10 CSV files and mask anomalies."""
    t0 = time.time()
    tbm10_dirs = sorted(p for p in RAW_ROOT.glob("TBM10*") if p.is_dir())
    req_set = set(RAW_REQUIRED_COLS)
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
            for col in RAW_REQUIRED_COLS:
                if col not in df.columns:
                    df[col] = np.nan
            frames.append(df[RAW_REQUIRED_COLS])
            loaded += 1

    print(f"[dataset] Loaded {loaded} CSVs (skipped {skipped} quarantined) in {time.time() - t0:.1f}s.")
    full = pd.concat(frames, ignore_index=True)

    full["timestamp"] = pd.to_datetime(full["运行时间-time"], errors="coerce")
    full = full.dropna(subset=["timestamp"]).sort_values("timestamp")
    before = len(full)
    full = full.drop_duplicates(subset=["timestamp"], keep="first").reset_index(drop=True)
    print(f"[dataset] Rows: {len(full)} (dropped {before - len(full)} duplicate timestamps).")

    for col in RAW_REQUIRED_COLS:
        if col != "运行时间-time":
            full[col] = pd.to_numeric(full[col], errors="coerce")

    mask_report: dict[str, int] = {}
    for tcol in sorted(TEMP_LIKE_COLS):
        bad = (full[tcol] <= -50.0) | (full[tcol] >= 200.0)
        n_bad = int(bad.sum())
        if n_bad > 0:
            mask_report[tcol] = n_bad
            full.loc[bad, tcol] = np.nan

    non_temp_cols = [
        c for c in RAW_REQUIRED_COLS if c not in TEMP_LIKE_COLS and c not in ("运行时间-time", "掘进状态")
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

    print(f"[dataset] Masked out-of-range/sentinel values in {len(mask_report)} columns.")
    return full, mask_report


def _extract_233_active_segments(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Reproduce Exp 02/03's exact 233 qualified active 1-minute segments."""
    dt_s = df["timestamp"].diff().dt.total_seconds()
    gap_break = (dt_s > MAX_GAP_SECONDS) | dt_s.isna()
    df["block_id"] = gap_break.cumsum()

    numeric_cols = [c for c in RAW_REQUIRED_COLS if c != "运行时间-time"]
    segments: list[dict[str, Any]] = []

    for block_id, grp in df.groupby("block_id", sort=True):
        dur_min = (grp["timestamp"].iloc[-1] - grp["timestamp"].iloc[0]).total_seconds() / 60.0
        if dur_min < MIN_SEG_MINUTES:
            continue

        g_idx = grp.set_index("timestamp")[numeric_cols]
        res = g_idx.resample("1min").mean()
        if len(res) < MIN_SEG_MINUTES:
            continue

        excav_ratio = float((res["掘进状态"] >= 0.5).mean())
        if excav_ratio < MIN_EXCAV_RATIO:
            continue

        torque_std = float(res["刀盘扭矩"].std(skipna=True)) if res["刀盘扭矩"].notna().sum() > 5 else 0.0
        thrust_std = float(res["推力"].std(skipna=True)) if res["推力"].notna().sum() > 5 else 0.0
        if torque_std < MIN_TORQUE_STD and thrust_std < MIN_THRUST_STD:
            continue

        # Keep only clean MODEL_FEATURE_COLS (guarantees 8 faulty cols are never present)
        clean_df = res[MODEL_FEATURE_COLS].astype(np.float32)
        year = int(clean_df.index[0].year)
        segments.append(
            {
                "seg_id": int(block_id),
                "year": year,
                "start_time": clean_df.index[0],
                "end_time": clean_df.index[-1],
                "n_min": int(len(clean_df)),
                "excav_ratio": round(excav_ratio, 4),
                "df": clean_df,
            }
        )

    # Sort chronologically
    segments.sort(key=lambda s: s["start_time"])
    return segments


def load_or_build_segments(force_rebuild: bool = False) -> list[dict[str, Any]]:
    """Load cached 233 active segments or build them from raw CSVs."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if CACHE_FILE.exists() and not force_rebuild:
        with open(CACHE_FILE, "rb") as f:
            payload = pickle.load(f)
        if payload.get("feature_cols") == MODEL_FEATURE_COLS and len(payload.get("segments", [])) == 233:
            print(f"[dataset] Loaded 233 cached segments from {CACHE_FILE}.")
            return payload["segments"]

    raw_df, mask_report = _load_raw_tbm10()
    segments = _extract_233_active_segments(raw_df)

    n_total = len(segments)
    n_2023 = sum(1 for s in segments if s["year"] == 2023)
    n_2024 = sum(1 for s in segments if s["year"] == 2024)
    assert n_total == 233 and n_2023 == 113 and n_2024 == 120, (
        f"Expected 233 segments (113 in 2023, 120 in 2024), got {n_total} ({n_2023}, {n_2024})"
    )

    with open(CACHE_FILE, "wb") as f:
        pickle.dump(
            {
                "feature_cols": MODEL_FEATURE_COLS,
                "mask_report": mask_report,
                "segments": segments,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    print(f"[dataset] Cached 233 segments to {CACHE_FILE}.")
    return segments


@dataclass
class SplitData:
    """Container for one split (train / val / test) in pure forecasting mode."""
    name: str
    seg_ids: list[int]
    seg_arrays_raw: list[np.ndarray]      # list of (T_s, F) float32, causally imputed (no future leak)
    seg_arrays_scaled: list[np.ndarray]   # list of (T_s, F) float32, scaled by Train scaler
    sample_seg_idx: np.ndarray            # (N,) index into seg_arrays_*
    sample_seg_id: np.ndarray             # (N,) original segment block_id
    sample_t: np.ndarray                  # (N,) anchor minute index t inside segment (input is [t-L+1 : t+1])
    y_base: np.ndarray                    # (N, 4) float32: T_p(t)
    y_true: np.ndarray                    # (N, 4, 3) float32: T_p(t + h) for h in HORIZONS
    y_delta: np.ndarray                   # (N, 4, 3) float32: T_p(t + h) - T_p(t)
    regimes: np.ndarray                   # (N, 3) int8: post-hoc regime label for [t, t+h]

    @property
    def n_samples(self) -> int:
        return int(len(self.sample_t))

    @property
    def n_segments(self) -> int:
        return int(len(self.seg_ids))


@dataclass
class ThermalForecastDataset:
    """Unified dataset bundle holding train/val/test splits and Train-fitted scalers."""
    feature_cols: list[str]
    target_cols: list[str]
    target_indices: list[int]
    horizons: list[int]
    history_len: int
    train: SplitData
    val: SplitData
    test: SplitData
    train_medians: np.ndarray             # (F,) float32
    feature_mean: np.ndarray              # (F,) float32
    feature_std: np.ndarray               # (F,) float32
    delta_std: np.ndarray                 # (4, 3) float32 (Train std of y_delta for balanced loss)
    manifest_df: pd.DataFrame


def _causal_impute_segment(arr_raw: np.ndarray, train_medians: np.ndarray) -> np.ndarray:
    """Strictly causal within-segment forward fill + Train-only median fallback.

    Never uses backward fill (bfill) so no future values ever leak backward.
    """
    out = arr_raw.copy()
    T, F = out.shape
    for j in range(F):
        col = out[:, j]
        if not np.isnan(col).any():
            continue
        # Forward fill
        valid_mask = ~np.isnan(col)
        if valid_mask.any():
            idx = np.where(valid_mask, np.arange(T), 0)
            np.maximum.accumulate(idx, out=idx)
            col = col[idx]
        # Leading NaNs (before first valid obs in segment) -> Train median
        still_nan = np.isnan(col)
        if still_nan.any():
            col[still_nan] = train_medians[j]
        out[:, j] = col
    return out


def _build_split(
    name: str,
    segments: list[dict[str, Any]],
    train_medians: np.ndarray,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    target_indices: list[int],
    excav_col_idx: int,
) -> SplitData:
    """Build sliding window indices and targets within each independent segment."""
    seg_ids: list[int] = []
    seg_arrays_raw: list[np.ndarray] = []
    seg_arrays_scaled: list[np.ndarray] = []

    sample_seg_idx_list: list[np.ndarray] = []
    sample_seg_id_list: list[np.ndarray] = []
    sample_t_list: list[np.ndarray] = []
    y_base_list: list[np.ndarray] = []
    y_true_list: list[np.ndarray] = []
    y_delta_list: list[np.ndarray] = []
    regimes_list: list[np.ndarray] = []

    n_targets = len(target_indices)
    n_horizons = len(HORIZONS)

    for s_idx, seg in enumerate(segments):
        raw_arr = seg["df"].to_numpy(dtype=np.float32, copy=True)
        T = raw_arr.shape[0]
        if T < HISTORY_LEN + MAX_HORIZON:
            continue

        # Identify valid anchor indices t using RAW (unimputed) targets so we never evaluate on imputed targets
        raw_targets = raw_arr[:, target_indices]  # (T, 4)
        t_candidates = np.arange(HISTORY_LEN - 1, T - MAX_HORIZON, dtype=np.int32)
        if len(t_candidates) == 0:
            continue

        valid = np.all(np.isfinite(raw_targets[t_candidates]), axis=1)
        for h in HORIZONS:
            valid &= np.all(np.isfinite(raw_targets[t_candidates + h]), axis=1)

        t_valid = t_candidates[valid]
        if len(t_valid) == 0:
            continue

        # Strictly causal imputation for input features
        imp_arr = _causal_impute_segment(raw_arr, train_medians)
        scaled_arr = ((imp_arr - feature_mean) / feature_std).astype(np.float32)

        # Targets from RAW unimputed observations
        yb = raw_targets[t_valid]  # (N_s, 4)
        yt = np.empty((len(t_valid), n_targets, n_horizons), dtype=np.float32)
        yd = np.empty((len(t_valid), n_targets, n_horizons), dtype=np.float32)
        for hi, h in enumerate(HORIZONS):
            yt[:, :, hi] = raw_targets[t_valid + h]
            yd[:, :, hi] = yt[:, :, hi] - yb

        # Post-hoc regime labels over [t, t + h] (inclusive)
        excav_bin = (imp_arr[:, excav_col_idx] >= 0.5).astype(np.int8)
        # Prefix sum for O(1) window sum queries
        csum = np.concatenate([[0], np.cumsum(excav_bin, dtype=np.int32)])
        reg = np.empty((len(t_valid), n_horizons), dtype=np.int8)
        for hi, h in enumerate(HORIZONS):
            win_len = h + 1
            win_sum = csum[t_valid + h + 1] - csum[t_valid]
            r = np.full(len(t_valid), REGIME_TRANSITION, dtype=np.int8)
            r[win_sum == win_len] = REGIME_EXCAVATING
            r[win_sum == 0] = REGIME_SHUTDOWN
            reg[:, hi] = r

        seg_ids.append(seg["seg_id"])
        seg_arrays_raw.append(imp_arr)
        seg_arrays_scaled.append(scaled_arr)

        cur_local_idx = len(seg_ids) - 1
        sample_seg_idx_list.append(np.full(len(t_valid), cur_local_idx, dtype=np.int32))
        sample_seg_id_list.append(np.full(len(t_valid), seg["seg_id"], dtype=np.int32))
        sample_t_list.append(t_valid)
        y_base_list.append(yb)
        y_true_list.append(yt)
        y_delta_list.append(yd)
        regimes_list.append(reg)

    return SplitData(
        name=name,
        seg_ids=seg_ids,
        seg_arrays_raw=seg_arrays_raw,
        seg_arrays_scaled=seg_arrays_scaled,
        sample_seg_idx=np.concatenate(sample_seg_idx_list),
        sample_seg_id=np.concatenate(sample_seg_id_list),
        sample_t=np.concatenate(sample_t_list),
        y_base=np.concatenate(y_base_list, axis=0),
        y_true=np.concatenate(y_true_list, axis=0),
        y_delta=np.concatenate(y_delta_list, axis=0),
        regimes=np.concatenate(regimes_list, axis=0),
    )


def build_dataset(force_rebuild_cache: bool = False) -> ThermalForecastDataset:
    """Build the unified Train/Val/Test dataset with strict anti-leakage checks."""
    # Verify none of the 8 audited faulty columns are in MODEL_FEATURE_COLS
    overlap_faults = EXCLUDED_FAULT_COLS.intersection(MODEL_FEATURE_COLS)
    assert not overlap_faults, f"Faulty columns leaked into MODEL_FEATURE_COLS: {overlap_faults}"

    segments = load_or_build_segments(force_rebuild=force_rebuild_cache)

    segs_2023 = sorted([s for s in segments if s["year"] == 2023], key=lambda s: s["start_time"])
    segs_2024 = sorted([s for s in segments if s["year"] == 2024], key=lambda s: s["start_time"])

    n_train = int(round(len(segs_2023) * TRAIN_RATIO_2023))  # round(113 * 0.85) = 96
    train_segs = segs_2023[:n_train]
    val_segs = segs_2023[n_train:]
    test_segs = segs_2024

    # Strict anti-leakage split assertions
    train_ids = {s["seg_id"] for s in train_segs}
    val_ids = {s["seg_id"] for s in val_segs}
    test_ids = {s["seg_id"] for s in test_segs}
    assert train_ids.isdisjoint(val_ids) and train_ids.isdisjoint(test_ids) and val_ids.isdisjoint(test_ids)
    assert max(s["end_time"] for s in train_segs) <= min(s["start_time"] for s in val_segs), (
        "Train/Val temporal ordering violated!"
    )
    assert max(s["end_time"] for s in val_segs) < min(s["start_time"] for s in test_segs), (
        "Val/Test temporal ordering violated!"
    )
    assert all(s["year"] == 2024 for s in test_segs)

    # Save split manifest
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    for split_name, split_segs in [("train", train_segs), ("val", val_segs), ("test", test_segs)]:
        for s in split_segs:
            manifest_rows.append(
                {
                    "seg_id": s["seg_id"],
                    "split": split_name,
                    "year": s["year"],
                    "start_time": s["start_time"],
                    "end_time": s["end_time"],
                    "n_min": s["n_min"],
                    "excav_ratio": s["excav_ratio"],
                }
            )
    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(RESULTS_DIR / "split_manifest.csv", index=False, encoding="utf-8-sig")

    # Fit medians & StandardScaler STRICTLY on Train segments only
    train_concat = np.concatenate(
        [s["df"].to_numpy(dtype=np.float32, copy=False) for s in train_segs], axis=0
    )
    train_medians = np.nanmedian(train_concat, axis=0).astype(np.float32)
    train_medians = np.where(np.isfinite(train_medians), train_medians, 0.0).astype(np.float32)

    # Compute mean/std on causally-imputed Train segments
    train_imp_concat = np.concatenate(
        [_causal_impute_segment(s["df"].to_numpy(dtype=np.float32, copy=True), train_medians) for s in train_segs],
        axis=0,
    )
    feature_mean = np.mean(train_imp_concat, axis=0).astype(np.float32)
    feature_std = np.std(train_imp_concat, axis=0).astype(np.float32)
    feature_std = np.where(feature_std < 1e-6, 1.0, feature_std).astype(np.float32)

    target_indices = [MODEL_FEATURE_COLS.index(c) for c in TARGET_COLS]
    excav_col_idx = MODEL_FEATURE_COLS.index("掘进状态")

    train_split = _build_split("train", train_segs, train_medians, feature_mean, feature_std, target_indices, excav_col_idx)
    val_split = _build_split("val", val_segs, train_medians, feature_mean, feature_std, target_indices, excav_col_idx)
    test_split = _build_split("test", test_segs, train_medians, feature_mean, feature_std, target_indices, excav_col_idx)

    # Train delta std per (component, horizon) for balanced multi-task training
    delta_std = np.std(train_split.y_delta, axis=0).astype(np.float32)
    delta_std = np.where(delta_std < 1e-6, 1.0, delta_std).astype(np.float32)

    print(
        f"[dataset] Split summary: "
        f"Train={train_split.n_segments} segs ({train_split.n_samples:,} samples) | "
        f"Val={val_split.n_segments} segs ({val_split.n_samples:,} samples) | "
        f"Test={test_split.n_segments} segs ({test_split.n_samples:,} samples) | "
        f"Features={len(MODEL_FEATURE_COLS)}"
    )

    return ThermalForecastDataset(
        feature_cols=list(MODEL_FEATURE_COLS),
        target_cols=list(TARGET_COLS),
        target_indices=target_indices,
        horizons=list(HORIZONS),
        history_len=HISTORY_LEN,
        train=train_split,
        val=val_split,
        test=test_split,
        train_medians=train_medians,
        feature_mean=feature_mean,
        feature_std=feature_std,
        delta_std=delta_std,
        manifest_df=manifest_df,
    )


if __name__ == "__main__":
    ds = build_dataset()
    for sp in [ds.train, ds.val, ds.test]:
        print(f"--- {sp.name.upper()} ---")
        for hi, h in enumerate(ds.horizons):
            r = sp.regimes[:, hi]
            n_tot = len(r)
            n_exc = int((r == REGIME_EXCAVATING).sum())
            n_trn = int((r == REGIME_TRANSITION).sum())
            n_shd = int((r == REGIME_SHUTDOWN).sum())
            print(
                f"  H={h:2d}m: total={n_tot:,} | excav={n_exc:,} ({n_exc/n_tot:.1%}) | "
                f"trans={n_trn:,} ({n_trn/n_tot:.1%}) | shut={n_shd:,} ({n_shd/n_tot:.1%})"
            )
