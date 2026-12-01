"""Unified evaluation metrics and paired Wilcoxon significance utilities.

Evaluates multi-horizon (H in {5, 15, 30} min) predictions across 4 target components:
- Overall MAE / RMSE (deg C)
- Excavating-regime MAE / RMSE (deg C)
- Start-stop transition-regime MAE / RMSE (deg C)
- Steady-shutdown-regime MAE / RMSE (deg C, supplementary)
- Per-segment RMSE distribution across the 120 independent 2024 test segments
- Paired Wilcoxon signed-rank test (cand vs reference) on per-segment RMSE
- Persistence of per-model per-segment RMSE CSV and test prediction NPZ files
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from krtd_exp.config import (
    COMPONENT_CONFIG,
    COMPONENT_ORDER,
    HORIZONS,
    PER_SEG_DIR,
    PRED_DIR,
    REGIME_EXCAVATING,
    REGIME_SHUTDOWN,
    REGIME_TRANSITION,
)


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return float("nan")
    return float(np.mean(np.abs(y_pred - y_true)))


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def evaluate_predictions(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    seg_ids: np.ndarray,
    regimes: np.ndarray,
    horizons: list[int] | None = None,
    components: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate predictions of shape (N, n_components, n_horizons) in degrees C.

    Returns:
      summary_df: one row per (model, component, horizon) with overall & regime metrics
                  and per-segment RMSE quantiles (p25, p50, p75, mean).
      per_seg_df: one row per (model, component, horizon, seg_id) with n_obs, mae, rmse.
    """
    horizons = list(horizons or HORIZONS)
    components = list(components or COMPONENT_ORDER)

    assert y_true.shape == y_pred.shape, f"Shape mismatch: {y_true.shape} vs {y_pred.shape}"
    assert y_true.ndim == 3 and y_true.shape[1] == len(components) and y_true.shape[2] == len(horizons)
    assert len(seg_ids) == len(y_true) and regimes.shape == (len(y_true), len(horizons))

    unique_segs = np.unique(seg_ids)
    # Pre-compute boolean masks or index lists per segment for speed
    seg_indices = {int(sid): np.where(seg_ids == sid)[0] for sid in unique_segs}

    summary_rows: list[dict[str, Any]] = []
    per_seg_rows: list[dict[str, Any]] = []

    for ci, comp_key in enumerate(components):
        label_cn = COMPONENT_CONFIG[comp_key]["label_cn"]
        for hi, h in enumerate(horizons):
            yt = y_true[:, ci, hi]
            yp = y_pred[:, ci, hi]
            reg = regimes[:, hi]

            err = yp - yt
            abs_err = np.abs(err)
            sq_err = err ** 2

            overall_mae = float(np.mean(abs_err))
            overall_rmse = float(np.sqrt(np.mean(sq_err)))

            m_exc = reg == REGIME_EXCAVATING
            m_trn = reg == REGIME_TRANSITION
            m_shd = reg == REGIME_SHUTDOWN

            exc_mae = float(np.mean(abs_err[m_exc])) if m_exc.any() else float("nan")
            exc_rmse = float(np.sqrt(np.mean(sq_err[m_exc]))) if m_exc.any() else float("nan")
            trn_mae = float(np.mean(abs_err[m_trn])) if m_trn.any() else float("nan")
            trn_rmse = float(np.sqrt(np.mean(sq_err[m_trn]))) if m_trn.any() else float("nan")
            shd_mae = float(np.mean(abs_err[m_shd])) if m_shd.any() else float("nan")
            shd_rmse = float(np.sqrt(np.mean(sq_err[m_shd]))) if m_shd.any() else float("nan")

            # Per-segment RMSE across all unique test segments
            seg_rmses = []
            for sid, idx in seg_indices.items():
                s_mae = float(np.mean(abs_err[idx]))
                s_rmse = float(np.sqrt(np.mean(sq_err[idx])))
                seg_rmses.append(s_rmse)
                per_seg_rows.append(
                    {
                        "model": model_name,
                        "component": comp_key,
                        "label_cn": label_cn,
                        "horizon": int(h),
                        "seg_id": sid,
                        "n_obs": int(len(idx)),
                        "mae": s_mae,
                        "rmse": s_rmse,
                    }
                )

            seg_rmses_arr = np.asarray(seg_rmses, dtype=np.float64)
            summary_rows.append(
                {
                    "model": model_name,
                    "component": comp_key,
                    "label_cn": label_cn,
                    "horizon": int(h),
                    "n_samples": int(len(yt)),
                    "n_segments": int(len(unique_segs)),
                    "overall_mae": overall_mae,
                    "overall_rmse": overall_rmse,
                    "excav_mae": exc_mae,
                    "excav_rmse": exc_rmse,
                    "excav_n": int(m_exc.sum()),
                    "trans_mae": trn_mae,
                    "trans_rmse": trn_rmse,
                    "trans_n": int(m_trn.sum()),
                    "shut_mae": shd_mae,
                    "shut_rmse": shd_rmse,
                    "shut_n": int(m_shd.sum()),
                    "seg_rmse_mean": float(np.mean(seg_rmses_arr)),
                    "seg_rmse_p25": float(np.percentile(seg_rmses_arr, 25)),
                    "seg_rmse_p50": float(np.percentile(seg_rmses_arr, 50)),
                    "seg_rmse_p75": float(np.percentile(seg_rmses_arr, 75)),
                }
            )

    return pd.DataFrame(summary_rows), pd.DataFrame(per_seg_rows)


def paired_wilcoxon_from_per_seg(
    per_seg_ref: pd.DataFrame,
    per_seg_cand: pd.DataFrame,
    metric: str = "rmse",
) -> pd.DataFrame:
    """Compute paired Wilcoxon signed-rank test (cand vs ref) across independent segments.

    Aligns on (component, horizon, seg_id). Tests whether cand < ref (improvement).
    """
    merged = pd.merge(
        per_seg_ref[["component", "label_cn", "horizon", "seg_id", metric]],
        per_seg_cand[["component", "horizon", "seg_id", metric]],
        on=["component", "horizon", "seg_id"],
        suffixes=("_ref", "_cand"),
        how="inner",
    )

    rows = []
    for (comp_key, h), grp in merged.groupby(["component", "horizon"], sort=False):
        ref_v = grp[f"{metric}_ref"].to_numpy(dtype=np.float64)
        cand_v = grp[f"{metric}_cand"].to_numpy(dtype=np.float64)
        diff = ref_v - cand_v  # positive => candidate improved over reference
        rel_drop = np.where(ref_v > 1e-12, diff / ref_v, 0.0)

        improve_rate = float(np.mean(diff > 0.0))
        median_rel_drop = float(np.median(rel_drop))

        nz = diff[np.abs(diff) > 1e-12]
        if len(nz) >= 5:
            # One-sided test: H1 is diff > 0 (cand < ref)
            res_one = stats.wilcoxon(nz, alternative="greater")
            p_one = float(res_one.pvalue)
            res_two = stats.wilcoxon(nz, alternative="two-sided")
            p_two = float(res_two.pvalue)
        else:
            p_one = float("nan")
            p_two = float("nan")

        rows.append(
            {
                "component": comp_key,
                "label_cn": grp["label_cn"].iloc[0],
                "horizon": int(h),
                "n_paired_segs": int(len(grp)),
                "improve_seg_ratio": improve_rate,
                "median_seg_rmse_drop_pct": median_rel_drop * 100.0,
                "wilcoxon_p_greater": p_one,
                "wilcoxon_p_twosided": p_two,
            }
        )

    return pd.DataFrame(rows)


def save_model_artifacts(
    model_slug: str,
    per_seg_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    seg_ids: np.ndarray,
    regimes: np.ndarray,
    extra_arrays: dict[str, np.ndarray] | None = None,
) -> tuple[Path, Path]:
    """Save individual model's per-segment RMSE CSV and test predictions NPZ.

    Designed so downstream KRTD-Net runs can directly load any baseline's
    120-segment RMSE or raw predictions for paired Wilcoxon significance testing.
    """
    PER_SEG_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    seg_csv_path = PER_SEG_DIR / f"{model_slug}_per_segment_rmse.csv"
    per_seg_df.to_csv(seg_csv_path, index=False, encoding="utf-8-sig")

    pred_npz_path = PRED_DIR / f"{model_slug}_test_preds.npz"
    payload: dict[str, Any] = {
        "y_true": y_true.astype(np.float32),
        "y_pred": y_pred.astype(np.float32),
        "seg_ids": seg_ids.astype(np.int32),
        "regimes": regimes.astype(np.int8),
        "components": np.array(COMPONENT_ORDER),
        "horizons": np.array(HORIZONS, dtype=np.int32),
    }
    if extra_arrays:
        payload.update(extra_arrays)
    np.savez_compressed(pred_npz_path, **payload)
    return seg_csv_path, pred_npz_path
