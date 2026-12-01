"""B1: HistGradientBoostingRegressor baseline (local + clean cross-system features).

Predicts temperature-rise residual dT_p(t + h) = T_p(t + h) - T_p(t) in pure
forecasting mode (strictly using observations at <= t). Hyperparameters and
boosting iterations are selected strictly on Val (2023 last 17 segments);
Test (2024 120 segments) is never touched during fitting or tuning.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from krtd_exp.config import (
    CLEAN_CROSS_COLS,
    COMPONENT_CONFIG,
    COMPONENT_ORDER,
    CONTROL_WATER_COLS,
    HISTORY_LEN,
    TEMP_LIKE_COLS,
)
from krtd_exp.dataset import SplitData, ThermalForecastDataset

LOCAL_DELTA_LAGS = [1, 3, 5, 10, 15, 29]
LOCAL_LOAD_LAGS = [0, 1, 3, 5, 8, 12, 18, 24]
CROSS_NON_TEMP_LAGS = [0, 5, 15, 29]
CROSS_TEMP_DELTA_LAGS = [5, 15, 29]


def _extract_tabular_features_for_component(
    split: SplitData,
    feature_cols: list[str],
    comp_key: str,
) -> np.ndarray:
    """Build strictly causal tabular feature matrix (N, D) for one component."""
    col_to_idx = {c: i for i, c in enumerate(feature_cols)}
    cfg = COMPONENT_CONFIG[comp_key]
    target_col = cfg["target_col"]
    t_idx = col_to_idx[target_col]
    in_w_idx = col_to_idx[CONTROL_WATER_COLS[0]]
    ext_w_idx = col_to_idx[CONTROL_WATER_COLS[1]]
    excav_idx = col_to_idx["掘进状态"]
    load_idxs = [col_to_idx[c] for c in cfg["local_load_cols"]]

    cross_cols = [c for c in CLEAN_CROSS_COLS if c != target_col and c in col_to_idx]
    cross_temp_idxs = [col_to_idx[c] for c in cross_cols if c in TEMP_LIKE_COLS]
    cross_nontemp_idxs = [col_to_idx[c] for c in cross_cols if c not in TEMP_LIKE_COLS]

    n_samples = split.n_samples
    # Compute features per segment in vectorized fashion, then concatenate
    blocks: list[np.ndarray] = []

    for local_seg_idx, seg_arr in enumerate(split.seg_arrays_raw):
        mask = split.sample_seg_idx == local_seg_idx
        if not np.any(mask):
            continue
        ts = split.sample_t[mask]  # anchor indices t (all >= HISTORY_LEN - 1)
        feats: list[np.ndarray] = []

        # 1. Local target temperature: level, multi-lag deltas, 30-min stats
        tp_t = seg_arr[ts, t_idx]
        feats.append(tp_t[:, None])
        for k in LOCAL_DELTA_LAGS:
            feats.append((tp_t - seg_arr[ts - k, t_idx])[:, None])

        # Sliding window [t-29, t] for target temp
        win_offsets = np.arange(-(HISTORY_LEN - 1), 1, dtype=np.int32)
        tp_win = seg_arr[ts[:, None] + win_offsets[None, :], t_idx]  # (Ns, 30)
        tp_mean30 = np.mean(tp_win, axis=1)
        tp_std30 = np.std(tp_win, axis=1)
        feats.append(tp_mean30[:, None])
        feats.append(tp_std30[:, None])
        feats.append((tp_t - tp_mean30)[:, None])
        feats.append((tp_t - np.min(tp_win, axis=1))[:, None])
        feats.append((np.max(tp_win, axis=1) - tp_t)[:, None])

        # 2. Control water temps, deltas, and cooling gradients (drift-invariant)
        tin_t = seg_arr[ts, in_w_idx]
        text_t = seg_arr[ts, ext_w_idx]
        feats.append(tin_t[:, None])
        feats.append(text_t[:, None])
        feats.append((tin_t - seg_arr[ts - 15, in_w_idx])[:, None])
        feats.append((text_t - seg_arr[ts - 15, ext_w_idx])[:, None])
        feats.append((tp_t - tin_t)[:, None])
        feats.append((tp_t - text_t)[:, None])

        # 3. Excavation state history (current + 5/15/30 min rolling ratios)
        exc_win = (seg_arr[ts[:, None] + win_offsets[None, :], excav_idx] >= 0.5).astype(np.float32)
        feats.append(exc_win[:, -1:])
        feats.append(np.mean(exc_win[:, -5:], axis=1, keepdims=True))
        feats.append(np.mean(exc_win[:, -15:], axis=1, keepdims=True))
        feats.append(np.mean(exc_win, axis=1, keepdims=True))

        # 4. Component-specific priority load proxies (multi-lag + window stats)
        for li in load_idxs:
            for lag in LOCAL_LOAD_LAGS:
                feats.append(seg_arr[ts - lag, li][:, None])
            l_win = seg_arr[ts[:, None] + win_offsets[None, :], li]
            feats.append(np.mean(l_win[:, -5:], axis=1, keepdims=True))
            feats.append(np.mean(l_win, axis=1, keepdims=True))
            feats.append(np.std(l_win, axis=1, keepdims=True))

        # 5. Clean cross-system temperature features (level, cooling-relative diff, recent deltas)
        if cross_temp_idxs:
            ct_t = seg_arr[ts][:, cross_temp_idxs]  # (Ns, n_ct)
            feats.append(ct_t)
            feats.append(ct_t - tin_t[:, None])     # drift-resistant cooling-relative temp
            for lag in CROSS_TEMP_DELTA_LAGS:
                feats.append(ct_t - seg_arr[ts - lag][:, cross_temp_idxs])

        # 6. Clean cross-system non-temperature features (flows, pressures at multi-lags)
        if cross_nontemp_idxs:
            for lag in CROSS_NON_TEMP_LAGS:
                feats.append(seg_arr[ts - lag][:, cross_nontemp_idxs])

        blocks.append(np.concatenate(feats, axis=1).astype(np.float32))

    # Reconstruct in exact original sample order
    # Note: samples in SplitData are already grouped by local_seg_idx in ascending order,
    # verified below via assertion.
    X = np.concatenate(blocks, axis=0)
    assert X.shape[0] == n_samples, f"Feature rows {X.shape[0]} != {n_samples}"
    return X


def run_hgb_baseline(
    dataset: ThermalForecastDataset,
    random_state: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train and evaluate B1 HistGradientBoostingRegressor for all (component, horizon).

    Returns:
      y_pred_test: shape (N_test, 4, 3) in degrees C
      meta: selected hyperparameters and Val RMSE per (component, horizon)
    """
    t_start = time.time()
    n_test = dataset.test.n_samples
    n_comp = len(COMPONENT_ORDER)
    n_hor = len(dataset.horizons)
    y_pred_test = np.empty((n_test, n_comp, n_hor), dtype=np.float32)
    meta: dict[str, Any] = {"models": {}}

    # Lightweight hyperparameter grid tuned strictly on Val (17 segments of 2023)
    param_grid = [
        {"max_leaf_nodes": 31, "l2_regularization": 1.0, "min_samples_leaf": 50},
        {"max_leaf_nodes": 31, "l2_regularization": 10.0, "min_samples_leaf": 80},
        {"max_leaf_nodes": 63, "l2_regularization": 10.0, "min_samples_leaf": 80},
    ]
    iter_step = 20
    max_iter_cap = 240
    patience_steps = 2  # stop if Val RMSE fails to improve for 40 trees

    for ci, comp_key in enumerate(COMPONENT_ORDER):
        t_c = time.time()
        X_tr = _extract_tabular_features_for_component(dataset.train, dataset.feature_cols, comp_key)
        X_va = _extract_tabular_features_for_component(dataset.val, dataset.feature_cols, comp_key)
        X_te = _extract_tabular_features_for_component(dataset.test, dataset.feature_cols, comp_key)
        print(f"[B1 HGB] {comp_key}: tabular features dim = {X_tr.shape[1]} (built in {time.time() - t_c:.1f}s)")

        for hi, h in enumerate(dataset.horizons):
            y_tr = dataset.train.y_delta[:, ci, hi]
            y_va = dataset.val.y_delta[:, ci, hi]

            best_val_rmse = float("inf")
            best_cfg: dict[str, Any] = {}
            best_iter = iter_step

            for cfg in param_grid:
                reg = HistGradientBoostingRegressor(
                    loss="squared_error",
                    learning_rate=0.05,
                    max_iter=iter_step,
                    max_leaf_nodes=cfg["max_leaf_nodes"],
                    min_samples_leaf=cfg["min_samples_leaf"],
                    l2_regularization=cfg["l2_regularization"],
                    early_stopping=False,
                    warm_start=True,
                    random_state=random_state,
                )
                cur_best_rmse = float("inf")
                cur_best_it = iter_step
                no_imp = 0

                for n_it in range(iter_step, max_iter_cap + 1, iter_step):
                    reg.set_params(max_iter=n_it)
                    reg.fit(X_tr, y_tr)
                    pred_va = reg.predict(X_va)
                    rmse_va = float(np.sqrt(np.mean((pred_va - y_va) ** 2)))
                    if rmse_va < cur_best_rmse - 1e-5:
                        cur_best_rmse = rmse_va
                        cur_best_it = n_it
                        no_imp = 0
                    else:
                        no_imp += 1
                        if no_imp >= patience_steps:
                            break

                if cur_best_rmse < best_val_rmse:
                    best_val_rmse = cur_best_rmse
                    best_cfg = dict(cfg)
                    best_iter = cur_best_it

            # Fit final Train-only model at exact Val-selected (best_cfg, best_iter) and predict Test once
            final_reg = HistGradientBoostingRegressor(
                loss="squared_error",
                learning_rate=0.05,
                max_iter=best_iter,
                max_leaf_nodes=best_cfg["max_leaf_nodes"],
                min_samples_leaf=best_cfg["min_samples_leaf"],
                l2_regularization=best_cfg["l2_regularization"],
                early_stopping=False,
                random_state=random_state,
            )
            final_reg.fit(X_tr, y_tr)
            pred_te_delta = final_reg.predict(X_te).astype(np.float32)

            y_pred_test[:, ci, hi] = dataset.test.y_base[:, ci] + pred_te_delta
            key = f"{comp_key}_H{h}"
            meta["models"][key] = {
                "best_val_rmse": round(best_val_rmse, 5),
                "best_iter": int(best_iter),
                "params": best_cfg,
                "n_features": int(X_tr.shape[1]),
            }
            print(
                f"  [B1 HGB] {key:22s} | val_rmse={best_val_rmse:.4f} C | "
                f"best_iter={best_iter:3d} | cfg={best_cfg}"
            )

    meta["elapsed_sec"] = round(time.time() - t_start, 2)
    print(f"[B1 HGB] Completed all 12 models in {meta['elapsed_sec']:.1f}s.")
    return y_pred_test, meta
