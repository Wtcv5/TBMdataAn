"""Phase 4 Engineering Value Evaluation for AEI:
1. High-temperature threshold early-warning metrics (Precision, Recall, F1, FAR) on 2024 blind test
   across all Pure & Conditional models at H in {5, 15, 30} min.
2. Counterfactual "What-If" thermal control simulation using trained M4_v3_KRTD_Net (zero retraining):
   - Realized excavation trajectory vs. -20% load derating vs. scheduled shutdown at +10 min
     vs. enhanced cooling (-2 deg C inlet / +30% outer flow).
3. Edge-deployment footprint benchmark (parameter count & inference latency on CPU/GPU).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from krtd_exp.config import COMPONENT_CONFIG, COMPONENT_ORDER, HISTORY_LEN, HORIZONS, RESULTS_DIR
from krtd_exp.dataset import build_dataset
from krtd_exp.models.krtd_net_v3 import (
    GPUKRTDv3Split,
    KRTDNetV3,
    V3_ABLATION_CONFIGS,
    build_krtd_v3_feature_spec,
)
from krtd_exp.run_krtd_v3 import V3_CKPT_DIR, V3_DIR, V3_PRED_DIR


def _binary_alarm_metrics(y_true: np.ndarray, y_pred: np.ndarray, thr: float) -> dict[str, float]:
    yt = y_true >= thr
    yp = y_pred >= thr
    tp = int(np.sum(yt & yp))
    fp = int(np.sum((~yt) & yp))
    fn = int(np.sum(yt & (~yp)))
    tn = int(np.sum((~yt) & (~yp)))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    far = fp / max(fp + tn, 1)
    return {
        "n_pos": int(np.sum(yt)),
        "pos_rate_pct": round(100.0 * float(np.mean(yt)), 2),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "far_pct": round(100.0 * far, 3),
    }


def run_alarm_evaluation() -> pd.DataFrame:
    """Evaluate high-temperature exceedance early warning across saved test predictions."""
    # Operational high-temperature warning thresholds (~90th-95th percentile of active 2024 operation)
    thresholds = {
        "m1_motor": [60.0, 65.0],
        "m3_reducer": [38.0],
        "gear_oil_tank": [40.0],
        "hydraulic_oil_tank": [45.0],
    }

    pred_files: list[tuple[str, str, Path, str]] = [
        ("B0_Persistence", "Pure", RESULTS_DIR / "predictions" / "B0_persistence_test_preds.npz", "y_pred"),
        ("B1_HGB", "Pure", RESULTS_DIR / "predictions" / "B1_hgb_test_preds.npz", "y_pred"),
        ("B2_GRU", "Pure", RESULTS_DIR / "predictions" / "B2_gru_test_preds.npz", "y_pred"),
        ("B3_RevIN_GRU", "Pure", V3_PRED_DIR / "B3_revin_gru_test_preds.npz", "y_pred"),
        ("B4_DLinear", "Pure", V3_PRED_DIR / "B4_dlinear_test_preds.npz", "y_pred"),
        ("B5_TNN", "Pure", V3_PRED_DIR / "B5_tnn_test_preds.npz", "y_pred"),
        ("M4_v3_KRTD_Net", "Pure", V3_PRED_DIR / "M4_v3_test_preds.npz", "y_pred"),
        ("C0_TNN_Cond", "Cond", V3_PRED_DIR / "C0_tnn_cond_test_preds.npz", "y_pred"),
        ("C1_Cond_HGB", "Cond", V3_PRED_DIR / "C1_cond_hgb_test_preds.npz", "y_pred"),
        ("C2_Cond_GRU", "Cond", V3_PRED_DIR / "C2_cond_gru_test_preds.npz", "y_pred"),
        ("M4_v3_KRTD_Net_Cond", "Cond", V3_PRED_DIR / "M4_v3_test_preds.npz", "y_pred_cond_ctrl"),
    ]

    rows = []
    # Exact B0_Persistence from dataset.test.y_base (no npz dependency needed)
    ds_alarm = build_dataset()
    yt_base = ds_alarm.test.y_true
    yp_pers = np.repeat(ds_alarm.test.y_base[:, :, None], len(HORIZONS), axis=2)
    for ci, ck in enumerate(COMPONENT_ORDER):
        for thr in thresholds[ck]:
            for hi, h in enumerate(HORIZONS):
                m = _binary_alarm_metrics(yt_base[:, ci, hi], yp_pers[:, ci, hi], thr)
                rows.append(
                    {
                        "model": "B0_Persistence",
                        "mode": "Pure",
                        "component": ck,
                        "label_cn": COMPONENT_CONFIG[ck]["label_cn"],
                        "threshold_c": thr,
                        "horizon": h,
                        **m,
                    }
                )

    for model_name, mode, path, key in pred_files:
        if model_name == "B0_Persistence" or not path.exists():
            continue
        npz = np.load(path)
        y_true = npz["y_true"]
        y_pred = npz[key]
        for ci, ck in enumerate(COMPONENT_ORDER):
            for thr in thresholds[ck]:
                for hi, h in enumerate(HORIZONS):
                    m = _binary_alarm_metrics(y_true[:, ci, hi], y_pred[:, ci, hi], thr)
                    rows.append(
                        {
                            "model": model_name,
                            "mode": mode,
                            "component": ck,
                            "label_cn": COMPONENT_CONFIG[ck]["label_cn"],
                            "threshold_c": thr,
                            "horizon": h,
                            **m,
                        }
                    )
    df = pd.DataFrame(rows)
    df.to_csv(V3_DIR / "overheating_alarm_eval.csv", index=False, encoding="utf-8-sig")
    return df


@torch.no_grad()
def run_counterfactual_whatif() -> dict[str, Any]:
    """Run counterfactual operational/cooling what-if scenarios on peak-heating 2024 episodes."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = build_dataset()
    spec, clim = build_krtd_v3_feature_spec(dataset)
    te_gpu = GPUKRTDv3Split(dataset.test, spec, HISTORY_LEN, device)

    cfg_m4 = [c for c in V3_ABLATION_CONFIGS if c.slug == "M4_v3"][0]
    ckpt_path = V3_CKPT_DIR / "M4_v3_seed42.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    model = KRTDNetV3(cfg_m4, spec, clim, seed=42).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    # Find sustained high-temperature excavation anchors on 2024 Test:
    # M1 motor >= 60 C at anchor t_0 and stays excavating over [t_0, t_0+30]
    m1_base = dataset.test.y_base[:, 0]
    m1_30 = dataset.test.y_true[:, 0, 2]
    is_excav_30 = dataset.test.regimes[:, 2] == 1  # REGIME_EXCAVATING
    hot_mask = is_excav_30 & (m1_base >= 58.0) & (m1_30 >= 63.0)
    hot_indices = np.where(hot_mask)[0]
    if len(hot_indices) < 20:
        hot_indices = np.where(is_excav_30 & (m1_base >= 52.0))[0]

    idx_t = torch.from_numpy(hot_indices.astype(np.int64)).to(device)
    t_hist, w_fut, c_fut, u_buf, x_hist, _ = te_gpu.get_conditional_batch(idx_t)

    # Baseline: realized excavation trajectory
    z_real = model.forward_conditional(t_hist, w_fut, c_fut, u_buf, x_hist)  # (N_hot, 30, 4)

    # Scenario A: -20% excavation load derating over [t_0..t_0+29]
    u_derate = u_buf.clone()
    u_derate[:, 29:, :] = u_derate[:, 29:, :] * 0.80
    z_derate = model.forward_conditional(t_hist, w_fut, c_fut, u_derate, x_hist)

    # Scenario B: Planned early shutdown starting at t_0 + 10 min
    u_shut10 = u_buf.clone()
    c_shut10 = c_fut.clone()
    u_shut10[:, 39:, :] = 0.0
    c_shut10[:, 10:, 3] = 0.0
    z_shut10 = model.forward_conditional(t_hist, w_fut, c_shut10, u_shut10, x_hist)

    # Scenario C: Enhanced cooling (-2.0 deg C inlet water & +1.0 std outer cooling flow)
    w_cool = w_fut.clone()
    c_cool = c_fut.clone()
    w_cool[:, :, 0] = w_cool[:, :, 0] - 2.0
    w_cool[:, :, 1] = w_cool[:, :, 1] - 2.0
    c_cool[:, :, 1] = c_cool[:, :, 1] + 1.0
    z_cool = model.forward_conditional(t_hist, w_cool, c_cool, u_buf, x_hist)

    # Scenario D: Combined (-20% load derating + enhanced cooling)
    z_comb = model.forward_conditional(t_hist, w_cool, c_cool, u_derate, x_hist)

    # Select one representative peak episode (highest M1 30-min rise among hot_indices)
    rep_local = int(np.argmax(dataset.test.y_true[hot_indices, 0, 2] - dataset.test.y_base[hot_indices, 0]))
    rep_global = int(hot_indices[rep_local])

    # Aggregate 30-min temperature reductions across all hot excavation anchors
    def _delta30(z_cf: torch.Tensor) -> dict[str, float]:
        diff = (z_cf[:, -1, :] - z_real[:, -1, :]).cpu().numpy()  # negative = cooling benefit
        return {
            COMPONENT_ORDER[p]: round(float(np.mean(diff[:, p])), 3)
            for p in range(4)
        }

    # Latency benchmark (1,000 samples batch=1 and batch=256 on CPU & GPU)
    sample_idx = torch.arange(0, 256, device=device)
    th_b, wh_b, ch_b, sh_b, uh_b, xh_b, _ = te_gpu.get_pure_batch(sample_idx, is_train=False)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        _ = model.forward_pure(th_b, wh_b, ch_b, sh_b, uh_b, xh_b)
    if device.type == "cuda":
        torch.cuda.synchronize()
    gpu_ms_per_256 = (time.perf_counter() - t0) / 20.0 * 1000.0

    model_cpu = model.cpu()
    th_1 = th_b[:1].cpu(); wh_1 = wh_b[:1].cpu(); ch_1 = ch_b[:1].cpu()
    sh_1 = sh_b[:1].cpu(); uh_1 = uh_b[:1].cpu(); xh_1 = xh_b[:1].cpu()
    t0 = time.perf_counter()
    for _ in range(50):
        _ = model_cpu.forward_pure(th_1, wh_1, ch_1, sh_1, uh_1, xh_1)
    cpu_ms_per_1 = (time.perf_counter() - t0) / 50.0 * 1000.0

    # Save representative episode trajectories for Fig13 plotting
    np.savez_compressed(
        V3_DIR / "counterfactual_trajectories.npz",
        rep_global_idx=np.array([rep_global], dtype=np.int32),
        t_hist=t_hist[rep_local].cpu().numpy(),
        z_real=z_real[rep_local].cpu().numpy(),
        z_derate=z_derate[rep_local].cpu().numpy(),
        z_shut10=z_shut10[rep_local].cpu().numpy(),
        z_cool=z_cool[rep_local].cpu().numpy(),
        z_comb=z_comb[rep_local].cpu().numpy(),
        all_z_real_30=z_real[:, -1, :].cpu().numpy(),
        all_z_derate_30=z_derate[:, -1, :].cpu().numpy(),
        all_z_shut10_30=z_shut10[:, -1, :].cpu().numpy(),
        all_z_cool_30=z_cool[:, -1, :].cpu().numpy(),
        all_z_comb_30=z_comb[:, -1, :].cpu().numpy(),
    )

    summary = {
        "n_hot_excavation_anchors": int(len(hot_indices)),
        "rep_sample_idx": rep_global,
        "rep_seg_id": int(dataset.test.sample_seg_id[rep_global]),
        "mean_delta_T_30min_C": {
            "A_derate_20pct": _delta30(z_derate),
            "B_shutdown_at_10m": _delta30(z_shut10),
            "C_enhanced_cooling": _delta30(z_cool),
            "D_combined": _delta30(z_comb),
        },
        "latency": {
            "gpu_ms_per_batch256": round(gpu_ms_per_256, 3),
            "cpu_ms_per_single_sample": round(cpu_ms_per_1, 3),
            "params": model_cpu.count_params(),
        },
    }
    with open(V3_DIR / "counterfactual_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def main() -> None:
    print("[run_engineering_eval] Running high-temperature early-warning evaluation...")
    alarm_df = run_alarm_evaluation()
    print(f"  Saved {len(alarm_df)} alarm rows to {V3_DIR / 'overheating_alarm_eval.csv'}")
    m1_60 = alarm_df[(alarm_df["component"] == "m1_motor") & (alarm_df["threshold_c"] == 60.0) & (alarm_df["horizon"] == 15)]
    if not m1_60.empty:
        print("\n  M1 Motor >= 60 C (H=15 min) Early-Warning F1:")
        for _, r in m1_60.iterrows():
            print(f"    {r['model']:22s} ({r['mode']:4s}) | P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} FAR={r['far_pct']:.2f}%")

    print("\n[run_engineering_eval] Running counterfactual thermal what-if simulation...")
    cf = run_counterfactual_whatif()
    print("  Hot excavation anchors:", cf["n_hot_excavation_anchors"])
    for k, v in cf["mean_delta_T_30min_C"].items():
        print(f"    {k:22s}: {v}")
    print("  Inference latency:", cf["latency"])


if __name__ == "__main__":
    main()
