"""Runner for new AEI baselines (Pure: RevIN-GRU, DLinear, TNN; Conditional: Cond-HGB, Cond-GRU, TNN-Cond).

Outputs saved cleanly under `krtd_exp/results/v3/` for direct paired comparison against KRTD-Net v3.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import numpy as np
import pandas as pd
import torch

from krtd_exp.config import COMPONENT_ORDER, GRU_SEEDS, HISTORY_LEN, HORIZONS, RESULTS_DIR
from krtd_exp.dataset import build_dataset
from krtd_exp.metrics import evaluate_predictions
from krtd_exp.models.aei_baselines import (
    DLinearThermal,
    GPUSeqBaselineSplit,
    RevINGRU,
    run_conditional_hgb,
    train_cond_gru_single_seed,
    train_seq_baseline_single_seed,
    train_tnn_single_seed,
)
from krtd_exp.models.krtd_net_v3 import GPUKRTDv3Split, build_krtd_v3_feature_spec
from krtd_exp.run_krtd_v3 import (
    V3_DIR,
    V3_PER_SEG_DIR,
    V3_PRED_DIR,
    _aggregate_seed_per_seg,
    _aggregate_seed_summaries,
    _macro_table,
    _save_v3_artifacts,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=GRU_SEEDS)
    args = parser.parse_args()

    t0 = time.time()
    V3_DIR.mkdir(parents=True, exist_ok=True)
    V3_PER_SEG_DIR.mkdir(parents=True, exist_ok=True)
    V3_PRED_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[run_aei_baselines] Device: {device} | Seeds: {args.seeds}")

    dataset = build_dataset()
    spec, _ = build_krtd_v3_feature_spec(dataset)

    tr_seq = GPUSeqBaselineSplit(dataset.train, dataset.target_indices, HISTORY_LEN, device)
    va_seq = GPUSeqBaselineSplit(dataset.val, dataset.target_indices, HISTORY_LEN, device)
    te_seq = GPUSeqBaselineSplit(dataset.test, dataset.target_indices, HISTORY_LEN, device)

    tr_v3 = GPUKRTDv3Split(dataset.train, spec, HISTORY_LEN, device)
    va_v3 = GPUKRTDv3Split(dataset.val, spec, HISTORY_LEN, device)
    te_v3 = GPUKRTDv3Split(dataset.test, spec, HISTORY_LEN, device)

    y_true = dataset.test.y_true
    seg_ids = dataset.test.sample_seg_id
    regimes = dataset.test.regimes

    pure_summaries: list[pd.DataFrame] = []
    cond_summaries: list[pd.DataFrame] = []
    meta_out: dict[str, Any] = {"seeds": args.seeds, "models": {}}

    # 1. B3_RevIN_GRU (3 seeds)
    print("\n=== B3_RevIN_GRU (Pure Forecasting) ===")
    dfs, pss, preds, metas = [], [], [], []
    for seed in args.seeds:
        yp, m = train_seq_baseline_single_seed(
            RevINGRU,
            {"n_features": tr_seq.n_features, "hidden_size": 96, "num_layers": 2, "dropout": 0.15},
            "B3_RevIN_GRU",
            tr_seq, va_seq, te_seq, spec.delta_std_eval, seed=seed, lr=1.5e-3,
        )
        s, ps = evaluate_predictions(f"B3_RevIN_GRU_s{seed}", y_true, yp, seg_ids, regimes)
        dfs.append(s); pss.append(ps); preds.append(yp); metas.append(m)
        print(f"  seed={seed} ep={m['best_epoch']} val={m['best_val_loss']:.4f} time={m['elapsed_sec']}s")
    agg_s = _aggregate_seed_summaries(dfs, "B3_RevIN_GRU")
    agg_ps = _aggregate_seed_per_seg(pss, "B3_RevIN_GRU")
    pure_summaries.append(agg_s)
    _save_v3_artifacts("B3_revin_gru", agg_ps, y_true, np.mean(preds, axis=0), seg_ids, regimes)
    meta_out["models"]["B3_RevIN_GRU"] = {"per_seed": metas, "n_params": metas[0]["n_params"]}
    print("  >> Macro RMSE:", _macro_table(agg_s)["macro_rmse"].round(4).tolist())

    # 2. B4_DLinear (3 seeds)
    print("\n=== B4_DLinear (Pure Forecasting) ===")
    dfs, pss, preds, metas = [], [], [], []
    for seed in args.seeds:
        yp, m = train_seq_baseline_single_seed(
            DLinearThermal,
            {"seq_len": HISTORY_LEN, "n_features": tr_seq.n_features, "kernel_size": 7},
            "B4_DLinear",
            tr_seq, va_seq, te_seq, spec.delta_std_eval, seed=seed, lr=1e-3,
        )
        s, ps = evaluate_predictions(f"B4_DLinear_s{seed}", y_true, yp, seg_ids, regimes)
        dfs.append(s); pss.append(ps); preds.append(yp); metas.append(m)
        print(f"  seed={seed} ep={m['best_epoch']} val={m['best_val_loss']:.4f} time={m['elapsed_sec']}s")
    agg_s = _aggregate_seed_summaries(dfs, "B4_DLinear")
    agg_ps = _aggregate_seed_per_seg(pss, "B4_DLinear")
    pure_summaries.append(agg_s)
    _save_v3_artifacts("B4_dlinear", agg_ps, y_true, np.mean(preds, axis=0), seg_ids, regimes)
    meta_out["models"]["B4_DLinear"] = {"per_seed": metas, "n_params": metas[0]["n_params"]}
    print("  >> Macro RMSE:", _macro_table(agg_s)["macro_rmse"].round(4).tolist())

    # 3. B5_TNN (Pure + Conditional-Ctrl, 3 seeds)
    print("\n=== B5_TNN (Kirchgässner et al. EAAI 2023 — Pure + Conditional) ===")
    p_dfs, p_pss, p_preds = [], [], []
    c_dfs, c_pss, c_preds = [], [], []
    metas = []
    for seed in args.seeds:
        yp, yc, m = train_tnn_single_seed(tr_v3, va_v3, te_v3, spec, seed=seed)
        sp, psp = evaluate_predictions(f"B5_TNN_s{seed}", y_true, yp, seg_ids, regimes)
        sc, psc = evaluate_predictions(f"C0_TNN_Cond_s{seed}", y_true, yc, seg_ids, regimes)
        p_dfs.append(sp); p_pss.append(psp); p_preds.append(yp)
        c_dfs.append(sc); c_pss.append(psc); c_preds.append(yc)
        metas.append(m)
        print(f"  seed={seed} ep={m['best_epoch']} val={m['best_val_loss']:.4f} time={m['elapsed_sec']}s")
    agg_sp = _aggregate_seed_summaries(p_dfs, "B5_TNN")
    agg_psp = _aggregate_seed_per_seg(p_pss, "B5_TNN")
    agg_sc = _aggregate_seed_summaries(c_dfs, "C0_TNN_Cond")
    agg_psc = _aggregate_seed_per_seg(c_pss, "C0_TNN_Cond")
    pure_summaries.append(agg_sp)
    cond_summaries.append(agg_sc)
    _save_v3_artifacts("B5_tnn", agg_psp, y_true, np.mean(p_preds, axis=0), seg_ids, regimes)
    _save_v3_artifacts("C0_tnn_cond", agg_psc, y_true, np.mean(c_preds, axis=0), seg_ids, regimes)
    meta_out["models"]["B5_TNN"] = {"per_seed": metas, "n_params": metas[0]["n_params"]}
    print("  >> TNN Pure Macro RMSE:", _macro_table(agg_sp)["macro_rmse"].round(4).tolist(),
          "| Cond:", _macro_table(agg_sc)["macro_rmse"].round(4).tolist())

    # 4. C2_Cond_GRU (Conditional-Ctrl, 3 seeds)
    print("\n=== C2_Cond_GRU (Same-Information Conditional Simulation) ===")
    dfs, pss, preds, metas = [], [], [], []
    for seed in args.seeds:
        yc, m = train_cond_gru_single_seed(tr_v3, va_v3, te_v3, spec, seed=seed)
        s, ps = evaluate_predictions(f"C2_Cond_GRU_s{seed}", y_true, yc, seg_ids, regimes)
        dfs.append(s); pss.append(ps); preds.append(yc); metas.append(m)
        print(f"  seed={seed} ep={m['best_epoch']} val={m['best_val_loss']:.4f} time={m['elapsed_sec']}s")
    agg_s = _aggregate_seed_summaries(dfs, "C2_Cond_GRU")
    agg_ps = _aggregate_seed_per_seg(pss, "C2_Cond_GRU")
    cond_summaries.append(agg_s)
    _save_v3_artifacts("C2_cond_gru", agg_ps, y_true, np.mean(preds, axis=0), seg_ids, regimes)
    meta_out["models"]["C2_Cond_GRU"] = {"per_seed": metas, "n_params": metas[0]["n_params"]}
    print("  >> Cond-GRU Macro RMSE:", _macro_table(agg_s)["macro_rmse"].round(4).tolist())

    # 5. C1_Cond_HGB (Conditional-Ctrl)
    print("\n=== C1_Cond_HGB (Same-Information Conditional Simulation) ===")
    yc_hgb, m_hgb = run_conditional_hgb(dataset, random_state=42)
    s_hgb, ps_hgb = evaluate_predictions("C1_Cond_HGB", y_true, yc_hgb, seg_ids, regimes)
    cond_summaries.append(s_hgb)
    _save_v3_artifacts("C1_cond_hgb", ps_hgb, y_true, yc_hgb, seg_ids, regimes)
    meta_out["models"]["C1_Cond_HGB"] = m_hgb
    print("  >> Cond-HGB Macro RMSE:", _macro_table(s_hgb)["macro_rmse"].round(4).tolist())

    pure_df = pd.concat(pure_summaries, ignore_index=True)
    cond_df = pd.concat(cond_summaries, ignore_index=True)
    pure_df.to_csv(V3_DIR / "aei_baselines_pure_summary.csv", index=False, encoding="utf-8-sig")
    cond_df.to_csv(V3_DIR / "aei_baselines_cond_summary.csv", index=False, encoding="utf-8-sig")
    meta_out["total_elapsed_sec"] = round(time.time() - t0, 2)
    with open(V3_DIR / "aei_baselines_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2, ensure_ascii=False)
    print(f"\n[run_aei_baselines] Finished in {meta_out['total_elapsed_sec']}s.")


if __name__ == "__main__":
    main()
