"""Runner for KRTD-Net v3 (3-seed Pure Forecasting + Controllable/Full Conditional Simulation).

Saves ALL outputs cleanly under `krtd_exp/results/v3/` without touching any v1/v2 artifacts.
Includes:
  - Formal KG JSON-LD + entity/relation count summary export
  - 3-seed training and evaluation of M0_v3 .. M5_v3 (exact L1-budget-matched M3/M4/M5)
  - Paired Wilcoxon signed-rank tests with Holm-Bonferroni multiple-comparison correction
  - Full markdown report (`krtd_v3_report.md`) and CSV/JSON/NPZ artifacts
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from krtd_exp.config import (
    COMPONENT_CONFIG,
    COMPONENT_ORDER,
    GRU_SEEDS,
    HISTORY_LEN,
    HORIZONS,
    RESULTS_DIR,
)
from krtd_exp.dataset import build_dataset
from krtd_exp.kg.thermal_kg import export_formal_kg_artifacts
from krtd_exp.metrics import evaluate_predictions, paired_wilcoxon_from_per_seg
from krtd_exp.models.krtd_net_v3 import (
    GPUKRTDv3Split,
    V3_ABLATION_CONFIGS,
    build_krtd_v3_feature_spec,
    train_krtd_v3_single_seed_gpu,
)

V3_DIR = RESULTS_DIR / "v3"
V3_PER_SEG_DIR = V3_DIR / "per_segment"
V3_PRED_DIR = V3_DIR / "predictions"
V3_CKPT_DIR = V3_DIR / "checkpoints"


def holm_bonferroni(pvals: np.ndarray) -> np.ndarray:
    """Apply Holm-Bonferroni step-down family-wise error correction."""
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p[idx] * (n - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def _save_v3_artifacts(
    slug: str,
    per_seg_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    seg_ids: np.ndarray,
    regimes: np.ndarray,
    extra: dict[str, np.ndarray] | None = None,
) -> None:
    V3_PER_SEG_DIR.mkdir(parents=True, exist_ok=True)
    V3_PRED_DIR.mkdir(parents=True, exist_ok=True)
    per_seg_df.to_csv(V3_PER_SEG_DIR / f"{slug}_per_segment_rmse.csv", index=False, encoding="utf-8-sig")
    payload: dict[str, Any] = {
        "y_true": y_true.astype(np.float32),
        "y_pred": y_pred.astype(np.float32),
        "seg_ids": seg_ids.astype(np.int32),
        "regimes": regimes.astype(np.int8),
        "components": np.array(COMPONENT_ORDER),
        "horizons": np.array(HORIZONS, dtype=np.int32),
    }
    if extra:
        payload.update(extra)
    np.savez_compressed(V3_PRED_DIR / f"{slug}_test_preds.npz", **payload)


def _aggregate_seed_summaries(per_seed_dfs: list[pd.DataFrame], model_name: str) -> pd.DataFrame:
    cat = pd.concat(per_seed_dfs, ignore_index=True)
    rows = []
    for (comp, h), grp in cat.groupby(["component", "horizon"], sort=False):
        rows.append(
            {
                "model": model_name,
                "component": comp,
                "label_cn": grp["label_cn"].iloc[0],
                "horizon": int(h),
                "n_samples": int(grp["n_samples"].iloc[0]),
                "n_segments": int(grp["n_segments"].iloc[0]),
                "overall_mae": float(grp["overall_mae"].mean()),
                "overall_mae_std": float(grp["overall_mae"].std(ddof=0)),
                "overall_rmse": float(grp["overall_rmse"].mean()),
                "overall_rmse_std": float(grp["overall_rmse"].std(ddof=0)),
                "excav_mae": float(grp["excav_mae"].mean()),
                "trans_mae": float(grp["trans_mae"].mean()),
                "shut_mae": float(grp["shut_mae"].mean()),
                "seg_rmse_p50": float(grp["seg_rmse_p50"].mean()),
            }
        )
    return pd.DataFrame(rows)


def _aggregate_seed_per_seg(per_seed_ps: list[pd.DataFrame], model_name: str) -> pd.DataFrame:
    cat = pd.concat(per_seed_ps, ignore_index=True)
    agg = (
        cat.groupby(["component", "label_cn", "horizon", "seg_id"], as_index=False, sort=False)
        .agg(n_obs=("n_obs", "first"), mae=("mae", "mean"), rmse=("rmse", "mean"))
    )
    agg.insert(0, "model", model_name)
    return agg


def _macro_table(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["horizon", "model"], as_index=False, sort=False)
        .agg(
            macro_mae=("overall_mae", "mean"),
            macro_rmse=("overall_rmse", "mean"),
            excav_mae=("excav_mae", "mean"),
            trans_mae=("trans_mae", "mean"),
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=GRU_SEEDS)
    parser.add_argument("--models", type=str, nargs="+", default=None, help="Subset of slugs e.g. M2_v3 M4_v3")
    parser.add_argument("--max-epochs", type=int, default=35)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=4e-3)
    args = parser.parse_args()

    t_global = time.time()
    V3_DIR.mkdir(parents=True, exist_ok=True)
    V3_CKPT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[run_krtd_v3] Device: {device} | Seeds: {args.seeds}")

    dataset = build_dataset()
    spec, clim = build_krtd_v3_feature_spec(dataset)

    # Export formal KG artifacts (JSON-LD + summary CSV + stats JSON)
    kg_stats = export_formal_kg_artifacts(spec.exog_cross_cols, V3_DIR)
    print(
        f"[run_krtd_v3] Exported formal KG: {kg_stats['n_entities']} entities, "
        f"{kg_stats['n_relations']} relations ({kg_stats['n_deterministic_relations']} det, "
        f"{kg_stats['n_candidate_relations']} cand)."
    )
    for ck, st in kg_stats["per_component_priors"].items():
        print(f"    {ck:20s}: K_p={st['n_strong_priors']:2d}/44 ({st['prior_density_pct']:4.1f}%), w_bar={st['mean_prior_weight']:.3f}")

    tr_gpu = GPUKRTDv3Split(dataset.train, spec, HISTORY_LEN, device)
    va_gpu = GPUKRTDv3Split(dataset.val, spec, HISTORY_LEN, device)
    te_gpu = GPUKRTDv3Split(dataset.test, spec, HISTORY_LEN, device)

    configs = V3_ABLATION_CONFIGS
    if args.models:
        wanted = set(args.models)
        configs = [c for c in configs if c.slug in wanted or c.name in wanted]

    pure_summaries: list[pd.DataFrame] = []
    cond_ctrl_summaries: list[pd.DataFrame] = []
    cond_full_summaries: list[pd.DataFrame] = []
    pure_per_seg_map: dict[str, pd.DataFrame] = {}
    cond_ctrl_per_seg_map: dict[str, pd.DataFrame] = {}
    all_meta: dict[str, Any] = {"seeds": args.seeds, "kg_stats": kg_stats, "models": {}}

    y_true = dataset.test.y_true
    seg_ids = dataset.test.sample_seg_id
    regimes = dataset.test.regimes

    for cfg in configs:
        print(f"\n==================== {cfg.name} ====================")
        seed_pure_dfs, seed_pure_ps, seed_pure_preds = [], [], []
        seed_ctrl_dfs, seed_ctrl_ps, seed_ctrl_preds = [], [], []
        seed_full_dfs, seed_full_preds = [], []
        seed_metas = []

        for seed in args.seeds:
            yp_pure, yp_ctrl, yp_full, meta, state = train_krtd_v3_single_seed_gpu(
                cfg=cfg,
                spec=spec,
                clim=clim,
                tr_gpu=tr_gpu,
                va_gpu=va_gpu,
                te_gpu=te_gpu,
                seed=seed,
                batch_size=args.batch_size,
                max_epochs=args.max_epochs,
                patience=args.patience,
                lr=args.lr,
            )
            torch.save(state, V3_CKPT_DIR / f"{cfg.slug}_seed{seed}.pt")

            s_pure, ps_pure = evaluate_predictions(f"{cfg.name}_s{seed}", y_true, yp_pure, seg_ids, regimes)
            s_ctrl, ps_ctrl = evaluate_predictions(f"{cfg.name}_ctrl_s{seed}", y_true, yp_ctrl, seg_ids, regimes)
            s_full, _ = evaluate_predictions(f"{cfg.name}_full_s{seed}", y_true, yp_full, seg_ids, regimes)

            seed_pure_dfs.append(s_pure)
            seed_pure_ps.append(ps_pure)
            seed_pure_preds.append(yp_pure)
            seed_ctrl_dfs.append(s_ctrl)
            seed_ctrl_ps.append(ps_ctrl)
            seed_ctrl_preds.append(yp_ctrl)
            seed_full_dfs.append(s_full)
            seed_full_preds.append(yp_full)
            seed_metas.append(meta)

        agg_pure = _aggregate_seed_summaries(seed_pure_dfs, cfg.name)
        agg_pure_ps = _aggregate_seed_per_seg(seed_pure_ps, cfg.name)
        agg_ctrl = _aggregate_seed_summaries(seed_ctrl_dfs, cfg.name)
        agg_ctrl_ps = _aggregate_seed_per_seg(seed_ctrl_ps, cfg.name)
        agg_full = _aggregate_seed_summaries(seed_full_dfs, cfg.name)

        pure_summaries.append(agg_pure)
        cond_ctrl_summaries.append(agg_ctrl)
        cond_full_summaries.append(agg_full)
        pure_per_seg_map[cfg.name] = agg_pure_ps
        cond_ctrl_per_seg_map[cfg.name] = agg_ctrl_ps

        _save_v3_artifacts(
            cfg.slug,
            agg_pure_ps,
            y_true,
            np.mean(seed_pure_preds, axis=0),
            seg_ids,
            regimes,
            extra={
                "y_pred_per_seed": np.stack(seed_pure_preds, axis=0).astype(np.float32),
                "y_pred_cond_ctrl": np.mean(seed_ctrl_preds, axis=0).astype(np.float32),
                "y_pred_cond_full": np.mean(seed_full_preds, axis=0).astype(np.float32),
            },
        )
        agg_ctrl_ps.to_csv(V3_PER_SEG_DIR / f"{cfg.slug}_cond_ctrl_per_segment_rmse.csv", index=False, encoding="utf-8-sig")

        all_meta["models"][cfg.name] = {
            "slug": cfg.slug,
            "per_seed": seed_metas,
            "n_params": seed_metas[0]["n_params"],
            "physics_params": seed_metas[0]["physics_params"],
            "exog_forecaster_params": seed_metas[0]["exog_forecaster_params"],
        }

        # Print immediate macro comparison
        mp = _macro_table(agg_pure)
        mc = _macro_table(agg_ctrl)
        mf = _macro_table(agg_full)
        print(f"  >> {cfg.name} Macro RMSE | Pure: {mp['macro_rmse'].round(4).tolist()} | CondCtrl: {mc['macro_rmse'].round(4).tolist()} | CondFull: {mf['macro_rmse'].round(4).tolist()}")

    pure_df = pd.concat(pure_summaries, ignore_index=True)
    ctrl_df = pd.concat(cond_ctrl_summaries, ignore_index=True)
    full_df = pd.concat(cond_full_summaries, ignore_index=True)

    pure_df.to_csv(V3_DIR / "krtd_v3_pure_summary.csv", index=False, encoding="utf-8-sig")
    ctrl_df.to_csv(V3_DIR / "krtd_v3_cond_ctrl_summary.csv", index=False, encoding="utf-8-sig")
    full_df.to_csv(V3_DIR / "krtd_v3_cond_full_summary.csv", index=False, encoding="utf-8-sig")

    all_meta["total_elapsed_sec"] = round(time.time() - t_global, 2)
    with open(V3_DIR / "krtd_v3_meta.json", "w", encoding="utf-8") as f:
        json.dump(all_meta, f, indent=2, ensure_ascii=False)

    # Load existing B0/B1/B2 summaries & per-segment files if present
    base_summary_path = RESULTS_DIR / "baselines_summary.csv"
    base_df = pd.read_csv(base_summary_path) if base_summary_path.exists() else pd.DataFrame()
    combined_pure = pd.concat([base_df, pure_df], ignore_index=True) if not base_df.empty else pure_df

    # Build concise Markdown summary report
    lines = [
        "# KRTD-Net v3 正式实验报告（Decoupled Expectation-Dynamics + Causal Increment Coupling + Budget-Matched Formal KG）",
        "",
        f"> **设备**：`{device}` | **随机种子**：`{args.seeds}` | **总耗时**：`{all_meta['total_elapsed_sec']}s`",
        "",
        "## 1. Pure Forecasting 跨部件宏平均汇总（2024 独立盲测 120 段，°C）",
        "",
        "| 步长 | 模型 | 宏平均 MAE | 宏平均 RMSE | 掘进期 MAE | 启停切换期 MAE |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    macro_p = _macro_table(combined_pure)
    for h in HORIZONS:
        sub = macro_p[macro_p["horizon"] == h]
        for _, r in sub.iterrows():
            lines.append(
                f"| {h} min | `{r['model']}` | {r['macro_mae']:.4f} | {r['macro_rmse']:.4f} | {r['excav_mae']:.4f} | {r['trans_mae']:.4f} |"
            )

    lines += [
        "",
        "## 2. Conditional Scenario Simulation（可控外生轨迹 vs 全外生诊断，零重训，°C）",
        "",
        "| 步长 | 模型 | Pure RMSE | Cond-Ctrl RMSE | Pure→Ctrl 降幅 | Cond-Full RMSE | Pure→Full 降幅 |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    mp_v3 = _macro_table(pure_df)
    mc_v3 = _macro_table(ctrl_df)
    mf_v3 = _macro_table(full_df)
    for h in HORIZONS:
        for cfg in configs:
            rp = mp_v3[(mp_v3["horizon"] == h) & (mp_v3["model"] == cfg.name)]["macro_rmse"].iloc[0]
            rc = mc_v3[(mc_v3["horizon"] == h) & (mc_v3["model"] == cfg.name)]["macro_rmse"].iloc[0]
            rf = mf_v3[(mf_v3["horizon"] == h) & (mf_v3["model"] == cfg.name)]["macro_rmse"].iloc[0]
            lines.append(
                f"| {h} min | `{cfg.name}` | {rp:.4f} | {rc:.4f} | {(rp-rc)/rp*100:+.2f}% | {rf:.4f} | {(rp-rf)/rp*100:+.2f}% |"
            )

    lines += [
        "",
        "## 3. 分部件 × 分步长 RMSE 明细（Pure / Cond-Ctrl / Cond-Full）",
        "",
        "| 部件 | 步长 | 模型 | Pure RMSE | Cond-Ctrl RMSE | Cond-Full RMSE |",
        "| --- | ---: | --- | ---: | ---: | ---: |",
    ]
    for ck in COMPONENT_ORDER:
        for h in HORIZONS:
            for cfg in configs:
                rp = pure_df[(pure_df["component"] == ck) & (pure_df["horizon"] == h) & (pure_df["model"] == cfg.name)]["overall_rmse"].iloc[0]
                rc = ctrl_df[(ctrl_df["component"] == ck) & (ctrl_df["horizon"] == h) & (ctrl_df["model"] == cfg.name)]["overall_rmse"].iloc[0]
                rf = full_df[(full_df["component"] == ck) & (full_df["horizon"] == h) & (full_df["model"] == cfg.name)]["overall_rmse"].iloc[0]
                lines.append(f"| {COMPONENT_CONFIG[ck]['label_cn']} | {h} min | `{cfg.name}` | {rp:.4f} | {rc:.4f} | {rf:.4f} |")

    # Paired Wilcoxon with Holm-Bonferroni for M4_v3 vs M3_v3 & M5_v3 & B1 & B2
    if "M4_v3_KRTD_Net" in pure_per_seg_map:
        m4_ps = pure_per_seg_map["M4_v3_KRTD_Net"]
        ref_sources: list[tuple[str, pd.DataFrame]] = []
        for ref_name in ["M3_v3_MatchedUniform", "M5_v3_DisjointKG", "M2_v3_RegimeDynamics"]:
            if ref_name in pure_per_seg_map:
                ref_sources.append((ref_name, pure_per_seg_map[ref_name]))
        for slug, label in [("B0_persistence", "B0_Persistence"), ("B1_hgb", "B1_HGB"), ("B2_gru", "B2_GRU")]:
            p_csv = RESULTS_DIR / "per_segment" / f"{slug}_per_segment_rmse.csv"
            if p_csv.exists():
                ref_sources.append((label, pd.read_csv(p_csv)))

        lines += ["", "## 4. 配对 Wilcoxon 检验 + Holm-Bonferroni 校正（`M4_v3_KRTD_Net` vs 对照）", ""]
        wilc_rows = []
        for ref_name, ref_ps in ref_sources:
            wdf = paired_wilcoxon_from_per_seg(ref_ps, m4_ps)
            wdf["p_holm"] = holm_bonferroni(wdf["wilcoxon_p_greater"].to_numpy())
            wdf.insert(0, "reference", ref_name)
            wilc_rows.append(wdf)
            lines.append(f"### M4_v3 vs {ref_name}")
            lines.append("| 部件 | 步长 | Win% | 中位 RMSE 降幅 | 单侧 $p$ | Holm-Bonferroni $p_{\\text{adj}}$ |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
            for _, r in wdf.iterrows():
                lines.append(
                    f"| {r['label_cn']} | {int(r['horizon'])} min | {r['improve_seg_ratio']*100:.1f}% | "
                    f"{r['median_seg_rmse_drop_pct']:+.2f}% | {r['wilcoxon_p_greater']:.2e} | {r['p_holm']:.2e} |"
                )
            lines.append("")
        if wilc_rows:
            pd.concat(wilc_rows, ignore_index=True).to_csv(
                V3_DIR / "krtd_v3_wilcoxon_holm.csv", index=False, encoding="utf-8-sig"
            )

        # Physics table for M4_v3 seed 0
        m4_phys = all_meta["models"]["M4_v3_KRTD_Net"]["per_seed"][0]["physics"]["components"]
        lines += [
            "## 5. `M4_v3_KRTD_Net` 学得的物理参数与留存正向耦合边（首个种子）",
            "",
            "| 部件 | $\\tau_p$ (min) | $b_p$ ($\\alpha, \\beta_{\\text{in}}, \\beta_{\\text{ext}}$) | 活跃边 | Top 留存稀疏边 |",
            "| --- | ---: | --- | ---: | --- |",
        ]
        for ck in COMPONENT_ORDER:
            info = m4_phys[ck]
            top_str = ", ".join(
                f"{e['source']}({e['weight']:+.3f}@{e['peak_window_min']}m, w={e['prior_w']:.1f})"
                for e in info.get("top_edges", [])[:4]
                if abs(e["weight"]) > 0.01
            )
            lines.append(
                f"| {info['label_cn']} | {info['tau_base_min']:.1f} | "
                f"({info['b_alpha']:.2f}, {info['b_beta_in']:.3f}, {info['b_beta_ext']:.3f}) | "
                f"{info.get('n_active_edges_gt_1e2', 0)}/44 | {top_str or '—'} |"
            )

    report_path = V3_DIR / "krtd_v3_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[run_krtd_v3] Done in {all_meta['total_elapsed_sec']}s. Report saved to {report_path}")


if __name__ == "__main__":
    main()
