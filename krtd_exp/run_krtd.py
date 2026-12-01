"""Run KRTD-Net M0-M5 ablation experiments (3 random seeds each) on 2024 blind test set.

Reuses the exact same 2023->2024 temporal split, sample alignment, and Pure Forecasting
evaluation protocol as B0/B1/B2 baselines (`krtd_exp/dataset.py` & `krtd_exp/metrics.py`).

Outputs in krtd_exp/results/:
  - krtd_summary.csv
  - krtd_meta.json
  - krtd_report.md
  - per_segment/M*_per_segment_rmse.csv
  - per_segment/M*_per_seed_per_segment_rmse.csv
  - predictions/M*_test_preds.npz
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd

from krtd_exp.config import (
    COMPONENT_CONFIG,
    COMPONENT_ORDER,
    GRU_SEEDS,
    HORIZONS,
    PER_SEG_DIR,
    RESULTS_DIR,
)
from krtd_exp.dataset import build_dataset
from krtd_exp.metrics import (
    evaluate_predictions,
    paired_wilcoxon_from_per_seg,
    save_model_artifacts,
)
from krtd_exp.models.krtd_net import (
    ABLATION_CONFIGS,
    KRTDWindowDataset,
    build_krtd_feature_spec,
    run_krtd_variant,
)

METRIC_COLS = [
    "overall_mae",
    "overall_rmse",
    "excav_mae",
    "excav_rmse",
    "trans_mae",
    "trans_rmse",
    "shut_mae",
    "shut_rmse",
    "seg_rmse_mean",
    "seg_rmse_p25",
    "seg_rmse_p50",
    "seg_rmse_p75",
]


def _format_p(p: float) -> str:
    if not np.isfinite(p):
        return "—"
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.4f}"


def _aggregate_seed_results(
    model_name: str,
    model_slug: str,
    y_pred_seeds: np.ndarray,
    y_true_test: np.ndarray,
    seg_ids_test: np.ndarray,
    regimes_test: np.ndarray,
    seeds: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate each seed and aggregate by mean (matching B2_GRU protocol)."""
    seed_sum_dfs = []
    seed_seg_dfs = []

    for si, seed in enumerate(seeds):
        s_sum, s_seg = evaluate_predictions(
            f"{model_name}_seed{seed}",
            y_true_test,
            y_pred_seeds[si],
            seg_ids_test,
            regimes_test,
        )
        s_sum["seed"] = seed
        s_seg["seed"] = seed
        seed_sum_dfs.append(s_sum)
        seed_seg_dfs.append(s_seg)

    all_seed_sum = pd.concat(seed_sum_dfs, ignore_index=True)
    all_seed_seg = pd.concat(seed_seg_dfs, ignore_index=True)

    PER_SEG_DIR.mkdir(parents=True, exist_ok=True)
    all_seed_seg.to_csv(
        PER_SEG_DIR / f"{model_slug}_per_seed_per_segment_rmse.csv",
        index=False,
        encoding="utf-8-sig",
    )

    agg_sum = (
        all_seed_sum.groupby(
            ["component", "label_cn", "horizon", "n_samples", "n_segments", "excav_n", "trans_n", "shut_n"],
            sort=False,
            as_index=False,
        )[METRIC_COLS]
        .mean()
    )
    agg_std = (
        all_seed_sum.groupby(["component", "horizon"], sort=False, as_index=False)[
            ["overall_mae", "overall_rmse"]
        ]
        .std(ddof=1)
        .rename(
            columns={
                "overall_mae": "overall_mae_seed_std",
                "overall_rmse": "overall_rmse_seed_std",
            }
        )
    )
    agg_sum = pd.merge(agg_sum, agg_std, on=["component", "horizon"], how="left")
    agg_sum.insert(0, "model", model_name)

    agg_seg = (
        all_seed_seg.groupby(
            ["component", "label_cn", "horizon", "seg_id", "n_obs"],
            sort=False,
            as_index=False,
        )[["mae", "rmse"]]
        .mean()
    )
    agg_seg.insert(0, "model", model_name)

    # Save mean prediction + all per-seed predictions
    y_pred_mean = np.mean(y_pred_seeds, axis=0).astype(np.float32)
    save_model_artifacts(
        model_slug,
        agg_seg,
        y_true_test,
        y_pred_mean,
        seg_ids_test,
        regimes_test,
        extra_arrays={
            "y_pred_seeds": y_pred_seeds.astype(np.float32),
            "seeds": np.array(seeds, dtype=np.int32),
        },
    )
    return agg_sum, agg_seg


def _render_wilcoxon_table(
    lines: list[str],
    title: str,
    w_df: pd.DataFrame,
    ref_label: str,
) -> None:
    lines.append(f"### {title}")
    lines.append("")
    lines.append(
        f"| 部件 | 步长 $H$ | M4 优于 {ref_label} 区段占比 | 逐段中位 RMSE 降幅 (M4 vs {ref_label}) | "
        f"单侧 Wilcoxon $p$ (M4 < {ref_label}) | 双侧 Wilcoxon $p$ |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for _, row in w_df.iterrows():
        lines.append(
            f"| {row['label_cn']} | {int(row['horizon'])} min | "
            f"{row['improve_seg_ratio']*100:.1f}% | "
            f"{row['median_seg_rmse_drop_pct']:+.2f}% | "
            f"{_format_p(row['wilcoxon_p_greater'])} | "
            f"{_format_p(row['wilcoxon_p_twosided'])} |"
        )
    lines.append("")


def _generate_krtd_report(
    krtd_summary_df: pd.DataFrame,
    base_summary_df: pd.DataFrame,
    wilcox_tables: dict[str, pd.DataFrame],
    meta: dict[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("# KRTD-Net 核心模型与 M0–M5 消融实验报告")
    lines.append("")
    lines.append(
        f"> **评估模式**：严格纯预测模式（Pure Forecasting Mode，历史窗口 $L=30\\text{{ min}}$，预测未来 "
        f"$H \\in \\{{5, 15, 30\\}}\\text{{ min}}$，外生特征锚点 Persistence 冻结 + 因果滞后缓冲，零未来泄露）。  \n"
        f"> **数据切分**：与基线完全一致——Train = 2023 前 85%（**{meta['split']['train_segs']} 段 / {meta['split']['train_samples']:,} 样本**），"
        f"Val = 2023 后 15%（**{meta['split']['val_segs']} 段 / {meta['split']['val_samples']:,} 样本**），"
        f"**Test = 2024 独立盲测集（{meta['split']['test_segs']} 段 / {meta['split']['test_samples']:,} 样本）**。  \n"
        f"> **随机种子**：全消融矩阵 M0–M5 均采用 3 随机种子 `{GRU_SEEDS}` 均值 ± 标准差汇报。  \n"
        f"> **产物清单**：[krtd_summary.csv](krtd_summary.csv) | [krtd_meta.json](krtd_meta.json) | "
        f"`per_segment/M*_per_segment_rmse.csv` | `predictions/M*_test_preds.npz`"
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 1: Macro-average comparison (B0, B1, B2 + M0..M5)
    lines.append("## 1. 跨部件宏平均性能总览（B0–B2 基线 vs M0–M5 消融，4 部件等权平均，°C）")
    lines.append("")
    lines.append(
        "| 步长 $H$ | 模型 | 宏平均 MAE | 宏平均 RMSE | 掘进期宏平均 MAE | 启停切换期宏平均 MAE | 相对 B0 RMSE 降幅 |"
    )
    lines.append("| ---: | --- | ---: | ---: | ---: | ---: | ---: |")

    combined_df = pd.concat([base_summary_df, krtd_summary_df], ignore_index=True)
    model_order = [
        "B0_Persistence",
        "B1_HGB",
        "B2_GRU",
        "M0_BaseLumped",
        "M1_LaggedThermal",
        "M2_RegimeThermal",
        "M3_NoKG_Coupling",
        "M4_KRTD_Net",
        "M5_Mismatched_KG",
    ]
    b0_macro = (
        base_summary_df[base_summary_df["model"] == "B0_Persistence"]
        .groupby("horizon")["overall_rmse"]
        .mean()
        .to_dict()
    )

    for h in HORIZONS:
        sub_h = combined_df[combined_df["horizon"] == h]
        best_macro_rmse = min(
            sub_h[sub_h["model"] == m]["overall_rmse"].mean()
            for m in model_order
            if not sub_h[sub_h["model"] == m].empty
        )
        for m in model_order:
            sm = sub_h[sub_h["model"] == m]
            if sm.empty:
                continue
            m_mae = sm["overall_mae"].mean()
            m_rmse = sm["overall_rmse"].mean()
            m_exc = sm["excav_mae"].mean()
            m_trn = sm["trans_mae"].mean()
            drop = (1.0 - m_rmse / b0_macro[h]) * 100.0 if m != "B0_Persistence" else 0.0
            drop_s = "—" if m == "B0_Persistence" else f"{drop:+.2f}%"
            rmse_s = f"**{m_rmse:.4f}**" if abs(m_rmse - best_macro_rmse) < 1e-12 else f"{m_rmse:.4f}"
            m_disp = f"**`{m}`**" if m == "M4_KRTD_Net" else f"`{m}`"
            lines.append(
                f"| {h} min | {m_disp} | {m_mae:.4f} | {rmse_s} | {m_exc:.4f} | {m_trn:.4f} | {drop_s} |"
            )

    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 2: Detailed 4 components x 3 horizons for M0-M5
    lines.append("## 2. M0–M5 分部件 × 分步长消融明细（2024 独立盲测集 120 段，°C）")
    lines.append("")
    lines.append(
        "| 部件 | 步长 $H$ | 模型 | 总体 MAE (3-seed) | 总体 RMSE (3-seed) | 掘进期 MAE | 启停切换期 MAE | 120段 RMSE (p50) |"
    )
    lines.append("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |")

    krtd_models = [c.name for c in ABLATION_CONFIGS]
    for comp_key in COMPONENT_ORDER:
        label_cn = COMPONENT_CONFIG[comp_key]["label_cn"]
        for h in HORIZONS:
            sub = krtd_summary_df[
                (krtd_summary_df["component"] == comp_key) & (krtd_summary_df["horizon"] == h)
            ]
            best_mae = sub["overall_mae"].min()
            best_rmse = sub["overall_rmse"].min()
            for m in krtd_models:
                row_df = sub[sub["model"] == m]
                if row_df.empty:
                    continue
                row = row_df.iloc[0]
                mae_s = f"{row['overall_mae']:.4f} ±{row['overall_mae_seed_std']:.4f}"
                rmse_s = f"{row['overall_rmse']:.4f} ±{row['overall_rmse_seed_std']:.4f}"
                if abs(row["overall_mae"] - best_mae) < 1e-12:
                    mae_s = f"**{mae_s}**"
                if abs(row["overall_rmse"] - best_rmse) < 1e-12:
                    rmse_s = f"**{rmse_s}**"
                lines.append(
                    f"| {label_cn} | {h} min | `{m}` | {mae_s} | {rmse_s} | "
                    f"{row['excav_mae']:.4f} | {row['trans_mae']:.4f} | {row['seg_rmse_p50']:.4f} |"
                )

    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 3: Paired Wilcoxon significance tests (120 independent 2024 segments)
    lines.append("## 3. 120 段配对 Wilcoxon 显著性检验（`M4_KRTD_Net` vs 基线与消融对照）")
    lines.append("")
    _render_wilcoxon_table(lines, "3.1 M4_KRTD_Net vs B0_Persistence", wilcox_tables["vs_b0"], "B0")
    _render_wilcoxon_table(lines, "3.2 M4_KRTD_Net vs B1_HGB", wilcox_tables["vs_b1"], "B1")
    _render_wilcoxon_table(lines, "3.3 M4_KRTD_Net vs B2_GRU", wilcox_tables["vs_b2"], "B2")
    _render_wilcoxon_table(lines, "3.4 M4_KRTD_Net vs M5_Mismatched_KG（知识先验有效性检验）", wilcox_tables["vs_m5"], "M5")
    _render_wilcoxon_table(lines, "3.5 M4_KRTD_Net vs M3_NoKG_Coupling（均匀惩罚对照）", wilcox_tables["vs_m3"], "M3")

    lines.append("---")
    lines.append("")

    # Section 4: Learned Physics Summary from M4 (seed 42)
    lines.append("## 4. M4_KRTD_Net 学得的物理动力学与稀疏耦合结构摘要（Seed 42）")
    lines.append("")
    m4_phys = meta["models"]["M4_KRTD_Net"]["per_seed"][0]["physics"]["components"]
    lines.append("| 部件 | 基准 $\\tau_p$ (min) | $b_p$ 系数 ($\\alpha, \\beta_{\\text{in}}, \\beta_{\\text{ext}}$) | 学得负荷峰值时滞 (min) | 活跃耦合边 ($|a|>0.01$) | Top-3 稀疏跨系统耦合边 (权重 / 滞后 / 先验 $w$) |")
    lines.append("| --- | ---: | --- | --- | ---: | --- |")
    for ck in COMPONENT_ORDER:
        info = m4_phys[ck]
        b_str = f"({info['b_alpha']:.2f}, {info['b_beta_in']:.3f}, {info['b_beta_ext']:.3f})"
        lag_str = ", ".join(
            f"{k}:{v['peak_lag_min']}m" for k, v in info.get("load_lags", {}).items()
        )
        top_e = ", ".join(
            f"{e['source']}({e['weight']:+.3f}@{e['peak_lag_min']}m, w={e['prior_w']})"
            for e in info.get("top_edges", [])[:3]
        )
        lines.append(
            f"| {info['label_cn']} | {info['tau_base_min']:.1f} | {b_str} | {lag_str} | "
            f"{info.get('n_active_edges_gt_1e2', 0)}/44 | {top_e} |"
        )

    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 5: Runtime & parameter budget
    lines.append("## 5. 模型参数量与训练耗时汇总")
    lines.append("")
    lines.append("| 模型 | 可训练参数量 | 3 种子总耗时 (s) | 平均最佳 Epoch | 末轮 `reg_loss` 均值 | 运行设备 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | --- |")
    for cfg in ABLATION_CONFIGS:
        mm = meta["models"][cfg.name]
        ps = mm["per_seed"]
        n_params = ps[0]["n_params"]
        avg_ep = float(np.mean([s["best_epoch"] for s in ps]))
        avg_reg = float(np.mean([s["final_reg_loss"] for s in ps]))
        dev = ps[0]["device"]
        lines.append(
            f"| `{cfg.name}` | {n_params:,} | {mm['elapsed_sec']:.1f} | {avg_ep:.1f} | {avg_reg:.5f} | `{dev}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    t_all = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ds = build_dataset(force_rebuild_cache=False)
    spec = build_krtd_feature_spec(ds)

    print("[KRTD] Building pre-processed pure-forecasting window datasets...")
    tr_ds = KRTDWindowDataset(ds.train, spec, ds.history_len, is_train=True)
    va_ds = KRTDWindowDataset(ds.val, spec, ds.history_len, is_train=False)
    te_ds = KRTDWindowDataset(ds.test, spec, ds.history_len, is_train=False)

    y_true_test = ds.test.y_true
    seg_ids_test = ds.test.sample_seg_id
    regimes_test = ds.test.regimes

    all_summary_dfs: list[pd.DataFrame] = []
    per_seg_map: dict[str, pd.DataFrame] = {}
    models_meta: dict[str, Any] = {}

    for cfg in ABLATION_CONFIGS:
        print(f"\n================ Running {cfg.name} (3 seeds) ================")
        y_pred_seeds, m_meta = run_krtd_variant(
            cfg=cfg,
            dataset=ds,
            spec=spec,
            tr_ds=tr_ds,
            va_ds=va_ds,
            te_ds=te_ds,
            seeds=GRU_SEEDS,
        )
        agg_sum, agg_seg = _aggregate_seed_results(
            model_name=cfg.name,
            model_slug=cfg.slug,
            y_pred_seeds=y_pred_seeds,
            y_true_test=y_true_test,
            seg_ids_test=seg_ids_test,
            regimes_test=regimes_test,
            seeds=GRU_SEEDS,
        )
        all_summary_dfs.append(agg_sum)
        per_seg_map[cfg.name] = agg_seg
        models_meta[cfg.name] = m_meta

    krtd_summary_df = pd.concat(all_summary_dfs, ignore_index=True)
    krtd_summary_df.to_csv(RESULTS_DIR / "krtd_summary.csv", index=False, encoding="utf-8-sig")

    # Load baseline artifacts for paired Wilcoxon tests & combined reporting
    base_summary_df = pd.read_csv(RESULTS_DIR / "baselines_summary.csv")
    seg_b0 = pd.read_csv(PER_SEG_DIR / "B0_persistence_per_segment_rmse.csv")
    seg_b1 = pd.read_csv(PER_SEG_DIR / "B1_hgb_per_segment_rmse.csv")
    seg_b2 = pd.read_csv(PER_SEG_DIR / "B2_gru_per_segment_rmse.csv")

    seg_m4 = per_seg_map["M4_KRTD_Net"]
    seg_m5 = per_seg_map["M5_Mismatched_KG"]
    seg_m3 = per_seg_map["M3_NoKG_Coupling"]

    wilcox_tables = {
        "vs_b0": paired_wilcoxon_from_per_seg(seg_b0, seg_m4),
        "vs_b1": paired_wilcoxon_from_per_seg(seg_b1, seg_m4),
        "vs_b2": paired_wilcoxon_from_per_seg(seg_b2, seg_m4),
        "vs_m5": paired_wilcoxon_from_per_seg(seg_m5, seg_m4),
        "vs_m3": paired_wilcoxon_from_per_seg(seg_m3, seg_m4),
    }

    meta: dict[str, Any] = {
        "split": {
            "train_segs": ds.train.n_segments,
            "train_samples": ds.train.n_samples,
            "val_segs": ds.val.n_segments,
            "val_samples": ds.val.n_samples,
            "test_segs": ds.test.n_segments,
            "test_samples": ds.test.n_samples,
            "n_features": len(ds.feature_cols),
        },
        "seeds": GRU_SEEDS,
        "models": models_meta,
        "total_elapsed_sec": round(time.time() - t_all, 2),
    }
    with open(RESULTS_DIR / "krtd_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    report_md = _generate_krtd_report(
        krtd_summary_df=krtd_summary_df,
        base_summary_df=base_summary_df,
        wilcox_tables=wilcox_tables,
        meta=meta,
    )
    (RESULTS_DIR / "krtd_report.md").write_text(report_md, encoding="utf-8")

    print(f"\n[DONE] KRTD-Net M0-M5 ablation finished in {meta['total_elapsed_sec']:.1f}s.")
    print(f"  Summary : {RESULTS_DIR / 'krtd_summary.csv'}")
    print(f"  Report  : {RESULTS_DIR / 'krtd_report.md'}")


if __name__ == "__main__":
    main()
