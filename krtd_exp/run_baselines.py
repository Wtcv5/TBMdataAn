"""Run B0 (Persistence), B1 (HGB), and B2 (GRU, 3 seeds) on the unified 2024 blind test set.

Outputs in krtd_exp/results/:
  - baselines_summary.csv
  - baselines_per_segment_rmse.csv
  - baselines_meta.json
  - baselines_report.md
  - per_segment/{B0_persistence,B1_hgb,B2_gru}_per_segment_rmse.csv
  - predictions/{B0_persistence,B1_hgb,B2_gru}_test_preds.npz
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
from krtd_exp.models.gru_baseline import run_gru_baseline
from krtd_exp.models.hgb_baseline import run_hgb_baseline
from krtd_exp.models.persistence import predict_persistence


def _format_p(p: float) -> str:
    if not np.isfinite(p):
        return "—"
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.4f}"


def _generate_markdown_report(
    summary_df: pd.DataFrame,
    wilcox_b1_vs_b0: pd.DataFrame,
    wilcox_b2_vs_b0: pd.DataFrame,
    wilcox_b2_vs_b1: pd.DataFrame,
    meta: dict[str, Any],
) -> str:
    """Generate structured Markdown report in krtd_exp/results/baselines_report.md."""
    lines: list[str] = []
    lines.append("# 正式实验基线报告（B0 Persistence / B1 HGB / B2 GRU）")
    lines.append("")
    lines.append(
        f"> **评估模式**：严格纯预测模式（Pure Forecasting Mode，历史窗口 $L=30\\text{{ min}}$，预测未来 "
        f"$H \\in \\{{5, 15, 30\\}}\\text{{ min}}$，零未来负荷/冷却信息泄露）。  \n"
        f"> **数据切分**：沿用实验 02/03 的 **233 个活跃 1 分钟区段**（已剔除 2 个 TBM9 重合文件及 8 个故障/掉线列）："
        f"Train = 2023 前 85%（**{meta['split']['train_segs']} 段 / {meta['split']['train_samples']:,} 样本**），"
        f"Val = 2023 后 15%（**{meta['split']['val_segs']} 段 / {meta['split']['val_samples']:,} 样本**），"
        f"**Test = 2024 独立盲测集（{meta['split']['test_segs']} 段 / {meta['split']['test_samples']:,} 样本）**。  \n"
        f"> **产物清单**：[baselines_summary.csv](baselines_summary.csv) | "
        f"[baselines_per_segment_rmse.csv](baselines_per_segment_rmse.csv) | "
        f"[split_manifest.csv](split_manifest.csv) | "
        f"`per_segment/*_per_segment_rmse.csv` | `predictions/*_test_preds.npz`"
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. 2024 独立盲测集总体性能对比（4 部件 × 3 步长）")
    lines.append("")
    lines.append(
        "下表汇报 B0 (Persistence)、B1 (HGB 残差预测) 与 B2 (GRU 3 种子均值，括号内为 3 种子标准差) "
        "在 2024 年 120 个独立区段上的总体 MAE / RMSE、掘进运行期 MAE、启停切换期 MAE 及 120 段中位 RMSE（单位：°C）："
    )
    lines.append("")
    lines.append(
        "| 部件 | 步长 $H$ | 模型 | 总体 MAE | 总体 RMSE | 掘进期 MAE | 启停切换期 MAE | 120段 RMSE (p50) | 相对 B0 改善段占比 | Wilcoxon $p$ (vs B0) |"
    )
    lines.append(
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )

    w_map = {
        "B1_HGB": wilcox_b1_vs_b0.set_index(["component", "horizon"]).to_dict("index"),
        "B2_GRU": wilcox_b2_vs_b0.set_index(["component", "horizon"]).to_dict("index"),
    }

    for comp_key in COMPONENT_ORDER:
        label_cn = COMPONENT_CONFIG[comp_key]["label_cn"]
        for h in HORIZONS:
            sub = summary_df[(summary_df["component"] == comp_key) & (summary_df["horizon"] == h)]
            best_mae = sub["overall_mae"].min()
            best_rmse = sub["overall_rmse"].min()
            for _, row in sub.iterrows():
                m = row["model"]
                mae_s = f"{row['overall_mae']:.4f}"
                rmse_s = f"{row['overall_rmse']:.4f}"
                if m == "B2_GRU" and pd.notna(row.get("overall_mae_seed_std")):
                    mae_s += f" ±{row['overall_mae_seed_std']:.4f}"
                    rmse_s += f" ±{row['overall_rmse_seed_std']:.4f}"
                if abs(row["overall_mae"] - best_mae) < 1e-12:
                    mae_s = f"**{mae_s}**"
                if abs(row["overall_rmse"] - best_rmse) < 1e-12:
                    rmse_s = f"**{rmse_s}**"

                if m in w_map:
                    w = w_map[m][(comp_key, h)]
                    imp_str = f"{w['improve_seg_ratio']*100:.1f}%"
                    p_str = _format_p(w["wilcoxon_p_greater"])
                else:
                    imp_str = "—"
                    p_str = "—"

                lines.append(
                    f"| {label_cn} | {h} min | `{m}` | {mae_s} | {rmse_s} | "
                    f"{row['excav_mae']:.4f} | {row['trans_mae']:.4f} | "
                    f"{row['seg_rmse_p50']:.4f} | {imp_str} | {p_str} |"
                )

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 2. 跨部件宏平均汇总（4 部件等权平均，°C）")
    lines.append("")
    lines.append("| 步长 $H$ | 模型 | 宏平均 MAE | 宏平均 RMSE | 掘进期宏平均 MAE | 启停切换期宏平均 MAE | 相对 B0 RMSE 降幅 |")
    lines.append("| ---: | --- | ---: | ---: | ---: | ---: | ---: |")

    b0_macro = (
        summary_df[summary_df["model"] == "B0_Persistence"]
        .groupby("horizon")["overall_rmse"]
        .mean()
        .to_dict()
    )
    for h in HORIZONS:
        sub_h = summary_df[summary_df["horizon"] == h]
        for m in ["B0_Persistence", "B1_HGB", "B2_GRU"]:
            sm = sub_h[sub_h["model"] == m]
            m_mae = sm["overall_mae"].mean()
            m_rmse = sm["overall_rmse"].mean()
            m_exc = sm["excav_mae"].mean()
            m_trn = sm["trans_mae"].mean()
            drop = (1.0 - m_rmse / b0_macro[h]) * 100.0 if m != "B0_Persistence" else 0.0
            drop_s = "—" if m == "B0_Persistence" else f"{drop:+.2f}%"
            lines.append(
                f"| {h} min | `{m}` | {m_mae:.4f} | {m_rmse:.4f} | {m_exc:.4f} | {m_trn:.4f} | {drop_s} |"
            )

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 3. B2 (GRU) vs B1 (HGB) 120 段配对 Wilcoxon 对比")
    lines.append("")
    lines.append("| 部件 | 步长 $H$ | GRU 优于 HGB 区段占比 | 逐段中位 RMSE 降幅 (GRU vs HGB) | 双侧 Wilcoxon $p$ |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for _, row in wilcox_b2_vs_b1.iterrows():
        lines.append(
            f"| {row['label_cn']} | {int(row['horizon'])} min | "
            f"{row['improve_seg_ratio']*100:.1f}% | {row['median_seg_rmse_drop_pct']:+.2f}% | "
            f"{_format_p(row['wilcoxon_p_twosided'])} |"
        )

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 4. 训练开销与后续 KRTD-Net 对照说明")
    lines.append("")
    lines.append(f"- **B1 (HGB)**：12 个模型（4 部件 × 3 步长）Val 网格筛选 + 预测总耗时 `{meta['b1_hgb']['elapsed_sec']:.1f}s`。")
    lines.append(
        f"- **B2 (GRU)**：3 个随机种子（`{GRU_SEEDS}`）联合多步残差训练总耗时 `{meta['b2_gru']['elapsed_sec']:.1f}s`（运行设备：`{meta['b2_gru']['per_seed'][0]['device']}`）。"
    )
    lines.append(
        "- **配对检验复用方式**：各模型在 2024 年 120 个独立区段上的逐段 RMSE 与原始预测值已分别落盘至 "
        "`krtd_exp/results/per_segment/`（`.csv`）和 `krtd_exp/results/predictions/`（`.npz`），"
        "后续 KRTD-Net 完成盲测后可直接调用 `krtd_exp.metrics.paired_wilcoxon_from_per_seg` 完成严格配对显著性检验。"
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    t_all = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ds = build_dataset(force_rebuild_cache=False)

    y_true_test = ds.test.y_true
    seg_ids_test = ds.test.sample_seg_id
    regimes_test = ds.test.regimes

    # ------------------------------------------------------------------
    # B0: Persistence
    # ------------------------------------------------------------------
    print("\n================ Running B0: Persistence ================")
    y_pred_b0 = predict_persistence(ds.test, n_horizons=len(HORIZONS))
    sum_b0, seg_b0 = evaluate_predictions(
        "B0_Persistence", y_true_test, y_pred_b0, seg_ids_test, regimes_test
    )
    save_model_artifacts("B0_persistence", seg_b0, y_true_test, y_pred_b0, seg_ids_test, regimes_test)

    # ------------------------------------------------------------------
    # B1: HistGradientBoostingRegressor (HGB)
    # ------------------------------------------------------------------
    print("\n================ Running B1: HGB ================")
    y_pred_b1, meta_b1 = run_hgb_baseline(ds, random_state=42)
    sum_b1, seg_b1 = evaluate_predictions(
        "B1_HGB", y_true_test, y_pred_b1, seg_ids_test, regimes_test
    )
    save_model_artifacts("B1_hgb", seg_b1, y_true_test, y_pred_b1, seg_ids_test, regimes_test)

    # ------------------------------------------------------------------
    # B2: GRU (3 random seeds -> mean metrics & mean per-segment RMSE)
    # ------------------------------------------------------------------
    print("\n================ Running B2: GRU (3 seeds) ================")
    y_pred_b2_seeds, meta_b2 = run_gru_baseline(ds, seeds=GRU_SEEDS)

    seed_sum_dfs = []
    seed_seg_dfs = []
    for si, seed in enumerate(GRU_SEEDS):
        s_sum, s_seg = evaluate_predictions(
            f"B2_GRU_seed{seed}", y_true_test, y_pred_b2_seeds[si], seg_ids_test, regimes_test
        )
        s_sum["seed"] = seed
        s_seg["seed"] = seed
        seed_sum_dfs.append(s_sum)
        seed_seg_dfs.append(s_seg)

    all_seed_sum = pd.concat(seed_sum_dfs, ignore_index=True)
    all_seed_seg = pd.concat(seed_seg_dfs, ignore_index=True)

    # Save per-seed per-segment RMSE for full reproducibility
    PER_SEG_DIR.mkdir(parents=True, exist_ok=True)
    all_seed_seg.to_csv(
        PER_SEG_DIR / "B2_gru_per_seed_per_segment_rmse.csv", index=False, encoding="utf-8-sig"
    )

    # Aggregate 3 seeds by mean for B2_GRU summary & per-segment RMSE
    metric_cols = [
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
    count_cols = ["n_samples", "n_segments", "excav_n", "trans_n", "shut_n"]

    sum_b2_rows = []
    for (comp_key, h), grp in all_seed_sum.groupby(["component", "horizon"], sort=False):
        row: dict[str, Any] = {
            "model": "B2_GRU",
            "component": comp_key,
            "label_cn": grp["label_cn"].iloc[0],
            "horizon": int(h),
        }
        for c in count_cols:
            row[c] = int(grp[c].iloc[0])
        for c in metric_cols:
            row[c] = float(grp[c].mean())
        row["overall_mae_seed_std"] = float(grp["overall_mae"].std(ddof=1))
        row["overall_rmse_seed_std"] = float(grp["overall_rmse"].std(ddof=1))
        sum_b2_rows.append(row)
    sum_b2 = pd.DataFrame(sum_b2_rows)

    seg_b2 = (
        all_seed_seg.groupby(["component", "label_cn", "horizon", "seg_id", "n_obs"], as_index=False)[
            ["mae", "rmse"]
        ]
        .mean()
    )
    seg_b2.insert(0, "model", "B2_GRU")

    # Save B2_GRU per-segment RMSE CSV and test predictions NPZ (mean pred + all 3 seed preds)
    y_pred_b2_mean = np.mean(y_pred_b2_seeds, axis=0).astype(np.float32)
    save_model_artifacts(
        "B2_gru",
        seg_b2,
        y_true_test,
        y_pred_b2_mean,
        seg_ids_test,
        regimes_test,
        extra_arrays={
            "y_pred_seeds": y_pred_b2_seeds.astype(np.float32),
            "seeds": np.array(GRU_SEEDS, dtype=np.int32),
        },
    )

    # ------------------------------------------------------------------
    # Paired Wilcoxon tests on 120 independent 2024 segments
    # ------------------------------------------------------------------
    wilcox_b1_vs_b0 = paired_wilcoxon_from_per_seg(seg_b0, seg_b1, metric="rmse")
    wilcox_b2_vs_b0 = paired_wilcoxon_from_per_seg(seg_b0, seg_b2, metric="rmse")
    wilcox_b2_vs_b1 = paired_wilcoxon_from_per_seg(seg_b1, seg_b2, metric="rmse")

    # Attach vs-B0 Wilcoxon columns to summary_df
    w_b1 = wilcox_b1_vs_b0.copy()
    w_b1["model"] = "B1_HGB"
    w_b2 = wilcox_b2_vs_b0.copy()
    w_b2["model"] = "B2_GRU"
    w_all = pd.concat([w_b1, w_b2], ignore_index=True)[
        ["model", "component", "horizon", "improve_seg_ratio", "median_seg_rmse_drop_pct", "wilcoxon_p_greater"]
    ].rename(
        columns={
            "improve_seg_ratio": "improve_seg_ratio_vs_b0",
            "median_seg_rmse_drop_pct": "median_seg_rmse_drop_pct_vs_b0",
            "wilcoxon_p_greater": "wilcoxon_p_vs_b0",
        }
    )

    summary_df = pd.concat([sum_b0, sum_b1, sum_b2], ignore_index=True)
    summary_df = pd.merge(summary_df, w_all, on=["model", "component", "horizon"], how="left")

    # Sort neatly: component -> horizon -> model
    comp_rank = {c: i for i, c in enumerate(COMPONENT_ORDER)}
    model_rank = {"B0_Persistence": 0, "B1_HGB": 1, "B2_GRU": 2}
    summary_df["_cr"] = summary_df["component"].map(comp_rank)
    summary_df["_mr"] = summary_df["model"].map(model_rank)
    summary_df = summary_df.sort_values(["_cr", "horizon", "_mr"]).drop(columns=["_cr", "_mr"]).reset_index(drop=True)

    per_seg_all = pd.concat([seg_b0, seg_b1, seg_b2], ignore_index=True)

    summary_csv = RESULTS_DIR / "baselines_summary.csv"
    per_seg_csv = RESULTS_DIR / "baselines_per_segment_rmse.csv"
    meta_json = RESULTS_DIR / "baselines_meta.json"
    report_md = RESULTS_DIR / "baselines_report.md"

    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    per_seg_all.to_csv(per_seg_csv, index=False, encoding="utf-8-sig")

    meta = {
        "split": {
            "train_segs": ds.train.n_segments,
            "train_samples": ds.train.n_samples,
            "val_segs": ds.val.n_segments,
            "val_samples": ds.val.n_samples,
            "test_segs": ds.test.n_segments,
            "test_samples": ds.test.n_samples,
            "n_features": len(ds.feature_cols),
        },
        "b1_hgb": meta_b1,
        "b2_gru": meta_b2,
        "total_elapsed_sec": round(time.time() - t_all, 2),
    }
    with open(meta_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    report_text = _generate_markdown_report(
        summary_df, wilcox_b1_vs_b0, wilcox_b2_vs_b0, wilcox_b2_vs_b1, meta
    )
    report_md.write_text(report_text, encoding="utf-8")

    print("\n================ Baselines Summary (2024 Test) ================")
    print(
        summary_df[
            [
                "model",
                "component",
                "horizon",
                "overall_mae",
                "overall_rmse",
                "excav_mae",
                "trans_mae",
                "seg_rmse_p50",
                "improve_seg_ratio_vs_b0",
            ]
        ].to_string(index=False)
    )
    print(f"\n[DONE] Saved summary to {summary_csv} and report to {report_md} in {meta['total_elapsed_sec']:.1f}s.")


if __name__ == "__main__":
    main()
