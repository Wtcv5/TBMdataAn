"""Final 3-seed KRTD-Net v2 M0-M5 Ablation & Dual-Mode Publication Report Runner.

Runs all 6 ablation variants (M0_v2 through M5_v2) across 3 random seeds [42, 1024, 2025]
under Pure Forecasting Mode (zero future leakage), and evaluates the trained 3-seed
M0_v2 / M2_v2 / M4_v2 weights under Scenario Simulation (Oracle Exogenous) Mode.

Outputs in krtd_exp/results/ (strictly preserves v1 results):
  - krtd_v2_summary.csv
  - krtd_v2_oracle_summary.csv
  - krtd_v2_meta.json
  - krtd_v2_final_report.md
  - per_segment/M*_v2_per_segment_rmse.csv (+ per-seed CSV)
  - predictions/M*_v2_test_preds.npz
  - checkpoints_v2_final/M*_v2_seed*.pt
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd
import torch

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
from krtd_exp.models.krtd_net_v2 import (
    V2_FINAL_CONFIGS,
    GPUKRTDv2Split,
    KRTDNetV2,
    build_krtd_v2_feature_spec,
    evaluate_v2_oracle_gpu,
    train_krtd_v2_single_seed_gpu,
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

ORACLE_MODELS = {"M0_v2_BaseLumped", "M2_v2_RegimeDecay", "M4_v2_KRTD_Net"}


def _format_p(p: float) -> str:
    if not np.isfinite(p):
        return "—"
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.4f}"


def _aggregate_3seed(
    model_name: str,
    model_slug: str,
    y_pred_seeds: np.ndarray,
    y_true_test: np.ndarray,
    seg_ids_test: np.ndarray,
    regimes_test: np.ndarray,
    seeds: list[int],
    save_artifacts: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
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

    if save_artifacts:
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

    if save_artifacts:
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


def _render_wilcoxon(lines: list[str], title: str, w_df: pd.DataFrame, ref_label: str) -> None:
    lines.append(f"### {title}")
    lines.append("")
    lines.append(
        f"| 部件 | 步长 $H$ | M4_v2 优于 {ref_label} 区段占比 | 逐段中位 RMSE 降幅 (M4_v2 vs {ref_label}) | "
        f"单侧 Wilcoxon $p$ (M4_v2 < {ref_label}) | 双侧 Wilcoxon $p$ |"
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


def _generate_final_report(
    base_summary_df: pd.DataFrame,
    v2_summary_df: pd.DataFrame,
    oracle_summary_df: pd.DataFrame,
    wilcox_tables: dict[str, pd.DataFrame],
    meta: dict[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("# KRTD-Net v2 终版实验报告（Pure Forecasting + Scenario Simulation 双模式，3 种子）")
    lines.append("")
    lines.append(
        f"> **最终定稿配置**：统一跨系统 41 维外生特征相对锚点 $t$ 局部增量中心化（零跨年 DC 漂移）+ "
        f"因果外生负荷/工况保持率衰减 $\\rho(m)$ + 收紧工程知识稀疏正则（`w_low=1.0, w_high=5.0, λ=0.03`，剔除冷/热水箱低惩罚）。  \n"
        f"> **数据切分与评估协议**：与基线完全一致——Train = 2023 前 85%（**{meta['split']['train_segs']} 段 / {meta['split']['train_samples']:,} 样本**），"
        f"Val = 2023 后 15%（**{meta['split']['val_segs']} 段 / {meta['split']['val_samples']:,} 样本**），"
        f"**Test = 2024 独立盲测集（{meta['split']['test_segs']} 段 / {meta['split']['test_samples']:,} 样本）**，3 随机种子 `{GRU_SEEDS}` 均值 ± 标准差。  \n"
        f"> **产物清单**：[krtd_v2_summary.csv](krtd_v2_summary.csv) | [krtd_v2_oracle_summary.csv](krtd_v2_oracle_summary.csv) | "
        f"[krtd_v2_meta.json](krtd_v2_meta.json) | `per_segment/M*_v2_per_segment_rmse.csv` | `predictions/M*_v2_test_preds.npz`"
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    # ======================================================================
    # TABLE 1: Pure Forecasting (Macro + Component x Horizon)
    # ======================================================================
    lines.append("## 表 1：Pure Forecasting 纯预测模式性能总览（B0–B2 vs M0–M5，3 种子均值±标准差，°C）")
    lines.append("")
    lines.append("### 1.1 跨部件宏平均汇总（4 部件等权平均）")
    lines.append("")
    lines.append("| 步长 $H$ | 模型 | 宏平均 MAE | 宏平均 RMSE | 掘进期宏平均 MAE | 启停切换期宏平均 MAE | 相对 B0 RMSE 降幅 |")
    lines.append("| ---: | --- | ---: | ---: | ---: | ---: | ---: |")

    comb = pd.concat([base_summary_df, v2_summary_df], ignore_index=True)
    model_order = [
        "B0_Persistence",
        "B1_HGB",
        "B2_GRU",
        "M0_v2_BaseLumped",
        "M1_v2_LaggedThermal",
        "M2_v2_RegimeDecay",
        "M3_v2_NoKG_Coupling",
        "M4_v2_KRTD_Net",
        "M5_v2_Mismatched_KG",
    ]
    b0_macro = (
        base_summary_df[base_summary_df["model"] == "B0_Persistence"]
        .groupby("horizon")["overall_rmse"]
        .mean()
        .to_dict()
    )
    for h in HORIZONS:
        sub_h = comb[comb["horizon"] == h]
        best_r = min(sub_h[sub_h["model"] == m]["overall_rmse"].mean() for m in model_order)
        for m in model_order:
            sm = sub_h[sub_h["model"] == m]
            r = sm["overall_rmse"].mean()
            drop = (1.0 - r / b0_macro[h]) * 100.0 if m != "B0_Persistence" else 0.0
            drop_s = "—" if m == "B0_Persistence" else f"{drop:+.2f}%"
            r_s = f"**{r:.4f}**" if abs(r - best_r) < 1e-12 else f"{r:.4f}"
            m_disp = f"**`{m}`**" if m == "M4_v2_KRTD_Net" else f"`{m}`"
            lines.append(
                f"| {h} min | {m_disp} | {sm['overall_mae'].mean():.4f} | {r_s} | "
                f"{sm['excav_mae'].mean():.4f} | {sm['trans_mae'].mean():.4f} | {drop_s} |"
            )

    lines.append("")
    lines.append("### 1.2 分部件 × 分步长详细消融表（4 部件 × 3 步长，2024 盲测 120 段）")
    lines.append("")
    lines.append("| 部件 | 步长 $H$ | 模型 | 总体 MAE | 总体 RMSE | 掘进期 MAE | 启停切换期 MAE | 120段 RMSE (p50) |")
    lines.append("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    for ck in COMPONENT_ORDER:
        lbl = COMPONENT_CONFIG[ck]["label_cn"]
        for h in HORIZONS:
            sub = comb[(comb["component"] == ck) & (comb["horizon"] == h)]
            best_mae = sub["overall_mae"].min()
            best_rmse = sub["overall_rmse"].min()
            for m in model_order:
                row = sub[sub["model"] == m].iloc[0]
                mae_s = f"{row['overall_mae']:.4f}"
                rmse_s = f"{row['overall_rmse']:.4f}"
                if pd.notna(row.get("overall_mae_seed_std")):
                    mae_s += f" ±{row['overall_mae_seed_std']:.4f}"
                    rmse_s += f" ±{row['overall_rmse_seed_std']:.4f}"
                if abs(row["overall_mae"] - best_mae) < 1e-12:
                    mae_s = f"**{mae_s}**"
                if abs(row["overall_rmse"] - best_rmse) < 1e-12:
                    rmse_s = f"**{rmse_s}**"
                m_disp = f"**`{m}`**" if m == "M4_v2_KRTD_Net" else f"`{m}`"
                lines.append(
                    f"| {lbl} | {h} min | {m_disp} | {mae_s} | {rmse_s} | "
                    f"{row['excav_mae']:.4f} | {row['trans_mae']:.4f} | {row['seg_rmse_p50']:.4f} |"
                )

    lines.append("")
    lines.append("---")
    lines.append("")

    # ======================================================================
    # TABLE 2: 120-segment Paired Wilcoxon Significance Tests
    # ======================================================================
    lines.append("## 表 2：120 段配对 Wilcoxon 显著性检验（`M4_v2_KRTD_Net` vs 基线与消融对照）")
    lines.append("")
    _render_wilcoxon(lines, "2.1 M4_v2_KRTD_Net vs B0_Persistence", wilcox_tables["vs_b0"], "B0")
    _render_wilcoxon(lines, "2.2 M4_v2_KRTD_Net vs B1_HGB", wilcox_tables["vs_b1"], "B1")
    _render_wilcoxon(lines, "2.3 M4_v2_KRTD_Net vs B2_GRU", wilcox_tables["vs_b2"], "B2")
    _render_wilcoxon(lines, "2.4 M4_v2_KRTD_Net vs M3_v2_NoKG_Coupling（均匀惩罚对照）", wilcox_tables["vs_m3"], "M3_v2")
    _render_wilcoxon(lines, "2.5 M4_v2_KRTD_Net vs M5_v2_Mismatched_KG（错配知识对照）", wilcox_tables["vs_m5"], "M5_v2")

    lines.append("---")
    lines.append("")

    # ======================================================================
    # TABLE 3: Scenario Simulation (Oracle Exogenous, 3-seed M0/M2/M4)
    # ======================================================================
    lines.append("## 表 3：Scenario Simulation（Oracle Exogenous 情景仿真模式，3 种子终版权重零重训推演）")
    lines.append("")
    lines.append(
        "直接使用 Pure Forecasting 训好的 3 种子 `M0_v2 / M2_v2 / M4_v2` 权重，在 2024 盲测集上喂入真实未来外生轨迹"
        "（目标温度状态 $z_p(t+1\\dots t+30)$ 仍 100% 自回归积分，绝不泄露未来目标温度）："
    )
    lines.append("")
    lines.append("### 3.1 宏平均对比（Pure Forecasting vs Scenario Simulation）")
    lines.append("")
    lines.append("| 步长 $H$ | 模型 | 模式 | 宏平均 MAE | 宏平均 RMSE | 掘进期 MAE | 启停切换期 MAE | 相对 Pure RMSE 降幅 |")
    lines.append("| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for h in HORIZONS:
        for base_m in ["M0_v2_BaseLumped", "M2_v2_RegimeDecay", "M4_v2_KRTD_Net"]:
            sp = v2_summary_df[(v2_summary_df["model"] == base_m) & (v2_summary_df["horizon"] == h)]
            so = oracle_summary_df[
                (oracle_summary_df["model"] == f"{base_m}_Oracle") & (oracle_summary_df["horizon"] == h)
            ]
            p_rmse = sp["overall_rmse"].mean()
            o_rmse = so["overall_rmse"].mean()
            drop = (1.0 - o_rmse / p_rmse) * 100.0
            lines.append(
                f"| {h} min | `{base_m}` | Pure | {sp['overall_mae'].mean():.4f} | {p_rmse:.4f} | "
                f"{sp['excav_mae'].mean():.4f} | {sp['trans_mae'].mean():.4f} | — |"
            )
            lines.append(
                f"| {h} min | `{base_m}` | **Scenario (Oracle)** | **{so['overall_mae'].mean():.4f}** | "
                f"**{o_rmse:.4f}** | {so['excav_mae'].mean():.4f} | **{so['trans_mae'].mean():.4f}** | **{drop:+.2f}%** |"
            )

    lines.append("")
    lines.append("### 3.2 分部件 × 分步长 Scenario Simulation RMSE 明细（3 种子均值±标准差，°C）")
    lines.append("")
    lines.append("| 部件 | 步长 $H$ | `M0_v2` (Oracle) | `M2_v2` (Oracle) | **`M4_v2` (Oracle)** | `M4_v2` Pure → Oracle 降幅 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for ck in COMPONENT_ORDER:
        lbl = COMPONENT_CONFIG[ck]["label_cn"]
        for h in HORIZONS:
            vals = {}
            for bm in ["M0_v2_BaseLumped", "M2_v2_RegimeDecay", "M4_v2_KRTD_Net"]:
                r = oracle_summary_df[
                    (oracle_summary_df["model"] == f"{bm}_Oracle")
                    & (oracle_summary_df["component"] == ck)
                    & (oracle_summary_df["horizon"] == h)
                ].iloc[0]
                vals[bm] = (r["overall_rmse"], r["overall_rmse_seed_std"])
            pure_m4 = v2_summary_df[
                (v2_summary_df["model"] == "M4_v2_KRTD_Net")
                & (v2_summary_df["component"] == ck)
                & (v2_summary_df["horizon"] == h)
            ]["overall_rmse"].iloc[0]
            drop = (1.0 - vals["M4_v2_KRTD_Net"][0] / pure_m4) * 100.0
            lines.append(
                f"| {lbl} | {h} min | "
                f"{vals['M0_v2_BaseLumped'][0]:.4f} ±{vals['M0_v2_BaseLumped'][1]:.4f} | "
                f"{vals['M2_v2_RegimeDecay'][0]:.4f} ±{vals['M2_v2_RegimeDecay'][1]:.4f} | "
                f"**{vals['M4_v2_KRTD_Net'][0]:.4f} ±{vals['M4_v2_KRTD_Net'][1]:.4f}** | "
                f"{drop:+.2f}% |"
            )

    lines.append("")
    lines.append("---")
    lines.append("")

    # ======================================================================
    # TABLE 4: Learned Physical Parameters & Surviving Sparse Edges (M4_v2)
    # ======================================================================
    lines.append("## 表 4：`M4_v2_KRTD_Net` 学得的物理动力学参数与留存稀疏耦合边摘要（Seed 42）")
    lines.append("")
    m4_phys = meta["models"]["M4_v2_KRTD_Net"]["per_seed"][0]["physics"]["components"]
    lines.append("| 部件 | 基准 $\\tau_p$ (min) | 冷却基准 $b_p$ ($\\alpha, \\beta_{\\text{in}}, \\beta_{\\text{ext}}$) | 产热负荷峰值时滞 (min) | 活跃耦合边 ($|a|>0.01$) | 留存 Top 稀疏耦合边 (权重 / 滞后 / 先验 $w$) |")
    lines.append("| --- | ---: | --- | --- | ---: | --- |")
    for ck in COMPONENT_ORDER:
        info = m4_phys[ck]
        b_str = f"({info['b_alpha']:.2f}, {info['b_beta_in']:.3f}, {info['b_beta_ext']:.3f})"
        lag_str = ", ".join(f"{k}:{v}m" for k, v in info.get("load_lags", {}).items())
        n_act = info.get("n_active_edges_gt_1e2", 0)
        top_e = ", ".join(
            f"{e['source']}({e['weight']:+.3f}@{e['peak_lag_min']}m, w={e['prior_w']})"
            for e in info.get("top_edges", [])[:4]
            if abs(e["weight"]) > 1e-2
        )
        lines.append(f"| {info['label_cn']} | {info['tau_base_min']:.1f} | {b_str} | {lag_str} | {n_act}/44 | {top_e} |")

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 附：模型参数量与训练耗时汇总（3 种子）")
    lines.append("")
    lines.append("| 模型 | 参数量 | 3 种子总耗时 (s) | 平均最佳 Epoch | 末轮 `reg_loss` 均值 | 设备 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | --- |")
    for cfg in V2_FINAL_CONFIGS:
        mm = meta["models"][cfg.name]
        ps = mm["per_seed"]
        lines.append(
            f"| `{cfg.name}` | {ps[0]['n_params']:,} | {mm['elapsed_sec']:.1f} | "
            f"{np.mean([s['best_epoch'] for s in ps]):.1f} | "
            f"{np.mean([s['final_reg_loss'] for s in ps]):.5f} | `{ps[0]['device']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    t_all = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_dir = RESULTS_DIR / "checkpoints_v2_final"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    ds = build_dataset(force_rebuild_cache=False)
    spec = build_krtd_v2_feature_spec(ds)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[KRTD v2 Final] Building GPU-resident uniform anchor-centered splits on {device}...")
    tr_gpu = GPUKRTDv2Split(ds.train, spec, ds.history_len, device=device)
    va_gpu = GPUKRTDv2Split(ds.val, spec, ds.history_len, device=device)
    te_gpu = GPUKRTDv2Split(ds.test, spec, ds.history_len, device=device)

    y_true_test = ds.test.y_true
    seg_ids_test = ds.test.sample_seg_id
    regimes_test = ds.test.regimes

    all_v2_summaries: list[pd.DataFrame] = []
    oracle_summaries: list[pd.DataFrame] = []
    per_seg_map: dict[str, pd.DataFrame] = {}
    models_meta: dict[str, Any] = {}

    for cfg in V2_FINAL_CONFIGS:
        print(f"\n================ Running {cfg.name} (3 seeds: {GRU_SEEDS}) ================")
        t_m = time.time()
        seed_preds_pure = []
        seed_preds_oracle = []
        seed_metas = []

        for seed in GRU_SEEDS:
            print(f"[{cfg.name}] Training seed={seed} ...")
            yp_pure, sm, best_state = train_krtd_v2_single_seed_gpu(
                cfg=cfg,
                spec=spec,
                tr_gpu=tr_gpu,
                va_gpu=va_gpu,
                te_gpu=te_gpu,
                seed=seed,
            )
            torch.save(best_state, ckpt_dir / f"{cfg.slug}_seed{seed}.pt")
            seed_preds_pure.append(yp_pure)
            seed_metas.append(sm)

            if cfg.name in ORACLE_MODELS:
                model_eval = KRTDNetV2(cfg=cfg, spec=spec, seed=seed).to(device)
                model_eval.load_state_dict(best_state)
                yp_orac = evaluate_v2_oracle_gpu(model_eval, te_gpu)
                seed_preds_oracle.append(yp_orac)

        y_pred_pure_seeds = np.stack(seed_preds_pure, axis=0)
        agg_sum, agg_seg = _aggregate_3seed(
            model_name=cfg.name,
            model_slug=cfg.slug,
            y_pred_seeds=y_pred_pure_seeds,
            y_true_test=y_true_test,
            seg_ids_test=seg_ids_test,
            regimes_test=regimes_test,
            seeds=GRU_SEEDS,
            save_artifacts=True,
        )
        all_v2_summaries.append(agg_sum)
        per_seg_map[cfg.name] = agg_seg

        if cfg.name in ORACLE_MODELS:
            y_pred_orac_seeds = np.stack(seed_preds_oracle, axis=0)
            o_sum, _ = _aggregate_3seed(
                model_name=f"{cfg.name}_Oracle",
                model_slug=f"{cfg.slug}_oracle",
                y_pred_seeds=y_pred_orac_seeds,
                y_true_test=y_true_test,
                seg_ids_test=seg_ids_test,
                regimes_test=regimes_test,
                seeds=GRU_SEEDS,
                save_artifacts=False,
            )
            oracle_summaries.append(o_sum)

        models_meta[cfg.name] = {
            "name": cfg.name,
            "slug": cfg.slug,
            "seeds": GRU_SEEDS,
            "per_seed": seed_metas,
            "elapsed_sec": round(time.time() - t_m, 2),
        }
        print(f"[{cfg.name}] Completed 3 seeds in {models_meta[cfg.name]['elapsed_sec']:.1f}s.")

    v2_summary_df = pd.concat(all_v2_summaries, ignore_index=True)
    v2_summary_df.to_csv(RESULTS_DIR / "krtd_v2_summary.csv", index=False, encoding="utf-8-sig")

    oracle_summary_df = pd.concat(oracle_summaries, ignore_index=True)
    oracle_summary_df.to_csv(
        RESULTS_DIR / "krtd_v2_oracle_summary.csv", index=False, encoding="utf-8-sig"
    )

    # Load baselines for combined report and 120-segment paired Wilcoxon tests
    base_summary_df = pd.read_csv(RESULTS_DIR / "baselines_summary.csv")
    seg_b0 = pd.read_csv(PER_SEG_DIR / "B0_persistence_per_segment_rmse.csv")
    seg_b1 = pd.read_csv(PER_SEG_DIR / "B1_hgb_per_segment_rmse.csv")
    seg_b2 = pd.read_csv(PER_SEG_DIR / "B2_gru_per_segment_rmse.csv")

    seg_m4 = per_seg_map["M4_v2_KRTD_Net"]
    wilcox_tables = {
        "vs_b0": paired_wilcoxon_from_per_seg(seg_b0, seg_m4),
        "vs_b1": paired_wilcoxon_from_per_seg(seg_b1, seg_m4),
        "vs_b2": paired_wilcoxon_from_per_seg(seg_b2, seg_m4),
        "vs_m3": paired_wilcoxon_from_per_seg(per_seg_map["M3_v2_NoKG_Coupling"], seg_m4),
        "vs_m5": paired_wilcoxon_from_per_seg(per_seg_map["M5_v2_Mismatched_KG"], seg_m4),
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
    with open(RESULTS_DIR / "krtd_v2_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    report_md = _generate_final_report(
        base_summary_df=base_summary_df,
        v2_summary_df=v2_summary_df,
        oracle_summary_df=oracle_summary_df,
        wilcox_tables=wilcox_tables,
        meta=meta,
    )
    report_path = RESULTS_DIR / "krtd_v2_final_report.md"
    report_path.write_text(report_md, encoding="utf-8")

    print(f"\n[DONE] KRTD-Net v2 Final 3-seed ablation finished in {meta['total_elapsed_sec']:.1f}s.")
    print(f"  Summary : {RESULTS_DIR / 'krtd_v2_summary.csv'}")
    print(f"  Report  : {report_path}")


if __name__ == "__main__":
    main()
