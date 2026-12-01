"""Diagnostic runner: (1) v1 Oracle Exogenous upper bound + (2) KRTD-Net v2 Seed-42 ablation.

Strictly non-destructive to v1 results (`krtd_summary.csv` / `krtd_report.md` untouched).
Outputs:
  - krtd_exp/results/krtd_v2_diag.md
  - krtd_exp/results/krtd_v2_diag_summary.csv
  - krtd_exp/results/krtd_v2_diag_meta.json
  - krtd_exp/results/checkpoints_v1_diag/*.pt
  - krtd_exp/results/checkpoints_v2_diag/*.pt
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from krtd_exp.config import (
    COMPONENT_CONFIG,
    COMPONENT_ORDER,
    HORIZONS,
    PER_SEG_DIR,
    RESULTS_DIR,
)
from krtd_exp.dataset import build_dataset
from krtd_exp.metrics import evaluate_predictions, paired_wilcoxon_from_per_seg
from krtd_exp.models.krtd_net import (
    ABLATION_CONFIGS as V1_CONFIGS,
    KRTDConfig,
    KRTDFeatureSpec,
    KRTDNet,
    KRTDWindowDataset,
    TRAIN_HORIZONS,
    _evaluate_loader as _eval_v1_pure,
    _set_seed,
    build_krtd_feature_spec,
)
from krtd_exp.models.krtd_net_v2 import (
    V2_DIAG_CONFIGS,
    KRTDv2WindowDataset,
    OracleExogenousDataset,
    build_krtd_v2_feature_spec,
    evaluate_v1_oracle,
    train_krtd_v2_single_seed,
)

SEED = 42


def _format_p(p: float) -> str:
    if not np.isfinite(p):
        return "—"
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.4f}"


def _train_or_load_v1_and_eval_oracle(
    cfg: KRTDConfig,
    spec: KRTDFeatureSpec,
    tr_ds: KRTDWindowDataset,
    va_ds: KRTDWindowDataset,
    te_ds: KRTDWindowDataset,
    oracle_te_ds: OracleExogenousDataset,
    ckpt_dir: Path,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Train (or load cached) v1 Seed-42 weights and evaluate both Pure & Oracle Exogenous."""
    _set_seed(seed)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{cfg.slug}_seed{seed}.pt"

    model = KRTDNet(cfg=cfg, spec=spec, seed=seed).to(device)
    eval_h_indices = [h - 1 for h in HORIZONS]
    delta_std_ev_t = torch.from_numpy(spec.delta_std_eval).to(device).unsqueeze(0)

    if ckpt_path.exists():
        print(f"  [v1 Oracle] Loading cached checkpoint {ckpt_path.name} ...")
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state)
        best_epoch = -1
        best_val_loss = float("nan")
    else:
        print(f"  [v1 Oracle] Training {cfg.name} (seed={seed}) for Oracle diagnosis ...")
        g = torch.Generator()
        g.manual_seed(seed)
        tr_loader = DataLoader(tr_ds, batch_size=512, shuffle=True, drop_last=False, generator=g)
        va_loader = DataLoader(va_ds, batch_size=1024, shuffle=False)

        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30, eta_min=1e-4)
        criterion = nn.SmoothL1Loss(beta=0.5)
        train_h_indices = [h - 1 for h in TRAIN_HORIZONS]
        delta_std_tr_t = torch.from_numpy(spec.delta_std_train).to(device).unsqueeze(0)

        best_val_loss = float("inf")
        best_epoch = 0
        best_state = None
        no_improve = 0

        for epoch in range(1, 31):
            model.train()
            for t_hist, w_anchor, c_cool, u_hist, x_exog, y_delta_tr in tr_loader:
                t_hist = t_hist.to(device)
                w_anchor = w_anchor.to(device)
                c_cool = c_cool.to(device)
                u_hist = u_hist.to(device)
                x_exog = x_exog.to(device)
                y_delta_tr = y_delta_tr.to(device)

                optimizer.zero_grad(set_to_none=True)
                z_roll = model(t_hist, w_anchor, c_cool, u_hist, x_exog)
                z_sup = z_roll[:, train_h_indices, :].transpose(1, 2)
                pred_delta = z_sup - t_hist[:, -1, :].unsqueeze(-1)
                loss = criterion(pred_delta / delta_std_tr_t, y_delta_tr / delta_std_tr_t) + (
                    cfg.lambda_kg * model.compute_kg_loss()
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            scheduler.step()
            _, va_loss = _eval_v1_pure(model, va_loader, delta_std_ev_t, eval_h_indices, device)
            if va_loss < best_val_loss - 1e-5:
                best_val_loss = va_loss
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
            if epoch == 1 or epoch % 10 == 0 or no_improve >= 7:
                print(
                    f"    [v1 {cfg.name}] ep {epoch:02d}/30 | va_loss={va_loss:.4f} | best={best_val_loss:.4f} (ep {best_epoch})"
                )
            if no_improve >= 7:
                break

        assert best_state is not None
        torch.save(best_state, ckpt_path)
        model.load_state_dict(best_state)

    te_loader = DataLoader(te_ds, batch_size=1024, shuffle=False)
    y_pred_pure, _ = _eval_v1_pure(model, te_loader, delta_std_ev_t, eval_h_indices, device)
    y_pred_oracle = evaluate_v1_oracle(model, oracle_te_ds, device)

    meta = {
        "name": cfg.name,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 5) if np.isfinite(best_val_loss) else None,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return y_pred_pure, y_pred_oracle, meta


def _render_wilcoxon(lines: list[str], title: str, w_df: pd.DataFrame, ref_label: str) -> None:
    lines.append(f"### {title}")
    lines.append("")
    lines.append(
        f"| 部件 | 步长 $H$ | M4_v2 优于 {ref_label} 区段占比 | 逐段中位 RMSE 降幅 | "
        f"单侧 Wilcoxon $p$ | 双侧 Wilcoxon $p$ |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for _, r in w_df.iterrows():
        lines.append(
            f"| {r['label_cn']} | {int(r['horizon'])} min | "
            f"{r['improve_seg_ratio']*100:.1f}% | {r['median_seg_rmse_drop_pct']:+.2f}% | "
            f"{_format_p(r['wilcoxon_p_greater'])} | {_format_p(r['wilcoxon_p_twosided'])} |"
        )
    lines.append("")


def main() -> None:
    t_all = time.time()
    ds = build_dataset(force_rebuild_cache=False)
    y_true_test = ds.test.y_true
    seg_ids_test = ds.test.sample_seg_id
    regimes_test = ds.test.regimes

    base_summary_df = pd.read_csv(RESULTS_DIR / "baselines_summary.csv")
    v1_summary_df = pd.read_csv(RESULTS_DIR / "krtd_summary.csv")
    seg_b0 = pd.read_csv(PER_SEG_DIR / "B0_persistence_per_segment_rmse.csv")
    seg_b1 = pd.read_csv(PER_SEG_DIR / "B1_hgb_per_segment_rmse.csv")
    seg_b2 = pd.read_csv(PER_SEG_DIR / "B2_gru_per_segment_rmse.csv")

    all_diag_summaries: list[pd.DataFrame] = []
    diag_per_seg: dict[str, pd.DataFrame] = {}
    meta: dict[str, Any] = {"seed": SEED, "oracle_v1": {}, "v2": {}}

    # ======================================================================
    # PART 1: v1 Oracle Exogenous Diagnosis (M0 / M2 / M4, Seed 42)
    # ======================================================================
    print("\n================ PART 1: v1 Oracle Exogenous Diagnosis (M0 / M2 / M4) ================")
    spec_v1 = build_krtd_feature_spec(ds)
    tr_v1 = KRTDWindowDataset(ds.train, spec_v1, ds.history_len, is_train=True)
    va_v1 = KRTDWindowDataset(ds.val, spec_v1, ds.history_len, is_train=False)
    te_v1 = KRTDWindowDataset(ds.test, spec_v1, ds.history_len, is_train=False)
    oracle_te_v1 = OracleExogenousDataset(ds.test, spec_v1, ds.history_len)

    v1_target_names = {"M0_BaseLumped", "M2_RegimeThermal", "M4_KRTD_Net"}
    ckpt_v1_dir = RESULTS_DIR / "checkpoints_v1_diag"

    for cfg in V1_CONFIGS:
        if cfg.name not in v1_target_names:
            continue
        yp_pure, yp_oracle, m_meta = _train_or_load_v1_and_eval_oracle(
            cfg, spec_v1, tr_v1, va_v1, te_v1, oracle_te_v1, ckpt_v1_dir, seed=SEED
        )
        s_pure, seg_pure = evaluate_predictions(
            f"{cfg.name}_Pure_s42", y_true_test, yp_pure, seg_ids_test, regimes_test
        )
        s_orac, seg_orac = evaluate_predictions(
            f"{cfg.name}_Oracle_s42", y_true_test, yp_oracle, seg_ids_test, regimes_test
        )
        all_diag_summaries.extend([s_pure, s_orac])
        diag_per_seg[f"{cfg.name}_Pure_s42"] = seg_pure
        diag_per_seg[f"{cfg.name}_Oracle_s42"] = seg_orac
        meta["oracle_v1"][cfg.name] = m_meta

    # ======================================================================
    # PART 2: KRTD-Net v2 Pure Forecasting (M0 / M2 / M3 / M4 / M5, Seed 42)
    # ======================================================================
    print("\n================ PART 2: KRTD-Net v2 Pure Forecasting (Seed 42) ================")
    spec_v2 = build_krtd_v2_feature_spec(ds)
    tr_v2 = KRTDv2WindowDataset(ds.train, spec_v2, ds.history_len, is_train=True)
    va_v2 = KRTDv2WindowDataset(ds.val, spec_v2, ds.history_len, is_train=False)
    te_v2 = KRTDv2WindowDataset(ds.test, spec_v2, ds.history_len, is_train=False)

    ckpt_v2_dir = RESULTS_DIR / "checkpoints_v2_diag"
    ckpt_v2_dir.mkdir(parents=True, exist_ok=True)

    for cfg in V2_DIAG_CONFIGS:
        print(f"\n--- Running {cfg.name} (seed={SEED}) ---")
        yp_v2, m_meta, state = train_krtd_v2_single_seed(
            cfg=cfg, spec=spec_v2, tr_ds=tr_v2, va_ds=va_v2, te_ds=te_v2, seed=SEED
        )
        torch.save(state, ckpt_v2_dir / f"{cfg.slug}_seed{SEED}.pt")
        s_v2, seg_v2 = evaluate_predictions(
            cfg.name, y_true_test, yp_v2, seg_ids_test, regimes_test
        )
        all_diag_summaries.append(s_v2)
        diag_per_seg[cfg.name] = seg_v2
        meta["v2"][cfg.name] = m_meta

    diag_summary_df = pd.concat(all_diag_summaries, ignore_index=True)
    diag_summary_df.to_csv(RESULTS_DIR / "krtd_v2_diag_summary.csv", index=False, encoding="utf-8-sig")

    meta["total_elapsed_sec"] = round(time.time() - t_all, 2)
    with open(RESULTS_DIR / "krtd_v2_diag_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # Paired Wilcoxon for M4_v2
    seg_m4_v2 = diag_per_seg["M4_v2_KRTD_Net"]
    w_vs_b0 = paired_wilcoxon_from_per_seg(seg_b0, seg_m4_v2)
    w_vs_b1 = paired_wilcoxon_from_per_seg(seg_b1, seg_m4_v2)
    w_vs_b2 = paired_wilcoxon_from_per_seg(seg_b2, seg_m4_v2)
    w_vs_m3 = paired_wilcoxon_from_per_seg(diag_per_seg["M3_v2_NoKG_Coupling"], seg_m4_v2)
    w_vs_m5 = paired_wilcoxon_from_per_seg(diag_per_seg["M5_v2_Mismatched_KG"], seg_m4_v2)

    # ======================================================================
    # Build Markdown Report: krtd_v2_diag.md
    # ======================================================================
    lines: list[str] = []
    lines.append("# KRTD-Net v1 Oracle 外生诊断与 v2 快速验证报告（Seed 42）")
    lines.append("")
    lines.append(
        "> **说明**：本报告严格保留 v1 结果文件不覆盖，包含两部分：\n"
        "> 1. **v1 Oracle Exogenous 诊断**：对 v1 `M0 / M2 / M4` 喂入真实未来外生轨迹（目标温度仍 100% 自回归递推），分离“纯热动力学建模能力”与“未知未来启停不确定性”；\n"
        "> 2. **KRTD-Net v2 纯预测快速验证（Seed 42）**：落实零漂移锚点增量 $C_p$、因果负荷保持率衰减 $\\rho(m)$ 与收紧知识先验（`w_low=1.0, w_high=5.0, lambda=0.03`，剔除冷/热水箱低惩罚）。"
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 1: Oracle Exogenous vs Pure Forecasting (v1 M0/M2/M4)
    lines.append("## 1. v1 Oracle Exogenous（情景仿真上限）vs Pure Forecasting（纯预测）")
    lines.append("")
    lines.append("| 步长 $H$ | 模型 | 模式 | 宏平均 MAE | 宏平均 RMSE | 掘进期 MAE | 启停切换期 MAE | 相对 Pure RMSE 降幅 |")
    lines.append("| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for h in HORIZONS:
        for base_m in ["M0_BaseLumped", "M2_RegimeThermal", "M4_KRTD_Net"]:
            sp = diag_summary_df[
                (diag_summary_df["model"] == f"{base_m}_Pure_s42") & (diag_summary_df["horizon"] == h)
            ]
            so = diag_summary_df[
                (diag_summary_df["model"] == f"{base_m}_Oracle_s42") & (diag_summary_df["horizon"] == h)
            ]
            p_rmse = sp["overall_rmse"].mean()
            o_rmse = so["overall_rmse"].mean()
            drop = (1.0 - o_rmse / p_rmse) * 100.0
            lines.append(
                f"| {h} min | `{base_m}` | Pure | {sp['overall_mae'].mean():.4f} | {p_rmse:.4f} | "
                f"{sp['excav_mae'].mean():.4f} | {sp['trans_mae'].mean():.4f} | — |"
            )
            lines.append(
                f"| {h} min | `{base_m}` | **Oracle Exog** | **{so['overall_mae'].mean():.4f}** | "
                f"**{o_rmse:.4f}** | {so['excav_mae'].mean():.4f} | **{so['trans_mae'].mean():.4f}** | **{drop:+.2f}%** |"
            )
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 2: Pure Forecasting Macro-average (B0/B1/B2 vs v1 M4 vs v2 M0/M2/M3/M4/M5)
    lines.append("## 2. 纯预测模式宏平均总览（B0–B2 vs v1 M4 vs v2 M0–M5，4 部件等权，°C）")
    lines.append("")
    lines.append("| 步长 $H$ | 模型 | 宏平均 MAE | 宏平均 RMSE | 掘进期 MAE | 启停切换期 MAE | 相对 B0 RMSE 降幅 |")
    lines.append("| ---: | --- | ---: | ---: | ---: | ---: | ---: |")

    b0_macro = (
        base_summary_df[base_summary_df["model"] == "B0_Persistence"]
        .groupby("horizon")["overall_rmse"]
        .mean()
        .to_dict()
    )
    comb = pd.concat(
        [
            base_summary_df,
            v1_summary_df[v1_summary_df["model"] == "M4_KRTD_Net"].assign(model="M4_v1_KRTD_Net(3s)"),
            diag_summary_df[diag_summary_df["model"].isin([c.name for c in V2_DIAG_CONFIGS])],
        ],
        ignore_index=True,
    )
    order_macro = [
        "B0_Persistence",
        "B1_HGB",
        "B2_GRU",
        "M4_v1_KRTD_Net(3s)",
        "M0_v2_BaseLumped",
        "M2_v2_RegimeDecay",
        "M3_v2_NoKG_Coupling",
        "M4_v2_KRTD_Net",
        "M5_v2_Mismatched_KG",
    ]
    for h in HORIZONS:
        sub_h = comb[comb["horizon"] == h]
        best_r = min(sub_h[sub_h["model"] == m]["overall_rmse"].mean() for m in order_macro)
        for m in order_macro:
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
    lines.append("---")
    lines.append("")

    # Section 3: Component x Horizon detail for v2 M0/M2/M3/M4/M5 (+ B0/B1/B2 reference)
    lines.append("## 3. 分部件 × 分步长对比明细（B0/B1/B2 vs v2 M0–M5，2024 120 段 RMSE，°C）")
    lines.append("")
    lines.append("| 部件 | $H$ | `B0` | `B1_HGB` | `B2_GRU` | `M4_v1` | `M0_v2` | `M2_v2` | `M3_v2` | **`M4_v2`** | `M5_v2` |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    cols_m = [
        "B0_Persistence",
        "B1_HGB",
        "B2_GRU",
        "M4_v1_KRTD_Net(3s)",
        "M0_v2_BaseLumped",
        "M2_v2_RegimeDecay",
        "M3_v2_NoKG_Coupling",
        "M4_v2_KRTD_Net",
        "M5_v2_Mismatched_KG",
    ]
    for ck in COMPONENT_ORDER:
        lbl = COMPONENT_CONFIG[ck]["label_cn"]
        for h in HORIZONS:
            vals = []
            for m in cols_m:
                v = comb[(comb["component"] == ck) & (comb["horizon"] == h) & (comb["model"] == m)]["overall_rmse"].iloc[0]
                vals.append(float(v))
            best_v = min(vals)
            val_strs = [f"**{v:.4f}**" if abs(v - best_v) < 1e-12 else f"{v:.4f}" for v in vals]
            lines.append(f"| {lbl} | {h}m | " + " | ".join(val_strs) + " |")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 4: Paired Wilcoxon tests for M4_v2
    lines.append("## 4. `M4_v2_KRTD_Net` 120 段配对 Wilcoxon 检验")
    lines.append("")
    _render_wilcoxon(lines, "4.1 M4_v2 vs B0_Persistence", w_vs_b0, "B0")
    _render_wilcoxon(lines, "4.2 M4_v2 vs B1_HGB", w_vs_b1, "B1")
    _render_wilcoxon(lines, "4.3 M4_v2 vs B2_GRU", w_vs_b2, "B2")
    _render_wilcoxon(lines, "4.4 M4_v2 vs M5_v2_Mismatched_KG", w_vs_m5, "M5_v2")
    _render_wilcoxon(lines, "4.5 M4_v2 vs M3_v2_NoKG_Coupling", w_vs_m3, "M3_v2")

    # Section 5: M4_v2 Physics & Sparsity Summary
    lines.append("---")
    lines.append("")
    lines.append("## 5. `M4_v2_KRTD_Net` 活跃耦合边与物理参数摘要（`w_low=1.0, w_high=5.0, λ=0.03`）")
    lines.append("")
    m4_v2_phys = meta["v2"]["M4_v2_KRTD_Net"]["physics"]["components"]
    lines.append("| 部件 | $\\tau_p$ (min) | 活跃边 ($|a|>0.01$) | Top-3 稀疏跨系统边 (权重 / 滞后 / 先验 $w$) |")
    lines.append("| --- | ---: | ---: | --- |")
    for ck in COMPONENT_ORDER:
        info = m4_v2_phys[ck]
        top_e = ", ".join(
            f"{e['source']}({e['weight']:+.3f}@{e['peak_lag_min']}m, w={e['prior_w']})"
            for e in info.get("top_edges", [])[:3]
        )
        lines.append(
            f"| {info['label_cn']} | {info['tau_base_min']:.1f} | "
            f"{info.get('n_active_edges_gt_1e2', 0)}/44 | {top_e} |"
        )
    lines.append("")
    lines.append(f"- **总耗时**：`{meta['total_elapsed_sec']:.1f}s`")
    lines.append("")

    report_path = RESULTS_DIR / "krtd_v2_diag.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[DONE] Diagnostic report saved to {report_path}")


if __name__ == "__main__":
    main()
