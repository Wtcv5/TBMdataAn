"""New AEI top-journal baselines (Pure Forecasting + Same-Information Conditional Simulation).

Pure Forecasting baselines (strictly causal inputs <= t_0):
  - B3_RevIN_GRU: Reversible Instance Normalization (Kim et al., ICLR 2022) + 2-layer GRU
  - B4_DLinear:   Trend/Seasonal Moving-Average Decomposition Linear model (Zeng et al., AAAI 2023)
  - B5_TNN:       Thermal Neural Network (Kirchgässner et al., EAAI 2023) — lumped-parameter
                  neural state-space model without formal KG prior, component-specific causal
                  heating lag kernels, or decoupled exogenous forecaster.

Same-Information Conditional Scenario Simulation baselines (given realized future controllable
trajectories u, s, w, c over [t_0 .. t_0 + 29], strictly zero future target temperature leakage):
  - C1_Cond_HGB:  HistGradientBoostingRegressor with identical historical + future controllable features
  - C2_Cond_GRU:  Encoder-Decoder GRU with identical historical context + step-by-step future controllable inputs
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingRegressor

from krtd_exp.config import (
    COMPONENT_CONFIG,
    COMPONENT_ORDER,
    CONTROL_WATER_COLS,
    HISTORY_LEN,
    HORIZONS,
    MAX_HORIZON,
    TARGET_COLS,
)
from krtd_exp.dataset import SplitData, ThermalForecastDataset
from krtd_exp.models.hgb_baseline import _extract_tabular_features_for_component
from krtd_exp.models.krtd_net import (
    TEMP_DIFF_SCALE,
    TRAIN_HORIZONS,
    KRTDFeatureSpec,
    _set_seed,
)
from krtd_exp.models.krtd_net_v3 import GPUKRTDv3Split


# ---------------------------------------------------------------------------
# GPU Split for All-Channel Sequence Models (B3_RevIN_GRU, B4_DLinear)
# ---------------------------------------------------------------------------


class GPUSeqBaselineSplit:
    """Stores full 57-channel standardized & raw target sequences on GPU."""

    def __init__(
        self,
        split: SplitData,
        target_indices: list[int],
        history_len: int,
        device: torch.device,
    ) -> None:
        self.device = device
        self.n_samples = split.n_samples
        self.n_features = split.seg_arrays_scaled[0].shape[1]
        t_idx = np.asarray(target_indices, dtype=np.int64)

        scaled_list, raw_t_list = [], []
        offsets = []
        cur = 0
        for raw_arr, sc_arr in zip(split.seg_arrays_raw, split.seg_arrays_scaled):
            offsets.append(cur)
            cur += raw_arr.shape[0]
            scaled_list.append(sc_arr.astype(np.float32, copy=True))
            raw_t_list.append(raw_arr[:, t_idx].astype(np.float32, copy=True))

        offsets_arr = np.asarray(offsets, dtype=np.int64)
        global_t = offsets_arr[split.sample_seg_idx] + split.sample_t.astype(np.int64)

        self.x_scaled = torch.from_numpy(np.concatenate(scaled_list, axis=0)).to(device)
        self.targets = torch.from_numpy(np.concatenate(raw_t_list, axis=0)).to(device)
        self.global_t = torch.from_numpy(global_t).to(device)
        self.y_delta_eval = torch.from_numpy(split.y_delta.astype(np.float32)).to(device)
        self.hist_offsets = torch.arange(-(history_len - 1), 1, dtype=torch.long, device=device)

    def get_batch(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gt = self.global_t[idx]
        win_idx = gt.unsqueeze(1) + self.hist_offsets
        x_win = self.x_scaled[win_idx]      # (B, 30, F)
        t_win = self.targets[win_idx]       # (B, 30, 4)
        y_delta = self.y_delta_eval[idx]    # (B, 4, 3)
        return x_win, t_win, y_delta


# ---------------------------------------------------------------------------
# B3: RevIN + Multi-layer GRU (Kim et al., ICLR 2022)
# ---------------------------------------------------------------------------


class RevINGRU(nn.Module):
    """Reversible Instance Normalization applied per-window over all channels + 2-layer GRU."""

    def __init__(
        self,
        n_features: int,
        n_targets: int = 4,
        n_horizons: int = 3,
        hidden_size: int = 96,
        num_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.eps = 1e-5
        self.affine_weight = nn.Parameter(torch.ones(1, 1, n_features))
        self.affine_bias = nn.Parameter(torch.zeros(1, 1, n_features))
        self.gru = nn.GRU(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, n_targets * n_horizons),
        )
        self.n_targets = n_targets
        self.n_horizons = n_horizons

    def forward(self, x_win: torch.Tensor, t_win: torch.Tensor) -> torch.Tensor:
        """Predict temperature rise delta (B, 4, 3) with RevIN instance normalization."""
        # Instance norm over time axis (dim=1) removes cross-year DC shift!
        mean = x_win.mean(dim=1, keepdim=True)
        std = torch.sqrt(x_win.var(dim=1, keepdim=True, unbiased=False) + self.eps)
        x_norm = ((x_win - mean) / std) * self.affine_weight + self.affine_bias

        out, _ = self.gru(x_norm)
        last_h = out[:, -1, :]
        pred_delta = self.head(last_h).view(-1, self.n_targets, self.n_horizons)
        return pred_delta


# ---------------------------------------------------------------------------
# B4: DLinear (Zeng et al., AAAI 2023)
# ---------------------------------------------------------------------------


class DLinearThermal(nn.Module):
    """Decomposition-Linear model predicting target deltas from trend/seasonal windows.

    Applies moving-average decomposition on window-centered (drift-invariant) channels
    and learns separate linear projections for trend and seasonal components.
    """

    def __init__(
        self,
        seq_len: int,
        n_features: int,
        n_targets: int = 4,
        n_horizons: int = 3,
        kernel_size: int = 7,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.n_features = n_features
        self.n_targets = n_targets
        self.n_horizons = n_horizons
        self.pad = (kernel_size - 1) // 2
        self.avg_pool = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)
        in_dim = seq_len * n_features
        out_dim = n_targets * n_horizons
        self.linear_trend = nn.Linear(in_dim, out_dim)
        self.linear_seasonal = nn.Linear(in_dim, out_dim)

    def _moving_avg(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, F)
        front = x[:, 0:1, :].repeat(1, self.pad, 1)
        end = x[:, -1:, :].repeat(1, self.pad, 1)
        x_pad = torch.cat([front, x, end], dim=1).transpose(1, 2)  # (B, F, L+2p)
        return self.avg_pool(x_pad).transpose(1, 2)

    def forward(self, x_win: torch.Tensor, t_win: torch.Tensor) -> torch.Tensor:
        # Center relative to anchor t_0 for cross-year drift robustness
        x_c = x_win - x_win[:, -1:, :]
        trend = self._moving_avg(x_c)
        seasonal = x_c - trend
        out = self.linear_trend(trend.reshape(x_win.shape[0], -1)) + self.linear_seasonal(
            seasonal.reshape(x_win.shape[0], -1)
        )
        return out.view(-1, self.n_targets, self.n_horizons)


def train_seq_baseline_single_seed(
    model_cls: type[nn.Module],
    model_kwargs: dict[str, Any],
    model_name: str,
    tr_split: GPUSeqBaselineSplit,
    va_split: GPUSeqBaselineSplit,
    te_split: GPUSeqBaselineSplit,
    delta_std_eval: np.ndarray,
    seed: int = 42,
    batch_size: int = 512,
    max_epochs: int = 35,
    patience: int = 7,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> tuple[np.ndarray, dict[str, Any]]:
    _set_seed(seed)
    t0 = time.time()
    device = tr_split.device
    model = model_cls(**model_kwargs).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)
    criterion = nn.SmoothL1Loss(beta=0.5)
    dstd = torch.from_numpy(delta_std_eval).to(device).unsqueeze(0)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    n_tr = tr_split.n_samples
    best_val = float("inf")
    best_ep = 0
    best_state = None
    no_imp = 0

    def _eval(sp: GPUSeqBaselineSplit) -> tuple[np.ndarray, float]:
        model.eval()
        preds = []
        tot_loss, tot_n = 0.0, 0
        c_sum = nn.SmoothL1Loss(beta=0.5, reduction="sum")
        with torch.no_grad():
            for s in range(0, sp.n_samples, 2048):
                idx = torch.arange(s, min(s + 2048, sp.n_samples), device=device)
                xw, tw, yd = sp.get_batch(idx)
                pd_hat = model(xw, tw)
                tot_loss += float(c_sum(pd_hat / dstd, yd / dstd).item())
                tot_n += yd.numel()
                y_abs = tw[:, -1, :].unsqueeze(-1) + pd_hat
                preds.append(y_abs.cpu().numpy())
        return np.concatenate(preds, axis=0).astype(np.float32), tot_loss / max(tot_n, 1)

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=gen, device=device)
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            xw, tw, yd = tr_split.get_batch(idx)
            optimizer.zero_grad(set_to_none=True)
            pd_hat = model(xw, tw)
            loss = criterion(pd_hat / dstd, yd / dstd)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        _, va_loss = _eval(va_split)
        if va_loss < best_val - 1e-5:
            best_val = va_loss
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if no_imp >= patience:
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    y_pred, _ = _eval(te_split)
    meta = {
        "name": model_name,
        "seed": seed,
        "best_epoch": best_ep,
        "best_val_loss": round(best_val, 5),
        "n_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return y_pred, meta


# ---------------------------------------------------------------------------
# B5: Thermal Neural Network (TNN — Kirchgässner et al., EAAI 2023 [4])
# ---------------------------------------------------------------------------


class ThermalNeuralNetwork(nn.Module):
    """Lumped-parameter Thermal Neural Network (Kirchgässner et al., EAAI 2023 [4]).

    Implements the standard TNN state-space cell:
      z(k+1) = z(k) + dt * C_inv(x_k) * [ P(x_k) + sum_q G_pq(x_k) (z_q(k) - z_p(k))
                                          + G_p,in(x_k) (T_in(k) - z_p(k))
                                          + G_p,ext(x_k) (T_ext(k) - z_p(k)) ]
    using non-negative neural conductances G, inverse thermal capacitances C_inv,
    and power-loss MLP P(u, c) — WITHOUT KRTD-Net's formal KG prior, component-specific
    causal heating lag kernels, or decoupled exogenous forecaster.
    """

    def __init__(self, n_loads: int, n_cool: int = 4, n_comp: int = 4, hidden: int = 32) -> None:
        super().__init__()
        self.n_comp = n_comp
        in_dim = n_loads + n_cool + n_comp  # (u, c, z_rel)
        self.power_net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, n_comp),
        )
        # Symmetric inter-node conductances (n_comp*(n_comp-1)/2 = 6) + 2 cooling-sink conductances per comp (8)
        self.cond_net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 6 + 2 * n_comp),
        )
        # Learnable log inverse thermal capacitances (1 / C_p)
        self.log_inv_cap = nn.Parameter(torch.full((n_comp,), -3.0))
        self.pairs = [(i, j) for i in range(n_comp) for j in range(i + 1, n_comp)]

    def rollout(
        self,
        t_hist: torch.Tensor,
        w_seq: torch.Tensor,
        c_seq: torch.Tensor,
        u_seq: torch.Tensor,
    ) -> torch.Tensor:
        """Roll out 30 steps from t_0 using given (w_seq, c_seq, u_seq) of length 30."""
        z = t_hist[:, -1, :]  # (B, 4)
        inv_cap = torch.exp(self.log_inv_cap).clamp(max=0.25)  # stability guard
        preds = []
        for m in range(MAX_HORIZON):
            w_m = w_seq[:, m, :]  # (B, 2) [T_in, T_ext]
            c_m = c_seq[:, m, :]  # (B, 4)
            u_m = u_seq[:, m, :]  # (B, 9)
            z_rel = (z - w_m[:, 0:1]) / TEMP_DIFF_SCALE
            inp = torch.cat([u_m, c_m, z_rel], dim=1)

            power = F.softplus(self.power_net(inp))                  # (B, 4) >= 0
            g_all = F.softplus(self.cond_net(inp)) * 0.2             # positive conductances
            g_pair = g_all[:, :6]                                    # (B, 6)
            g_in = g_all[:, 6 : 6 + self.n_comp]                     # (B, 4)
            g_ext = g_all[:, 6 + self.n_comp :]                      # (B, 4)

            heat_flow = power + g_in * (w_m[:, 0:1] - z) + g_ext * (w_m[:, 1:2] - z)
            for pi, (i, j) in enumerate(self.pairs):
                flux = g_pair[:, pi] * (z[:, j] - z[:, i])
                heat_flow = heat_flow.clone()
                heat_flow[:, i] = heat_flow[:, i] + flux
                heat_flow[:, j] = heat_flow[:, j] - flux

            dz = (inv_cap.unsqueeze(0) * heat_flow).clamp(-5.0, 5.0)
            z = z + dz
            preds.append(z)
        return torch.stack(preds, dim=1)


def train_tnn_single_seed(
    tr_gpu: GPUKRTDv3Split,
    va_gpu: GPUKRTDv3Split,
    te_gpu: GPUKRTDv3Split,
    spec: KRTDFeatureSpec,
    seed: int = 42,
    batch_size: int = 512,
    max_epochs: int = 35,
    patience: int = 8,
    lr: float = 3e-3,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Train B5_TNN in Pure mode (frozen anchor inputs) and evaluate Pure + Conditional-Ctrl."""
    _set_seed(seed)
    t0 = time.time()
    device = tr_gpu.device
    model = ThermalNeuralNetwork(n_loads=len(spec.unique_load_cols)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-4)
    criterion = nn.SmoothL1Loss(beta=0.5)

    train_h_idx = [h - 1 for h in TRAIN_HORIZONS]
    eval_h_idx = [h - 1 for h in HORIZONS]
    dstd_tr = torch.from_numpy(spec.delta_std_train).to(device).unsqueeze(0)
    dstd_ev = torch.from_numpy(spec.delta_std_eval).to(device).unsqueeze(0)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    n_tr = tr_gpu.n_samples
    best_val = float("inf")
    best_ep = 0
    best_state = None
    no_imp = 0

    def _eval_pure(sp: GPUKRTDv3Split) -> tuple[np.ndarray, float]:
        model.eval()
        preds = []
        tot_loss, tot_n = 0.0, 0
        c_sum = nn.SmoothL1Loss(beta=0.5, reduction="sum")
        with torch.no_grad():
            for s in range(0, sp.n_samples, 2048):
                idx = torch.arange(s, min(s + 2048, sp.n_samples), device=device)
                th, wh, ch, _, uh, _, yd = sp.get_pure_batch(idx, is_train=False)
                w_seq = wh[:, -1:, :].expand(-1, MAX_HORIZON, -1)
                c_seq = ch[:, -1:, :].expand(-1, MAX_HORIZON, -1)
                u_seq = uh[:, -1:, :].expand(-1, MAX_HORIZON, -1)
                z_roll = model.rollout(th, w_seq, c_seq, u_seq)
                ze = z_roll[:, eval_h_idx, :].transpose(1, 2)
                pd_hat = ze - th[:, -1, :].unsqueeze(-1)
                tot_loss += float(c_sum(pd_hat / dstd_ev, yd / dstd_ev).item())
                tot_n += yd.numel()
                preds.append(ze.cpu().numpy())
        return np.concatenate(preds, axis=0).astype(np.float32), tot_loss / max(tot_n, 1)

    def _eval_cond(sp: GPUKRTDv3Split) -> np.ndarray:
        model.eval()
        preds = []
        with torch.no_grad():
            for s in range(0, sp.n_samples, 2048):
                idx = torch.arange(s, min(s + 2048, sp.n_samples), device=device)
                th, wf, cf, ub, _, _ = sp.get_conditional_batch(idx)
                z_roll = model.rollout(th, wf, cf, ub[:, 29:, :])
                preds.append(z_roll[:, eval_h_idx, :].transpose(1, 2).cpu().numpy())
        return np.concatenate(preds, axis=0).astype(np.float32)

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=gen, device=device)
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            th, wh, ch, _, uh, _, yd = tr_gpu.get_pure_batch(idx, is_train=True)
            w_seq = wh[:, -1:, :].expand(-1, MAX_HORIZON, -1)
            c_seq = ch[:, -1:, :].expand(-1, MAX_HORIZON, -1)
            u_seq = uh[:, -1:, :].expand(-1, MAX_HORIZON, -1)
            optimizer.zero_grad(set_to_none=True)
            z_roll = model.rollout(th, w_seq, c_seq, u_seq)
            zs = z_roll[:, train_h_idx, :].transpose(1, 2)
            pd_hat = zs - th[:, -1, :].unsqueeze(-1)
            loss = criterion(pd_hat / dstd_tr, yd / dstd_tr)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        _, va_loss = _eval_pure(va_gpu)
        if va_loss < best_val - 1e-5:
            best_val = va_loss
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if no_imp >= patience:
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    y_pure, _ = _eval_pure(te_gpu)
    y_cond = _eval_cond(te_gpu)
    meta = {
        "name": "B5_TNN",
        "seed": seed,
        "best_epoch": best_ep,
        "best_val_loss": round(best_val, 5),
        "n_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return y_pure, y_cond, meta


# ---------------------------------------------------------------------------
# C2: Conditional Encoder-Decoder GRU (Same-Information Controllable Future Inputs)
# ---------------------------------------------------------------------------


class ConditionalEncDecGRU(nn.Module):
    """Encoder-Decoder GRU receiving the EXACT same future controllable inputs (w, c, u) as KRTD-Net."""

    def __init__(self, n_loads: int, hidden_size: int = 96, num_layers: int = 2, dropout: float = 0.15) -> None:
        super().__init__()
        # Encoder input: relative targets (4) + water_rel (2) + cool (4) + loads (9) = 19
        enc_in = 4 + 2 + 4 + n_loads
        # Decoder input at step m: prev predicted delta (4) + w_rel_m (2) + c_m (4) + u_m (9) = 19
        dec_in = 4 + 2 + 4 + n_loads
        self.encoder = nn.GRU(enc_in, hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.decoder_cell = nn.GRU(dec_in, hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.out_proj = nn.Linear(hidden_size, 4)

    def forward(
        self,
        t_hist: torch.Tensor,
        w_hist: torch.Tensor,
        c_hist: torch.Tensor,
        u_hist: torch.Tensor,
        w_fut: torch.Tensor,
        c_fut: torch.Tensor,
        u_fut_seq: torch.Tensor,
    ) -> torch.Tensor:
        """Predict absolute temperatures (B, 30, 4) autoregressively given controllable futures."""
        t_anchor = t_hist[:, -1:, :]
        w_anchor = w_hist[:, -1:, :]
        enc_x = torch.cat(
            [
                (t_hist - t_anchor) / TEMP_DIFF_SCALE,
                (w_hist - w_anchor) / TEMP_DIFF_SCALE,
                c_hist,
                u_hist,
            ],
            dim=-1,
        )
        _, h = self.encoder(enc_x)

        cur_delta = torch.zeros_like(t_hist[:, -1, :])  # (B, 4)
        preds = []
        for m in range(MAX_HORIZON):
            dec_in = torch.cat(
                [
                    cur_delta / TEMP_DIFF_SCALE,
                    (w_fut[:, m, :] - w_anchor[:, 0, :]) / TEMP_DIFF_SCALE,
                    c_fut[:, m, :],
                    u_fut_seq[:, m, :],
                ],
                dim=-1,
            ).unsqueeze(1)
            out_m, h = self.decoder_cell(dec_in, h)
            step_inc = self.out_proj(out_m[:, 0, :])
            cur_delta = cur_delta + step_inc
            preds.append(t_anchor[:, 0, :] + cur_delta)
        return torch.stack(preds, dim=1)


def train_cond_gru_single_seed(
    tr_gpu: GPUKRTDv3Split,
    va_gpu: GPUKRTDv3Split,
    te_gpu: GPUKRTDv3Split,
    spec: KRTDFeatureSpec,
    seed: int = 42,
    batch_size: int = 512,
    max_epochs: int = 35,
    patience: int = 7,
    lr: float = 2e-3,
) -> tuple[np.ndarray, dict[str, Any]]:
    _set_seed(seed)
    t0 = time.time()
    device = tr_gpu.device
    model = ConditionalEncDecGRU(n_loads=len(spec.unique_load_cols)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-4)
    criterion = nn.SmoothL1Loss(beta=0.5)

    train_h_idx = [h - 1 for h in TRAIN_HORIZONS]
    eval_h_idx = [h - 1 for h in HORIZONS]
    dstd_tr = torch.from_numpy(spec.delta_std_train).to(device).unsqueeze(0)
    dstd_ev = torch.from_numpy(spec.delta_std_eval).to(device).unsqueeze(0)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    n_tr = tr_gpu.n_samples
    best_val = float("inf")
    best_ep = 0
    best_state = None
    no_imp = 0

    def _eval(sp: GPUKRTDv3Split) -> tuple[np.ndarray, float]:
        model.eval()
        preds = []
        tot_loss, tot_n = 0.0, 0
        c_sum = nn.SmoothL1Loss(beta=0.5, reduction="sum")
        with torch.no_grad():
            for s in range(0, sp.n_samples, 2048):
                idx = torch.arange(s, min(s + 2048, sp.n_samples), device=device)
                th, wh, ch, _, uh, _, yd = sp.get_pure_batch(idx, is_train=False)
                _, wf, cf, ub, _, _ = sp.get_conditional_batch(idx)
                z_roll = model(th, wh, ch, uh, wf, cf, ub[:, 29:, :])
                ze = z_roll[:, eval_h_idx, :].transpose(1, 2)
                pd_hat = ze - th[:, -1, :].unsqueeze(-1)
                tot_loss += float(c_sum(pd_hat / dstd_ev, yd / dstd_ev).item())
                tot_n += yd.numel()
                preds.append(ze.cpu().numpy())
        return np.concatenate(preds, axis=0).astype(np.float32), tot_loss / max(tot_n, 1)

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=gen, device=device)
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            th, wh, ch, _, uh, _, wf, cf, ub, _, yd = tr_gpu.get_dual_train_batch(idx)
            optimizer.zero_grad(set_to_none=True)
            z_roll = model(th, wh, ch, uh, wf, cf, ub[:, 29:, :])
            zs = z_roll[:, train_h_idx, :].transpose(1, 2)
            pd_hat = zs - th[:, -1, :].unsqueeze(-1)
            loss = criterion(pd_hat / dstd_tr, yd / dstd_tr)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        _, va_loss = _eval(va_gpu)
        if va_loss < best_val - 1e-5:
            best_val = va_loss
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if no_imp >= patience:
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    y_pred, _ = _eval(te_gpu)
    meta = {
        "name": "C2_Cond_GRU",
        "seed": seed,
        "best_epoch": best_ep,
        "best_val_loss": round(best_val, 5),
        "n_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return y_pred, meta


# ---------------------------------------------------------------------------
# C1: Conditional HGB (Same-Information Controllable Future Summary Features)
# ---------------------------------------------------------------------------


def _extract_future_controllable_features(
    split: SplitData,
    feature_cols: list[str],
    comp_key: str,
    horizon: int,
) -> np.ndarray:
    """Extract realized controllable future features over [t+1 .. t+horizon] for comp_key.

    Strictly uses ONLY controllable inputs (component loads, excavation regime, inner/outer
    cooling water inlet temperatures and flows) — ZERO future target or neighbor temperatures!
    """
    col_to_idx = {c: i for i, c in enumerate(feature_cols)}
    cfg = COMPONENT_CONFIG[comp_key]
    in_w_idx = col_to_idx[CONTROL_WATER_COLS[0]]
    ext_w_idx = col_to_idx[CONTROL_WATER_COLS[1]]
    in_f_idx = col_to_idx["内循环流量"]
    out_f_idx = col_to_idx["外水进水流量"]
    excav_idx = col_to_idx["掘进状态"]
    load_idxs = [col_to_idx[c] for c in cfg["local_load_cols"]]

    offsets = np.arange(1, horizon + 1, dtype=np.int32)
    blocks: list[np.ndarray] = []

    for local_seg_idx, seg_arr in enumerate(split.seg_arrays_raw):
        mask = split.sample_seg_idx == local_seg_idx
        if not np.any(mask):
            continue
        ts = split.sample_t[mask]
        fut_idx = ts[:, None] + offsets[None, :]  # (Ns, h)
        feats: list[np.ndarray] = []

        # Future excavation duty cycle & end-state
        exc_fut = (seg_arr[fut_idx, excav_idx] >= 0.5).astype(np.float32)
        feats.append(np.mean(exc_fut, axis=1, keepdims=True))
        feats.append(exc_fut[:, -1:])
        if horizon >= 15:
            feats.append(np.mean(exc_fut[:, :5], axis=1, keepdims=True))
            feats.append(np.mean(exc_fut[:, -5:], axis=1, keepdims=True))

        # Future cooling water deltas relative to anchor t (drift-invariant) & mean flows
        tin_t = seg_arr[ts, in_w_idx]
        text_t = seg_arr[ts, ext_w_idx]
        tin_fut = seg_arr[fut_idx, in_w_idx]
        text_fut = seg_arr[fut_idx, ext_w_idx]
        feats.append((np.mean(tin_fut, axis=1) - tin_t)[:, None])
        feats.append((tin_fut[:, -1] - tin_t)[:, None])
        feats.append((np.mean(text_fut, axis=1) - text_t)[:, None])
        feats.append(np.mean(seg_arr[fut_idx, in_f_idx], axis=1, keepdims=True))
        feats.append(np.mean(seg_arr[fut_idx, out_f_idx], axis=1, keepdims=True))

        # Future component load summary (mean, max, end, early/late split)
        for li in load_idxs:
            lf = seg_arr[fut_idx, li]
            feats.append(np.mean(lf, axis=1, keepdims=True))
            feats.append(np.max(lf, axis=1, keepdims=True))
            feats.append(lf[:, -1:])
            if horizon >= 15:
                feats.append(np.mean(lf[:, :5], axis=1, keepdims=True))
                feats.append(np.mean(lf[:, -5:], axis=1, keepdims=True))

        blocks.append(np.concatenate(feats, axis=1).astype(np.float32))

    return np.concatenate(blocks, axis=0)


def run_conditional_hgb(
    dataset: ThermalForecastDataset,
    random_state: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train & evaluate C1_Cond_HGB receiving identical historical + controllable future features."""
    t0 = time.time()
    n_test = dataset.test.n_samples
    y_pred_test = np.empty((n_test, len(COMPONENT_ORDER), len(HORIZONS)), dtype=np.float32)
    meta: dict[str, Any] = {"models": {}}
    param_grid = [
        {"max_leaf_nodes": 31, "l2_regularization": 1.0, "min_samples_leaf": 50},
        {"max_leaf_nodes": 31, "l2_regularization": 10.0, "min_samples_leaf": 80},
        {"max_leaf_nodes": 63, "l2_regularization": 10.0, "min_samples_leaf": 80},
    ]

    for ci, ck in enumerate(COMPONENT_ORDER):
        X_tr_hist = _extract_tabular_features_for_component(dataset.train, dataset.feature_cols, ck)
        X_va_hist = _extract_tabular_features_for_component(dataset.val, dataset.feature_cols, ck)
        X_te_hist = _extract_tabular_features_for_component(dataset.test, dataset.feature_cols, ck)

        for hi, h in enumerate(HORIZONS):
            X_tr = np.concatenate(
                [X_tr_hist, _extract_future_controllable_features(dataset.train, dataset.feature_cols, ck, h)], axis=1
            )
            X_va = np.concatenate(
                [X_va_hist, _extract_future_controllable_features(dataset.val, dataset.feature_cols, ck, h)], axis=1
            )
            X_te = np.concatenate(
                [X_te_hist, _extract_future_controllable_features(dataset.test, dataset.feature_cols, ck, h)], axis=1
            )

            y_tr = dataset.train.y_delta[:, ci, hi]
            y_va = dataset.val.y_delta[:, ci, hi]

            best_rmse = float("inf")
            best_model = None
            best_cfg = None
            for cfg in param_grid:
                reg = HistGradientBoostingRegressor(
                    max_iter=300,
                    learning_rate=0.05,
                    early_stopping=True,
                    validation_fraction=None,
                    n_iter_no_change=20,
                    random_state=random_state,
                    **cfg,
                )
                # Fit on Train, pick best grid config strictly on 2023 Val
                reg.set_params(early_stopping=False)
                reg.fit(X_tr, y_tr)
                va_pred = reg.predict(X_va)
                va_rmse = float(np.sqrt(np.mean((va_pred - y_va) ** 2)))
                if va_rmse < best_rmse:
                    best_rmse = va_rmse
                    best_model = reg
                    best_cfg = cfg

            assert best_model is not None
            te_delta = best_model.predict(X_te).astype(np.float32)
            y_pred_test[:, ci, hi] = dataset.test.y_base[:, ci] + te_delta
            meta["models"][f"{ck}_h{h}"] = {"val_rmse": round(best_rmse, 4), "cfg": best_cfg}
            print(f"  [C1_Cond_HGB] {ck:18s} h={h:2d}m | val_rmse={best_rmse:.4f}")

    meta["elapsed_sec"] = round(time.time() - t0, 2)
    return y_pred_test, meta
