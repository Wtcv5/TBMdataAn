"""KRTD-Net v3: Decoupled Expectation-Dynamics + Sign-Consistent Causal Coupling + Formal KG.

Key architectural & methodological upgrades over v2 (v2 kept untouched for provenance):
1. Sign-Consistent, Zero-Drift Causal Increment Coupling C_p(k):
   - Replaces anchor-centered (x(s) - x(t_0)) — which flipped sign between s <= t_0
     (Pure) and s > t_0 (Oracle) — with time-translation-invariant causal local
     increments:
         Delta_d x_j(k) = x_j(k) - x_j(k - d),   d in {3, 5, 10, 15, 20} min.
   - Guarantees:
       (a) Exact zero cross-year DC drift (any constant seasonal/geothermal offset cancels),
       (b) Identical physical sign in history (k <= t_0) and future rollout (k > t_0),
       (c) Smooth natural decay to 0 after historical pulse passes in Pure mode,
       (d) Physically positive coupling weights for warming neighbor components.
   - Target-to-target coupling uses the exact matching causal increment difference:
         (Delta_d z_q(k) - Delta_d z_p(k)) / 10.0.
2. Decoupled Expectation-Dynamics Architecture (Dual-Mode Consistent):
   - Separates the shared Physics Operator F_Theta (~2,400 params, strict Q_p(0) == 0)
     from a lightweight Causal Exogenous Forecaster E_psi (active ONLY in Pure
     Forecasting mode; bypassed in Conditional Scenario Simulation).
   - E_psi predicts expected future controllable trajectories (u_hat, s_hat, w_hat, c_hat)
     from strictly causal historical context [t_0 - 29 .. t_0] (including current regime
     run-length hazard and Train-only stationary climatological expectation), solving the
     start-stop transition overshoot and shutdown-restart blindness of v2.
   - Dual-mode consistency training (strictly on 2023 Train; Val early stopping strictly
     on Pure Forecasting; 2024 Test strictly blind) calibrates unbiased physical dynamics
     in F_Theta while optimizing E_psi for real-time Pure Forecasting.
3. Exact L1-Budget-Matched Formal Knowledge Graph Ablations:
   - Tight formal KG (`krtd_exp.kg.thermal_kg`, 16%-25% prior density per component).
   - M3_v3_MatchedUniform: exact same component-wise mean L1 weight as M4_v3.
   - M4_v3_KRTD_Net:       formal thermal-process KG prior (w_low=1.0, w_high=5.0).
   - M5_v3_DisjointKG:     0%-overlap mismatched prior with exact same K_p and L1 budget.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from krtd_exp.config import (
    COMPONENT_CONFIG,
    COMPONENT_ORDER,
    HORIZONS,
    MAX_HORIZON,
    TARGET_COLS,
)
from krtd_exp.dataset import SplitData, ThermalForecastDataset
from krtd_exp.kg.thermal_kg import build_kg_weight_matrices
from krtd_exp.models.krtd_net import (
    LOAD_MAX_LAG,
    TAU_INIT_MIN,
    TEMP_DIFF_SCALE,
    TRAIN_HORIZONS,
    ComponentHeatModule,
    KRTDFeatureSpec,
    _inv_softplus,
    _set_seed,
    build_krtd_feature_spec,
)

# Causal differencing windows for sign-consistent, zero-drift coupling C_p(k)
DELTA_WINDOWS: list[int] = [3, 5, 10, 15, 20]


@dataclass
class KRTDv3Config:
    name: str
    slug: str
    use_cooling_baseline: bool = True
    use_lagged_load: bool = True
    use_regime_cooling: bool = True
    use_regime_heat_gate: bool = True
    use_exog_forecaster: bool = True
    use_dual_mode_train: bool = True
    use_cross_coupling: bool = True
    kg_mode: str = "knowledge"  # "none" | "matched_uniform" | "knowledge" | "disjoint" | "random"
    w_low: float = 1.0
    w_high: float = 5.0
    lambda_kg: float = 0.025
    alpha_cond: float = 0.7
    alpha_exog: float = 0.25


V3_ABLATION_CONFIGS: list[KRTDv3Config] = [
    KRTDv3Config(
        name="M0_v3_BaseLumped",
        slug="M0_v3",
        use_cooling_baseline=False,
        use_lagged_load=False,
        use_regime_cooling=False,
        use_regime_heat_gate=False,
        use_exog_forecaster=False,
        use_dual_mode_train=False,
        use_cross_coupling=False,
        kg_mode="none",
        lambda_kg=0.0,
        alpha_cond=0.0,
        alpha_exog=0.0,
    ),
    KRTDv3Config(
        name="M1_v3_LaggedThermal",
        slug="M1_v3",
        use_cooling_baseline=True,
        use_lagged_load=True,
        use_regime_cooling=False,
        use_regime_heat_gate=False,
        use_exog_forecaster=False,
        use_dual_mode_train=False,
        use_cross_coupling=False,
        kg_mode="none",
        lambda_kg=0.0,
        alpha_cond=0.0,
        alpha_exog=0.0,
    ),
    KRTDv3Config(
        name="M2_v3_RegimeDynamics",
        slug="M2_v3",
        use_cooling_baseline=True,
        use_lagged_load=True,
        use_regime_cooling=True,
        use_regime_heat_gate=True,
        use_exog_forecaster=True,
        use_dual_mode_train=True,
        use_cross_coupling=False,
        kg_mode="none",
        lambda_kg=0.0,
    ),
    KRTDv3Config(
        name="M3_v3_MatchedUniform",
        slug="M3_v3",
        use_cooling_baseline=True,
        use_lagged_load=True,
        use_regime_cooling=True,
        use_regime_heat_gate=True,
        use_exog_forecaster=True,
        use_dual_mode_train=True,
        use_cross_coupling=True,
        kg_mode="matched_uniform",
        w_low=1.0,
        w_high=5.0,
        lambda_kg=0.025,
    ),
    KRTDv3Config(
        name="M4_v3_KRTD_Net",
        slug="M4_v3",
        use_cooling_baseline=True,
        use_lagged_load=True,
        use_regime_cooling=True,
        use_regime_heat_gate=True,
        use_exog_forecaster=True,
        use_dual_mode_train=True,
        use_cross_coupling=True,
        kg_mode="knowledge",
        w_low=1.0,
        w_high=5.0,
        lambda_kg=0.025,
    ),
    KRTDv3Config(
        name="M5_v3_DisjointKG",
        slug="M5_v3",
        use_cooling_baseline=True,
        use_lagged_load=True,
        use_regime_cooling=True,
        use_regime_heat_gate=True,
        use_exog_forecaster=True,
        use_dual_mode_train=True,
        use_cross_coupling=True,
        kg_mode="disjoint",
        w_low=1.0,
        w_high=5.0,
        lambda_kg=0.025,
    ),
]


def build_krtd_v3_feature_spec(dataset: ThermalForecastDataset) -> tuple[KRTDFeatureSpec, dict[str, np.ndarray]]:
    """Build v3 feature spec plus Train-only stationary climatological priors for E_psi."""
    spec = build_krtd_feature_spec(dataset)
    w_s, w_e = build_kg_weight_matrices(spec.exog_cross_cols, kg_mode="knowledge", w_low=1.0, w_high=5.0)
    spec.W_state_kg = w_s
    spec.W_exog_kg = w_e

    # Strictly Train-only stationary means for controllable exogenous variables
    train_raw = np.concatenate(dataset.train.seg_arrays_raw, axis=0)
    l_idx = np.asarray(spec.unique_load_indices, dtype=np.int64)
    loads_tr = np.maximum(train_raw[:, l_idx], 0.0) / spec.load_pos_scales[None, :]
    excav_tr = np.clip(train_raw[:, spec.excav_idx], 0.0, 1.0)

    clim = {
        "load_mean_train": np.mean(loads_tr, axis=0).astype(np.float32),      # (9,)
        "excav_mean_train": np.array([float(np.mean(excav_tr))], dtype=np.float32),  # (1,)
    }
    return spec, clim


class CausalExogenousForecaster(nn.Module):
    """Lightweight causal exogenous forecaster E_psi(H_{t_0}) for Pure Forecasting mode.

    Predicts smooth expected future trajectories over m = 1..29 min for:
      - load proxies u_hat(t_0 + m) >= 0 (9 channels)
      - operating regime probability s_hat(t_0 + m) in [0, 1] (1 channel)
      - cooling water inlet drift dw_hat(t_0 + m) (2 channels)
      - cooling flow & dT_cw drift dc_hat(t_0 + m) (3 channels)

    Uses a 3-basis smooth temporal expansion phi(m) so predictions remain smooth and
    parameter-efficient (~2.6k parameters). Strictly causal (inputs <= t_0) and
    completely bypassed in Conditional Scenario Simulation mode.
    """

    def __init__(
        self,
        n_loads: int,
        load_mean_train: np.ndarray,
        excav_mean_train: np.ndarray,
    ) -> None:
        super().__init__()
        self.n_loads = n_loads
        self.register_buffer("load_mean_train", torch.from_numpy(load_mean_train.astype(np.float32)))
        self.register_buffer("excav_mean_train", torch.from_numpy(excav_mean_train.astype(np.float32)))

        # 3 smooth causal horizon basis functions over m = 1..29 (normalized to [0, 1])
        m = torch.arange(1, MAX_HORIZON, dtype=torch.float32)  # (29,)
        b1 = 1.0 - torch.exp(-m / 5.0)
        b2 = 1.0 - torch.exp(-m / 15.0)
        b3 = m / float(MAX_HORIZON)
        basis = torch.stack([b1, b2, b3], dim=0)  # (3, 29)
        self.register_buffer("basis", basis)

        # Context dimension:
        # s_t(1) + s_means(3) + run_len(1) + temp_deltas(8) + c_t(4) + w_trends(2) + u_t(9) + u_trend(9) = 37
        ctx_dim = 1 + 3 + 1 + 8 + 4 + 2 + n_loads + n_loads
        hidden = 32
        self.encoder = nn.Sequential(
            nn.Linear(ctx_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        # Outputs per basis (3):
        # - u_mix_logit (n_loads): interpolation weight toward predicted target load
        # - u_target_raw (n_loads): non-negative target load intensity around stationary prior
        # - s_delta (1): regime probability shift
        # - w_delta (2): water inlet temperature drift (deg C)
        # - c_delta (3): cooling flow & dT_cw drift
        self.head_u_rate = nn.Linear(hidden, n_loads)       # decay rate eta_u >= 0
        self.head_u_target = nn.Linear(hidden, n_loads)     # target load offset around clim mean
        self.head_s = nn.Linear(hidden, 3)                  # 3 basis coeffs for s_hat
        self.head_w = nn.Linear(hidden, 2 * 3)              # 2 water channels x 3 basis
        self.head_c = nn.Linear(hidden, 3 * 3)              # 3 cooling channels x 3 basis

        # Mild zero/small init so epoch-1 behaves like smooth persistence decay
        nn.init.zeros_(self.head_u_rate.weight)
        nn.init.constant_(self.head_u_rate.bias, _inv_softplus(0.05))
        nn.init.zeros_(self.head_u_target.weight)
        nn.init.zeros_(self.head_u_target.bias)
        nn.init.zeros_(self.head_s.weight)
        nn.init.zeros_(self.head_s.bias)
        nn.init.zeros_(self.head_w.weight)
        nn.init.zeros_(self.head_w.bias)
        nn.init.zeros_(self.head_c.weight)
        nn.init.zeros_(self.head_c.bias)

        self.register_buffer("future_steps", torch.arange(1, MAX_HORIZON, dtype=torch.float32))

    @staticmethod
    def _current_run_length(s_hist: torch.Tensor) -> torch.Tensor:
        """Compute normalized consecutive duration (in [0, 1]) in the current binary state s(t)."""
        s_bin = (s_hist >= 0.5).to(torch.float32)  # (B, 30)
        cur = s_bin[:, -1:]                        # (B, 1)
        same = (s_bin == cur).to(torch.float32)    # (B, 30)
        # Reverse cumprod counts consecutive True from the right end
        rev_same = torch.flip(same, dims=[1])
        run_len = torch.cumprod(rev_same, dim=1).sum(dim=1, keepdim=True) / float(s_hist.shape[1])
        return run_len  # (B, 1)

    def forward(
        self,
        t_hist: torch.Tensor,
        w_hist: torch.Tensor,
        c_hist: torch.Tensor,
        s_hist: torch.Tensor,
        u_hist: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict future controllable trajectories over m = 0..29 (index 0 is exact anchor t_0).

        Returns:
          u_fut: (B, 29, 9)  for m = 1..29
          s_seq: (B, 30)     for m = 0..29 (s_seq[:, 0] == s(t_0))
          w_seq: (B, 30, 2)  for m = 0..29 (w_seq[:, 0] == w(t_0))
          c_seq: (B, 30, 4)  for m = 0..29 (c_seq[:, 0] == c(t_0), channel 3 is s_seq)
        """
        B = t_hist.shape[0]
        s_t = s_hist[:, -1:]                                       # (B, 1)
        s_m5 = s_hist[:, -5:].mean(dim=1, keepdim=True)
        s_m15 = s_hist[:, -15:].mean(dim=1, keepdim=True)
        s_m30 = s_hist.mean(dim=1, keepdim=True)
        run_len = self._current_run_length(s_hist)                 # (B, 1)

        dt5 = (t_hist[:, -1, :] - t_hist[:, -6, :]) / TEMP_DIFF_SCALE     # (B, 4)
        dt15 = (t_hist[:, -1, :] - t_hist[:, -16, :]) / TEMP_DIFF_SCALE   # (B, 4)
        c_t = c_hist[:, -1, :]                                     # (B, 4)
        dw15 = (w_hist[:, -1, :] - w_hist[:, -16, :]) / TEMP_DIFF_SCALE   # (B, 2)
        u_t = u_hist[:, -1, :]                                     # (B, 9)
        u_trend = u_t - u_hist[:, -10:, :].mean(dim=1)             # (B, 9)

        ctx = torch.cat([s_t, s_m5, s_m15, s_m30, run_len, dt5, dt15, c_t, dw15, u_t, u_trend], dim=1)
        h = self.encoder(ctx)  # (B, 32)

        # 1. Expected future load u_fut (B, 29, 9): decays smoothly from u(t_0) toward predicted stationary target
        eta_u = F.softplus(self.head_u_rate(h))                    # (B, 9) >= 0
        rho_u = torch.exp(-eta_u.unsqueeze(1) * self.future_steps.view(1, MAX_HORIZON - 1, 1))  # (B, 29, 9)
        u_clim = self.load_mean_train.unsqueeze(0)                 # (1, 9)
        u_target = F.softplus(self.head_u_target(h) + torch.log(torch.expm1(u_clim.clamp(min=1e-4))))
        u_fut = rho_u * u_t.unsqueeze(1) + (1.0 - rho_u) * u_target.unsqueeze(1)  # (B, 29, 9) >= 0

        # 2. Expected future regime probability s_seq (B, 30) in [0, 1]
        s_coeffs = self.head_s(h)                                  # (B, 3)
        s_shift = torch.matmul(s_coeffs, self.basis)               # (B, 29)
        # Anchor smoothly toward Train stationary mean with learned shift
        s_base_fut = s_t + (self.excav_mean_train - s_t) * self.basis[1:2, :]  # (B, 29)
        s_fut = torch.clamp(s_base_fut + 0.5 * torch.tanh(s_shift), 0.0, 1.0)
        s_seq = torch.cat([s_t, s_fut], dim=1)                     # (B, 30)

        # 3. Expected future water inlet temperature w_seq (B, 30, 2)
        w_coeffs = self.head_w(h).view(B, 2, 3)
        dw_fut = 5.0 * torch.tanh(torch.einsum("bdk,km->bmd", w_coeffs, self.basis) / 5.0)  # (B, 29, 2)
        w_t = w_hist[:, -1:, :]                                    # (B, 1, 2)
        w_seq = torch.cat([w_t, w_t + dw_fut], dim=1)              # (B, 30, 2)

        # 4. Expected future cooling vector c_seq (B, 30, 4)
        c_coeffs = self.head_c(h).view(B, 3, 3)
        dc_fut = 3.0 * torch.tanh(torch.einsum("bdk,km->bmd", c_coeffs, self.basis) / 3.0)  # (B, 29, 3)
        c3_t = c_hist[:, -1:, :3]
        c3_seq = torch.cat([c3_t, c3_t + dc_fut], dim=1)           # (B, 30, 3)
        c_seq = torch.cat([c3_seq, s_seq.unsqueeze(-1)], dim=-1)   # (B, 30, 4)

        return u_fut, s_seq, w_seq, c_seq


class KRTDNetV3(nn.Module):
    """KRTD-Net v3 with decoupled E_psi (Pure only) and shared F_Theta (Pure + Conditional)."""

    def __init__(
        self,
        cfg: KRTDv3Config,
        spec: KRTDFeatureSpec,
        clim: dict[str, np.ndarray],
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.spec = spec
        self.n_comp = len(COMPONENT_ORDER)
        self.n_exog = len(spec.exog_cross_cols)
        self.n_deltas = len(DELTA_WINDOWS)
        self.comp_load_local_idx = spec.comp_load_local_idx

        # --- Shared Physics Operator F_Theta ---
        # 1. Cooling-anchored equilibrium baseline b_p(t)
        if cfg.use_cooling_baseline:
            beta1_init = 0.7
            beta2_init = 0.2
            alpha_init = (
                spec.train_target_mean
                - beta1_init * spec.train_water_mean[0]
                - beta2_init * spec.train_water_mean[1]
            )
            self.b_alpha = nn.Parameter(torch.tensor(alpha_init, dtype=torch.float32))
            self.b_beta1_raw = nn.Parameter(
                torch.full((self.n_comp,), _inv_softplus(beta1_init), dtype=torch.float32)
            )
            self.b_beta2_raw = nn.Parameter(
                torch.full((self.n_comp,), _inv_softplus(beta2_init), dtype=torch.float32)
            )
        else:
            self.b_const = nn.Parameter(
                torch.tensor(spec.train_target_mean, dtype=torch.float32)
            )

        # 2. Effective positive dissipation rate k_p(c_t, s_t) > 0
        k_base_init = [_inv_softplus(1.0 / tau) for tau in TAU_INIT_MIN]
        self.k_base_raw = nn.Parameter(torch.tensor(k_base_init, dtype=torch.float32))
        if cfg.use_regime_cooling:
            self.k_nets = nn.ModuleList()
            for _ in range(self.n_comp):
                fc1 = nn.Linear(4, 16)
                fc2 = nn.Linear(16, 1)
                nn.init.zeros_(fc2.weight)
                nn.init.zeros_(fc2.bias)
                self.k_nets.append(nn.Sequential(fc1, nn.GELU(), fc2))

        # 3. Component-specific lagged heat generation Q_p(t) >= 0 (strictly Q_p(0) == 0)
        self.heat_modules = nn.ModuleList(
            [
                ComponentHeatModule(
                    n_loads=len(spec.comp_load_local_idx[p]),
                    use_lagged_load=cfg.use_lagged_load,
                    use_regime_heat_gate=cfg.use_regime_heat_gate,
                )
                for p in range(self.n_comp)
            ]
        )

        # 4. Sign-consistent, zero-drift causal increment sparse coupling C_p(k)
        if cfg.use_cross_coupling:
            self.a_state = nn.Parameter(torch.zeros(self.n_comp, self.n_comp))
            self.theta_state = nn.Parameter(
                torch.zeros(self.n_comp, self.n_comp, self.n_deltas)
            )
            off_diag = 1.0 - torch.eye(self.n_comp, dtype=torch.float32)
            self.register_buffer("state_mask", off_diag)

            self.a_exog = nn.Parameter(torch.zeros(self.n_comp, self.n_exog))
            self.theta_exog = nn.Parameter(
                torch.zeros(self.n_comp, self.n_exog, self.n_deltas)
            )

            w_s, w_e = build_kg_weight_matrices(
                exog_cross_cols=spec.exog_cross_cols,
                kg_mode=cfg.kg_mode,
                w_low=cfg.w_low,
                w_high=cfg.w_high,
                seed=seed,
            )
            self.register_buffer("W_state", torch.from_numpy(w_s))
            self.register_buffer("W_exog", torch.from_numpy(w_e))

        # --- Decoupled Causal Exogenous Forecaster E_psi (Pure Forecasting ONLY) ---
        if cfg.use_exog_forecaster:
            self.exog_forecaster = CausalExogenousForecaster(
                n_loads=len(spec.unique_load_cols),
                load_mean_train=clim["load_mean_train"],
                excav_mean_train=clim["excav_mean_train"],
            )
        else:
            self.exog_forecaster = None

    def count_params(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        exog_n = (
            sum(p.numel() for p in self.exog_forecaster.parameters() if p.requires_grad)
            if self.exog_forecaster is not None
            else 0
        )
        return {
            "physics_params": int(total - exog_n),
            "exog_forecaster_params": int(exog_n),
            "total_params": int(total),
        }

    def compute_baseline_seq(self, w_seq: torch.Tensor) -> torch.Tensor:
        """w_seq: (B, H, 2) -> b_seq: (B, H, 4)."""
        B, H, _ = w_seq.shape
        if self.cfg.use_cooling_baseline:
            beta1 = F.softplus(self.b_beta1_raw)
            beta2 = F.softplus(self.b_beta2_raw)
            return (
                self.b_alpha.view(1, 1, -1)
                + w_seq[:, :, 0:1] * beta1.view(1, 1, -1)
                + w_seq[:, :, 1:2] * beta2.view(1, 1, -1)
            )
        return self.b_const.view(1, 1, -1).expand(B, H, -1)

    def compute_cooling_rate_seq(self, c_seq: torch.Tensor) -> torch.Tensor:
        """c_seq: (B, H, 4) -> k_seq: (B, H, 4) > 0 with bounded physical modulation [0.5x, 2.0x]."""
        B, H, _ = c_seq.shape
        k_base = F.softplus(self.k_base_raw).view(1, 1, -1) + 1e-4
        if self.cfg.use_regime_cooling:
            c_flat = c_seq.reshape(B * H, 4)
            mod = torch.cat([net(c_flat) for net in self.k_nets], dim=1).view(B, H, self.n_comp)
            return k_base * torch.exp(0.7 * torch.tanh(mod))
        return k_base.expand(B, H, -1)

    def compute_kg_loss(self) -> torch.Tensor:
        if not self.cfg.use_cross_coupling:
            return torch.tensor(0.0, device=self.k_base_raw.device)
        s_term = (self.W_state * (self.a_state * self.state_mask).abs()).sum()
        e_term = (self.W_exog * self.a_exog.abs()).sum()
        return (s_term + e_term) / float(self.n_comp)

    def rollout_physics(
        self,
        t_hist: torch.Tensor,
        w_seq: torch.Tensor,
        c_seq: torch.Tensor,
        u_buf_all: torch.Tensor,
        x_buf: torch.Tensor,
    ) -> torch.Tensor:
        """Shared 30-step continuous-time ZOH physics rollout F_Theta.

        Inputs:
          t_hist:    (B, 30, 4)  strictly historical target temperatures [t_0-29..t_0]
          w_seq:     (B, 30, 2)  cooling water inlet trajectory [t_0..t_0+29]
          c_seq:     (B, 30, 4)  cooling & regime trajectory [t_0..t_0+29]
          u_buf_all: (B, 59, 9)  load trajectory [t_0-29..t_0+29]
          x_buf:     (B, 59, 41) auxiliary trajectory [t_0-29..t_0+29] (raw/10 for temps)
        Returns:
          z_roll:    (B, 30, 4)  predicted target temperatures [t_0+1..t_0+30]
        """
        H = MAX_HORIZON
        b_seq = self.compute_baseline_seq(w_seq)        # (B, 30, 4)
        k_seq = self.compute_cooling_rate_seq(c_seq)    # (B, 30, 4)
        decay_seq = torch.exp(-k_seq)
        one_minus_decay_seq = 1.0 - decay_seq

        # 1. Component-specific lagged heat generation Q_p(k)
        s_seq = c_seq[:, :, 3]  # (B, 30)
        q_list = []
        for p in range(self.n_comp):
            hm = self.heat_modules[p]
            u_buf_p = u_buf_all[:, :, self.comp_load_local_idx[p]]  # (B, 59, D_p)
            if hm.use_lagged_load:
                weights = F.softmax(hm.lag_logits, dim=-1)
                kernel = torch.flip(weights, dims=[-1]).unsqueeze(1)
                u_in = u_buf_p[:, 29 - LOAD_MAX_LAG :, :].transpose(1, 2)
                u_eff = F.conv1d(u_in, kernel, groups=hm.n_loads).transpose(1, 2)
            else:
                u_eff = u_buf_p[:, 29:, :]
            h = hm.linear_direct(u_eff) + hm.mlp_fc2(F.silu(hm.mlp_fc1(u_eff)))
            q_raw = torch.clamp(F.softplus(h.squeeze(-1)) - math.log(2.0), min=0.0)
            if hm.use_regime_heat_gate:
                gate = 2.0 * torch.sigmoid(hm.gate_w * s_seq + hm.gate_b)
                q_raw = q_raw * gate
            q_list.append(q_raw)
        q_seq = torch.stack(q_list, dim=-1)  # (B, 30, 4)

        # 2. Sign-consistent causal increment coupling C_p(k)
        if self.cfg.use_cross_coupling:
            # Delta_d x_j(k) = x_j(k) - x_j(k - d) for k in [29..58]
            # Exact zero DC offset AND identical sign for history (k<=29) and future (k>29)!
            x_cur = x_buf[:, 29:59, :]  # (B, 30, 41)
            delta_slices = [x_cur - x_buf[:, 29 - d : 59 - d, :] for d in DELTA_WINDOWS]
            x_deltas = torch.stack(delta_slices, dim=-1)  # (B, 30, 41, 5)

            pi_exog = F.softmax(self.theta_exog, dim=-1)
            w_exog_eff = self.a_exog.unsqueeze(-1) * pi_exog
            c_exog_seq = torch.einsum("btjl,pjl->btp", x_deltas, w_exog_eff)  # (B, 30, 4)

            a_state_eff = self.a_state * self.state_mask
            pi_state = F.softmax(self.theta_state, dim=-1)
            w_state_eff = a_state_eff.unsqueeze(-1) * pi_state
            z_hist: list[torch.Tensor] = [t_hist[:, i, :] for i in range(t_hist.shape[1])]
        else:
            c_exog_seq = None
            w_state_eff = None
            z_hist = []

        # 3. 30-step autoregressive ZOH exponential integration
        z = t_hist[:, -1, :]
        preds: list[torch.Tensor] = []
        for m in range(H):
            q_m = q_seq[:, m, :]
            if self.cfg.use_cross_coupling:
                k_idx = 29 + m
                # Causal state increments: Delta_d z_q(k) = z_q(k) - z_q(k - d)
                z_cur = z_hist[k_idx]  # (B, 4)
                dz_all = torch.stack(
                    [z_cur - z_hist[k_idx - d] for d in DELTA_WINDOWS], dim=-1
                )  # (B, 4, 5)
                # Pairwise increment difference (Delta_d z_q - Delta_d z_p) / 10.0
                diff_pq = (dz_all.unsqueeze(1) - dz_all.unsqueeze(2)) / TEMP_DIFF_SCALE  # (B, 4_p, 4_q, 5)
                c_state_m = (diff_pq * w_state_eff.unsqueeze(0)).sum(dim=(2, 3))
                c_m = c_exog_seq[:, m, :] + c_state_m
            else:
                c_m = 0.0

            k_m = k_seq[:, m, :]
            z_eq = b_seq[:, m, :] + (q_m + c_m) / k_m
            z = decay_seq[:, m, :] * z + one_minus_decay_seq[:, m, :] * z_eq
            preds.append(z)
            if self.cfg.use_cross_coupling:
                z_hist.append(z)

        return torch.stack(preds, dim=1)

    def forward_pure(
        self,
        t_hist: torch.Tensor,
        w_hist: torch.Tensor,
        c_hist: torch.Tensor,
        s_hist: torch.Tensor,
        u_hist: torch.Tensor,
        x_hist: torch.Tensor,
        return_exog_preds: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Strict Pure Forecasting forward pass (ZERO future information)."""
        H = MAX_HORIZON
        if self.exog_forecaster is not None:
            u_fut, s_seq, w_seq, c_seq = self.exog_forecaster(t_hist, w_hist, c_hist, s_hist, u_hist)
            u_buf_all = torch.cat([u_hist, u_fut], dim=1)  # (B, 59, 9)
        else:
            u_fut = u_hist[:, -1:, :].expand(-1, H - 1, -1)
            u_buf_all = torch.cat([u_hist, u_fut], dim=1)
            w_seq = w_hist[:, -1:, :].expand(-1, H, -1)
            c_seq = c_hist[:, -1:, :].expand(-1, H, -1)
            s_seq = c_seq[:, :, 3]

        # Auxiliary channels held at x(t_0) -> Delta_d x_j smoothly decays to 0 as m -> d
        x_fut = x_hist[:, -1:, :].expand(-1, H - 1, -1)
        x_buf = torch.cat([x_hist, x_fut], dim=1)  # (B, 59, 41)

        z_roll = self.rollout_physics(t_hist, w_seq, c_seq, u_buf_all, x_buf)
        if return_exog_preds:
            return z_roll, (u_fut, s_seq, w_seq, c_seq)
        return z_roll

    def forward_conditional(
        self,
        t_hist: torch.Tensor,
        w_fut: torch.Tensor,
        c_fut: torch.Tensor,
        u_buf_real: torch.Tensor,
        x_hist: torch.Tensor,
        x_buf_real: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Conditional Scenario Simulation forward pass (bypasses E_psi, shares F_Theta).

        By default (`x_buf_real=None`), uses ONLY controllable future operational & cooling
        inputs (u, s, w, c) while keeping all 41 auxiliary sensors strictly causal/frozen
        at t_0 (zero future neighbor-temperature leakage!). If `x_buf_real` is supplied,
        evaluates the full-exogenous diagnostic mode with sign-consistent Delta_d x_j(k).
        """
        if x_buf_real is None:
            x_fut = x_hist[:, -1:, :].expand(-1, MAX_HORIZON - 1, -1)
            x_buf = torch.cat([x_hist, x_fut], dim=1)
        else:
            x_buf = x_buf_real
        return self.rollout_physics(t_hist, w_fut, c_fut, u_buf_real, x_buf)

    @torch.no_grad()
    def export_physics_summary(self) -> dict[str, Any]:
        k_base = (F.softplus(self.k_base_raw) + 1e-4).detach().cpu().numpy()
        tau_base = 1.0 / k_base
        comp_info: dict[str, Any] = {}

        for p, ck in enumerate(COMPONENT_ORDER):
            info: dict[str, Any] = {
                "label_cn": COMPONENT_CONFIG[ck]["label_cn"],
                "tau_base_min": round(float(tau_base[p]), 2),
            }
            if self.cfg.use_cooling_baseline:
                info["b_alpha"] = round(float(self.b_alpha[p].item()), 3)
                info["b_beta_in"] = round(float(F.softplus(self.b_beta1_raw[p]).item()), 4)
                info["b_beta_ext"] = round(float(F.softplus(self.b_beta2_raw[p]).item()), 4)
            if self.cfg.use_lagged_load:
                w_lag = F.softmax(self.heat_modules[p].lag_logits, dim=-1).detach().cpu().numpy()
                load_names = COMPONENT_CONFIG[ck]["local_load_cols"]
                info["load_lags"] = {
                    lname: int(np.argmax(w_lag[di])) for di, lname in enumerate(load_names)
                }
            if self.cfg.use_cross_coupling:
                a_s = (self.a_state[p] * self.state_mask[p]).detach().cpu().numpy()
                pi_s = F.softmax(self.theta_state[p], dim=-1).detach().cpu().numpy()
                w_s = self.W_state[p].detach().cpu().numpy()

                a_e = self.a_exog[p].detach().cpu().numpy()
                pi_e = F.softmax(self.theta_exog[p], dim=-1).detach().cpu().numpy()
                w_e = self.W_exog[p].detach().cpu().numpy()

                edges = []
                for q in range(self.n_comp):
                    if q != p:
                        edges.append(
                            {
                                "source": TARGET_COLS[q],
                                "weight": float(a_s[q]),
                                "abs_weight": float(abs(a_s[q])),
                                "peak_window_min": int(DELTA_WINDOWS[int(np.argmax(pi_s[q]))]),
                                "prior_w": round(float(w_s[q]), 3),
                            }
                        )
                for j, j_col in enumerate(self.spec.exog_cross_cols):
                    edges.append(
                        {
                            "source": j_col,
                            "weight": float(a_e[j]),
                            "abs_weight": float(abs(a_e[j])),
                            "peak_window_min": int(DELTA_WINDOWS[int(np.argmax(pi_e[j]))]),
                            "prior_w": round(float(w_e[j]), 3),
                        }
                    )
                edges.sort(key=lambda e: e["abs_weight"], reverse=True)
                info["n_active_edges_gt_1e2"] = sum(1 for e in edges if e["abs_weight"] > 1e-2)
                info["top_edges"] = [
                    {
                        "source": e["source"],
                        "weight": round(e["weight"], 4),
                        "peak_window_min": e["peak_window_min"],
                        "prior_w": e["prior_w"],
                    }
                    for e in edges[:6]
                ]
            comp_info[ck] = info

        return {"components": comp_info}


class GPUKRTDv3Split:
    """GPU-resident vectorized split container for KRTD-Net v3 (~15 MB VRAM)."""

    def __init__(
        self,
        split: SplitData,
        spec: KRTDFeatureSpec,
        history_len: int,
        device: torch.device,
    ) -> None:
        self.device = device
        self.history_len = history_len
        self.n_samples = split.n_samples

        t_idx = np.asarray(spec.target_indices, dtype=np.int64)
        l_idx = np.asarray(spec.unique_load_indices, dtype=np.int64)
        e_idx = np.asarray(spec.exog_cross_indices, dtype=np.int64)
        temp_mask = spec.exog_cross_is_temp

        targets_list, water_list, cool_list, excav_list, loads_list, exog_list = [], [], [], [], [], []
        offsets = []
        cur = 0
        for raw_arr, scaled_arr in zip(split.seg_arrays_raw, split.seg_arrays_scaled):
            offsets.append(cur)
            cur += raw_arr.shape[0]

            targets_list.append(raw_arr[:, t_idx].astype(np.float32, copy=True))
            water_list.append(
                raw_arr[:, [spec.water_in_idx, spec.water_ext_idx]].astype(np.float32, copy=True)
            )
            dt_cw = (raw_arr[:, spec.water_out_idx] - raw_arr[:, spec.water_in_idx]) / TEMP_DIFF_SCALE
            excav = np.clip(raw_arr[:, spec.excav_idx], 0.0, 1.0).astype(np.float32)
            excav_list.append(excav)
            cool_list.append(
                np.stack(
                    [
                        scaled_arr[:, spec.inner_flow_idx],
                        scaled_arr[:, spec.outer_flow_idx],
                        dt_cw,
                        excav,
                    ],
                    axis=1,
                ).astype(np.float32)
            )
            loads_list.append(
                (np.maximum(raw_arr[:, l_idx], 0.0) / spec.load_pos_scales[None, :]).astype(np.float32)
            )
            exog = scaled_arr[:, e_idx].astype(np.float32, copy=True)
            exog[:, temp_mask] = raw_arr[:, e_idx[temp_mask]] / TEMP_DIFF_SCALE
            exog_list.append(exog.astype(np.float32))

        offsets_arr = np.asarray(offsets, dtype=np.int64)
        global_t = offsets_arr[split.sample_seg_idx] + split.sample_t.astype(np.int64)

        self.targets = torch.from_numpy(np.concatenate(targets_list, axis=0)).to(device)
        self.water = torch.from_numpy(np.concatenate(water_list, axis=0)).to(device)
        self.cool = torch.from_numpy(np.concatenate(cool_list, axis=0)).to(device)
        self.excav = torch.from_numpy(np.concatenate(excav_list, axis=0)).to(device)
        self.loads = torch.from_numpy(np.concatenate(loads_list, axis=0)).to(device)
        self.exog = torch.from_numpy(np.concatenate(exog_list, axis=0)).to(device)

        self.global_t = torch.from_numpy(global_t).to(device)
        self.y_delta_eval = torch.from_numpy(split.y_delta.astype(np.float32)).to(device)

        self.hist_offsets = torch.arange(-(history_len - 1), 1, dtype=torch.long, device=device)  # [-29..0]
        self.train_h_offsets = torch.tensor(TRAIN_HORIZONS, dtype=torch.long, device=device)
        self.fut_offsets = torch.arange(0, MAX_HORIZON, dtype=torch.long, device=device)  # [0..29]
        self.buf_offsets = torch.arange(-(history_len - 1), MAX_HORIZON, dtype=torch.long, device=device)  # [-29..29]

    def get_pure_batch(self, idx: torch.Tensor, is_train: bool) -> tuple[torch.Tensor, ...]:
        gt = self.global_t[idx]
        win_idx = gt.unsqueeze(1) + self.hist_offsets  # (B, 30)

        t_hist = self.targets[win_idx]
        w_hist = self.water[win_idx]
        c_hist = self.cool[win_idx]
        s_hist = self.excav[win_idx]
        u_hist = self.loads[win_idx]
        x_hist = self.exog[win_idx]

        if is_train:
            fut_t_idx = gt.unsqueeze(1) + self.train_h_offsets
            y_fut = self.targets[fut_t_idx]
            y_delta = (y_fut - t_hist[:, -1:, :]).transpose(1, 2)  # (B, 4, 6)
        else:
            y_delta = self.y_delta_eval[idx]  # (B, 4, 3)

        return t_hist, w_hist, c_hist, s_hist, u_hist, x_hist, y_delta

    def get_dual_train_batch(self, idx: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return both history and 2023-Train realized controllable future trajectories."""
        gt = self.global_t[idx]
        win_idx = gt.unsqueeze(1) + self.hist_offsets   # [-29..0]
        fut_idx = gt.unsqueeze(1) + self.fut_offsets    # [0..29]
        buf_idx = gt.unsqueeze(1) + self.buf_offsets    # [-29..29]
        sup_idx = gt.unsqueeze(1) + self.train_h_offsets

        t_hist = self.targets[win_idx]
        w_hist = self.water[win_idx]
        c_hist = self.cool[win_idx]
        s_hist = self.excav[win_idx]
        u_hist = self.loads[win_idx]
        x_hist = self.exog[win_idx]

        w_fut = self.water[fut_idx]         # (B, 30, 2)
        c_fut = self.cool[fut_idx]          # (B, 30, 4)
        u_buf = self.loads[buf_idx]         # (B, 59, 9)
        x_buf = self.exog[buf_idx]          # (B, 59, 41)

        y_fut = self.targets[sup_idx]
        y_delta = (y_fut - t_hist[:, -1:, :]).transpose(1, 2)  # (B, 4, 6)
        return t_hist, w_hist, c_hist, s_hist, u_hist, x_hist, w_fut, c_fut, u_buf, x_buf, y_delta

    def get_conditional_batch(self, idx: torch.Tensor) -> tuple[torch.Tensor, ...]:
        gt = self.global_t[idx]
        win_idx = gt.unsqueeze(1) + self.hist_offsets
        fut_idx = gt.unsqueeze(1) + self.fut_offsets
        buf_idx = gt.unsqueeze(1) + self.buf_offsets

        t_hist = self.targets[win_idx]
        w_fut = self.water[fut_idx]
        c_fut = self.cool[fut_idx]
        u_buf = self.loads[buf_idx]
        x_hist = self.exog[win_idx]
        x_buf = self.exog[buf_idx]
        return t_hist, w_fut, c_fut, u_buf, x_hist, x_buf


@torch.no_grad()
def evaluate_v3_pure_gpu(
    model: KRTDNetV3,
    gpu_split: GPUKRTDv3Split,
    delta_std_eval_t: torch.Tensor,
    eval_h_indices: list[int],
    batch_size: int = 2048,
) -> tuple[np.ndarray, float]:
    model.eval()
    criterion = nn.SmoothL1Loss(beta=0.5, reduction="sum")
    preds = []
    total_loss = 0.0
    total_elems = 0
    n = gpu_split.n_samples
    for start in range(0, n, batch_size):
        idx = torch.arange(start, min(start + batch_size, n), device=gpu_split.device)
        t_hist, w_hist, c_hist, s_hist, u_hist, x_hist, y_delta_eval = gpu_split.get_pure_batch(
            idx, is_train=False
        )
        z_roll = model.forward_pure(t_hist, w_hist, c_hist, s_hist, u_hist, x_hist)
        z_eval = z_roll[:, eval_h_indices, :].transpose(1, 2)
        pred_delta = z_eval - t_hist[:, -1, :].unsqueeze(-1)
        total_loss += float(
            criterion(pred_delta / delta_std_eval_t, y_delta_eval / delta_std_eval_t).item()
        )
        total_elems += y_delta_eval.numel()
        preds.append(z_eval.cpu().numpy())
    return np.concatenate(preds, axis=0).astype(np.float32), total_loss / max(total_elems, 1)


@torch.no_grad()
def evaluate_v3_conditional_gpu(
    model: KRTDNetV3,
    gpu_test: GPUKRTDv3Split,
    use_full_exog: bool = False,
    batch_size: int = 2048,
) -> np.ndarray:
    """Evaluate Conditional Scenario Simulation (controllable-only by default, or full-exog)."""
    model.eval()
    eval_h_indices = [h - 1 for h in HORIZONS]
    preds = []
    n = gpu_test.n_samples
    for start in range(0, n, batch_size):
        idx = torch.arange(start, min(start + batch_size, n), device=gpu_test.device)
        t_hist, w_fut, c_fut, u_buf, x_hist, x_buf = gpu_test.get_conditional_batch(idx)
        z_roll = model.forward_conditional(
            t_hist,
            w_fut,
            c_fut,
            u_buf,
            x_hist,
            x_buf_real=x_buf if use_full_exog else None,
        )
        z_eval = z_roll[:, eval_h_indices, :].transpose(1, 2)
        preds.append(z_eval.cpu().numpy())
    return np.concatenate(preds, axis=0).astype(np.float32)


def train_krtd_v3_single_seed_gpu(
    cfg: KRTDv3Config,
    spec: KRTDFeatureSpec,
    clim: dict[str, np.ndarray],
    tr_gpu: GPUKRTDv3Split,
    va_gpu: GPUKRTDv3Split,
    te_gpu: GPUKRTDv3Split,
    seed: int = 42,
    batch_size: int = 512,
    max_epochs: int = 35,
    patience: int = 8,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], dict[str, torch.Tensor]]:
    """Train one KRTD-Net v3 variant for one seed (early stopping strictly on 2023 Val Pure).

    Returns:
      y_pred_pure:      (N_test, 4, 3) strict Pure Forecasting predictions on 2024 Test
      y_pred_cond_ctrl: (N_test, 4, 3) Controllable-Only Conditional Simulation on 2024 Test
      y_pred_cond_full: (N_test, 4, 3) Full-Exogenous Oracle Diagnostic on 2024 Test
      meta:             run statistics & learned physics summary
      best_state:       best Val checkpoint state_dict
    """
    _set_seed(seed)
    t0 = time.time()
    device = tr_gpu.device

    model = KRTDNetV3(cfg=cfg, spec=spec, clim=clim, seed=seed).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs, eta_min=1e-4
    )
    criterion = nn.SmoothL1Loss(beta=0.5)

    train_h_indices = [h - 1 for h in TRAIN_HORIZONS]
    eval_h_indices = [h - 1 for h in HORIZONS]
    delta_std_tr_t = torch.from_numpy(spec.delta_std_train).to(device).unsqueeze(0)
    delta_std_ev_t = torch.from_numpy(spec.delta_std_eval).to(device).unsqueeze(0)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    n_tr = tr_gpu.n_samples

    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=gen, device=device)
        tr_pure_sum = 0.0
        tr_cond_sum = 0.0
        tr_reg_sum = 0.0

        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            (
                t_hist,
                w_hist,
                c_hist,
                s_hist,
                u_hist,
                x_hist,
                w_fut,
                c_fut,
                u_buf,
                x_buf,
                y_delta_tr,
            ) = tr_gpu.get_dual_train_batch(idx)

            optimizer.zero_grad(set_to_none=True)

            # 1. Pure Forecasting rollout (zero future leakage)
            z_pure, exog_preds = model.forward_pure(
                t_hist, w_hist, c_hist, s_hist, u_hist, x_hist, return_exog_preds=True
            )
            z_sup_pure = z_pure[:, train_h_indices, :].transpose(1, 2)
            pred_delta_pure = z_sup_pure - t_hist[:, -1, :].unsqueeze(-1)
            loss_pure = criterion(pred_delta_pure / delta_std_tr_t, y_delta_tr / delta_std_tr_t)

            # 2. Dual-mode physics calibration on 2023-Train controllable future inputs
            if cfg.use_dual_mode_train and cfg.alpha_cond > 0.0:
                z_cond = model.forward_conditional(
                    t_hist, w_fut, c_fut, u_buf, x_hist, x_buf_real=None
                )
                z_sup_cond = z_cond[:, train_h_indices, :].transpose(1, 2)
                pred_delta_cond = z_sup_cond - t_hist[:, -1, :].unsqueeze(-1)
                loss_cond = criterion(pred_delta_cond / delta_std_tr_t, y_delta_tr / delta_std_tr_t)
            else:
                loss_cond = torch.tensor(0.0, device=device)

            # 3. Auxiliary causal exogenous supervision on 2023-Train (keeps E_psi physically calibrated)
            if cfg.use_exog_forecaster and cfg.alpha_exog > 0.0:
                u_fut_hat, s_seq_hat, w_seq_hat, c_seq_hat = exog_preds
                loss_u = F.smooth_l1_loss(u_fut_hat, u_buf[:, 30:, :], beta=0.2)
                loss_s = F.mse_loss(s_seq_hat[:, 1:], c_fut[:, 1:, 3])
                loss_w = F.smooth_l1_loss(
                    (w_seq_hat[:, 1:, :] - w_hist[:, -1:, :]) / TEMP_DIFF_SCALE,
                    (w_fut[:, 1:, :] - w_hist[:, -1:, :]) / TEMP_DIFF_SCALE,
                    beta=0.2,
                )
                loss_c = F.smooth_l1_loss(c_seq_hat[:, 1:, :3], c_fut[:, 1:, :3], beta=0.5)
                loss_exog = loss_u + 0.5 * loss_s + 0.25 * loss_w + 0.25 * loss_c
            else:
                loss_exog = torch.tensor(0.0, device=device)

            reg_term = cfg.lambda_kg * model.compute_kg_loss()
            loss = loss_pure + cfg.alpha_cond * loss_cond + cfg.alpha_exog * loss_exog + reg_term
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            bs = idx.numel()
            tr_pure_sum += float(loss_pure.item()) * bs
            tr_cond_sum += float(loss_cond.item()) * bs
            tr_reg_sum += float(reg_term.item()) * bs

        scheduler.step()
        tr_pure = tr_pure_sum / max(n_tr, 1)
        tr_cond = tr_cond_sum / max(n_tr, 1)
        tr_reg = tr_reg_sum / max(n_tr, 1)
        _, va_loss = evaluate_v3_pure_gpu(model, va_gpu, delta_std_ev_t, eval_h_indices)

        if va_loss < best_val_loss - 1e-5:
            best_val_loss = va_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch == 1 or epoch % 5 == 0 or no_improve == 0 or no_improve >= patience:
            print(
                f"  [{cfg.name} seed={seed}] ep {epoch:02d}/{max_epochs} | "
                f"tr_pure={tr_pure:.4f} | tr_cond={tr_cond:.4f} | reg={tr_reg:.5f} | "
                f"va_pure={va_loss:.4f} | best={best_val_loss:.4f} (ep {best_epoch})"
            )
        if no_improve >= patience:
            print(f"  [{cfg.name} seed={seed}] Early stopping at epoch {epoch} (best ep {best_epoch}).")
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    y_pred_pure, _ = evaluate_v3_pure_gpu(model, te_gpu, delta_std_ev_t, eval_h_indices)
    y_pred_cond_ctrl = evaluate_v3_conditional_gpu(model, te_gpu, use_full_exog=False)
    y_pred_cond_full = evaluate_v3_conditional_gpu(model, te_gpu, use_full_exog=True)
    final_reg = float((cfg.lambda_kg * model.compute_kg_loss()).item())

    pcounts = model.count_params()
    meta = {
        "name": cfg.name,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 5),
        "final_reg_loss": round(final_reg, 5),
        "n_params": pcounts["total_params"],
        "physics_params": pcounts["physics_params"],
        "exog_forecaster_params": pcounts["exog_forecaster_params"],
        "elapsed_sec": round(time.time() - t0, 2),
        "device": str(device),
        "physics": model.export_physics_summary(),
    }
    return y_pred_pure, y_pred_cond_ctrl, y_pred_cond_full, meta, best_state
