"""KRTD-Net v2 + v1 Oracle Exogenous Diagnostic Evaluator.

Upgrades over KRTD-Net v1 (`krtd_net.py`, kept untouched):
1. Zero-drift cross-system coupling C_p(k):
   - Exogenous cross-system temperatures use anchor-relative local change
     (T_j(s) - T_j(t)) / 10.0 (exact 0 cross-year DC offset; 0 for s > t).
   - Dynamic target-to-target edges use anchor-centered relative rise difference
     ((z_q(k-tau) - T_q(t)) - (z_p(k) - T_p(t))) / 10.0 (exact 0 DC offset).
   - Removes `热水箱温度`, `冷水箱温度`, `冷水泵进水温度` from strong prior (w_low).
   - Tightened knowledge-weighted L1: w_low=1.0, w_high=5.0, lambda_kg=0.03.
2. Zero-leakage exogenous persistence decay rho(m) in (0, 1]:
   - Strictly conditioned on historical window [t-29, t] (excavating state,
     30-min excavating ratio, recent state trend, anchor load intensity).
   - Smoothly decays future frozen load u(t) toward historical mean load over
     m = 1..29 min to prevent 30-min constant-load overshoot during start-stop
     transitions while preserving strict Q_p(0) == 0 at shutdown.
3. Oracle Exogenous evaluator for v1 KRTDNet:
   - Feeds true future exogenous trajectories [t+1..t+29] while keeping target
     states z_p(t+1..t+30) 100% autoregressive from T_p(t), isolating pure
     thermal dynamics accuracy from unpredictable future start-stop switches.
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
from torch.utils.data import DataLoader, Dataset

from krtd_exp.config import (
    CLEAN_CROSS_COLS,
    COMPONENT_CONFIG,
    COMPONENT_ORDER,
    CROSS_CANDIDATE_GROUPS,
    HORIZONS,
    MAX_HORIZON,
    TARGET_COLS,
)
from krtd_exp.dataset import SplitData, ThermalForecastDataset
from krtd_exp.models.krtd_net import (
    CROSS_LAGS,
    LOAD_KERNEL_LEN,
    LOAD_MAX_LAG,
    TAU_INIT_MIN,
    TEMP_DIFF_SCALE,
    TRAIN_HORIZONS,
    ComponentHeatModule,
    KRTDConfig,
    KRTDFeatureSpec,
    KRTDNet,
    _inv_softplus,
    _set_seed,
    build_krtd_feature_spec,
)

# ---------------------------------------------------------------------------
# Part 1: Oracle Exogenous Dataset & Forward for v1 KRTDNet
# ---------------------------------------------------------------------------


class OracleExogenousDataset(Dataset):
    """Provides true future exogenous trajectories [t-29..t+29] for Oracle diagnosis.

    Target temperatures z_p(t+1..t+30) are NEVER fed as inputs; only t_hist [t-29..t]
    is given so state integration remains 100% autoregressive from T_p(t).
    """

    def __init__(self, split: SplitData, spec: KRTDFeatureSpec, history_len: int) -> None:
        self.split = split
        self.spec = spec
        self.history_len = history_len

        t_idx = np.asarray(spec.target_indices, dtype=np.int64)
        l_idx = np.asarray(spec.unique_load_indices, dtype=np.int64)
        e_idx = np.asarray(spec.exog_cross_indices, dtype=np.int64)

        self.seg_targets: list[np.ndarray] = []
        self.seg_water: list[np.ndarray] = []
        self.seg_cool: list[np.ndarray] = []
        self.seg_loads: list[np.ndarray] = []
        self.seg_exog: list[np.ndarray] = []

        for raw_arr, scaled_arr in zip(split.seg_arrays_raw, split.seg_arrays_scaled):
            self.seg_targets.append(raw_arr[:, t_idx].astype(np.float32, copy=True))
            self.seg_water.append(
                raw_arr[:, [spec.water_in_idx, spec.water_ext_idx]].astype(np.float32, copy=True)
            )
            dt_cw = (raw_arr[:, spec.water_out_idx] - raw_arr[:, spec.water_in_idx]) / TEMP_DIFF_SCALE
            excav = np.clip(raw_arr[:, spec.excav_idx], 0.0, 1.0)
            cool = np.stack(
                [
                    scaled_arr[:, spec.inner_flow_idx],
                    scaled_arr[:, spec.outer_flow_idx],
                    dt_cw,
                    excav,
                ],
                axis=1,
            ).astype(np.float32)
            self.seg_cool.append(cool)

            loads = np.maximum(raw_arr[:, l_idx], 0.0) / spec.load_pos_scales[None, :]
            self.seg_loads.append(loads.astype(np.float32))

            exog = scaled_arr[:, e_idx].astype(np.float32, copy=True)
            t_in_col = raw_arr[:, spec.water_in_idx : spec.water_in_idx + 1]
            temp_mask = spec.exog_cross_is_temp
            exog[:, temp_mask] = (raw_arr[:, e_idx[temp_mask]] - t_in_col) / TEMP_DIFF_SCALE
            self.seg_exog.append(exog.astype(np.float32))

    def __len__(self) -> int:
        return self.split.n_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        s_i = int(self.split.sample_seg_idx[idx])
        t = int(self.split.sample_t[idx])
        t0 = t - self.history_len + 1
        t_end = t + MAX_HORIZON  # t + 30 (exclusive -> covers t..t+29, length 30)

        t_hist = self.seg_targets[s_i][t0 : t + 1]        # (30, 4) strictly history!
        w_fut = self.seg_water[s_i][t:t_end]              # (30, 2) real [t..t+29]
        c_fut = self.seg_cool[s_i][t:t_end]               # (30, 4) real [t..t+29]
        u_buf = self.seg_loads[s_i][t0:t_end]             # (59, 9) real [t-29..t+29]
        x_buf = self.seg_exog[s_i][t0:t_end]              # (59, 41) real [t-29..t+29]
        return (
            torch.from_numpy(t_hist),
            torch.from_numpy(w_fut),
            torch.from_numpy(c_fut),
            torch.from_numpy(u_buf),
            torch.from_numpy(x_buf),
        )


@torch.no_grad()
def forward_v1_oracle(
    model: KRTDNet,
    t_hist: torch.Tensor,
    w_fut: torch.Tensor,
    c_fut: torch.Tensor,
    u_buf_all: torch.Tensor,
    x_buf: torch.Tensor,
) -> torch.Tensor:
    """Run trained v1 KRTDNet in Oracle Exogenous mode (time-varying real exogenous inputs)."""
    B = t_hist.shape[0]
    H = MAX_HORIZON

    # 1. Time-varying b_p(k) and k_p(c_k, s_k) over k = t..t+29: (B, 30, 4)
    w_flat = w_fut.reshape(B * H, 2)
    c_flat = c_fut.reshape(B * H, 4)
    b_seq = model.compute_baseline(w_flat).view(B, H, 4)
    k_seq = model.compute_cooling_rate(c_flat).view(B, H, 4)
    decay_seq = torch.exp(-k_seq)
    one_minus_decay_seq = 1.0 - decay_seq

    # 2. Q_p(k) with real u_buf_all (B, 59, 9) and time-varying s_k (B, 30)
    s_fut = c_fut[:, :, 3]  # (B, 30)
    q_list = []
    for p in range(model.n_comp):
        hm = model.heat_modules[p]
        u_buf_p = u_buf_all[:, :, model.comp_load_local_idx[p]]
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
            gate = 2.0 * torch.sigmoid(hm.gate_w * s_fut + hm.gate_b)  # (B, 30)
            q_raw = q_raw * gate
        q_list.append(q_raw)
    q_seq = torch.stack(q_list, dim=-1)  # (B, 30, 4)

    # 3. C_exog(k) with real x_buf (B, 59, 41)
    if model.cfg.use_cross_coupling:
        lagged_slices = [x_buf[:, 29 - lag : 59 - lag, :] for lag in CROSS_LAGS]
        x_lagged = torch.stack(lagged_slices, dim=-1)
        pi_exog = F.softmax(model.theta_exog, dim=-1)
        w_exog_eff = model.a_exog.unsqueeze(-1) * pi_exog
        c_exog_seq = torch.einsum("btjl,pjl->btp", x_lagged, w_exog_eff)

        a_state_eff = model.a_state * model.state_mask
        pi_state = F.softmax(model.theta_state, dim=-1)
        w_state_eff = a_state_eff.unsqueeze(-1) * pi_state
        state_hist: list[torch.Tensor] = [t_hist[:, i, :] for i in range(t_hist.shape[1])]
    else:
        c_exog_seq = None
        w_state_eff = None
        state_hist = []

    # 4. 30-step autoregressive ZOH integration
    z = t_hist[:, -1, :]
    preds: list[torch.Tensor] = []
    for m in range(H):
        q_m = q_seq[:, m, :]
        if model.cfg.use_cross_coupling:
            k_idx = 29 + m
            z_lagged = torch.stack([state_hist[k_idx - lag] for lag in CROSS_LAGS], dim=-1)
            diff_pq = (z_lagged.unsqueeze(1) - z.unsqueeze(2).unsqueeze(3)) / TEMP_DIFF_SCALE
            c_state_m = (diff_pq * w_state_eff.unsqueeze(0)).sum(dim=(2, 3))
            c_m = c_exog_seq[:, m, :] + c_state_m
        else:
            c_m = 0.0
        k_m = k_seq[:, m, :]
        z_eq = b_seq[:, m, :] + (q_m + c_m) / k_m
        z = decay_seq[:, m, :] * z + one_minus_decay_seq[:, m, :] * z_eq
        preds.append(z)
        if model.cfg.use_cross_coupling:
            state_hist.append(z)

    return torch.stack(preds, dim=1)


@torch.no_grad()
def evaluate_v1_oracle(
    model: KRTDNet,
    oracle_ds: OracleExogenousDataset,
    device: torch.device,
) -> np.ndarray:
    """Return Oracle Exogenous predictions (N, 4, 3) on HORIZONS = [5, 15, 30]."""
    model.eval()
    loader = DataLoader(oracle_ds, batch_size=1024, shuffle=False)
    eval_h_indices = [h - 1 for h in HORIZONS]
    preds = []
    for t_hist, w_fut, c_fut, u_buf, x_buf in loader:
        z_roll = forward_v1_oracle(
            model,
            t_hist.to(device),
            w_fut.to(device),
            c_fut.to(device),
            u_buf.to(device),
            x_buf.to(device),
        )
        z_eval = z_roll[:, eval_h_indices, :].transpose(1, 2)  # (B, 4, 3)
        preds.append(z_eval.cpu().numpy())
    return np.concatenate(preds, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Part 2: KRTD-Net v2 Architecture (Zero-Drift C_p + Persistence Decay rho(m))
# ---------------------------------------------------------------------------


@dataclass
class KRTDv2Config:
    name: str
    slug: str
    use_cooling_baseline: bool = True
    use_lagged_load: bool = True
    use_regime_cooling: bool = True
    use_regime_heat_gate: bool = True
    use_persistence_decay: bool = True
    use_cross_coupling: bool = True
    kg_mode: str = "knowledge"  # "none" | "uniform" | "knowledge" | "mismatched"
    w_low: float = 1.0
    w_high: float = 5.0
    lambda_kg: float = 0.03


V2_DIAG_CONFIGS: list[KRTDv2Config] = [
    KRTDv2Config(
        name="M0_v2_BaseLumped",
        slug="M0_v2",
        use_cooling_baseline=False,
        use_lagged_load=False,
        use_regime_cooling=False,
        use_regime_heat_gate=False,
        use_persistence_decay=False,
        use_cross_coupling=False,
        kg_mode="none",
        lambda_kg=0.0,
    ),
    KRTDv2Config(
        name="M1_v2_LaggedThermal",
        slug="M1_v2",
        use_cooling_baseline=True,
        use_lagged_load=True,
        use_regime_cooling=False,
        use_regime_heat_gate=False,
        use_persistence_decay=False,
        use_cross_coupling=False,
        kg_mode="none",
        lambda_kg=0.0,
    ),
    KRTDv2Config(
        name="M2_v2_RegimeDecay",
        slug="M2_v2",
        use_cooling_baseline=True,
        use_lagged_load=True,
        use_regime_cooling=True,
        use_regime_heat_gate=True,
        use_persistence_decay=True,
        use_cross_coupling=False,
        kg_mode="none",
        lambda_kg=0.0,
    ),
    KRTDv2Config(
        name="M3_v2_NoKG_Coupling",
        slug="M3_v2",
        use_cooling_baseline=True,
        use_lagged_load=True,
        use_regime_cooling=True,
        use_regime_heat_gate=True,
        use_persistence_decay=True,
        use_cross_coupling=True,
        kg_mode="uniform",
        w_low=1.0,
        w_high=5.0,
        lambda_kg=0.03,
    ),
    KRTDv2Config(
        name="M4_v2_KRTD_Net",
        slug="M4_v2",
        use_cooling_baseline=True,
        use_lagged_load=True,
        use_regime_cooling=True,
        use_regime_heat_gate=True,
        use_persistence_decay=True,
        use_cross_coupling=True,
        kg_mode="knowledge",
        w_low=1.0,
        w_high=5.0,
        lambda_kg=0.03,
    ),
    KRTDv2Config(
        name="M5_v2_Mismatched_KG",
        slug="M5_v2",
        use_cooling_baseline=True,
        use_lagged_load=True,
        use_regime_cooling=True,
        use_regime_heat_gate=True,
        use_persistence_decay=True,
        use_cross_coupling=True,
        kg_mode="mismatched",
        w_low=1.0,
        w_high=5.0,
        lambda_kg=0.03,
    ),
]

V2_FINAL_CONFIGS = V2_DIAG_CONFIGS


def _strong_engineering_prior_cols_v2(comp_key: str) -> set[str]:
    """Refined v2 strong engineering prior (excludes drifting tank temps 热水箱/冷水箱/冷水泵进水温度)."""
    active_cooling = {
        "内循环出水温度",
        "内循环流量",
        "内循环压力",
        "外水进水流量",
    }
    oil_circ = {c for c in CROSS_CANDIDATE_GROUPS["oil_circulation"] if c in CLEAN_CROSS_COLS}
    motors = {c for c in CROSS_CANDIDATE_GROUPS["main_drive_motor"] if c in CLEAN_CROSS_COLS}
    reducers = {c for c in CROSS_CANDIDATE_GROUPS["main_drive_reducer"] if c in CLEAN_CROSS_COLS}
    inv_cool = {c for c in CROSS_CANDIDATE_GROUPS["inverter_cooling"] if c in CLEAN_CROSS_COLS}
    aux_tanks = {"L1区锚杆油箱温度", "L2区锚杆油箱温度", "机械手泵油箱温度"}

    if comp_key == "m1_motor":
        strong = active_cooling | motors | inv_cool | {"M1减速机温度"}
    elif comp_key == "m3_reducer":
        strong = active_cooling | reducers | motors | oil_circ | {"齿轮油箱温度"}
    elif comp_key == "gear_oil_tank":
        strong = active_cooling | oil_circ | reducers
    elif comp_key == "hydraulic_oil_tank":
        strong = active_cooling | aux_tanks
    else:
        raise ValueError(f"Unknown component key: {comp_key}")

    strong.discard(COMPONENT_CONFIG[comp_key]["target_col"])
    return strong


def build_krtd_v2_feature_spec(dataset: ThermalForecastDataset) -> KRTDFeatureSpec:
    """Build v2 feature spec with refined knowledge prior matrix."""
    spec = build_krtd_feature_spec(dataset)

    W_state_kg = np.full((4, 4), 5.0, dtype=np.float32)
    np.fill_diagonal(W_state_kg, 0.0)
    W_exog_kg = np.full((4, len(spec.exog_cross_cols)), 5.0, dtype=np.float32)

    for p, comp_key in enumerate(COMPONENT_ORDER):
        strong_cols = _strong_engineering_prior_cols_v2(comp_key)
        for q, q_col in enumerate(TARGET_COLS):
            if q != p and q_col in strong_cols:
                W_state_kg[p, q] = 1.0
        for j, j_col in enumerate(spec.exog_cross_cols):
            if j_col in strong_cols:
                W_exog_kg[p, j] = 1.0

    spec.W_state_kg = W_state_kg
    spec.W_exog_kg = W_exog_kg
    return spec


class KRTDv2WindowDataset(Dataset):
    """Zero-leakage Pure Forecasting dataset for KRTD-Net v2.

    Key difference vs v1:
      - Stores raw exogenous cross-system temperatures so __getitem__ computes
        exact anchor-relative local change (T_j(s) - T_j(t)) / 10.0 on the fly
        (100% zero cross-year DC drift!).
      - Also returns causal historical excavating sequence s_hist [t-29..t] (30,)
        for the zero-leakage persistence decay module rho(m).
    """

    def __init__(
        self,
        split: SplitData,
        spec: KRTDFeatureSpec,
        history_len: int,
        is_train: bool,
    ) -> None:
        self.split = split
        self.spec = spec
        self.history_len = history_len
        self.is_train = is_train
        self.temp_mask = spec.exog_cross_is_temp.copy()  # (41,) bool

        t_idx = np.asarray(spec.target_indices, dtype=np.int64)
        l_idx = np.asarray(spec.unique_load_indices, dtype=np.int64)
        e_idx = np.asarray(spec.exog_cross_indices, dtype=np.int64)

        self.seg_targets: list[np.ndarray] = []
        self.seg_water: list[np.ndarray] = []
        self.seg_cool: list[np.ndarray] = []
        self.seg_excav: list[np.ndarray] = []
        self.seg_loads: list[np.ndarray] = []
        self.seg_exog_base: list[np.ndarray] = []

        for raw_arr, scaled_arr in zip(split.seg_arrays_raw, split.seg_arrays_scaled):
            self.seg_targets.append(raw_arr[:, t_idx].astype(np.float32, copy=True))
            self.seg_water.append(
                raw_arr[:, [spec.water_in_idx, spec.water_ext_idx]].astype(np.float32, copy=True)
            )
            dt_cw = (raw_arr[:, spec.water_out_idx] - raw_arr[:, spec.water_in_idx]) / TEMP_DIFF_SCALE
            excav = np.clip(raw_arr[:, spec.excav_idx], 0.0, 1.0).astype(np.float32)
            self.seg_excav.append(excav)
            cool = np.stack(
                [
                    scaled_arr[:, spec.inner_flow_idx],
                    scaled_arr[:, spec.outer_flow_idx],
                    dt_cw,
                    excav,
                ],
                axis=1,
            ).astype(np.float32)
            self.seg_cool.append(cool)

            loads = np.maximum(raw_arr[:, l_idx], 0.0) / spec.load_pos_scales[None, :]
            self.seg_loads.append(loads.astype(np.float32))

            # Uniformly pre-scaled exogenous cross-system features (anchor-differenced in __getitem__):
            # - 35 temp cols: raw deg C / 10.0
            # - 6 non-temp flow/pressure cols: Train-standardized
            exog = scaled_arr[:, e_idx].astype(np.float32, copy=True)
            exog[:, self.temp_mask] = raw_arr[:, e_idx[self.temp_mask]] / TEMP_DIFF_SCALE
            self.seg_exog_base.append(exog.astype(np.float32))

    def __len__(self) -> int:
        return self.split.n_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        s_i = int(self.split.sample_seg_idx[idx])
        t = int(self.split.sample_t[idx])
        t0 = t - self.history_len + 1

        t_hist = self.seg_targets[s_i][t0 : t + 1]        # (30, 4)
        w_anchor = self.seg_water[s_i][t]                 # (2,)
        c_cool = self.seg_cool[s_i][t]                    # (4,)
        s_hist = self.seg_excav[s_i][t0 : t + 1]          # (30,)
        u_hist = self.seg_loads[s_i][t0 : t + 1]          # (30, 9)

        # Uniform anchor-relative local increment for ALL 41 exogenous cross-system cols
        # (35 temp cols + 6 flow/pressure cols): exact 0 at s=t and exact 0 cross-year DC drift!
        x_win = self.seg_exog_base[s_i][t0 : t + 1]       # (30, 41)
        x_exog = (x_win - x_win[-1:, :]).astype(np.float32)

        if self.is_train:
            yb = t_hist[-1]
            targets_s = self.seg_targets[s_i]
            y_delta = np.stack([targets_s[t + h] - yb for h in TRAIN_HORIZONS], axis=1)  # (4, 6)
            return (
                torch.from_numpy(t_hist),
                torch.from_numpy(w_anchor),
                torch.from_numpy(c_cool),
                torch.from_numpy(s_hist),
                torch.from_numpy(u_hist),
                torch.from_numpy(x_exog),
                torch.from_numpy(y_delta),
            )
        else:
            y_delta_eval = self.split.y_delta[idx]  # (4, 3)
            return (
                torch.from_numpy(t_hist),
                torch.from_numpy(w_anchor),
                torch.from_numpy(c_cool),
                torch.from_numpy(s_hist),
                torch.from_numpy(u_hist),
                torch.from_numpy(x_exog),
                torch.from_numpy(y_delta_eval),
            )


class KRTDNetV2(nn.Module):
    """KRTD-Net v2 with zero-drift C_p and causal persistence decay rho(m)."""

    def __init__(
        self,
        cfg: KRTDv2Config,
        spec: KRTDFeatureSpec,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.spec = spec
        self.n_comp = len(COMPONENT_ORDER)
        self.n_exog = len(spec.exog_cross_cols)
        self.n_cross_lags = len(CROSS_LAGS)
        self.comp_load_local_idx = spec.comp_load_local_idx

        # 1. Equilibrium baseline b_p(t)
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

        # 2. Effective cooling rate k_p(c_t, s_t) > 0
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

        # 3. Component-specific lagged heat generation Q_p(k) >= 0 (strictly Q(0)=0)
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

        # 4. Zero-leakage exogenous persistence decay rho(m) in (0, 1]
        #    Strictly uses causal summary from [t-29..t]:
        #    [s(t), mean(s[t-29:t]), s(t) - mean(s[t-9:t]), mean(u(t)), mean(u(t)) - mean(u[t-9:t])]
        if cfg.use_persistence_decay:
            self.decay_net = nn.Sequential(
                nn.Linear(5, 16),
                nn.GELU(),
                nn.Linear(16, self.n_comp),
            )
            # Initialize decay rate around 0.03 min^-1 (half-life ~23 min)
            nn.init.zeros_(self.decay_net[2].weight)
            nn.init.constant_(self.decay_net[2].bias, _inv_softplus(0.03))
            # Learnable shrinkage floor ratio toward historical mean load (sigmoid -> [0, 1])
            self.load_floor_logit = nn.Parameter(torch.full((self.n_comp,), -1.0))
            self.register_buffer(
                "future_steps", torch.arange(1, MAX_HORIZON, dtype=torch.float32)  # [1..29]
            )

        # 5. Zero-drift sparse cross-system coupling C_p(k)
        if cfg.use_cross_coupling:
            self.a_state = nn.Parameter(torch.zeros(self.n_comp, self.n_comp))
            self.theta_state = nn.Parameter(
                torch.zeros(self.n_comp, self.n_comp, self.n_cross_lags)
            )
            off_diag = 1.0 - torch.eye(self.n_comp, dtype=torch.float32)
            self.register_buffer("state_mask", off_diag)

            self.a_exog = nn.Parameter(torch.zeros(self.n_comp, self.n_exog))
            self.theta_exog = nn.Parameter(
                torch.zeros(self.n_comp, self.n_exog, self.n_cross_lags)
            )
            self.register_buffer(
                "exog_is_temp_mask", torch.from_numpy(spec.exog_cross_is_temp.astype(np.float32))
            )

            w_state, w_exog = self._build_kg_weights(cfg, spec, seed)
            self.register_buffer("W_state", torch.from_numpy(w_state))
            self.register_buffer("W_exog", torch.from_numpy(w_exog))

    @staticmethod
    def _build_kg_weights(
        cfg: KRTDv2Config,
        spec: KRTDFeatureSpec,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        if cfg.kg_mode == "uniform":
            w_s = np.full((4, 4), cfg.w_high, dtype=np.float32)
            np.fill_diagonal(w_s, 0.0)
            w_e = np.full((4, len(spec.exog_cross_cols)), cfg.w_high, dtype=np.float32)
            return w_s, w_e

        w_s = np.where(spec.W_state_kg < 2.5, cfg.w_low, cfg.w_high).astype(np.float32)
        np.fill_diagonal(w_s, 0.0)
        w_e = np.where(spec.W_exog_kg < 2.5, cfg.w_low, cfg.w_high).astype(np.float32)

        if cfg.kg_mode == "knowledge":
            return w_s, w_e

        if cfg.kg_mode == "mismatched":
            rng = np.random.default_rng(seed + 99991)
            w_s_shuf = np.zeros_like(w_s)
            w_e_shuf = np.zeros_like(w_e)
            for p in range(4):
                other_q = [q for q in range(4) if q != p]
                row_44 = np.concatenate([w_s[p, other_q], w_e[p]], axis=0)
                perm = rng.permutation(len(row_44))
                row_perm = row_44[perm]
                w_s_shuf[p, other_q] = row_perm[:3]
                w_e_shuf[p] = row_perm[3:]
            return w_s_shuf, w_e_shuf

        raise ValueError(f"Unsupported kg_mode: {cfg.kg_mode}")

    def compute_baseline(self, w_anchor: torch.Tensor) -> torch.Tensor:
        if self.cfg.use_cooling_baseline:
            beta1 = F.softplus(self.b_beta1_raw)
            beta2 = F.softplus(self.b_beta2_raw)
            return (
                self.b_alpha.unsqueeze(0)
                + w_anchor[:, 0:1] * beta1.unsqueeze(0)
                + w_anchor[:, 1:2] * beta2.unsqueeze(0)
            )
        return self.b_const.unsqueeze(0).expand(w_anchor.shape[0], -1)

    def compute_cooling_rate(self, c_cool: torch.Tensor) -> torch.Tensor:
        if self.cfg.use_regime_cooling:
            mod = torch.cat([net(c_cool) for net in self.k_nets], dim=1)
            return F.softplus(self.k_base_raw.unsqueeze(0) + mod) + 1e-4
        return F.softplus(self.k_base_raw).unsqueeze(0).expand(c_cool.shape[0], -1) + 1e-4

    def compute_kg_loss(self) -> torch.Tensor:
        """Knowledge-weighted L1 sparsity penalty: (1/4) * sum_p sum_j w_{jp} |a_{jp}|."""
        if not self.cfg.use_cross_coupling:
            return torch.tensor(0.0, device=self.k_base_raw.device)
        s_term = (self.W_state * (self.a_state * self.state_mask).abs()).sum()
        e_term = (self.W_exog * self.a_exog.abs()).sum()
        return (s_term + e_term) / float(self.n_comp)

    def forward(
        self,
        t_hist: torch.Tensor,
        w_anchor: torch.Tensor,
        c_cool: torch.Tensor,
        s_hist: torch.Tensor,
        u_hist: torch.Tensor,
        x_exog: torch.Tensor,
    ) -> torch.Tensor:
        """Pure-prediction 30-step ZOH rollout with zero future leakage."""
        B = t_hist.shape[0]
        H = MAX_HORIZON

        b_p = self.compute_baseline(w_anchor)    # (B, 4)
        k_p = self.compute_cooling_rate(c_cool)  # (B, 4)
        decay = torch.exp(-k_p)
        one_minus_decay = 1.0 - decay

        # Causal persistence decay rho_p(m) in (0, 1] for m = 1..29
        if self.cfg.use_persistence_decay:
            s_t = s_hist[:, -1:]                                      # (B, 1)
            s_mean30 = s_hist.mean(dim=1, keepdim=True)               # (B, 1)
            s_trend10 = s_t - s_hist[:, -10:].mean(dim=1, keepdim=True)
            u_t_mean = u_hist[:, -1, :].mean(dim=1, keepdim=True)     # (B, 1)
            u_trend10 = u_t_mean - u_hist[:, -10:, :].mean(dim=(1, 2)).unsqueeze(1)
            r_hist = torch.cat([s_t, s_mean30, s_trend10, u_t_mean, u_trend10], dim=1)  # (B, 5)
            eta = F.softplus(self.decay_net(r_hist))                  # (B, 4) >= 0
            # rho_fut: (B, 29, 4) for m = 1..29
            rho_fut = torch.exp(-eta.unsqueeze(1) * self.future_steps.view(1, H - 1, 1))
            rho_full = torch.cat([torch.ones(B, 1, self.n_comp, device=t_hist.device), rho_fut], dim=1)  # (B, 30, 4)
            floor_ratio = torch.sigmoid(self.load_floor_logit)        # (4,)
        else:
            rho_fut = None
            rho_full = None
            floor_ratio = None

        # Component-specific causal load buffer & Q_p(k)
        s_anchor = c_cool[:, 3:4]  # (B, 1)
        q_list = []
        for p in range(self.n_comp):
            idx_p = self.comp_load_local_idx[p]
            u_hist_p = u_hist[:, :, idx_p]  # (B, 30, D_p)
            if self.cfg.use_persistence_decay:
                u_t_p = u_hist_p[:, -1:, :]                        # (B, 1, D_p)
                u_mean_p = u_hist_p.mean(dim=1, keepdim=True)      # (B, 1, D_p)
                # Shrinks toward floor_ratio * u_mean_p (strictly 0 when u_hist_p == 0!)
                u_target_p = floor_ratio[p] * u_mean_p
                rho_p = rho_fut[:, :, p : p + 1]                   # (B, 29, 1)
                u_fut_p = rho_p * u_t_p + (1.0 - rho_p) * u_target_p
                u_buf_p = torch.cat([u_hist_p, u_fut_p], dim=1)    # (B, 59, D_p)
                # Also smoothly decay regime gate proxy s_k toward historical mean s_mean30
                s_k_p = rho_full[:, :, p] * s_anchor + (1.0 - rho_full[:, :, p]) * s_mean30  # (B, 30)
                hm = self.heat_modules[p]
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
                    gate = 2.0 * torch.sigmoid(hm.gate_w * s_k_p + hm.gate_b)
                    q_raw = q_raw * gate
                q_list.append(q_raw)
            else:
                u_frozen_p = u_hist_p[:, -1:, :].expand(-1, H - 1, -1)
                u_buf_p = torch.cat([u_hist_p, u_frozen_p], dim=1)
                q_list.append(self.heat_modules[p](u_buf_p, s_anchor))

        q_seq = torch.stack(q_list, dim=-1)  # (B, 30, 4)

        # Zero-drift sparse cross-system coupling C_p(k)
        if self.cfg.use_cross_coupling:
            # For temp cols: x_exog[:, -1, temp] == 0.0 identically, so future frozen value is 0!
            # For non-temp flow/pressure cols: smoothly decay frozen deviation with mean rho to avoid 30m DC drift.
            x_last = x_exog[:, -1:, :]  # (B, 1, 41)
            if self.cfg.use_persistence_decay:
                rho_mean_fut = rho_fut.mean(dim=-1, keepdim=True)  # (B, 29, 1)
                x_fut = x_last * rho_mean_fut                      # (B, 29, 41); temp cols stay 0!
            else:
                x_fut = x_last.expand(-1, H - 1, -1)
            x_buf = torch.cat([x_exog, x_fut], dim=1)  # (B, 59, 41)

            lagged_slices = [x_buf[:, 29 - lag : 59 - lag, :] for lag in CROSS_LAGS]
            x_lagged = torch.stack(lagged_slices, dim=-1)  # (B, 30, 41, 6)

            pi_exog = F.softmax(self.theta_exog, dim=-1)
            w_exog_eff = self.a_exog.unsqueeze(-1) * pi_exog
            c_exog_seq = torch.einsum("btjl,pjl->btp", x_lagged, w_exog_eff)  # (B, 30, 4)

            a_state_eff = self.a_state * self.state_mask
            pi_state = F.softmax(self.theta_state, dim=-1)
            w_state_eff = a_state_eff.unsqueeze(-1) * pi_state

            # Anchor-centered state history: d_hist = T(s) - T(t) (exact 0 DC offset!)
            t_anchor = t_hist[:, -1, :]  # (B, 4)
            d_hist: list[torch.Tensor] = [
                t_hist[:, i, :] - t_anchor for i in range(t_hist.shape[1])
            ]
        else:
            c_exog_seq = None
            w_state_eff = None
            t_anchor = t_hist[:, -1, :]
            d_hist = []

        # 30-step ZOH exponential integration loop
        z = t_hist[:, -1, :]
        preds: list[torch.Tensor] = []
        for m in range(H):
            q_m = q_seq[:, m, :]
            if self.cfg.use_cross_coupling:
                k_idx = 29 + m
                d_lagged = torch.stack([d_hist[k_idx - lag] for lag in CROSS_LAGS], dim=-1)  # (B, 4_q, 6)
                d_cur = z - t_anchor  # (B, 4_p)
                diff_pq = (d_lagged.unsqueeze(1) - d_cur.unsqueeze(2).unsqueeze(3)) / TEMP_DIFF_SCALE
                c_state_m = (diff_pq * w_state_eff.unsqueeze(0)).sum(dim=(2, 3))
                c_m = c_exog_seq[:, m, :] + c_state_m
            else:
                c_m = 0.0

            z_eq = b_p + (q_m + c_m) / k_p
            z = decay * z + one_minus_decay * z_eq
            preds.append(z)
            if self.cfg.use_cross_coupling:
                d_hist.append(z - t_anchor)

        return torch.stack(preds, dim=1)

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
                                "peak_lag_min": int(CROSS_LAGS[int(np.argmax(pi_s[q]))]),
                                "prior_w": round(float(w_s[q]), 1),
                            }
                        )
                for j, j_col in enumerate(self.spec.exog_cross_cols):
                    edges.append(
                        {
                            "source": j_col,
                            "weight": float(a_e[j]),
                            "abs_weight": float(abs(a_e[j])),
                            "peak_lag_min": int(CROSS_LAGS[int(np.argmax(pi_e[j]))]),
                            "prior_w": round(float(w_e[j]), 1),
                        }
                    )
                edges.sort(key=lambda e: e["abs_weight"], reverse=True)
                info["n_active_edges_gt_1e2"] = sum(1 for e in edges if e["abs_weight"] > 1e-2)
                info["top_edges"] = [
                    {
                        "source": e["source"],
                        "weight": round(e["weight"], 4),
                        "peak_lag_min": e["peak_lag_min"],
                        "prior_w": e["prior_w"],
                    }
                    for e in edges[:5]
                ]
            comp_info[ck] = info

        return {"components": comp_info}


@torch.no_grad()
def _evaluate_v2_loader(
    model: KRTDNetV2,
    loader: DataLoader,
    delta_std_eval_t: torch.Tensor,
    eval_h_indices: list[int],
    device: torch.device,
) -> tuple[np.ndarray, float]:
    model.eval()
    criterion = nn.SmoothL1Loss(beta=0.5, reduction="sum")
    preds = []
    total_loss = 0.0
    total_elems = 0
    for t_hist, w_anchor, c_cool, s_hist, u_hist, x_exog, y_delta_eval in loader:
        t_hist = t_hist.to(device)
        w_anchor = w_anchor.to(device)
        c_cool = c_cool.to(device)
        s_hist = s_hist.to(device)
        u_hist = u_hist.to(device)
        x_exog = x_exog.to(device)
        y_delta_eval = y_delta_eval.to(device)

        z_roll = model(t_hist, w_anchor, c_cool, s_hist, u_hist, x_exog)
        z_eval = z_roll[:, eval_h_indices, :].transpose(1, 2)
        pred_delta = z_eval - t_hist[:, -1, :].unsqueeze(-1)
        total_loss += float(
            criterion(pred_delta / delta_std_eval_t, y_delta_eval / delta_std_eval_t).item()
        )
        total_elems += y_delta_eval.numel()
        preds.append(z_eval.cpu().numpy())
    return np.concatenate(preds, axis=0).astype(np.float32), total_loss / max(total_elems, 1)


def train_krtd_v2_single_seed(
    cfg: KRTDv2Config,
    spec: KRTDFeatureSpec,
    tr_ds: KRTDv2WindowDataset,
    va_ds: KRTDv2WindowDataset,
    te_ds: KRTDv2WindowDataset,
    seed: int = 42,
    batch_size: int = 512,
    max_epochs: int = 30,
    patience: int = 7,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
) -> tuple[np.ndarray, dict[str, Any], dict[str, torch.Tensor]]:
    """Train one KRTD-Net v2 variant for one seed with 2023 Val early stopping."""
    _set_seed(seed)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    g = torch.Generator()
    g.manual_seed(seed)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False, generator=g)
    va_loader = DataLoader(va_ds, batch_size=1024, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=1024, shuffle=False)

    model = KRTDNetV2(cfg=cfg, spec=spec, seed=seed).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs, eta_min=1e-4
    )
    criterion = nn.SmoothL1Loss(beta=0.5)

    train_h_indices = [h - 1 for h in TRAIN_HORIZONS]
    eval_h_indices = [h - 1 for h in HORIZONS]
    delta_std_tr_t = torch.from_numpy(spec.delta_std_train).to(device).unsqueeze(0)
    delta_std_ev_t = torch.from_numpy(spec.delta_std_eval).to(device).unsqueeze(0)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_pred_sum = 0.0
        tr_reg_sum = 0.0
        tr_n = 0

        for t_hist, w_anchor, c_cool, s_hist, u_hist, x_exog, y_delta_tr in tr_loader:
            t_hist = t_hist.to(device)
            w_anchor = w_anchor.to(device)
            c_cool = c_cool.to(device)
            s_hist = s_hist.to(device)
            u_hist = u_hist.to(device)
            x_exog = x_exog.to(device)
            y_delta_tr = y_delta_tr.to(device)

            optimizer.zero_grad(set_to_none=True)
            z_roll = model(t_hist, w_anchor, c_cool, s_hist, u_hist, x_exog)
            z_sup = z_roll[:, train_h_indices, :].transpose(1, 2)
            pred_delta = z_sup - t_hist[:, -1, :].unsqueeze(-1)

            pred_loss = criterion(pred_delta / delta_std_tr_t, y_delta_tr / delta_std_tr_t)
            reg_term = cfg.lambda_kg * model.compute_kg_loss()
            loss = pred_loss + reg_term
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            bs = t_hist.shape[0]
            tr_pred_sum += float(pred_loss.item()) * bs
            tr_reg_sum += float(reg_term.item()) * bs
            tr_n += bs

        scheduler.step()
        tr_pred = tr_pred_sum / max(tr_n, 1)
        tr_reg = tr_reg_sum / max(tr_n, 1)
        _, va_loss = _evaluate_v2_loader(model, va_loader, delta_std_ev_t, eval_h_indices, device)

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
                f"tr_pred={tr_pred:.4f} | reg_loss={tr_reg:.5f} | "
                f"va_loss={va_loss:.4f} | best={best_val_loss:.4f} (ep {best_epoch})"
            )
        if no_improve >= patience:
            print(f"  [{cfg.name} seed={seed}] Early stopping at epoch {epoch} (best ep {best_epoch}).")
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    y_pred_test, _ = _evaluate_v2_loader(model, te_loader, delta_std_ev_t, eval_h_indices, device)
    final_reg = float((cfg.lambda_kg * model.compute_kg_loss()).item())

    meta = {
        "name": cfg.name,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 5),
        "final_reg_loss": round(final_reg, 5),
        "n_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "elapsed_sec": round(time.time() - t0, 2),
        "device": str(device),
        "physics": model.export_physics_summary(),
    }
    return y_pred_test, meta, best_state



# ---------------------------------------------------------------------------
# Part 3: Scenario Simulation (Oracle Exogenous) Evaluator for KRTD-Net v2
# ---------------------------------------------------------------------------


class OracleExogenousV2Dataset(Dataset):
    """Provides true future exogenous trajectories [t-29..t+29] for v2 Scenario Simulation.

    All 41 exogenous cross-system features are uniformly centered relative to anchor t,
    matching KRTDv2WindowDataset. Target states z_p(t+1..t+30) remain 100% autoregressive.
    """

    def __init__(self, split: SplitData, spec: KRTDFeatureSpec, history_len: int) -> None:
        self.split = split
        self.spec = spec
        self.history_len = history_len
        self.temp_mask = spec.exog_cross_is_temp.copy()

        t_idx = np.asarray(spec.target_indices, dtype=np.int64)
        l_idx = np.asarray(spec.unique_load_indices, dtype=np.int64)
        e_idx = np.asarray(spec.exog_cross_indices, dtype=np.int64)

        self.seg_targets: list[np.ndarray] = []
        self.seg_water: list[np.ndarray] = []
        self.seg_cool: list[np.ndarray] = []
        self.seg_loads: list[np.ndarray] = []
        self.seg_exog_base: list[np.ndarray] = []

        for raw_arr, scaled_arr in zip(split.seg_arrays_raw, split.seg_arrays_scaled):
            self.seg_targets.append(raw_arr[:, t_idx].astype(np.float32, copy=True))
            self.seg_water.append(
                raw_arr[:, [spec.water_in_idx, spec.water_ext_idx]].astype(np.float32, copy=True)
            )
            dt_cw = (raw_arr[:, spec.water_out_idx] - raw_arr[:, spec.water_in_idx]) / TEMP_DIFF_SCALE
            excav = np.clip(raw_arr[:, spec.excav_idx], 0.0, 1.0)
            cool = np.stack(
                [
                    scaled_arr[:, spec.inner_flow_idx],
                    scaled_arr[:, spec.outer_flow_idx],
                    dt_cw,
                    excav,
                ],
                axis=1,
            ).astype(np.float32)
            self.seg_cool.append(cool)

            loads = np.maximum(raw_arr[:, l_idx], 0.0) / spec.load_pos_scales[None, :]
            self.seg_loads.append(loads.astype(np.float32))

            exog = scaled_arr[:, e_idx].astype(np.float32, copy=True)
            exog[:, self.temp_mask] = raw_arr[:, e_idx[self.temp_mask]] / TEMP_DIFF_SCALE
            self.seg_exog_base.append(exog.astype(np.float32))

    def __len__(self) -> int:
        return self.split.n_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        s_i = int(self.split.sample_seg_idx[idx])
        t = int(self.split.sample_t[idx])
        t0 = t - self.history_len + 1
        t_end = t + MAX_HORIZON  # covers [t-29..t+29], len 59

        t_hist = self.seg_targets[s_i][t0 : t + 1]        # (30, 4) strictly history!
        w_fut = self.seg_water[s_i][t:t_end]              # (30, 2) real [t..t+29]
        c_fut = self.seg_cool[s_i][t:t_end]               # (30, 4) real [t..t+29]
        u_buf = self.seg_loads[s_i][t0:t_end]             # (59, 9) real [t-29..t+29]
        x_raw = self.seg_exog_base[s_i][t0:t_end]         # (59, 41)
        x_anchor = self.seg_exog_base[s_i][t : t + 1]     # (1, 41)
        x_buf = (x_raw - x_anchor).astype(np.float32)     # anchor-relative increment!
        return (
            torch.from_numpy(t_hist),
            torch.from_numpy(w_fut),
            torch.from_numpy(c_fut),
            torch.from_numpy(u_buf),
            torch.from_numpy(x_buf),
        )


@torch.no_grad()
def forward_v2_oracle(
    model: KRTDNetV2,
    t_hist: torch.Tensor,
    w_fut: torch.Tensor,
    c_fut: torch.Tensor,
    u_buf_all: torch.Tensor,
    x_buf: torch.Tensor,
) -> torch.Tensor:
    """Run trained KRTDNetV2 in Scenario Simulation (Oracle Exogenous) mode."""
    B = t_hist.shape[0]
    H = MAX_HORIZON

    w_flat = w_fut.reshape(B * H, 2)
    c_flat = c_fut.reshape(B * H, 4)
    b_seq = model.compute_baseline(w_flat).view(B, H, 4)
    k_seq = model.compute_cooling_rate(c_flat).view(B, H, 4)
    decay_seq = torch.exp(-k_seq)
    one_minus_decay_seq = 1.0 - decay_seq

    s_fut = c_fut[:, :, 3]  # (B, 30)
    q_list = []
    for p in range(model.n_comp):
        hm = model.heat_modules[p]
        u_buf_p = u_buf_all[:, :, model.comp_load_local_idx[p]]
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
            gate = 2.0 * torch.sigmoid(hm.gate_w * s_fut + hm.gate_b)
            q_raw = q_raw * gate
        q_list.append(q_raw)
    q_seq = torch.stack(q_list, dim=-1)

    t_anchor = t_hist[:, -1, :]
    if model.cfg.use_cross_coupling:
        lagged_slices = [x_buf[:, 29 - lag : 59 - lag, :] for lag in CROSS_LAGS]
        x_lagged = torch.stack(lagged_slices, dim=-1)
        pi_exog = F.softmax(model.theta_exog, dim=-1)
        w_exog_eff = model.a_exog.unsqueeze(-1) * pi_exog
        c_exog_seq = torch.einsum("btjl,pjl->btp", x_lagged, w_exog_eff)

        a_state_eff = model.a_state * model.state_mask
        pi_state = F.softmax(model.theta_state, dim=-1)
        w_state_eff = a_state_eff.unsqueeze(-1) * pi_state
        d_hist: list[torch.Tensor] = [t_hist[:, i, :] - t_anchor for i in range(t_hist.shape[1])]
    else:
        c_exog_seq = None
        w_state_eff = None
        d_hist = []

    z = t_hist[:, -1, :]
    preds: list[torch.Tensor] = []
    for m in range(H):
        q_m = q_seq[:, m, :]
        if model.cfg.use_cross_coupling:
            k_idx = 29 + m
            d_lagged = torch.stack([d_hist[k_idx - lag] for lag in CROSS_LAGS], dim=-1)
            d_cur = z - t_anchor
            diff_pq = (d_lagged.unsqueeze(1) - d_cur.unsqueeze(2).unsqueeze(3)) / TEMP_DIFF_SCALE
            c_state_m = (diff_pq * w_state_eff.unsqueeze(0)).sum(dim=(2, 3))
            c_m = c_exog_seq[:, m, :] + c_state_m
        else:
            c_m = 0.0
        k_m = k_seq[:, m, :]
        z_eq = b_seq[:, m, :] + (q_m + c_m) / k_m
        z = decay_seq[:, m, :] * z + one_minus_decay_seq[:, m, :] * z_eq
        preds.append(z)
        if model.cfg.use_cross_coupling:
            d_hist.append(z - t_anchor)

    return torch.stack(preds, dim=1)


@torch.no_grad()
def evaluate_v2_oracle(
    model: KRTDNetV2,
    oracle_ds: OracleExogenousV2Dataset,
    device: torch.device,
) -> np.ndarray:
    """Return Scenario Simulation (Oracle Exogenous) predictions (N, 4, 3) on [5, 15, 30]."""
    model.eval()
    loader = DataLoader(oracle_ds, batch_size=1024, shuffle=False)
    eval_h_indices = [h - 1 for h in HORIZONS]
    preds = []
    for t_hist, w_fut, c_fut, u_buf, x_buf in loader:
        z_roll = forward_v2_oracle(
            model,
            t_hist.to(device),
            w_fut.to(device),
            c_fut.to(device),
            u_buf.to(device),
            x_buf.to(device),
        )
        z_eval = z_roll[:, eval_h_indices, :].transpose(1, 2)
        preds.append(z_eval.cpu().numpy())
    return np.concatenate(preds, axis=0).astype(np.float32)



# ---------------------------------------------------------------------------
# Part 4: GPU-Resident Vectorized Batching (100% Bit-Identical to Dataset)
# ---------------------------------------------------------------------------


class GPUKRTDv2Split:
    """Stores a split's pre-processed segment tensors directly on device (~10 MB VRAM).

    Eliminates per-sample Python DataLoader slicing and host->device transfers,
    giving 10-20x speedup on RTX 4070 while producing bit-identical batches.
    """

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
        self.oracle_buf_offsets = torch.arange(-(history_len - 1), MAX_HORIZON, dtype=torch.long, device=device)  # [-29..29]
        self.oracle_fut_offsets = torch.arange(0, MAX_HORIZON, dtype=torch.long, device=device)  # [0..29]

    def get_pure_batch(
        self, idx: torch.Tensor, is_train: bool
    ) -> tuple[torch.Tensor, ...]:
        gt = self.global_t[idx]                           # (B,)
        win_idx = gt.unsqueeze(1) + self.hist_offsets     # (B, 30)

        t_hist = self.targets[win_idx]                    # (B, 30, 4)
        w_anchor = self.water[gt]                         # (B, 2)
        c_cool = self.cool[gt]                            # (B, 4)
        s_hist = self.excav[win_idx]                      # (B, 30)
        u_hist = self.loads[win_idx]                      # (B, 30, 9)
        x_win = self.exog[win_idx]                        # (B, 30, 41)
        x_exog = x_win - x_win[:, -1:, :]                 # (B, 30, 41), exact 0 at anchor t

        if is_train:
            fut_t_idx = gt.unsqueeze(1) + self.train_h_offsets  # (B, 6)
            y_fut = self.targets[fut_t_idx]                     # (B, 6, 4)
            y_delta = (y_fut - t_hist[:, -1:, :]).transpose(1, 2)  # (B, 4, 6)
        else:
            y_delta = self.y_delta_eval[idx]                    # (B, 4, 3)

        return t_hist, w_anchor, c_cool, s_hist, u_hist, x_exog, y_delta

    def get_oracle_batch(self, idx: torch.Tensor) -> tuple[torch.Tensor, ...]:
        gt = self.global_t[idx]
        win_idx = gt.unsqueeze(1) + self.hist_offsets
        fut_idx = gt.unsqueeze(1) + self.oracle_fut_offsets
        buf_idx = gt.unsqueeze(1) + self.oracle_buf_offsets

        t_hist = self.targets[win_idx]                         # (B, 30, 4)
        w_fut = self.water[fut_idx]                            # (B, 30, 2)
        c_fut = self.cool[fut_idx]                             # (B, 30, 4)
        u_buf = self.loads[buf_idx]                            # (B, 59, 9)
        x_buf = self.exog[buf_idx] - self.exog[gt].unsqueeze(1)  # (B, 59, 41)
        return t_hist, w_fut, c_fut, u_buf, x_buf


@torch.no_grad()
def _evaluate_v2_gpu(
    model: KRTDNetV2,
    gpu_split: GPUKRTDv2Split,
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
        t_hist, w_anchor, c_cool, s_hist, u_hist, x_exog, y_delta_eval = gpu_split.get_pure_batch(
            idx, is_train=False
        )
        z_roll = model(t_hist, w_anchor, c_cool, s_hist, u_hist, x_exog)
        z_eval = z_roll[:, eval_h_indices, :].transpose(1, 2)
        pred_delta = z_eval - t_hist[:, -1, :].unsqueeze(-1)
        total_loss += float(
            criterion(pred_delta / delta_std_eval_t, y_delta_eval / delta_std_eval_t).item()
        )
        total_elems += y_delta_eval.numel()
        preds.append(z_eval.cpu().numpy())
    return np.concatenate(preds, axis=0).astype(np.float32), total_loss / max(total_elems, 1)


@torch.no_grad()
def evaluate_v2_oracle_gpu(
    model: KRTDNetV2,
    gpu_test: GPUKRTDv2Split,
    batch_size: int = 2048,
) -> np.ndarray:
    model.eval()
    eval_h_indices = [h - 1 for h in HORIZONS]
    preds = []
    n = gpu_test.n_samples
    for start in range(0, n, batch_size):
        idx = torch.arange(start, min(start + batch_size, n), device=gpu_test.device)
        t_hist, w_fut, c_fut, u_buf, x_buf = gpu_test.get_oracle_batch(idx)
        z_roll = forward_v2_oracle(model, t_hist, w_fut, c_fut, u_buf, x_buf)
        z_eval = z_roll[:, eval_h_indices, :].transpose(1, 2)
        preds.append(z_eval.cpu().numpy())
    return np.concatenate(preds, axis=0).astype(np.float32)


def train_krtd_v2_single_seed_gpu(
    cfg: KRTDv2Config,
    spec: KRTDFeatureSpec,
    tr_gpu: GPUKRTDv2Split,
    va_gpu: GPUKRTDv2Split,
    te_gpu: GPUKRTDv2Split,
    seed: int = 42,
    batch_size: int = 512,
    max_epochs: int = 30,
    patience: int = 7,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
) -> tuple[np.ndarray, dict[str, Any], dict[str, torch.Tensor]]:
    """Fast GPU-resident training for KRTD-Net v2 (identical math & hyperparameters)."""
    _set_seed(seed)
    t0 = time.time()
    device = tr_gpu.device

    model = KRTDNetV2(cfg=cfg, spec=spec, seed=seed).to(device)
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
        tr_pred_sum = 0.0
        tr_reg_sum = 0.0

        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            t_hist, w_anchor, c_cool, s_hist, u_hist, x_exog, y_delta_tr = tr_gpu.get_pure_batch(
                idx, is_train=True
            )
            optimizer.zero_grad(set_to_none=True)
            z_roll = model(t_hist, w_anchor, c_cool, s_hist, u_hist, x_exog)
            z_sup = z_roll[:, train_h_indices, :].transpose(1, 2)
            pred_delta = z_sup - t_hist[:, -1, :].unsqueeze(-1)

            pred_loss = criterion(pred_delta / delta_std_tr_t, y_delta_tr / delta_std_tr_t)
            reg_term = cfg.lambda_kg * model.compute_kg_loss()
            loss = pred_loss + reg_term
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            bs = idx.numel()
            tr_pred_sum += float(pred_loss.item()) * bs
            tr_reg_sum += float(reg_term.item()) * bs

        scheduler.step()
        tr_pred = tr_pred_sum / max(n_tr, 1)
        tr_reg = tr_reg_sum / max(n_tr, 1)
        _, va_loss = _evaluate_v2_gpu(model, va_gpu, delta_std_ev_t, eval_h_indices)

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
                f"tr_pred={tr_pred:.4f} | reg_loss={tr_reg:.5f} | "
                f"va_loss={va_loss:.4f} | best={best_val_loss:.4f} (ep {best_epoch})"
            )
        if no_improve >= patience:
            print(f"  [{cfg.name} seed={seed}] Early stopping at epoch {epoch} (best ep {best_epoch}).")
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    y_pred_test, _ = _evaluate_v2_gpu(model, te_gpu, delta_std_ev_t, eval_h_indices)
    final_reg = float((cfg.lambda_kg * model.compute_kg_loss()).item())

    meta = {
        "name": cfg.name,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 5),
        "final_reg_loss": round(final_reg, 5),
        "n_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "elapsed_sec": round(time.time() - t0, 2),
        "device": str(device),
        "physics": model.export_physics_summary(),
    }
    return y_pred_test, meta, best_state
