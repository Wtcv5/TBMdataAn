"""KRTD-Net: Knowledge-guided Regime-aware Thermal Dynamics Network.

Implements the physical-space ZOH exponential integration thermal dynamics model
with boolean ablation switches covering M0-M5:
  - M0_BaseLumped:     constant k_p, constant b_p, instantaneous Q_p, no C_p
  - M1_LaggedThermal:  M0 + constrained cooling baseline b_p(t) + lagged Q_p(t)
  - M2_RegimeThermal:  M1 + regime/cooling-aware k_p(c, s) + heat gate g_p(s)
  - M3_NoKG_Coupling:  M2 + temperature-difference sparse C_p(t) (uniform w=1.0)
  - M4_KRTD_Net:       M2 + knowledge-weighted sparse C_p(t) (w_low=0.2, w_high=1.0)
  - M5_Mismatched_KG:  M4 with row-wise randomly permuted knowledge weights w_{jp}

Strict Pure Forecasting Mode (zero future leakage):
  - History window: [t - 29, ..., t] (L = 30 min)
  - Rollout steps:  k in [t, ..., t + 29] -> z(t + 1) ... z(t + 30) (dt = 1 min)
  - Future exogenous inputs (loads, cooling water, flows, regime) are strictly
    frozen at anchor t (persistence freezing), while the true historical window
    [t - 29, ..., t] remains in the causal lag buffer for lagged kernels.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from krtd_exp.config import (
    ALL_LOCAL_LOAD_COLS,
    CLEAN_CROSS_COLS,
    COMPONENT_CONFIG,
    COMPONENT_ORDER,
    CONTROL_WATER_COLS,
    CROSS_CANDIDATE_GROUPS,
    GRU_SEEDS,
    HORIZONS,
    MAX_HORIZON,
    TARGET_COLS,
    TEMP_LIKE_COLS,
)
from krtd_exp.dataset import SplitData, ThermalForecastDataset

# Training rollout supervision horizons (evaluation & early stopping use HORIZONS = [5, 15, 30])
TRAIN_HORIZONS = [1, 5, 10, 15, 20, 30]
LOAD_MAX_LAG = 25  # covers lags tau in {0, 1, ..., 25} -> kernel size 26
LOAD_KERNEL_LEN = LOAD_MAX_LAG + 1
CROSS_LAGS = [1, 3, 5, 10, 15, 20]  # discrete lag grid for C_p(k)
TEMP_DIFF_SCALE = 10.0  # fixed physical scaling (deg C) preserving exact shift invariance

# Exp 01 physical time-constant prior initialization (minutes)
TAU_INIT_MIN = [20.0, 65.0, 110.0, 20.0]


def _inv_softplus(x: float) -> float:
    x = max(float(x), 1e-6)
    if x > 20.0:
        return x
    return float(math.log(math.expm1(x)))


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class KRTDConfig:
    """Boolean switches and hyperparameters for M0-M5 ablation variants."""

    name: str
    slug: str
    use_cooling_baseline: bool = True
    use_lagged_load: bool = True
    use_regime_cooling: bool = True
    use_regime_heat_gate: bool = True
    use_cross_coupling: bool = True
    kg_mode: str = "knowledge"  # "none" | "uniform" | "knowledge" | "mismatched"
    w_low: float = 0.2
    w_high: float = 1.0
    lambda_kg: float = 0.01


ABLATION_CONFIGS: list[KRTDConfig] = [
    KRTDConfig(
        name="M0_BaseLumped",
        slug="M0_base_lumped",
        use_cooling_baseline=False,
        use_lagged_load=False,
        use_regime_cooling=False,
        use_regime_heat_gate=False,
        use_cross_coupling=False,
        kg_mode="none",
        lambda_kg=0.0,
    ),
    KRTDConfig(
        name="M1_LaggedThermal",
        slug="M1_lagged_thermal",
        use_cooling_baseline=True,
        use_lagged_load=True,
        use_regime_cooling=False,
        use_regime_heat_gate=False,
        use_cross_coupling=False,
        kg_mode="none",
        lambda_kg=0.0,
    ),
    KRTDConfig(
        name="M2_RegimeThermal",
        slug="M2_regime_thermal",
        use_cooling_baseline=True,
        use_lagged_load=True,
        use_regime_cooling=True,
        use_regime_heat_gate=True,
        use_cross_coupling=False,
        kg_mode="none",
        lambda_kg=0.0,
    ),
    KRTDConfig(
        name="M3_NoKG_Coupling",
        slug="M3_nokg_coupling",
        use_cooling_baseline=True,
        use_lagged_load=True,
        use_regime_cooling=True,
        use_regime_heat_gate=True,
        use_cross_coupling=True,
        kg_mode="uniform",
        lambda_kg=0.01,
    ),
    KRTDConfig(
        name="M4_KRTD_Net",
        slug="M4_krtd_net",
        use_cooling_baseline=True,
        use_lagged_load=True,
        use_regime_cooling=True,
        use_regime_heat_gate=True,
        use_cross_coupling=True,
        kg_mode="knowledge",
        lambda_kg=0.01,
    ),
    KRTDConfig(
        name="M5_Mismatched_KG",
        slug="M5_mismatched_kg",
        use_cooling_baseline=True,
        use_lagged_load=True,
        use_regime_cooling=True,
        use_regime_heat_gate=True,
        use_cross_coupling=True,
        kg_mode="mismatched",
        lambda_kg=0.01,
    ),
]


@dataclass
class KRTDFeatureSpec:
    """Deterministic feature indices, Train-only scales, and engineering prior matrix."""

    target_indices: list[int]                 # 4 target cols in feature_cols
    water_in_idx: int                         # 内循环进水温度
    water_ext_idx: int                        # 外水进水温度
    water_out_idx: int                        # 内循环出水温度
    inner_flow_idx: int                       # 内循环流量
    outer_flow_idx: int                       # 外水进水流量
    excav_idx: int                            # 掘进状态

    unique_load_cols: list[str]               # 9 unique local load cols
    unique_load_indices: list[int]            # indices in feature_cols
    load_pos_scales: np.ndarray               # (9,) Train-only positive scales
    comp_load_local_idx: list[list[int]]      # per component: indices into unique_load_cols

    exog_cross_cols: list[str]                # 41 non-target clean cross cols
    exog_cross_indices: list[int]             # indices in feature_cols
    exog_cross_is_temp: np.ndarray            # (41,) bool: True => (T_j - T_in) / 10.0

    # Train-only statistics for physically grounded initialization & multi-step loss scaling
    train_target_mean: np.ndarray             # (4,) deg C
    train_water_mean: np.ndarray              # (2,) deg C [T_in, T_ext]
    delta_std_train: np.ndarray               # (4, len(TRAIN_HORIZONS)) deg C
    delta_std_eval: np.ndarray                # (4, len(HORIZONS)) deg C

    # Knowledge prior matrices:
    # For target p, 44 candidate edges = [other 3 targets (q != p)] + [41 exog cross cols]
    # W_state_kg: (4, 4) with diag=0; W_exog_kg: (4, 41)
    W_state_kg: np.ndarray
    W_exog_kg: np.ndarray


def _strong_engineering_prior_cols(comp_key: str) -> set[str]:
    """Return strong engineering prior cross-system column names (w_low=0.2) for comp_key."""
    cooling_water = set(CROSS_CANDIDATE_GROUPS["cooling_water"])
    oil_circ = {c for c in CROSS_CANDIDATE_GROUPS["oil_circulation"] if c in CLEAN_CROSS_COLS}
    motors = {c for c in CROSS_CANDIDATE_GROUPS["main_drive_motor"] if c in CLEAN_CROSS_COLS}
    reducers = {c for c in CROSS_CANDIDATE_GROUPS["main_drive_reducer"] if c in CLEAN_CROSS_COLS}
    inv_cool = {c for c in CROSS_CANDIDATE_GROUPS["inverter_cooling"] if c in CLEAN_CROSS_COLS}
    aux_tanks = {"L1区锚杆油箱温度", "L2区锚杆油箱温度", "机械手泵油箱温度"}

    if comp_key == "m1_motor":
        strong = cooling_water | motors | inv_cool | {"M1减速机温度"}
    elif comp_key == "m3_reducer":
        strong = cooling_water | reducers | motors | oil_circ | {"齿轮油箱温度"}
    elif comp_key == "gear_oil_tank":
        strong = cooling_water | oil_circ | reducers
    elif comp_key == "hydraulic_oil_tank":
        strong = cooling_water | aux_tanks
    else:
        raise ValueError(f"Unknown component key: {comp_key}")

    strong.discard(COMPONENT_CONFIG[comp_key]["target_col"])
    return strong


def build_krtd_feature_spec(dataset: ThermalForecastDataset) -> KRTDFeatureSpec:
    """Build Train-only feature scaling spec and knowledge prior matrices."""
    col_to_idx = {c: i for i, c in enumerate(dataset.feature_cols)}

    target_indices = [col_to_idx[c] for c in TARGET_COLS]
    water_in_idx = col_to_idx[CONTROL_WATER_COLS[0]]   # 内循环进水温度
    water_ext_idx = col_to_idx[CONTROL_WATER_COLS[1]]  # 外水进水温度
    water_out_idx = col_to_idx["内循环出水温度"]
    inner_flow_idx = col_to_idx["内循环流量"]
    outer_flow_idx = col_to_idx["外水进水流量"]
    excav_idx = col_to_idx["掘进状态"]

    unique_load_cols = list(ALL_LOCAL_LOAD_COLS)
    unique_load_indices = [col_to_idx[c] for c in unique_load_cols]
    load_col_to_local = {c: i for i, c in enumerate(unique_load_cols)}
    comp_load_local_idx = [
        [load_col_to_local[c] for c in COMPONENT_CONFIG[ck]["local_load_cols"]]
        for ck in COMPONENT_ORDER
    ]

    # Positive Train-only scales for load channels (95th percentile of clamped >=0 values)
    train_raw_concat = np.concatenate(dataset.train.seg_arrays_raw, axis=0)
    load_pos_scales = np.empty(len(unique_load_indices), dtype=np.float32)
    for li, f_idx in enumerate(unique_load_indices):
        vals = np.maximum(train_raw_concat[:, f_idx], 0.0)
        p95 = float(np.percentile(vals, 95))
        scale = p95 if p95 > 1e-3 else max(float(np.std(vals)), 1.0)
        load_pos_scales[li] = scale

    # 41 exogenous clean cross-system columns (45 CLEAN_CROSS_COLS minus 4 TARGET_COLS)
    target_set = set(TARGET_COLS)
    exog_cross_cols = [c for c in CLEAN_CROSS_COLS if c not in target_set]
    assert len(exog_cross_cols) == 41, f"Expected 41 exog cross cols, got {len(exog_cross_cols)}"
    exog_cross_indices = [col_to_idx[c] for c in exog_cross_cols]
    exog_cross_is_temp = np.array([c in TEMP_LIKE_COLS for c in exog_cross_cols], dtype=bool)

    train_target_mean = np.mean(train_raw_concat[:, target_indices], axis=0).astype(np.float32)
    train_water_mean = np.mean(
        train_raw_concat[:, [water_in_idx, water_ext_idx]], axis=0
    ).astype(np.float32)

    # Train delta_std for TRAIN_HORIZONS = [1, 5, 10, 15, 20, 30]
    n_tr = dataset.train.n_samples
    y_delta_tr = np.empty((n_tr, len(TARGET_COLS), len(TRAIN_HORIZONS)), dtype=np.float32)
    t_idx_arr = np.asarray(target_indices, dtype=np.int64)
    for i in range(n_tr):
        s_i = int(dataset.train.sample_seg_idx[i])
        t = int(dataset.train.sample_t[i])
        arr = dataset.train.seg_arrays_raw[s_i]
        yb = arr[t, t_idx_arr]
        for hi, h in enumerate(TRAIN_HORIZONS):
            y_delta_tr[i, :, hi] = arr[t + h, t_idx_arr] - yb
    delta_std_train = np.std(y_delta_tr, axis=0).astype(np.float32)
    delta_std_train = np.where(delta_std_train < 1e-6, 1.0, delta_std_train).astype(np.float32)

    # Build engineering knowledge prior matrix W_kg (w_low=0.2 for strong, w_high=1.0 for weak)
    W_state_kg = np.ones((4, 4), dtype=np.float32)
    np.fill_diagonal(W_state_kg, 0.0)
    W_exog_kg = np.ones((4, len(exog_cross_cols)), dtype=np.float32)

    for p, comp_key in enumerate(COMPONENT_ORDER):
        strong_cols = _strong_engineering_prior_cols(comp_key)
        for q, q_col in enumerate(TARGET_COLS):
            if q != p and q_col in strong_cols:
                W_state_kg[p, q] = 0.2
        for j, j_col in enumerate(exog_cross_cols):
            if j_col in strong_cols:
                W_exog_kg[p, j] = 0.2

    return KRTDFeatureSpec(
        target_indices=target_indices,
        water_in_idx=water_in_idx,
        water_ext_idx=water_ext_idx,
        water_out_idx=water_out_idx,
        inner_flow_idx=inner_flow_idx,
        outer_flow_idx=outer_flow_idx,
        excav_idx=excav_idx,
        unique_load_cols=unique_load_cols,
        unique_load_indices=unique_load_indices,
        load_pos_scales=load_pos_scales,
        comp_load_local_idx=comp_load_local_idx,
        exog_cross_cols=exog_cross_cols,
        exog_cross_indices=exog_cross_indices,
        exog_cross_is_temp=exog_cross_is_temp,
        train_target_mean=train_target_mean,
        train_water_mean=train_water_mean,
        delta_std_train=delta_std_train,
        delta_std_eval=dataset.delta_std.astype(np.float32),
        W_state_kg=W_state_kg,
        W_exog_kg=W_exog_kg,
    )


class KRTDWindowDataset(Dataset):
    """Pre-processed per-segment arrays for fast zero-leakage pure-forecasting slicing."""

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

        t_idx = np.asarray(spec.target_indices, dtype=np.int64)
        l_idx = np.asarray(spec.unique_load_indices, dtype=np.int64)
        e_idx = np.asarray(spec.exog_cross_indices, dtype=np.int64)

        self.seg_targets: list[np.ndarray] = []
        self.seg_water: list[np.ndarray] = []
        self.seg_cool: list[np.ndarray] = []
        self.seg_loads: list[np.ndarray] = []
        self.seg_exog: list[np.ndarray] = []

        for raw_arr, scaled_arr in zip(split.seg_arrays_raw, split.seg_arrays_scaled):
            # 1. Raw target temperatures in deg C: (T_s, 4)
            self.seg_targets.append(raw_arr[:, t_idx].astype(np.float32, copy=True))

            # 2. Raw control cooling water temps [T_in, T_ext] in deg C: (T_s, 2)
            water = raw_arr[:, [spec.water_in_idx, spec.water_ext_idx]].astype(np.float32, copy=True)
            self.seg_water.append(water)

            # 3. Cooling/regime features at anchor t: (T_s, 4)
            #    [z(内循环流量), z(外水进水流量), (内循环出水温度 - 内循环进水温度)/10, 掘进状态]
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

            # 4. Non-negative scaled local load channels: (T_s, 9)
            loads = np.maximum(raw_arr[:, l_idx], 0.0) / spec.load_pos_scales[None, :]
            self.seg_loads.append(loads.astype(np.float32))

            # 5. Shift-invariant exogenous cross-system features: (T_s, 41)
            #    Temperature cols -> (T_j - T_in) / 10.0; non-temp cols -> Train-standardized
            exog = scaled_arr[:, e_idx].astype(np.float32, copy=True)
            t_in_col = raw_arr[:, spec.water_in_idx : spec.water_in_idx + 1]
            temp_mask = spec.exog_cross_is_temp
            exog[:, temp_mask] = (
                raw_arr[:, e_idx[temp_mask]] - t_in_col
            ) / TEMP_DIFF_SCALE
            self.seg_exog.append(exog.astype(np.float32))

    def __len__(self) -> int:
        return self.split.n_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        s_i = int(self.split.sample_seg_idx[idx])
        t = int(self.split.sample_t[idx])
        t0 = t - self.history_len + 1

        t_hist = self.seg_targets[s_i][t0 : t + 1]      # (30, 4)
        w_anchor = self.seg_water[s_i][t]               # (2,)
        c_cool = self.seg_cool[s_i][t]                  # (4,)
        u_hist = self.seg_loads[s_i][t0 : t + 1]        # (30, 9)
        x_exog = self.seg_exog[s_i][t0 : t + 1]         # (30, 41)

        if self.is_train:
            # Multi-step targets for TRAIN_HORIZONS = [1, 5, 10, 15, 20, 30]
            yb = t_hist[-1]  # (4,)
            targets_s = self.seg_targets[s_i]
            y_delta = np.stack([targets_s[t + h] - yb for h in TRAIN_HORIZONS], axis=1)  # (4, 6)
            return (
                torch.from_numpy(t_hist),
                torch.from_numpy(w_anchor),
                torch.from_numpy(c_cool),
                torch.from_numpy(u_hist),
                torch.from_numpy(x_exog),
                torch.from_numpy(y_delta),
            )
        else:
            # Exact raw unimputed targets for evaluation HORIZONS = [5, 15, 30]
            y_delta_eval = self.split.y_delta[idx]  # (4, 3)
            return (
                torch.from_numpy(t_hist),
                torch.from_numpy(w_anchor),
                torch.from_numpy(c_cool),
                torch.from_numpy(u_hist),
                torch.from_numpy(x_exog),
                torch.from_numpy(y_delta_eval),
            )


class ComponentHeatModule(nn.Module):
    """Component-specific lagged non-negative heat generation Q_p(k).

    Guarantees Q_p = 0 strictly when effective load U_eff = 0:
      - All linear layers have bias=False
      - Activation SiLU(0) = 0
      - Output: g_p(s_k) * clamp(softplus(h) - ln(2), min=0)
    """

    def __init__(
        self,
        n_loads: int,
        use_lagged_load: bool,
        use_regime_heat_gate: bool,
        hidden_dim: int = 16,
    ) -> None:
        super().__init__()
        self.n_loads = n_loads
        self.use_lagged_load = use_lagged_load
        self.use_regime_heat_gate = use_regime_heat_gate

        if use_lagged_load:
            # Causal lag logits over tau in {0, 1, ..., 25}
            self.lag_logits = nn.Parameter(torch.zeros(n_loads, LOAD_KERNEL_LEN))

        # Strictly zero-at-zero mapping: h(0) == 0
        self.linear_direct = nn.Linear(n_loads, 1, bias=False)
        nn.init.uniform_(self.linear_direct.weight, 0.05, 0.15)
        self.mlp_fc1 = nn.Linear(n_loads, hidden_dim, bias=False)
        self.mlp_fc2 = nn.Linear(hidden_dim, 1, bias=False)
        nn.init.kaiming_uniform_(self.mlp_fc1.weight, a=math.sqrt(5))
        nn.init.zeros_(self.mlp_fc2.weight)  # starts as clean linear heat response

        if use_regime_heat_gate:
            # g_p(s) = 2 * sigmoid(w * s + b); initialized near 1.0 (w=0, b=0)
            self.gate_w = nn.Parameter(torch.tensor(0.0))
            self.gate_b = nn.Parameter(torch.tensor(0.0))

    def forward(self, u_buf: torch.Tensor, s_anchor: torch.Tensor) -> torch.Tensor:
        """Compute Q_p(k) for all 30 rollout steps.

        Args:
          u_buf:    (B, 59, D_p) causal load buffer [t-29..t, t..t]
          s_anchor: (B, 1) excavating regime proxy at anchor t
        Returns:
          q_seq:    (B, 30) non-negative heat generation rate (deg C / min)
        """
        if self.use_lagged_load:
            # Softmax weights over tau in {0, 1, ..., 25}
            weights = F.softmax(self.lag_logits, dim=-1)  # (D_p, 26)
            # Flip for conv1d so weight[..., 0] multiplies oldest (k - 25) and weight[..., -1] multiplies (k - 0)
            kernel = torch.flip(weights, dims=[-1]).unsqueeze(1)  # (D_p, 1, 26)
            # Slice indices [29 - 25 : 59] = [4 : 59] -> length 55; conv1d(len=55, k=26) -> len 30!
            # Output step m=0 uses buf[4..29] (t-25..t); step m=29 uses buf[33..58] (t+4..t+29)
            u_in = u_buf[:, 29 - LOAD_MAX_LAG :, :].transpose(1, 2)  # (B, D_p, 55)
            u_eff = F.conv1d(u_in, kernel, groups=self.n_loads).transpose(1, 2)  # (B, 30, D_p)
        else:
            # Instantaneous load at step k = t + m (indices 29..58)
            u_eff = u_buf[:, 29:, :]  # (B, 30, D_p)

        h = self.linear_direct(u_eff) + self.mlp_fc2(F.silu(self.mlp_fc1(u_eff)))  # (B, 30, 1)
        q_raw = torch.clamp(F.softplus(h.squeeze(-1)) - math.log(2.0), min=0.0)  # (B, 30)

        if self.use_regime_heat_gate:
            gate = 2.0 * torch.sigmoid(self.gate_w * s_anchor + self.gate_b)  # (B, 1)
            q_raw = q_raw * gate
        return q_raw


class KRTDNet(nn.Module):
    """KRTD-Net with ZOH exponential integration and M0-M5 ablation switches."""

    def __init__(
        self,
        cfg: KRTDConfig,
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

        # ------------------------------------------------------------------
        # 1. Effective equilibrium baseline b_p(t)
        # ------------------------------------------------------------------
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

        # ------------------------------------------------------------------
        # 2. Effective cooling rate k_p(c_t, s_t) > 0
        # ------------------------------------------------------------------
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

        # ------------------------------------------------------------------
        # 3. Component-specific lagged heat generation Q_p(k) >= 0
        # ------------------------------------------------------------------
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

        # ------------------------------------------------------------------
        # 4. Temperature-difference sparse cross-system coupling C_p(k)
        # ------------------------------------------------------------------
        if cfg.use_cross_coupling:
            # Target-to-target coupling (4x4, diagonal masked to 0)
            self.a_state = nn.Parameter(torch.zeros(self.n_comp, self.n_comp))
            self.theta_state = nn.Parameter(
                torch.zeros(self.n_comp, self.n_comp, self.n_cross_lags)
            )
            off_diag = 1.0 - torch.eye(self.n_comp, dtype=torch.float32)
            self.register_buffer("state_mask", off_diag)

            # Exogenous cross-system coupling (4 x 41)
            self.a_exog = nn.Parameter(torch.zeros(self.n_comp, self.n_exog))
            self.theta_exog = nn.Parameter(
                torch.zeros(self.n_comp, self.n_exog, self.n_cross_lags)
            )

            # Build knowledge penalty weight buffers W_state (4, 4) and W_exog (4, 41)
            w_state, w_exog = self._build_kg_weights(cfg, spec, seed)
            self.register_buffer("W_state", torch.from_numpy(w_state))
            self.register_buffer("W_exog", torch.from_numpy(w_exog))

    @staticmethod
    def _build_kg_weights(
        cfg: KRTDConfig,
        spec: KRTDFeatureSpec,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        if cfg.kg_mode == "uniform":
            w_s = np.ones((4, 4), dtype=np.float32)
            np.fill_diagonal(w_s, 0.0)
            w_e = np.ones((4, len(spec.exog_cross_cols)), dtype=np.float32)
            return w_s, w_e

        # Map spec's 0.2/1.0 to cfg.w_low / cfg.w_high
        w_s = np.where(spec.W_state_kg < 0.5, cfg.w_low, cfg.w_high).astype(np.float32)
        np.fill_diagonal(w_s, 0.0)
        w_e = np.where(spec.W_exog_kg < 0.5, cfg.w_low, cfg.w_high).astype(np.float32)

        if cfg.kg_mode == "knowledge":
            return w_s, w_e

        if cfg.kg_mode == "mismatched":
            # Row-wise random permutation over all 44 candidate edges per component,
            # preserving the EXACT count of w_low vs w_high entries per component.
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
        """Compute b_p(t) of shape (B, 4) in deg C."""
        if self.cfg.use_cooling_baseline:
            beta1 = F.softplus(self.b_beta1_raw)  # (4,) >= 0
            beta2 = F.softplus(self.b_beta2_raw)  # (4,) >= 0
            return (
                self.b_alpha.unsqueeze(0)
                + w_anchor[:, 0:1] * beta1.unsqueeze(0)
                + w_anchor[:, 1:2] * beta2.unsqueeze(0)
            )
        return self.b_const.unsqueeze(0).expand(w_anchor.shape[0], -1)

    def compute_cooling_rate(self, c_cool: torch.Tensor) -> torch.Tensor:
        """Compute k_p(c_t, s_t) > 0 of shape (B, 4) in min^-1."""
        if self.cfg.use_regime_cooling:
            mod = torch.cat([net(c_cool) for net in self.k_nets], dim=1)  # (B, 4)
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
        u_hist: torch.Tensor,
        x_exog: torch.Tensor,
    ) -> torch.Tensor:
        """Pure-prediction 30-step ZOH rollout from anchor t to t + 30.

        Args:
          t_hist:   (B, 30, 4) historical target temperatures [t-29..t] (deg C)
          w_anchor: (B, 2)     [T_in(t), T_ext(t)] (deg C)
          c_cool:   (B, 4)     cooling & regime anchor features
          u_hist:   (B, 30, 9) historical non-negative scaled local loads [t-29..t]
          x_exog:   (B, 30, 41) historical shift-invariant exog cross features [t-29..t]
        Returns:
          z_pred:   (B, 30, 4) predicted temperatures for [t+1..t+30] (deg C)
        """
        B = t_hist.shape[0]
        H = MAX_HORIZON  # 30 steps

        # 1. Equilibrium baseline b_p(t) and cooling rate k_p(c_t, s_t) (frozen over rollout)
        b_p = self.compute_baseline(w_anchor)      # (B, 4)
        k_p = self.compute_cooling_rate(c_cool)    # (B, 4)
        decay = torch.exp(-k_p)                    # (B, 4), dt = 1.0 min
        one_minus_decay = 1.0 - decay              # (B, 4)

        # 2. Vectorized causal load buffer [t-29..t, t..t] (len 59) -> Q_p (B, 30, 4)
        u_frozen = u_hist[:, -1:, :].expand(-1, H - 1, -1)  # (B, 29, 9)
        u_buf_all = torch.cat([u_hist, u_frozen], dim=1)    # (B, 59, 9)
        s_anchor = c_cool[:, 3:4]                           # (B, 1) excavating state

        q_list = []
        for p in range(self.n_comp):
            u_buf_p = u_buf_all[:, :, self.comp_load_local_idx[p]]  # (B, 59, D_p)
            q_list.append(self.heat_modules[p](u_buf_p, s_anchor))  # (B, 30)
        q_seq = torch.stack(q_list, dim=-1)  # (B, 30, 4)

        # 3. Vectorized exogenous cross-system coupling C_exog (B, 30, 4)
        if self.cfg.use_cross_coupling:
            x_frozen = x_exog[:, -1:, :].expand(-1, H - 1, -1)  # (B, 29, 41)
            x_buf = torch.cat([x_exog, x_frozen], dim=1)        # (B, 59, 41)

            # Gather lagged slices for all 30 steps simultaneously: (B, 30, 41, n_lags)
            lagged_slices = [x_buf[:, 29 - lag : 59 - lag, :] for lag in CROSS_LAGS]
            x_lagged = torch.stack(lagged_slices, dim=-1)  # (B, 30, 41, 6)

            pi_exog = F.softmax(self.theta_exog, dim=-1)          # (4, 41, 6)
            w_exog_eff = self.a_exog.unsqueeze(-1) * pi_exog      # (4, 41, 6)
            c_exog_seq = torch.einsum("btjl,pjl->btp", x_lagged, w_exog_eff)  # (B, 30, 4)

            # Dynamic target-to-target coupling weights
            a_state_eff = self.a_state * self.state_mask           # (4, 4)
            pi_state = F.softmax(self.theta_state, dim=-1)         # (4, 4, 6)
            w_state_eff = a_state_eff.unsqueeze(-1) * pi_state     # (4, 4, 6)

            # Maintain causal state history list (length 30 -> 60) for dynamic z_q(k - tau)
            state_hist: list[torch.Tensor] = [t_hist[:, i, :] for i in range(t_hist.shape[1])]
        else:
            c_exog_seq = None
            w_state_eff = None
            state_hist = []

        # 4. 30-step ZOH exponential integration loop
        z = t_hist[:, -1, :]  # (B, 4) = T(t)
        preds: list[torch.Tensor] = []

        for m in range(H):
            q_m = q_seq[:, m, :]  # (B, 4)
            if self.cfg.use_cross_coupling:
                # k = t + m corresponds to index (29 + m) in state_hist
                k_idx = 29 + m
                # Stack z_q(k - tau) for tau in CROSS_LAGS: (B, 4, 6)
                z_lagged = torch.stack(
                    [state_hist[k_idx - lag] for lag in CROSS_LAGS], dim=-1
                )
                # Driving temp diff: (z_q(k - tau) - z_p(k)) / 10.0 -> (B, 4_p, 4_q, 6_l)
                diff_pq = (z_lagged.unsqueeze(1) - z.unsqueeze(2).unsqueeze(3)) / TEMP_DIFF_SCALE
                c_state_m = (diff_pq * w_state_eff.unsqueeze(0)).sum(dim=(2, 3))  # (B, 4)
                c_m = c_exog_seq[:, m, :] + c_state_m
            else:
                c_m = 0.0

            z_eq = b_p + (q_m + c_m) / k_p
            z = decay * z + one_minus_decay * z_eq
            preds.append(z)
            if self.cfg.use_cross_coupling:
                state_hist.append(z)

        return torch.stack(preds, dim=1)  # (B, 30, 4)

    @torch.no_grad()
    def export_physics_summary(self) -> dict[str, Any]:
        """Export interpretable learned thermal parameters and top sparse edges."""
        summary: dict[str, Any] = {}
        k_base = (F.softplus(self.k_base_raw) + 1e-4).detach().cpu().numpy()
        tau_base = 1.0 / k_base

        comp_info: dict[str, Any] = {}
        for p, ck in enumerate(COMPONENT_ORDER):
            info: dict[str, Any] = {
                "label_cn": COMPONENT_CONFIG[ck]["label_cn"],
                "tau_base_min": round(float(tau_base[p]), 2),
                "k_base_per_min": round(float(k_base[p]), 5),
            }
            if self.cfg.use_cooling_baseline:
                info["b_alpha"] = round(float(self.b_alpha[p].item()), 3)
                info["b_beta_in"] = round(float(F.softplus(self.b_beta1_raw[p]).item()), 4)
                info["b_beta_ext"] = round(float(F.softplus(self.b_beta2_raw[p]).item()), 4)
            else:
                info["b_const"] = round(float(self.b_const[p].item()), 3)

            if self.cfg.use_lagged_load:
                w_lag = F.softmax(self.heat_modules[p].lag_logits, dim=-1).detach().cpu().numpy()
                lags = np.arange(LOAD_KERNEL_LEN, dtype=np.float32)
                load_names = COMPONENT_CONFIG[ck]["local_load_cols"]
                info["load_lags"] = {
                    lname: {
                        "peak_lag_min": int(np.argmax(w_lag[di])),
                        "mean_lag_min": round(float(np.sum(w_lag[di] * lags)), 2),
                    }
                    for di, lname in enumerate(load_names)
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
                                "prior_w": round(float(w_s[q]), 2),
                            }
                        )
                for j, j_col in enumerate(self.spec.exog_cross_cols):
                    edges.append(
                        {
                            "source": j_col,
                            "weight": float(a_e[j]),
                            "abs_weight": float(abs(a_e[j])),
                            "peak_lag_min": int(CROSS_LAGS[int(np.argmax(pi_e[j]))]),
                            "prior_w": round(float(w_e[j]), 2),
                        }
                    )
                edges.sort(key=lambda e: e["abs_weight"], reverse=True)
                n_active = sum(1 for e in edges if e["abs_weight"] > 1e-2)
                info["n_active_edges_gt_1e2"] = n_active
                info["top_edges"] = [
                    {
                        "source": e["source"],
                        "weight": round(e["weight"], 4),
                        "peak_lag_min": e["peak_lag_min"],
                        "prior_w": e["prior_w"],
                    }
                    for e in edges[:6]
                ]

            comp_info[ck] = info

        summary["components"] = comp_info
        return summary


@torch.no_grad()
def _evaluate_loader(
    model: KRTDNet,
    loader: DataLoader,
    delta_std_eval_t: torch.Tensor,
    eval_h_indices: list[int],
    device: torch.device,
) -> tuple[np.ndarray, float]:
    """Evaluate model on Val or Test loader strictly on HORIZONS = [5, 15, 30]."""
    model.eval()
    criterion = nn.SmoothL1Loss(beta=0.5, reduction="sum")
    preds = []
    total_loss = 0.0
    total_elems = 0

    for t_hist, w_anchor, c_cool, u_hist, x_exog, y_delta_eval in loader:
        t_hist = t_hist.to(device)
        w_anchor = w_anchor.to(device)
        c_cool = c_cool.to(device)
        u_hist = u_hist.to(device)
        x_exog = x_exog.to(device)
        y_delta_eval = y_delta_eval.to(device)  # (B, 4, 3)

        z_rollout = model(t_hist, w_anchor, c_cool, u_hist, x_exog)  # (B, 30, 4)
        z_eval = z_rollout[:, eval_h_indices, :].transpose(1, 2)     # (B, 4, 3)
        pred_delta = z_eval - t_hist[:, -1, :].unsqueeze(-1)         # (B, 4, 3)

        pred_norm = pred_delta / delta_std_eval_t
        true_norm = y_delta_eval / delta_std_eval_t
        total_loss += float(criterion(pred_norm, true_norm).item())
        total_elems += y_delta_eval.numel()
        preds.append(z_eval.cpu().numpy())

    y_pred = np.concatenate(preds, axis=0).astype(np.float32)  # (N, 4, 3)
    return y_pred, total_loss / max(total_elems, 1)


def train_krtd_single_seed(
    cfg: KRTDConfig,
    dataset: ThermalForecastDataset,
    spec: KRTDFeatureSpec,
    tr_ds: KRTDWindowDataset,
    va_ds: KRTDWindowDataset,
    te_ds: KRTDWindowDataset,
    seed: int,
    batch_size: int = 512,
    max_epochs: int = 30,
    patience: int = 7,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train one KRTD-Net variant for one random seed with 2023 Val early stopping."""
    _set_seed(seed)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    g = torch.Generator()
    g.manual_seed(seed)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False, generator=g)
    va_loader = DataLoader(va_ds, batch_size=1024, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=1024, shuffle=False)

    model = KRTDNet(cfg=cfg, spec=spec, seed=seed).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs, eta_min=1e-4
    )
    criterion = nn.SmoothL1Loss(beta=0.5)

    train_h_indices = [h - 1 for h in TRAIN_HORIZONS]
    eval_h_indices = [h - 1 for h in HORIZONS]
    delta_std_tr_t = torch.from_numpy(spec.delta_std_train).to(device).unsqueeze(0)   # (1, 4, 6)
    delta_std_ev_t = torch.from_numpy(spec.delta_std_eval).to(device).unsqueeze(0)    # (1, 4, 3)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_pred_loss_sum = 0.0
        tr_reg_loss_sum = 0.0
        tr_n = 0

        for t_hist, w_anchor, c_cool, u_hist, x_exog, y_delta_tr in tr_loader:
            t_hist = t_hist.to(device)
            w_anchor = w_anchor.to(device)
            c_cool = c_cool.to(device)
            u_hist = u_hist.to(device)
            x_exog = x_exog.to(device)
            y_delta_tr = y_delta_tr.to(device)  # (B, 4, 6)

            optimizer.zero_grad(set_to_none=True)
            z_rollout = model(t_hist, w_anchor, c_cool, u_hist, x_exog)  # (B, 30, 4)
            z_sup = z_rollout[:, train_h_indices, :].transpose(1, 2)     # (B, 4, 6)
            pred_delta = z_sup - t_hist[:, -1, :].unsqueeze(-1)          # (B, 4, 6)

            pred_loss = criterion(pred_delta / delta_std_tr_t, y_delta_tr / delta_std_tr_t)
            kg_loss = model.compute_kg_loss()
            reg_term = cfg.lambda_kg * kg_loss
            loss = pred_loss + reg_term

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            bs = t_hist.shape[0]
            tr_pred_loss_sum += float(pred_loss.item()) * bs
            tr_reg_loss_sum += float(reg_term.item()) * bs
            tr_n += bs

        scheduler.step()
        tr_pred_loss = tr_pred_loss_sum / max(tr_n, 1)
        tr_reg_loss = tr_reg_loss_sum / max(tr_n, 1)

        _, va_loss = _evaluate_loader(model, va_loader, delta_std_ev_t, eval_h_indices, device)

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
                f"tr_pred={tr_pred_loss:.4f} | reg_loss={tr_reg_loss:.5f} | "
                f"va_loss={va_loss:.4f} | best={best_val_loss:.4f} (ep {best_epoch})"
            )
        if no_improve >= patience:
            print(
                f"  [{cfg.name} seed={seed}] Early stopping at epoch {epoch} (best ep {best_epoch})."
            )
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    y_pred_test, _ = _evaluate_loader(model, te_loader, delta_std_ev_t, eval_h_indices, device)
    final_reg = float((cfg.lambda_kg * model.compute_kg_loss()).item())
    physics_summary = model.export_physics_summary()

    seed_meta: dict[str, Any] = {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 5),
        "final_reg_loss": round(final_reg, 5),
        "n_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "elapsed_sec": round(time.time() - t0, 2),
        "device": str(device),
        "physics": physics_summary,
    }
    return y_pred_test, seed_meta


def run_krtd_variant(
    cfg: KRTDConfig,
    dataset: ThermalForecastDataset,
    spec: KRTDFeatureSpec,
    tr_ds: KRTDWindowDataset,
    va_ds: KRTDWindowDataset,
    te_ds: KRTDWindowDataset,
    seeds: list[int] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train one KRTD-Net ablation variant across 3 random seeds."""
    seeds = list(seeds or GRU_SEEDS)
    t_all = time.time()
    seed_preds = []
    seed_metas = []

    for seed in seeds:
        print(f"[{cfg.name}] Training seed={seed} ...")
        yp, sm = train_krtd_single_seed(
            cfg=cfg,
            dataset=dataset,
            spec=spec,
            tr_ds=tr_ds,
            va_ds=va_ds,
            te_ds=te_ds,
            seed=seed,
        )
        seed_preds.append(yp)
        seed_metas.append(sm)

    y_pred_seeds = np.stack(seed_preds, axis=0)  # (S, N_test, 4, 3)
    meta = {
        "name": cfg.name,
        "slug": cfg.slug,
        "seeds": seeds,
        "per_seed": seed_metas,
        "elapsed_sec": round(time.time() - t_all, 2),
    }
    print(f"[{cfg.name}] Finished {len(seeds)} seeds in {meta['elapsed_sec']:.1f}s.")
    return y_pred_seeds, meta
