"""Global experiment configuration for KRTD-Net formal experiments.

Matches the audited TBM10 data contract established in pilot_krtd Exp 01-03:
- 233 qualified active 1-minute resampled segments (2023: 113, 2024: 120)
- Excludes 2 TBM9 overlapping CSV files
- Masks out-of-range temperature/load sentinel values
- Excludes 8 audited faulty/dropout columns
- Strict temporal split: 2023 first 85% Train (96 segs), last 15% Val (17 segs), 2024 Test (120 segs)
- Pure Forecasting Mode: L = 30 min history -> H in {5, 15, 30} min targets
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

# Paths
EXP_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EXP_ROOT.parent
RAW_ROOT = REPO_ROOT / "TBMData" / "TBMData"
CACHE_DIR = EXP_ROOT / "cache"
RESULTS_DIR = EXP_ROOT / "results"
PER_SEG_DIR = RESULTS_DIR / "per_segment"
PRED_DIR = RESULTS_DIR / "predictions"

# Quarantined TBM9 overlap files (excluded in Exp 01-03)
QUARANTINED_FILES = {
    ("TBM10-2023-6f-伯舒拉岭左线", "tbm_data (31).csv"),
    ("TBM10-2023-6f-伯舒拉岭左线", "tbm_data (32).csv"),
}

# Target components (ordered) and Exp 02 confirmed priority load proxies
COMPONENT_ORDER = [
    "m1_motor",
    "m3_reducer",
    "gear_oil_tank",
    "hydraulic_oil_tank",
]

COMPONENT_CONFIG: dict[str, dict[str, Any]] = {
    "m1_motor": {
        "target_col": "M1电机温度",
        "label_cn": "M1 电机",
        "subsystem_group": "main_drive_motor",
        "local_load_cols": ["M1电机电流", "M1电机扭矩", "刀盘扭矩"],
    },
    "m3_reducer": {
        "target_col": "M3减速机温度",
        "label_cn": "M3 减速机",
        "subsystem_group": "main_drive_reducer",
        "local_load_cols": ["M3电机扭矩", "M3电机电流", "刀盘扭矩"],
    },
    "gear_oil_tank": {
        "target_col": "齿轮油箱温度",
        "label_cn": "齿轮油箱",
        "subsystem_group": "gear_oil",
        "local_load_cols": ["刀盘扭矩", "推力"],
    },
    "hydraulic_oil_tank": {
        "target_col": "液压油箱温度",
        "label_cn": "液压油箱",
        "subsystem_group": "hydraulic_oil",
        "local_load_cols": ["推力", "推进泵压力", "辅助系统压力", "撑靴泵压力"],
    },
}

TARGET_COLS = [COMPONENT_CONFIG[k]["target_col"] for k in COMPONENT_ORDER]
CONTROL_WATER_COLS = ["内循环进水温度", "外水进水温度"]

# Candidate cross-system variables grouped by physical subsystem (from Exp 03)
CROSS_CANDIDATE_GROUPS: dict[str, list[str]] = {
    "main_drive_motor": [f"M{i}电机温度" for i in range(1, 15)],
    "main_drive_reducer": [f"M{i}减速机温度" for i in range(1, 15)],
    "oil_tank_target": ["齿轮油箱温度", "液压油箱温度"],
    "cooling_water": [
        "内循环出水温度",
        "内循环流量",
        "内循环压力",
        "外水进水流量",
        "冷水箱温度",
        "冷水泵进水温度",
        "热水箱温度",
    ],
    "inverter_cooling": [
        "变频器出水温度",
        "变频器流量",
        "1#变频柜内部水温度",
        "2#变频柜内部水温度",
    ],
    "oil_circulation": [
        "回油流量",
        "回油温度",
        "齿轮1#油泵压力",
    ],
    "seal_and_aux_tank": [
        "内密封1#温度",
        "内密封2#温度",
        "内密封3#温度",
        "内密封4#温度",
        "内密封5#温度",
        "内密封6#温度",
        "L1区锚杆油箱温度",
        "L2区锚杆油箱温度",
        "机械手泵油箱温度",
    ],
}

ALL_CROSS_CANDIDATES: list[str] = [
    col for cols in CROSS_CANDIDATE_GROUPS.values() for col in cols
]

# 8 audited faulty / zero-dropout columns from Exp 03
EXCLUDED_FAULT_COLS: set[str] = {
    # 4 full-scale / sentinel fault columns
    "M3电机温度",      # 655.34
    "回油温度",        # -9999.0
    "内密封5#温度",    # -9999.0
    "内密封6#温度",    # -9999.0
    # 4 temperature zero-dropout > 3% columns
    "内密封1#温度",    # 98.3% zeros
    "M14减速机温度",   # 18.0% zeros
    "内密封2#温度",    # 9.7% zeros
    "M13减速机温度",   # 8.6% zeros
}

# 45 healthy cross-system columns (deterministic order)
CLEAN_CROSS_COLS: list[str] = [
    c for c in ALL_CROSS_CANDIDATES if c not in EXCLUDED_FAULT_COLS
]

# All unique local load columns across the 4 components
ALL_LOCAL_LOAD_COLS: list[str] = list(
    dict.fromkeys(
        c for k in COMPONENT_ORDER for c in COMPONENT_CONFIG[k]["local_load_cols"]
    )
)

# Columns required when loading raw CSVs (needed for segment filtering + features)
RAW_REQUIRED_COLS: list[str] = sorted(
    set(
        ["运行时间-time", "掘进状态", "刀盘扭矩", "推力", "推进速度"]
        + CONTROL_WATER_COLS
        + TARGET_COLS
        + ALL_LOCAL_LOAD_COLS
        + CLEAN_CROSS_COLS
    )
)

# Unified model input feature columns (strictly clean, deterministic order)
# Order: 4 targets -> 2 control water -> excav state -> local load cols -> remaining clean cross cols
MODEL_FEATURE_COLS: list[str] = list(
    dict.fromkeys(
        TARGET_COLS
        + CONTROL_WATER_COLS
        + ["掘进状态"]
        + ALL_LOCAL_LOAD_COLS
        + CLEAN_CROSS_COLS
    )
)

TEMP_LIKE_COLS: set[str] = {
    c for c in RAW_REQUIRED_COLS if "温度" in c
}

# Active segment extraction thresholds (exact match with Exp 02 / Exp 03)
MAX_GAP_SECONDS = 60.0
MIN_SEG_MINUTES = 60
MIN_EXCAV_RATIO = 0.20
MIN_TORQUE_STD = 50.0
MIN_THRUST_STD = 200.0

# Split & Forecasting task settings
TRAIN_RATIO_2023 = 0.85  # 96 Train / 17 Val out of 113 segments in 2023
HISTORY_LEN = 30         # L = 30 min: [t - 29, ..., t]
HORIZONS = [5, 15, 30]   # H in {5, 15, 30} min
MAX_HORIZON = max(HORIZONS)

# Regime integer codes (post-hoc evaluation only, never used as future inputs)
REGIME_SHUTDOWN = 0
REGIME_EXCAVATING = 1
REGIME_TRANSITION = 2

REGIME_NAMES = {
    REGIME_SHUTDOWN: "shutdown",
    REGIME_EXCAVATING: "excavating",
    REGIME_TRANSITION: "transition",
}

# Random seeds for deep baselines (B2 GRU)
GRU_SEEDS = [42, 1024, 2025]
