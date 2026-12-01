"""Lightweight data inspection script for TBM10 raw monitoring CSV files.

Scans TBM10 directories under TBMData/TBMData/, collects per-file metadata,
column schemas, timestamp formats, sampling intervals, missingness statistics,
and preliminary column categorizations for KRTD-Net pilot experiments.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = REPO_ROOT / "TBMData" / "TBMData"
OUT_DIR = Path(__file__).resolve().parent / "results"
QUARANTINE_CSV = REPO_ROOT / "analysis" / "outputs" / "quarantined_files.csv"

CANDIDATE_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030", "gbk")


def detect_encoding_and_header(path: Path) -> tuple[str, list[str], list[str]]:
    """Detect file encoding and return (encoding, header, first_data_row)."""
    for enc in CANDIDATE_ENCODINGS:
        try:
            with path.open("r", encoding=enc, newline="") as f:
                reader = csv.reader(f)
                header = next(reader, [])
                first_row = next(reader, [])
            if header:
                return enc, [c.strip() for c in header], first_row
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("unknown", b"", 0, 1, f"Could not decode {path}")


def find_time_column(columns: list[str]) -> str | None:
    """Identify the timestamp column from headers."""
    for col in columns:
        low = col.lower()
        if "time" in low or "时间" in col or "日期" in col:
            return col
    return columns[0] if columns else None


def infer_time_format_pattern(samples: list[str]) -> str:
    """Summarize raw timestamp string patterns."""
    patterns = Counter()
    for s in samples:
        s = str(s).strip()
        if not s or s.lower() == "nan":
            continue
        pat = re.sub(r"\d", "D", s)
        patterns[pat] += 1
    if not patterns:
        return "unknown"
    return "; ".join(f"{p} (n={c})" for p, c in patterns.most_common(3))


def categorize_columns(all_columns: list[str]) -> dict[str, Any]:
    """Heuristically categorize TBM10 columns for KRTD-Net."""
    target_temp_candidates = {
        "hydraulic_oil_tank_temp": [],
        "gear_oil_tank_temp": [],
        "m1_motor_temp": [],
        "m3_reducer_temp": [],
        "other_temp_columns": [],
    }
    load_proxy_cols = []
    cooling_flow_cols = []
    regime_state_cols = []

    for col in all_columns:
        # 1. Temperature columns
        if "温度" in col or "温" in col:
            matched = False
            if "液压油" in col and ("油箱" in col or "箱" in col or "温度" in col):
                target_temp_candidates["hydraulic_oil_tank_temp"].append(col)
                matched = True
            if "齿轮油" in col and ("油箱" in col or "箱" in col or "温度" in col):
                target_temp_candidates["gear_oil_tank_temp"].append(col)
                matched = True
            if (
                re.search(r"(1#|1号|电机1|马达1|M1)", col, re.IGNORECASE)
                and ("电机" in col or "主驱" in col or "马达" in col)
            ):
                target_temp_candidates["m1_motor_temp"].append(col)
                matched = True
            if (
                re.search(r"(3#|3号|减速机3|减速器3|M3)", col, re.IGNORECASE)
                and ("减速" in col or "齿轮箱" in col or "主驱" in col)
            ):
                target_temp_candidates["m3_reducer_temp"].append(col)
                matched = True
            if not matched:
                target_temp_candidates["other_temp_columns"].append(col)

        # 2. Load proxy columns
        if any(
            kw in col
            for kw in (
                "推力",
                "推进力",
                "扭矩",
                "转矩",
                "刀盘转速",
                "刀盘速度",
                "推进速度",
                "贯入度",
                "主驱动电机",
                "刀盘平均电流",
                "主驱",
                "功率",
                "推进压力",
                "推进泵",
                "撑靴",
            )
        ):
            if "温度" not in col and "冷却" not in col and "水" not in col and "油" not in col:
                load_proxy_cols.append(col)

        # 3. Cooling & flow columns
        if any(
            kw in col
            for kw in (
                "冷却",
                "流量",
                "水箱",
                "水温",
                "水压",
                "冷水",
                "热水",
                "喷水",
                "冲洗水",
                "水冷",
                "散热",
                "制冷",
                "风机",
                "风扇",
                "换热",
            )
        ):
            cooling_flow_cols.append(col)

        # 4. Regime / operating state columns
        if any(kw in col for kw in ("状态", "模式", "掘进", "正转", "反转", "启动", "运行")):
            if "时间" not in col:
                regime_state_cols.append(col)

    return {
        "target_temp_candidates": target_temp_candidates,
        "load_proxy_columns": load_proxy_cols,
        "cooling_flow_columns": cooling_flow_cols,
        "regime_state_columns": regime_state_cols,
    }


def load_quarantined_set() -> set[str]:
    """Load quarantined relative file paths if available."""
    if not QUARANTINE_CSV.exists():
        return set()
    df = pd.read_csv(QUARANTINE_CSV)
    for col in ("file", "path", "rel_path", "filename"):
        if col in df.columns:
            return set(df[col].astype(str).str.replace("\\", "/", regex=False))
    return set()


def inspect_tbm10() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tbm10_dirs = sorted(p for p in RAW_ROOT.glob("TBM10*") if p.is_dir())
    if not tbm10_dirs:
        raise FileNotFoundError(f"No TBM10* directories found under {RAW_ROOT}")

    quarantined = load_quarantined_set()

    schema_to_id: dict[tuple[str, ...], int] = {}
    schemas: list[dict[str, Any]] = []
    file_records: list[dict[str, Any]] = []

    col_total_rows: Counter[str] = Counter()
    col_missing_rows: Counter[str] = Counter()
    dir_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "files": 0,
            "size_bytes": 0,
            "rows": 0,
            "time_min": None,
            "time_max": None,
            "interval_counts": Counter(),
            "gaps_gt_60s": 0,
            "invalid_time": 0,
            "dup_time": 0,
            "quarantined_files": 0,
        }
    )

    all_col_order: list[str] = []
    all_col_set: set[str] = set()
    time_format_samples: list[str] = []

    # First pass: scan every file for size, rows, schema, timestamps, missingness
    csv_files = []
    for d in tbm10_dirs:
        for f in sorted(d.glob("*.csv")):
            csv_files.append((d.name, f))

    print(f"Found {len(csv_files)} CSV files across {[d.name for d in tbm10_dirs]}")

    for idx, (dir_name, csv_path) in enumerate(csv_files, 1):
        size_bytes = csv_path.stat().st_size
        enc, header, first_row = detect_encoding_and_header(csv_path)
        header_tuple = tuple(header)
        if header_tuple not in schema_to_id:
            sid = len(schemas)
            schema_to_id[header_tuple] = sid
            schemas.append({"schema_id": sid, "num_columns": len(header), "columns": header})
        else:
            sid = schema_to_id[header_tuple]

        for c in header:
            if c not in all_col_set:
                all_col_set.add(c)
                all_col_order.append(c)

        time_col = find_time_column(header)

        # Read with pandas (low_memory=False avoided by reading as string/object only for missingness or chunked)
        # Reading full single CSV (typically 2-15MB) is very fast and lightweight in pandas
        df = pd.read_csv(csv_path, encoding=enc, low_memory=False)
        df.columns = [str(c).strip() for c in df.columns]
        n_rows = len(df)

        # Missing counts per column
        na_counts = df.isna().sum()
        for c, na_cnt in na_counts.items():
            col_total_rows[c] += n_rows
            col_missing_rows[c] += int(na_cnt)

        # Time column inspection
        t_min_str = t_max_str = None
        invalid_t = 0
        dup_t = 0
        mode_dt = median_dt = None
        gaps_gt_60 = 0
        if time_col and time_col in df.columns and n_rows > 0:
            raw_t = df[time_col].astype(str)
            if len(time_format_samples) < 500:
                time_format_samples.extend(raw_t.head(3).tolist())
            ts = pd.to_datetime(raw_t, errors="coerce")
            invalid_t = int(ts.isna().sum())
            valid_ts = ts.dropna()
            if len(valid_ts) > 0:
                t_min = valid_ts.min()
                t_max = valid_ts.max()
                t_min_str = t_min.strftime("%Y-%m-%d %H:%M:%S")
                t_max_str = t_max.strftime("%Y-%m-%d %H:%M:%S")
                dup_t = int(valid_ts.duplicated().sum())
                diffs = valid_ts.sort_values().diff().dt.total_seconds().dropna()
                pos_diffs = diffs[diffs > 0]
                if len(pos_diffs) > 0:
                    rounded = pos_diffs.round(1)
                    vc = rounded.value_counts()
                    mode_dt = float(vc.index[0])
                    median_dt = float(pos_diffs.median())
                    gaps_gt_60 = int((pos_diffs > 60).sum())
                    for k, v in vc.head(10).items():
                        dir_stats[dir_name]["interval_counts"][float(k)] += int(v)

        rel_str = str(csv_path.relative_to(REPO_ROOT)).replace("\\", "/")
        is_quarantined = any(q.endswith(csv_path.name) and dir_name in q for q in quarantined)

        file_records.append(
            {
                "directory": dir_name,
                "filename": csv_path.name,
                "size_bytes": size_bytes,
                "size_mb": round(size_bytes / (1024 * 1024), 3),
                "rows": n_rows,
                "num_columns": len(header),
                "schema_id": sid,
                "encoding": enc,
                "time_col": time_col,
                "time_min": t_min_str,
                "time_max": t_max_str,
                "invalid_time": invalid_t,
                "duplicate_time": dup_t,
                "interval_mode_s": mode_dt,
                "interval_median_s": median_dt,
                "gaps_gt_60s": gaps_gt_60,
                "file_missing_rate_pct": round(100.0 * float(na_counts.sum()) / max(1, n_rows * len(header)), 4),
                "quarantined": is_quarantined,
            }
        )

        ds = dir_stats[dir_name]
        ds["files"] += 1
        ds["size_bytes"] += size_bytes
        ds["rows"] += n_rows
        ds["gaps_gt_60s"] += gaps_gt_60
        ds["invalid_time"] += invalid_t
        ds["dup_time"] += dup_t
        if is_quarantined:
            ds["quarantined_files"] += 1
        if t_min_str and (ds["time_min"] is None or t_min_str < ds["time_min"]):
            ds["time_min"] = t_min_str
        if t_max_str and (ds["time_max"] is None or t_max_str > ds["time_max"]):
            ds["time_max"] = t_max_str

        if idx % 50 == 0 or idx == len(csv_files):
            print(f"Processed {idx}/{len(csv_files)} files...")

    # Save per-file CSV
    files_df = pd.DataFrame(file_records)
    files_df.to_csv(OUT_DIR / "tbm10_files_summary.csv", index=False, encoding="utf-8-sig")

    # Column-level missingness table
    total_all_rows = int(files_df["rows"].sum())
    col_stats_rows = []
    for c in all_col_order:
        present_rows = col_total_rows[c]
        na_rows = col_missing_rows[c]
        absent_rows = total_all_rows - present_rows
        col_stats_rows.append(
            {
                "column": c,
                "present_rows": present_rows,
                "na_in_present_rows": na_rows,
                "absent_file_rows": absent_rows,
                "overall_missing_rate_pct": round(100.0 * (na_rows + absent_rows) / max(1, total_all_rows), 4),
            }
        )
    col_stats_df = pd.DataFrame(col_stats_rows)
    col_stats_df.to_csv(OUT_DIR / "tbm10_columns_missingness.csv", index=False, encoding="utf-8-sig")

    # Categorize columns
    categories = categorize_columns(all_col_order)

    # Second lightweight pass: compute value quantiles on key candidate columns using a 10-file strided sample
    # across both 2023 and 2024 to help user confirm units & shutdown thresholds quickly
    key_cols = []
    for lst in categories["target_temp_candidates"].values():
        key_cols.extend(lst)
    # Add top core load & state columns
    core_load_kws = ("总推力", "总推进力", "推力", "刀盘转矩", "刀盘扭矩", "刀盘速度", "刀盘转速", "推进速度", "贯入度", "主驱动电机1电流", "刀盘平均电流", "推进工作状态", "刀盘工作状态")
    for c in all_col_order:
        if any(k in c for k in core_load_kws) and c not in key_cols:
            key_cols.append(c)
    key_cols = list(dict.fromkeys(key_cols))

    sample_step = max(1, len(csv_files) // 20)
    sampled_files = csv_files[::sample_step]
    val_frames = []
    for _, csv_path in sampled_files:
        enc, header, _ = detect_encoding_and_header(csv_path)
        usecols = [c for c in key_cols if c in header]
        if usecols:
            sdf = pd.read_csv(csv_path, encoding=enc, usecols=usecols, low_memory=False)
            val_frames.append(sdf)

    key_col_profiles: dict[str, dict[str, Any]] = {}
    if val_frames:
        cat_df = pd.concat(val_frames, ignore_index=True)
        for c in key_cols:
            if c not in cat_df.columns:
                continue
            s = pd.to_numeric(cat_df[c], errors="coerce")
            valid = s.dropna()
            if len(valid) == 0:
                key_col_profiles[c] = {"non_null_sampled": 0}
                continue
            key_col_profiles[c] = {
                "non_null_sampled": int(len(valid)),
                "zero_rate_pct": round(100.0 * float((valid == 0).mean()), 2),
                "pos_rate_pct": round(100.0 * float((valid > 0).mean()), 2),
                "min": round(float(valid.min()), 4),
                "p05": round(float(valid.quantile(0.05)), 4),
                "p50": round(float(valid.median()), 4),
                "p95": round(float(valid.quantile(0.95)), 4),
                "max": round(float(valid.max()), 4),
            }

    # Summarize directory stats cleanly for JSON
    dir_summary = {}
    for dname, ds in dir_stats.items():
        top_intervals = ds["interval_counts"].most_common(5)
        dir_summary[dname] = {
            "files": ds["files"],
            "size_mb": round(ds["size_bytes"] / (1024 * 1024), 2),
            "rows": ds["rows"],
            "time_min": ds["time_min"],
            "time_max": ds["time_max"],
            "top_intervals_s": top_intervals,
            "gaps_gt_60s": ds["gaps_gt_60s"],
            "invalid_time": ds["invalid_time"],
            "dup_time": ds["dup_time"],
            "quarantined_files": ds["quarantined_files"],
        }

    summary = {
        "total_files": len(csv_files),
        "total_size_mb": round(float(files_df["size_bytes"].sum()) / (1024 * 1024), 2),
        "total_rows": total_all_rows,
        "num_unique_schemas": len(schemas),
        "total_unique_columns": len(all_col_order),
        "time_format_pattern": infer_time_format_pattern(time_format_samples),
        "sample_timestamps": time_format_samples[:6],
        "directories": dir_summary,
        "schemas_overview": [
            {"schema_id": s["schema_id"], "num_columns": s["num_columns"], "file_count": int((files_df["schema_id"] == s["schema_id"]).sum())}
            for s in schemas
        ],
        "all_columns": all_col_order,
        "categories": categories,
        "key_col_profiles_sampled": key_col_profiles,
        "missingness_summary": {
            "columns_with_zero_missing": int((col_stats_df["overall_missing_rate_pct"] == 0).sum()),
            "columns_with_gt_0_missing": int((col_stats_df["overall_missing_rate_pct"] > 0).sum()),
            "columns_with_gt_50_missing": int((col_stats_df["overall_missing_rate_pct"] > 50).sum()),
            "top_missing_columns": col_stats_df.sort_values("overall_missing_rate_pct", ascending=False)
            .head(20)
            .to_dict(orient="records"),
        },
    }

    with (OUT_DIR / "tbm10_inspect_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("DONE. Summary written to:", OUT_DIR / "tbm10_inspect_summary.json")
    print(f"Total files: {summary['total_files']}, Total rows: {summary['total_rows']}, Unique schemas: {summary['num_unique_schemas']}, Unique columns: {summary['total_unique_columns']}")


if __name__ == "__main__":
    inspect_tbm10()
