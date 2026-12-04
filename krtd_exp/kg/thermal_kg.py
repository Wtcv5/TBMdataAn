"""Formal Thermal-Process Knowledge Graph (G_TBM10) for KRTD-Net v3.

Provides:
1. Explicit typed ontology entities (Subsystem, Component, Sensor, OperatingRegime)
   and typed directed relations partitioned into:
     - Deterministic physical pathways E_det:
         BELONGS_TO, GENERATES_HEAT, REGULATES_COOLING, GOVERNS_REGIME
     - Candidate cross-system thermal associations E_cand:
         CO_MOUNTED_WITH, ADJACENT_TO, SHARES_LUBRICATION,
         SHARES_COOLING, SHARES_HYDRAULIC_LOOP
2. Deterministic compilation Phi(G) -> ({U_p, B_p, R_p}, W_kg), plus strictly
   L1-budget-matched controls:
     - W_uniform:  uniform weight equal to each component's mean KG weight w_bar_p
     - W_disjoint: 0%-overlap mismatched prior assigning the exact same count K_p
                   of w_low edges exclusively to non-KG channels (exact same L1 budget)
     - W_random:   matched-count random permutation control
3. Formal JSON-LD export (`tbm10_thermal_kg.jsonld`) and structured count summary CSV
   (`tbm10_thermal_kg_summary.csv`) for full reproducibility and AEI manuscript reporting.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from krtd_exp.config import (
    CLEAN_CROSS_COLS,
    COMPONENT_CONFIG,
    COMPONENT_ORDER,
    CONTROL_WATER_COLS,
    TARGET_COLS,
    TEMP_LIKE_COLS,
)


@dataclass(frozen=True)
class KGEntity:
    entity_id: str
    entity_type: str  # Subsystem | Component | Sensor | OperatingRegime
    label_en: str
    channel_cn: str | None = None
    subsystem: str | None = None
    sensor_role: str | None = None  # target_temp | load | cooling | aux_temp | aux_flow_press | regime


@dataclass(frozen=True)
class KGRelation:
    source_id: str
    relation_type: str
    target_id: str
    category: str  # deterministic | candidate
    engineering_basis: str


# Physical active cooling circuit channels shared across heat exchangers
ACTIVE_COOLING_CHANNELS: tuple[str, ...] = (
    "内循环出水温度",
    "内循环流量",
    "内循环压力",
    "外水进水流量",
)

# Tight, physically grounded candidate associations per target component (16%-27% density)
# Every edge has an explicit physical relation type and engineering justification.
TIGHT_CANDIDATE_EDGES: dict[str, list[tuple[str, str, str]]] = {
    "m1_motor": [
        # Co-mounted reducer on drive unit #1
        ("M1减速机温度", "CO_MOUNTED_WITH", "Direct shaft/housing conduction between M1 motor and M1 reducer"),
        # Ring-adjacent main drive motors (14-motor ring: M14 - M1 - M2) and symmetric bank peers
        ("M2电机温度", "ADJACENT_TO", "Circumferentially adjacent main-drive motor on cutterhead ring"),
        ("M14电机温度", "ADJACENT_TO", "Circumferentially adjacent main-drive motor on cutterhead ring"),
        ("M11电机温度", "SHARES_COOLING", "Parallel main-drive motor sharing inner-loop cooling manifold"),
        ("M12电机温度", "SHARES_COOLING", "Parallel main-drive motor sharing inner-loop cooling manifold"),
        # Inverter cooling circuit feeding main-drive motors
        ("变频器出水温度", "SHARES_COOLING", "Main-drive VFD cooling loop thermally linked to motor excitation"),
        ("1#变频柜内部水温度", "SHARES_COOLING", "VFD cabinet #1 cooling water temperature"),
        # Active inner/outer cooling water
        ("内循环出水温度", "SHARES_COOLING", "Shared inner-loop return water manifold"),
        ("内循环流量", "SHARES_COOLING", "Shared inner-loop cooling circulation flow"),
        ("外水进水流量", "SHARES_COOLING", "Outer-loop heat-exchanger cooling supply flow"),
    ],
    "m3_reducer": [
        # Circumferentially adjacent reducers on cutterhead ring (M2 - M3 - M4)
        ("M2减速机温度", "ADJACENT_TO", "Circumferentially adjacent main-drive reducer on ring gear"),
        ("M4减速机温度", "ADJACENT_TO", "Circumferentially adjacent main-drive reducer on ring gear"),
        ("M1减速机温度", "ADJACENT_TO", "Nearby main-drive reducer in same ring sector"),
        ("M12减速机温度", "SHARES_LUBRICATION", "Parallel reducer sharing main-drive gear-oil return manifold"),
        # Adjacent drive motors (M3 motor sensor is fault-excluded; M2/M4 capture local sector heat)
        ("M2电机温度", "ADJACENT_TO", "Adjacent drive motor thermally coupled via mounting flange"),
        ("M4电机温度", "ADJACENT_TO", "Adjacent drive motor thermally coupled via mounting flange"),
        # Shared gear lubrication & cooling circuits
        ("齿轮油箱温度", "SHARES_LUBRICATION", "Central gear-oil sump supplying lubrication to M3 reducer"),
        ("回油流量", "SHARES_LUBRICATION", "Main-drive gear-oil return circulation flow"),
        ("齿轮1#油泵压力", "SHARES_LUBRICATION", "Gear lubrication supply pump pressure"),
        ("内循环出水温度", "SHARES_COOLING", "Shared inner-loop cooling water return temperature"),
        ("外水进水流量", "SHARES_COOLING", "Outer-loop heat-exchanger cooling supply flow"),
    ],
    "gear_oil_tank": [
        # Direct lubrication circuit & pumped oil circulation
        ("齿轮1#油泵压力", "SHARES_LUBRICATION", "Primary gear-oil circulation pump pressure"),
        ("回油流量", "SHARES_LUBRICATION", "Hot oil return flow from main-drive gearboxes"),
        # Representative clean main-drive reducers draining into gear oil sump
        ("M3减速机温度", "SHARES_LUBRICATION", "Monitored main-drive reducer sharing gear-oil sump"),
        ("M2减速机温度", "SHARES_LUBRICATION", "Main-drive reducer draining into gear-oil sump"),
        ("M4减速机温度", "SHARES_LUBRICATION", "Main-drive reducer draining into gear-oil sump"),
        ("M1减速机温度", "SHARES_LUBRICATION", "Main-drive reducer draining into gear-oil sump"),
        # Active cooling water heat-exchanger channels
        ("内循环出水温度", "SHARES_COOLING", "Inner-loop water outlet downstream of oil cooler"),
        ("内循环流量", "SHARES_COOLING", "Inner-loop water flow through oil-water heat exchanger"),
        ("内循环压力", "SHARES_COOLING", "Inner-loop cooling circuit pressure"),
        ("外水进水流量", "SHARES_COOLING", "Outer-loop cooling water supply flow"),
    ],
    "hydraulic_oil_tank": [
        # Auxiliary hydraulic tanks sharing hydraulic return/cooling infrastructure
        ("L1区锚杆油箱温度", "SHARES_HYDRAULIC_LOOP", "Auxiliary rock-bolter L1 hydraulic tank on shared cooling bay"),
        ("L2区锚杆油箱温度", "SHARES_HYDRAULIC_LOOP", "Auxiliary rock-bolter L2 hydraulic tank on shared cooling bay"),
        ("机械手泵油箱温度", "SHARES_HYDRAULIC_LOOP", "Erector/manipulator hydraulic pump tank"),
        # Active cooling water heat-exchanger channels
        ("内循环出水温度", "SHARES_COOLING", "Inner-loop cooling water return from hydraulic oil cooler"),
        ("内循环流量", "SHARES_COOLING", "Inner-loop water flow through hydraulic oil cooler"),
        ("内循环压力", "SHARES_COOLING", "Inner-loop cooling water circuit pressure"),
        ("外水进水流量", "SHARES_COOLING", "Outer-loop heat-exchanger cooling supply flow"),
    ],
}


def get_tight_kg_prior_cols(comp_key: str) -> set[str]:
    """Return the exact set of tight KG candidate channels (w_low) for comp_key."""
    clean_set = set(CLEAN_CROSS_COLS)
    target_col = COMPONENT_CONFIG[comp_key]["target_col"]
    cols = {
        ch for ch, _, _ in TIGHT_CANDIDATE_EDGES[comp_key]
        if ch in clean_set and ch != target_col
    }
    return cols


def build_kg_weight_matrices(
    exog_cross_cols: list[str],
    kg_mode: str,
    w_low: float = 1.0,
    w_high: float = 5.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Compile KG prior matrices (W_state: 4x4, W_exog: 4x41) with exact L1-budget matching.

    Modes:
      - "knowledge":        w_low on KG candidate edges, w_high elsewhere
      - "matched_uniform":  every candidate edge for component p receives exact row-mean
                            weight w_bar_p = (K_p * w_low + (44 - K_p) * w_high) / 44
                            -> IDENTICAL L1 budget to "knowledge" per component!
      - "disjoint":         0%-overlap mismatched prior placing the EXACT same count K_p
                            of w_low edges exclusively onto non-KG channels (and w_high
                            onto all true KG edges) -> IDENTICAL L1 budget!
      - "random":           random permutation of the component's {w_low, w_high} multiset
                            -> IDENTICAL L1 budget!
      - "uniform_high":     legacy v2 uniform all-w_high control (retained for diagnostic ref)
    """
    n_comp = len(COMPONENT_ORDER)
    n_exog = len(exog_cross_cols)
    w_s_kg = np.full((n_comp, n_comp), w_high, dtype=np.float32)
    np.fill_diagonal(w_s_kg, 0.0)
    w_e_kg = np.full((n_comp, n_exog), w_high, dtype=np.float32)

    for p, ck in enumerate(COMPONENT_ORDER):
        strong = get_tight_kg_prior_cols(ck)
        for q, q_col in enumerate(TARGET_COLS):
            if q != p and q_col in strong:
                w_s_kg[p, q] = w_low
        for j, j_col in enumerate(exog_cross_cols):
            if j_col in strong:
                w_e_kg[p, j] = w_low

    if kg_mode == "knowledge":
        return w_s_kg, w_e_kg

    if kg_mode == "uniform_high":
        w_s = np.full((n_comp, n_comp), w_high, dtype=np.float32)
        np.fill_diagonal(w_s, 0.0)
        w_e = np.full((n_comp, n_exog), w_high, dtype=np.float32)
        return w_s, w_e

    if kg_mode == "matched_uniform":
        w_s = np.zeros((n_comp, n_comp), dtype=np.float32)
        w_e = np.zeros((n_comp, n_exog), dtype=np.float32)
        for p in range(n_comp):
            other_q = [q for q in range(n_comp) if q != p]
            row_44 = np.concatenate([w_s_kg[p, other_q], w_e_kg[p]], axis=0)
            w_bar = float(np.mean(row_44))
            for q in other_q:
                w_s[p, q] = w_bar
            w_e[p, :] = w_bar
        return w_s, w_e

    if kg_mode == "disjoint":
        # Strictly 0% overlap with true KG edges, preserving exact K_p count per component!
        rng = np.random.default_rng(seed + 77711)
        w_s = np.full((n_comp, n_comp), w_high, dtype=np.float32)
        np.fill_diagonal(w_s, 0.0)
        w_e = np.full((n_comp, n_exog), w_high, dtype=np.float32)
        for p in range(n_comp):
            other_q = [q for q in range(n_comp) if q != p]
            row_44 = np.concatenate([w_s_kg[p, other_q], w_e_kg[p]], axis=0)
            kg_mask = row_44 < (0.5 * (w_low + w_high))
            k_p = int(np.sum(kg_mask))
            non_kg_indices = np.where(~kg_mask)[0]
            assert len(non_kg_indices) >= k_p, (
                f"Component {COMPONENT_ORDER[p]} has too many KG edges ({k_p}) for disjoint control"
            )
            chosen = rng.choice(non_kg_indices, size=k_p, replace=False)
            row_disjoint = np.full_like(row_44, w_high)
            row_disjoint[chosen] = w_low
            w_s[p, other_q] = row_disjoint[:3]
            w_e[p, :] = row_disjoint[3:]
        return w_s, w_e

    if kg_mode == "random":
        rng = np.random.default_rng(seed + 99991)
        w_s = np.zeros((n_comp, n_comp), dtype=np.float32)
        w_e = np.zeros((n_comp, n_exog), dtype=np.float32)
        for p in range(n_comp):
            other_q = [q for q in range(n_comp) if q != p]
            row_44 = np.concatenate([w_s_kg[p, other_q], w_e_kg[p]], axis=0)
            row_perm = row_44[rng.permutation(len(row_44))]
            w_s[p, other_q] = row_perm[:3]
            w_e[p, :] = row_perm[3:]
        return w_s, w_e

    raise ValueError(f"Unsupported kg_mode: {kg_mode}")


def build_formal_kg_instance(exog_cross_cols: list[str]) -> tuple[list[KGEntity], list[KGRelation]]:
    """Instantiate the complete TBM10 Thermal-Process Knowledge Graph G = (V, E)."""
    entities: dict[str, KGEntity] = {}
    relations: list[KGRelation] = []

    def add_ent(e: KGEntity) -> None:
        if e.entity_id not in entities:
            entities[e.entity_id] = e

    # Tier 1: Subsystems
    subsystems = [
        ("sub:main_drive", "Main Drive Subsystem"),
        ("sub:gear_lubrication", "Gear Lubrication Subsystem"),
        ("sub:hydraulic", "Hydraulic Actuation Subsystem"),
        ("sub:cooling", "Inner/Outer Cooling Water Subsystem"),
        ("sub:auxiliary_shield", "Auxiliary & Sealing Subsystem"),
    ]
    for sid, label in subsystems:
        add_ent(KGEntity(sid, "Subsystem", label))

    # Tier 2: Target Thermal Components
    comp_sub = {
        "m1_motor": ("sub:main_drive", "M1 Main Drive Motor"),
        "m3_reducer": ("sub:main_drive", "M3 Main Drive Reducer"),
        "gear_oil_tank": ("sub:gear_lubrication", "Gear Lubrication Oil Tank"),
        "hydraulic_oil_tank": ("sub:hydraulic", "Hydraulic Oil Tank"),
    }
    for ck in COMPONENT_ORDER:
        sub_id, label_en = comp_sub[ck]
        cid = f"comp:{ck}"
        add_ent(KGEntity(cid, "Component", label_en, channel_cn=COMPONENT_CONFIG[ck]["target_col"], subsystem=sub_id))
        relations.append(KGRelation(cid, "BELONGS_TO", sub_id, "deterministic", "Equipment structural hierarchy"))

        # Target temperature sensor
        tcol = COMPONENT_CONFIG[ck]["target_col"]
        tsid = f"sensor:temp:{tcol}"
        add_ent(KGEntity(tsid, "Sensor", f"{label_en} Temperature Sensor", channel_cn=tcol, subsystem=sub_id, sensor_role="target_temp"))
        relations.append(KGRelation(tsid, "BELONGS_TO", cid, "deterministic", "Direct thermal state observation"))

        # Local load sensors (GENERATES_HEAT)
        for lcol in COMPONENT_CONFIG[ck]["local_load_cols"]:
            lsid = f"sensor:load:{lcol}"
            add_ent(KGEntity(lsid, "Sensor", f"Load Proxy ({lcol})", channel_cn=lcol, subsystem=sub_id, sensor_role="load"))
            relations.append(KGRelation(lsid, "GENERATES_HEAT", cid, "deterministic", "Mechanical/hydraulic/electrical dissipation pathway"))

        # Cooling control sensors (REGULATES_COOLING)
        cooling_cols = list(CONTROL_WATER_COLS) + ["内循环出水温度", "内循环流量", "外水进水流量"]
        for ccol in cooling_cols:
            csid = f"sensor:cool:{ccol}"
            add_ent(KGEntity(csid, "Sensor", f"Cooling Channel ({ccol})", channel_cn=ccol, subsystem="sub:cooling", sensor_role="cooling"))
            relations.append(KGRelation(csid, "REGULATES_COOLING", cid, "deterministic", "Cooling-reference anchoring and dissipation rate modulation"))

    # Tier 4: Operating Regimes
    for reg_id, label in [("regime:excavation", "Excavation Regime"), ("regime:shutdown", "Shutdown / Regrip Regime")]:
        add_ent(KGEntity(reg_id, "OperatingRegime", label, channel_cn="掘进状态", sensor_role="regime"))
        for ck in COMPONENT_ORDER:
            relations.append(KGRelation(reg_id, "GOVERNS_REGIME", f"comp:{ck}", "deterministic", "Operating-state modulation of heat generation and cooling"))

    # Auxiliary clean cross-system sensors (all 41 exog channels)
    target_by_col = {COMPONENT_CONFIG[ck]["target_col"]: f"comp:{ck}" for ck in COMPONENT_ORDER}
    for xcol in exog_cross_cols:
        role = "aux_temp" if xcol in TEMP_LIKE_COLS else "aux_flow_press"
        xsid = f"sensor:aux:{xcol}"
        add_ent(KGEntity(xsid, "Sensor", f"Auxiliary Channel ({xcol})", channel_cn=xcol, sensor_role=role))

    # Candidate relations (E_cand)
    clean_set = set(CLEAN_CROSS_COLS)
    for ck in COMPONENT_ORDER:
        cid = f"comp:{ck}"
        for ch, rel_type, basis in TIGHT_CANDIDATE_EDGES[ck]:
            if ch not in clean_set or ch == COMPONENT_CONFIG[ck]["target_col"]:
                continue
            src_id = target_by_col[ch] if ch in target_by_col else f"sensor:aux:{ch}"
            relations.append(KGRelation(src_id, rel_type, cid, "candidate", basis))

    return list(entities.values()), relations


def export_formal_kg_artifacts(
    exog_cross_cols: list[str],
    out_dir: Path,
) -> dict[str, Any]:
    """Export JSON-LD graph instance and summary CSV table for manuscript reporting."""
    out_dir.mkdir(parents=True, exist_ok=True)
    entities, relations = build_formal_kg_instance(exog_cross_cols)

    # JSON-LD payload
    jsonld = {
        "@context": {
            "tbm": "https://w3id.org/tbm-thermal-kg#",
            "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
            "entityType": "tbm:entityType",
            "channelCN": "tbm:scadaChannelName",
            "sensorRole": "tbm:sensorRole",
            "relationType": "tbm:relationType",
            "category": "tbm:knowledgeCategory",
            "engineeringBasis": "tbm:engineeringBasis",
        },
        "@id": "tbm:G_TBM10",
        "name": "TBM10 Multi-System Thermal-Process Knowledge Graph",
        "equipment": "Open-type hard-rock TBM (TBM10, Boshulaling Left Line)",
        "nodes": [
            {
                "@id": e.entity_id,
                "entityType": e.entity_type,
                "rdfs:label": e.label_en,
                "channelCN": e.channel_cn,
                "subsystem": e.subsystem,
                "sensorRole": e.sensor_role,
            }
            for e in entities
        ],
        "edges": [
            {
                "source": r.source_id,
                "relationType": r.relation_type,
                "target": r.target_id,
                "category": r.category,
                "engineeringBasis": r.engineering_basis,
            }
            for r in relations
        ],
    }
    jsonld_path = out_dir / "tbm10_thermal_kg.jsonld"
    with open(jsonld_path, "w", encoding="utf-8") as f:
        json.dump(jsonld, f, indent=2, ensure_ascii=False)

    # Summary statistics table
    ent_counts: dict[str, int] = {}
    for e in entities:
        ent_counts[e.entity_type] = ent_counts.get(e.entity_type, 0) + 1

    rel_counts: dict[tuple[str, str], int] = {}
    for r in relations:
        key = (r.category, r.relation_type)
        rel_counts[key] = rel_counts.get(key, 0) + 1

    rows = []
    for etype, cnt in sorted(ent_counts.items()):
        rows.append({"kind": "Entity", "category": "node", "type": etype, "count": cnt})
    for (cat, rtype), cnt in sorted(rel_counts.items()):
        rows.append({"kind": "Relation", "category": cat, "type": rtype, "count": cnt})

    # Per-component prior density stats
    per_comp_stats = {}
    for ck in COMPONENT_ORDER:
        strong = get_tight_kg_prior_cols(ck)
        k_p = len(strong)
        w_bar = (k_p * 1.0 + (44 - k_p) * 5.0) / 44.0
        per_comp_stats[ck] = {
            "n_strong_priors": k_p,
            "prior_density_pct": round(100.0 * k_p / 44.0, 1),
            "mean_prior_weight": round(w_bar, 4),
            "channels": sorted(strong),
        }

    summary_df = pd.DataFrame(rows)
    summary_csv = out_dir / "tbm10_thermal_kg_summary.csv"
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    stats_payload = {
        "n_entities": len(entities),
        "n_relations": len(relations),
        "n_deterministic_relations": sum(1 for r in relations if r.category == "deterministic"),
        "n_candidate_relations": sum(1 for r in relations if r.category == "candidate"),
        "entity_counts": ent_counts,
        "relation_counts": {f"{cat}:{rt}": c for (cat, rt), c in sorted(rel_counts.items())},
        "per_component_priors": per_comp_stats,
        "jsonld_path": str(jsonld_path),
        "summary_csv": str(summary_csv),
    }
    stats_json = out_dir / "tbm10_thermal_kg_stats.json"
    with open(stats_json, "w", encoding="utf-8") as f:
        json.dump(stats_payload, f, indent=2, ensure_ascii=False)

    return stats_payload
