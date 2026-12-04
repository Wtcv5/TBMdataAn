r"""Elsevier / Advanced Engineering Informatics (AEI) vector figure generator
for Manuscript v15:
  - Fig. 3 (Section 3.2): Pure schema-level conceptual ontology & compilation Phi(G)
  - Fig. 8 (Section 4.2): Pure instance-level TBM knowledge graph subgraph & 4x44 matrix W

Typography & Style Policy (identical to AEI_Fig1-4_final):
  - Prose, labels, plain numbers: Arial (sans-serif)
  - Mathematical variables, indices, operators, equations: Times New Roman (custom mathtext)
  - Strict zero fallback (`mathtext.fallback = 'none'`), ZERO STIX, ZERO DejaVu, ZERO \mathcal{}.
  - Pure charcoal black (#111827) text on crisp white background.
  - Five-color physical semantic palette: Slate, Brick Red, Warm Amber, Steel Blue, Deep Teal, Muted Plum.
  - Zero circled numbers, zero decorative vertical bars.
  - Automated strict preflight audits:
      (1) System Arial & Times New Roman availability,
      (2) Strict zero-instance-leakage audit on Fig. 3 (no M1/M3, 70, 86, 4x44, w_low=1, w_high=5, etc.),
      (3) JSON-LD triple verification & real 4x44 matrix loading on Fig. 8,
      (4) PDF embedded font table whitelist compliance,
      (5) Minimum font size >= 7.0 pt.
"""

from __future__ import annotations

import json
import re
import sys
import warnings
from pathlib import Path

import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath
import numpy as np
from PIL import Image

# --- Elsevier Official Whitelist Typography (Arial + Times New Roman ONLY) ---
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica"]
plt.rcParams["mathtext.fontset"] = "custom"
plt.rcParams["mathtext.rm"] = "Times New Roman"
plt.rcParams["mathtext.it"] = "Times New Roman:italic"
plt.rcParams["mathtext.bf"] = "Times New Roman:bold"
plt.rcParams["mathtext.default"] = "it"
plt.rcParams["mathtext.fallback"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_DIR = Path(__file__).resolve().parent
KG_JSONLD = ROOT / "krtd_exp" / "results" / "v3" / "tbm10_thermal_kg.jsonld"

# --- Consistent Semantic Palette ---
C_THERM = "#B84233"       # Brick Red: Component / Target thermal state z_p
C_THERM_BG = "#FDF2F0"    # Ultra-light brick-red tint
C_HEAT = "#C57B27"        # Warm Amber: Heat generation Q_p & loads
C_HEAT_BG = "#FEF7EC"     # Ultra-light warm tint
C_COOL = "#0077B6"        # Steel Blue: Cooling regulation & dissipation
C_COOL_BG = "#EFF8FC"     # Ultra-light cool tint
C_TEAL = "#0F766E"        # Deep Teal: Candidate prior E_cand, W, weighted L1
C_TEAL_BG = "#EDF8F7"     # Ultra-light teal tint
C_SLATE = "#35465B"       # Charcoal Slate: Subsystem, boxes, deterministic edges
C_PLUM = "#6E5A82"        # Muted Plum: OperatingRegime
C_INK = "#111827"         # Pure charcoal black for ALL text & math
C_MUTED = "#475569"       # Subtle muted charcoal for secondary captions/subtitles
C_LINE = "#CBD5E1"        # Subtle structural hairlines
C_NONPRIOR = "#EEF2F6"    # Non-prior / unlinked cells in matrix W
WHITE = "#FFFFFF"

MM_TO_IN = 1.0 / 25.4
FIG_W_MM = 190.0


# =============================================================================
# Audits & Helpers
# =============================================================================
def audit_system_fonts():
    print("=== 1. System Whitelist Font Verification ===")
    for fam in ["Arial", "Times New Roman"]:
        for style, weight in [("normal", "normal"), ("normal", "bold"), ("italic", "normal")]:
            fp = font_manager.FontProperties(family=fam, style=style, weight=weight)
            path = font_manager.findfont(fp, fallback_to_default=False)
            print(f"  {fam:16s} ({style:6s}, {weight:6s}) -> {path}")


def audit_pdf_fonts(pdf_path: Path):
    doc = fitz.open(pdf_path)
    page = doc[0]
    w_mm = round(page.rect.width * 25.4 / 72.0, 2)
    h_mm = round(page.rect.height * 25.4 / 72.0, 2)
    fonts = sorted(set((f[2], f[3]) for f in page.get_fonts()))
    doc.close()

    forbidden = ["stix", "dejavu", "cmr", "cmmi", "cmsy", "cambria", "lucida"]
    bad = [(ft, fn) for ft, fn in fonts if ft == "Type3" or any(k in fn.lower() for k in forbidden)]
    font_names = [f[1] for f in fonts]
    print(f"  [PDF Audit] {pdf_path.name}: {w_mm}x{h_mm} mm | fonts={font_names}")
    if bad:
        raise RuntimeError(f"Non-whitelist or Type3 font detected in {pdf_path.name}: {bad}")


def audit_fig3_no_instances(texts: list[str]):
    joined = " | ".join(texts)
    low = joined.lower()
    forbidden_substrings = [
        "tbm10", "m1", "m2", "m3", "m4", "m12",
        "70", "86", "48", "38", "44", "4×44", "4 × 44", "4x44",
        "= 1", "=1", "= 5", "=5",
        "main drive", "gear oil", "hydr.", "gear tank", "pump", "excavation", "shutdown",
    ]
    for tok in forbidden_substrings:
        if tok in low:
            raise AssertionError(f"Fig. 3 schema-only violation: found forbidden instance token '{tok}' in '{joined}'")
    # Also ensure no standalone numeric digits outside math subscripts (e.g., L_1 is allowed)
    stripped = re.sub(r"L_1", "", joined)
    if re.search(r"\d", stripped):
        raise AssertionError(f"Fig. 3 schema-only violation: unexpected digit found in '{stripped}'")
    print("  [Schema-Only Audit] Fig. 3 PASSED: zero instance names, zero case numbers.")


def audit_figure_text(fig, stem: str, min_floor: float = 7.0) -> tuple[float, list[str]]:
    sizes = []
    texts = []
    for ax in fig.axes:
        for txt in ax.texts:
            raw = txt.get_text().strip()
            if raw:
                texts.append(raw)
                sizes.append((float(txt.get_fontsize()), raw.replace("\n", " / ")))
    joined = " | ".join(texts)
    assert "tbm10" not in joined.lower(), f"Forbidden 'TBM10' found in {stem}!"
    min_fs, min_lbl = min(sizes, key=lambda kv: kv[0])
    print(f"  [Text/FontSize Audit] {stem}: min={min_fs:.2f} pt (label='{min_lbl[:50]}')")
    if min_fs < min_floor:
        raise ValueError(f"{stem} violates font floor (>={min_floor} pt): {min_fs} pt on '{min_lbl}'")
    return min_fs, texts


def make_canvas(h_mm: float, w_mm: float = FIG_W_MM):
    fig = plt.figure(figsize=(w_mm * MM_TO_IN, h_mm * MM_TO_IN), facecolor=WHITE)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, w_mm)
    ax.set_ylim(0.0, h_mm)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_facecolor(WHITE)
    return fig, ax


def draw_bezier_curve(ax, p0, p1, p2, p3, color=C_SLATE, lw=0.8, ls="-", alpha=0.5, zorder=3):
    verts = [p0, p1, p2, p3]
    codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]
    patch = PathPatch(
        MplPath(verts, codes),
        facecolor="none",
        edgecolor=color,
        linewidth=lw,
        linestyle=ls,
        alpha=alpha,
        capstyle="round",
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_rect(ax, x, y, w, h, ec=C_SLATE, fc=WHITE, lw=1.1, ls="-", zorder=2):
    patch = Rectangle(
        (x, y), w, h,
        edgecolor=ec, facecolor=fc, linewidth=lw, linestyle=ls,
        joinstyle="miter", zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_arrow(ax, p1, p2, color=C_SLATE, lw=1.35, ls="-", rad=0.0, ms=7.0, style="-|>", zorder=4, alpha=1.0):
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle=style, mutation_scale=ms, linewidth=lw, linestyle=ls,
        color=color, connectionstyle=f"arc3,rad={rad}",
        shrinkA=0.0, shrinkB=0.0, alpha=alpha, zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def draw_polyline_arrow(ax, pts, color=C_SLATE, lw=1.35, ls="-", ms=7.0, arrow=True, zorder=4, alpha=1.0):
    if len(pts) < 2:
        return
    if not arrow:
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="butt", solid_joinstyle="miter", alpha=alpha, zorder=zorder)
        return
    if len(pts) > 2:
        xs, ys = zip(*pts[:-1])
        ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="butt", solid_joinstyle="miter", alpha=alpha, zorder=zorder)
    draw_arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, ms=ms, zorder=zorder, alpha=alpha)


def text_pill(ax, x, y, s, fontsize=7.4, color=C_INK, ha="center", va="center", weight="normal", pad=0.4, alpha=1.0, zorder=8):
    ax.text(
        x, y, s,
        fontsize=fontsize, color=color, ha=ha, va=va, fontweight=weight,
        bbox=dict(facecolor=WHITE, edgecolor="none", alpha=alpha, pad=pad),
        zorder=zorder,
    )


def save_fig(fig, stem: str, extra_audit=None):
    min_fs, texts = audit_figure_text(fig, stem)
    if extra_audit is not None:
        extra_audit(texts)
    pdf_p = OUT_DIR / f"{stem}.pdf"
    svg_p = OUT_DIR / f"{stem}.svg"
    png_p = OUT_DIR / f"{stem}.png"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig.savefig(pdf_p, format="pdf", dpi=600)
        fig.savefig(svg_p, format="svg", dpi=600)
        fig.savefig(png_p, format="png", dpi=600)
    plt.close(fig)

    glyph_warns = [str(w.message) for w in caught if "glyph" in str(w.message).lower() or "dummy" in str(w.message).lower()]
    if glyph_warns:
        raise RuntimeError(f"Missing glyph warning in {stem}: {glyph_warns}")

    audit_pdf_fonts(pdf_p)
    im = Image.open(png_p)
    print(f"  Exported {stem}: PDF={pdf_p.stat().st_size//1024}KB, SVG={svg_p.stat().st_size//1024}KB, PNG={im.size[0]}x{im.size[1]}, min_fs={min_fs:.1f}pt")
    return pdf_p, svg_p, png_p


# =============================================================================
# Real Data Loaders for Fig. 8
# =============================================================================
def load_real_compiled_prior():
    from krtd_exp.config import CLEAN_CROSS_COLS, TARGET_COLS
    from krtd_exp.kg.thermal_kg import build_kg_weight_matrices

    exog_cross_cols = [c for c in CLEAN_CROSS_COLS if c not in TARGET_COLS]
    w_s, w_e = build_kg_weight_matrices(exog_cross_cols, kg_mode="knowledge", w_low=1.0, w_high=5.0)
    assert w_s.shape == (4, 4) and w_e.shape == (4, 41)

    mat = np.zeros((4, 44), dtype=np.float32)
    for p in range(4):
        other_q = [q for q in range(4) if q != p]
        mat[p, :3] = w_s[p, other_q]
        mat[p, 3:] = w_e[p, :]

    row_labels = ["M1 Motor", "M3 Reducer", "Gear Tank", "Hydr. Tank"]
    groups = [
        ("Tgt",       0,  3),
        ("Motors",    3, 15),
        ("Reducers", 15, 26),
        ("Cool/VFD", 26, 37),
        ("Lubr.",    37, 41),
        ("Hydr.",    41, 44),
    ]
    return mat, row_labels, groups, exog_cross_cols


def verify_jsonld_triples():
    data = json.loads(KG_JSONLD.read_text(encoding="utf-8"))
    edge_set = {(e["source"], e["relationType"], e["target"], e["category"]) for e in data["edges"]}
    required = [
        ("comp:m3_reducer", "BELONGS_TO", "sub:main_drive", "deterministic"),
        ("comp:m1_motor", "BELONGS_TO", "sub:main_drive", "deterministic"),
        ("comp:gear_oil_tank", "BELONGS_TO", "sub:gear_lubrication", "deterministic"),
        ("sensor:aux:M1减速机温度", "CO_MOUNTED_WITH", "comp:m1_motor", "candidate"),
        ("sensor:aux:M1减速机温度", "ADJACENT_TO", "comp:m3_reducer", "candidate"),
        ("sensor:aux:M1减速机温度", "SHARES_LUBRICATION", "comp:gear_oil_tank", "candidate"),
        ("sensor:aux:M2电机温度", "ADJACENT_TO", "comp:m1_motor", "candidate"),
        ("sensor:aux:M2电机温度", "ADJACENT_TO", "comp:m3_reducer", "candidate"),
        ("sensor:aux:M2减速机温度", "ADJACENT_TO", "comp:m3_reducer", "candidate"),
        ("sensor:aux:M4减速机温度", "ADJACENT_TO", "comp:m3_reducer", "candidate"),
        ("sensor:aux:M12减速机温度", "SHARES_LUBRICATION", "comp:m3_reducer", "candidate"),
        ("comp:gear_oil_tank", "SHARES_LUBRICATION", "comp:m3_reducer", "candidate"),
        ("comp:m3_reducer", "SHARES_LUBRICATION", "comp:gear_oil_tank", "candidate"),
        ("sensor:aux:回油流量", "SHARES_LUBRICATION", "comp:m3_reducer", "candidate"),
        ("sensor:aux:齿轮1#油泵压力", "SHARES_LUBRICATION", "comp:m3_reducer", "candidate"),
        ("sensor:aux:内循环出水温度", "SHARES_COOLING", "comp:m3_reducer", "candidate"),
        ("sensor:aux:外水进水流量", "SHARES_COOLING", "comp:m3_reducer", "candidate"),
    ]
    for triple in required:
        assert triple in edge_set, f"Unverified triple requested: {triple}"
    n_nodes = len(data["nodes"])
    n_edges = len(data["edges"])
    n_det = sum(1 for e in data["edges"] if e["category"] == "deterministic")
    n_cand = sum(1 for e in data["edges"] if e["category"] == "candidate")
    assert (n_nodes, n_edges, n_det, n_cand) == (70, 86, 48, 38)
    return data


# =============================================================================
# NEW FIG. 3 — Conceptual Ontology Schema & Deterministic Compilation Phi(G)
# (Strictly schema-level: ZERO instance names or case-study numbers!)
# =============================================================================
def build_fig3_conceptual():
    H = 104.0
    fig, ax = make_canvas(H)

    # Vertical panel separator
    ax.plot([89.5, 89.5], [9.8, 100.8], color=C_LINE, lw=0.85, zorder=1)

    # Panel titles
    ax.text(2.0, 99.6, "(a) Ontology schema", fontsize=10.0, fontweight="bold", color=C_INK, va="center")
    ax.text(92.0, 99.6, r"(b) Deterministic compilation $\Phi(G)$", fontsize=10.0, fontweight="bold", color=C_INK, va="center")

    # =========================================================================
    # PANEL (a): Four-tier Ontology Schema (x = 2.0 .. 87.5)
    # =========================================================================
    # Tier 1: Subsystem
    draw_rect(ax, 14.0, 85.2, 29.0, 8.6, ec=C_SLATE, fc=WHITE, lw=1.2, zorder=4)
    ax.text(28.5, 89.5, "Subsystem", fontsize=8.8, fontweight="bold", color=C_INK, ha="center", va="center", zorder=5)

    # Tier 2: Component
    draw_rect(ax, 13.0, 61.2, 31.0, 9.4, ec=C_THERM, fc=C_THERM_BG, lw=1.5, zorder=4)
    ax.text(28.5, 65.9, "Component", fontsize=9.0, fontweight="bold", color=C_INK, ha="center", va="center", zorder=5)

    # Component -> Subsystem (BELONGS_TO)
    draw_arrow(ax, (28.5, 70.6), (28.5, 85.0), color=C_SLATE, lw=1.4, ms=7.2)
    ax.text(30.6, 78.4, "BELONGS_TO", fontsize=7.6, fontweight="bold", color=C_INK, ha="left", va="center", zorder=6)

    # Dashed self-loop on Component right side for E_cand (between Components)
    draw_arrow(ax, (44.0, 68.4), (44.0, 63.4), color=C_TEAL, lw=1.4, ls="--", rad=-1.30, ms=6.8)
    ax.text(51.8, 74.6, r"$E_{\mathrm{cand}}$:", fontsize=8.4, fontweight="bold", color=C_INK, ha="left", va="center")
    ax.text(
        51.8, 71.8,
        "CO_MOUNTED\nADJACENT_TO\nSHARES_LUBRICATION\nSHARES_COOLING\nSHARES_HYDRAULIC",
        fontsize=7.3,
        color=C_INK,
        ha="left",
        va="top",
        linespacing=1.30,
    )

    # Tier 3: Sensor (Load, Cooling, Target z_p)
    draw_rect(ax, 12.2, 33.4, 21.8, 10.6, ec=C_HEAT, fc=WHITE, lw=1.2, zorder=4)
    ax.text(23.1, 40.6, "Sensor", fontsize=8.2, fontweight="bold", color=C_INK, ha="center", va="center", zorder=5)
    ax.text(23.1, 36.2, "Load", fontsize=8.0, color=C_INK, ha="center", va="center", zorder=5)

    draw_rect(ax, 36.8, 33.4, 22.4, 10.6, ec=C_COOL, fc=WHITE, lw=1.2, zorder=4)
    ax.text(48.0, 40.6, "Sensor", fontsize=8.2, fontweight="bold", color=C_INK, ha="center", va="center", zorder=5)
    ax.text(48.0, 36.2, "Cooling", fontsize=8.0, color=C_INK, ha="center", va="center", zorder=5)

    draw_rect(ax, 62.0, 33.4, 23.8, 10.6, ec=C_THERM, fc=WHITE, lw=1.2, zorder=4)
    ax.text(73.9, 40.6, "Sensor", fontsize=8.2, fontweight="bold", color=C_INK, ha="center", va="center", zorder=5)
    ax.text(73.9, 36.2, r"Target $z_p$", fontsize=8.2, color=C_INK, ha="center", va="center", zorder=5)

    # Deterministic arrows Sensor -> Component
    draw_arrow(ax, (23.1, 44.0), (23.1, 61.0), color=C_HEAT, lw=1.4, ms=7.0)
    text_pill(ax, 23.1, 52.6, "GENERATES_\nHEAT", fontsize=7.4, color=C_INK, weight="bold", pad=0.32)

    draw_arrow(ax, (48.0, 44.0), (33.5, 61.0), color=C_COOL, lw=1.4, ms=7.0)
    text_pill(ax, 43.2, 51.2, "REGULATES_\nCOOLING", fontsize=7.4, color=C_INK, weight="bold", pad=0.32)

    draw_arrow(ax, (73.9, 44.0), (41.2, 61.0), color=C_THERM, lw=1.35, ms=7.0)
    text_pill(ax, 66.0, 50.8, "BELONGS_TO", fontsize=7.4, color=C_INK, weight="bold", pad=0.32)

    # Tier 4: OperatingRegime
    draw_rect(ax, 23.5, 13.0, 46.0, 9.0, ec=C_PLUM, fc=WHITE, lw=1.3, zorder=4)
    ax.text(46.5, 17.5, "OperatingRegime", fontsize=8.6, fontweight="bold", color=C_INK, ha="center", va="center", zorder=5)

    # Orthogonal clean left-corridor arrow OperatingRegime -> Component
    draw_polyline_arrow(
        ax,
        [(23.5, 17.5), (6.0, 17.5), (6.0, 65.9), (12.8, 65.9)],
        color=C_PLUM, lw=1.4, ms=7.0, zorder=4,
    )
    text_pill(ax, 8.2, 27.6, "GOVERNS_REGIME", fontsize=7.6, color=C_INK, ha="left", weight="bold", pad=0.30)

    # =========================================================================
    # PANEL (b): Deterministic Compilation Phi(G) (x = 92.0 .. 188.0)
    # =========================================================================
    # Top flow: Knowledge graph G=(V,E) -> Compiler Phi(G)
    draw_rect(ax, 93.0, 86.2, 31.0, 8.4, ec=C_SLATE, fc=WHITE, lw=1.2, zorder=3)
    ax.text(108.5, 92.0, "Knowledge graph", fontsize=7.6, fontweight="bold", color=C_INK, ha="center", va="center", zorder=4)
    ax.text(108.5, 88.2, r"$G = (V, E)$", fontsize=8.4, color=C_INK, ha="center", va="center", zorder=4)

    draw_arrow(ax, (124.0, 90.4), (133.2, 90.4), color=C_SLATE, lw=1.4, ms=7.0)

    draw_rect(ax, 133.4, 86.2, 32.0, 8.4, ec=C_TEAL, fc=C_TEAL_BG, lw=1.4, zorder=3)
    ax.text(149.4, 92.0, "Compiler", fontsize=7.6, fontweight="bold", color=C_INK, ha="center", va="center", zorder=4)
    ax.text(149.4, 88.2, r"$\Phi(G)$", fontsize=8.8, fontweight="bold", color=C_INK, ha="center", va="center", zorder=4)

    # Branch 1 arrow: Compiler -> Deterministic bindings (solid E_det, centered under Compiler)
    draw_arrow(ax, (149.4, 86.2), (149.4, 80.2), color=C_SLATE, lw=1.4, ms=6.8)
    ax.text(147.2, 83.2, r"$E_{\mathrm{det}}$", fontsize=8.0, fontweight="bold", color=C_INK, ha="right", va="center")

    # Branch 2 arrow: Compiler -> Candidate prior matrix (dashed teal E_cand along right channel)
    draw_polyline_arrow(
        ax,
        [(165.4, 90.4), (186.2, 90.4), (186.2, 42.0), (182.6, 42.0)],
        color=C_TEAL, lw=1.4, ls="--", ms=6.8, zorder=4,
    )
    ax.text(175.8, 92.6, r"$E_{\mathrm{cand}}$", fontsize=8.0, fontweight="bold", color=C_INK, ha="center", va="center")

    # --- Block 1: Deterministic bindings (y = 57.6 .. 80.0, x = 93.0 .. 182.4) ---
    draw_rect(ax, 93.0, 57.6, 89.4, 22.4, ec=C_SLATE, fc=WHITE, lw=1.05, zorder=2)
    ax.text(95.2, 77.4, "Deterministic bindings", fontsize=8.3, fontweight="bold", color=C_INK, ha="left", va="center", zorder=4)
    ax.text(180.4, 77.4, "Component-specific inputs", fontsize=7.4, color=C_MUTED, ha="right", va="center", zorder=4)
    ax.plot([93.0, 182.4], [74.9, 74.9], color=C_LINE, lw=0.7, zorder=3)

    bindings = [
        (71.9, C_HEAT, "GENERATES_HEAT",    r"$U_p \to Q_p$",      "Heat input"),
        (66.1, C_COOL, "REGULATES_COOLING", r"$B_p \to b_p, k_p$", "Cooling & dissipation"),
        (60.3, C_PLUM, "GOVERNS_REGIME",    r"$R_p \to g_p, k_p$", "Regime modulation"),
    ]
    for idx, (by, col, rel_txt, math_txt, desc_txt) in enumerate(bindings):
        draw_rect(ax, 94.8, by - 1.2, 2.4, 2.4, ec=col, fc=WHITE, lw=1.25, zorder=4)
        ax.text(98.4, by, rel_txt, fontsize=7.2, fontweight="bold", color=C_INK, ha="left", va="center", zorder=4)
        draw_arrow(ax, (130.6, by), (135.0, by), color=col, lw=1.2, ms=5.6, zorder=4)
        ax.text(136.4, by, math_txt, fontsize=8.1, color=C_INK, ha="left", va="center", zorder=4)
        ax.text(180.8, by, desc_txt, fontsize=7.1, color=C_MUTED, ha="right", va="center", zorder=4)
        if idx < 2:
            ax.plot([94.6, 180.8], [by - 2.9, by - 2.9], color=C_LINE, lw=0.55, zorder=3)

    # --- Block 2: Candidate prior compilation -> Abstract P x J matrix W ---
    draw_rect(ax, 93.0, 27.0, 89.4, 28.0, ec=C_TEAL, fc=WHITE, lw=1.05, ls="--", zorder=2)
    ax.text(95.2, 52.6, r"Candidate prior matrix $\mathbf{W}$ ($P \times J$)", fontsize=8.3, fontweight="bold", color=C_INK, ha="left", va="center", zorder=4)

    # Abstract schematic P x J matrix (5 rows x 15 cols — strictly schematic, no instance dimensions!)
    n_r, n_c = 5, 15
    cw, rh = 3.55, 2.40
    mat_w = n_c * cw   # 53.25 mm
    mat_h = n_r * rh   # 12.00 mm
    mx0 = 114.2
    my0 = 33.4

    # Clean sparse schematic pattern (no relationship to 4x44!)
    linked_cells = {
        (0, 1), (0, 2), (0, 6), (0, 11),
        (1, 0), (1, 4), (1, 5), (1, 9), (1, 13),
        (2, 2), (2, 7), (2, 8), (2, 12),
        (3, 1), (3, 5), (3, 10), (3, 14),
        (4, 3), (4, 8), (4, 11), (4, 13),
    }
    for r in range(n_r):
        ry = my0 + (n_r - 1 - r) * rh
        for c in range(n_c):
            fc = C_TEAL if (r, c) in linked_cells else C_NONPRIOR
            ax.add_patch(Rectangle(
                (mx0 + c * cw + 0.12, ry + 0.12),
                cw - 0.24, rh - 0.24,
                facecolor=fc, edgecolor="none", zorder=4,
            ))
    ax.add_patch(Rectangle(
        (mx0 - 0.15, my0 - 0.15), mat_w + 0.30, mat_h + 0.30,
        facecolor="none", edgecolor=C_SLATE, linewidth=0.95, zorder=5,
    ))

    # Dimension brackets: P (left) and J (top)
    bx_l = mx0 - 2.2
    ax.plot([bx_l + 1.0, bx_l, bx_l, bx_l + 1.0], [my0, my0, my0 + mat_h, my0 + mat_h], color=C_SLATE, lw=0.85, zorder=5)
    ax.text(bx_l - 1.6, my0 + mat_h / 2.0 + 1.7, r"$P$", fontsize=8.4, color=C_INK, ha="right", va="center", zorder=5)
    ax.text(bx_l - 1.6, my0 + mat_h / 2.0 - 1.9, "targets", fontsize=7.2, color=C_MUTED, ha="right", va="center", zorder=5)

    # Top horizontal bracket for J (clean continuous bracket with label centered just above)
    by_t = my0 + mat_h + 1.5
    ax.plot([mx0, mx0, mx0 + mat_w, mx0 + mat_w], [by_t - 0.85, by_t, by_t, by_t - 0.85], color=C_SLATE, lw=0.85, zorder=5)
    ax.text(mx0 + mat_w / 2.0, by_t + 1.2, r"$J$ candidate channels", fontsize=7.4, color=C_INK, ha="center", va="bottom", zorder=6)

    # Schematic matrix legend inside Block 2 (strictly w_low and w_high, NO numerical values)
    ly_m = 29.8
    ax.add_patch(Rectangle((102.0, ly_m - 1.1), 3.4, 2.2, facecolor=C_TEAL, edgecolor="none", zorder=4))
    ax.text(106.6, ly_m, r"Candidate-linked ($w_{\mathrm{low}}$)", fontsize=7.6, color=C_INK, ha="left", va="center", zorder=4)

    ax.add_patch(Rectangle((146.5, ly_m - 1.1), 3.4, 2.2, facecolor=C_NONPRIOR, edgecolor=C_SLATE, lw=0.7, zorder=4))
    ax.text(151.1, ly_m, r"Unlinked ($w_{\mathrm{high}}$)", fontsize=7.6, color=C_INK, ha="left", va="center", zorder=4)

    # Downward dashed teal arrow into Knowledge-weighted sparse regularization box
    draw_arrow(ax, (137.7, 27.0), (137.7, 22.8), color=C_TEAL, lw=1.4, ls="--", ms=7.0)

    draw_rect(ax, 102.5, 11.4, 70.4, 11.2, ec=C_TEAL, fc=WHITE, lw=1.4, ls="--", zorder=3)
    ax.text(137.7, 19.4, "Knowledge-weighted sparse regularization", fontsize=7.8, fontweight="bold", color=C_INK, ha="center", va="center", zorder=4)
    ax.text(137.7, 14.4, r"$(\lambda / P)\sum w_{jp}|a_{jp}|$", fontsize=9.0, color=C_INK, ha="center", va="center", zorder=4)

    # --- Shared Bottom Legend Row ---
    ax.plot([2.0, 188.0], [7.6, 7.6], color=C_LINE, lw=0.75)
    ly = 3.6
    leg_items = [
        (3.0,   C_SLATE, "Subsystem"),
        (27.5,  C_THERM, "Component"),
        (54.0,  C_HEAT,  "Load sensor"),
        (81.5,  C_COOL,  "Cooling sensor"),
        (111.5, C_PLUM,  "Operating regime"),
    ]
    for lx, ec, lbl in leg_items:
        draw_rect(ax, lx, ly - 1.5, 3.6, 3.0, ec=ec, fc=WHITE, lw=1.15)
        ax.text(lx + 4.8, ly, lbl, fontsize=7.6, color=C_INK, va="center")

    draw_arrow(ax, (143.0, ly), (150.5, ly), color=C_SLATE, lw=1.35, ms=6.0)
    ax.text(151.8, ly, r"$E_{\mathrm{det}}$", fontsize=8.0, color=C_INK, va="center")
    draw_arrow(ax, (164.0, ly), (171.5, ly), color=C_TEAL, lw=1.35, ls="--", ms=6.0)
    ax.text(172.8, ly, r"$E_{\mathrm{cand}}$", fontsize=8.0, color=C_INK, va="center")

    return save_fig(fig, "Fig03_ontology_schema_and_compilation", extra_audit=audit_fig3_no_instances)


# =============================================================================
# REFACTORED FIG. 8 — Unified Full-Width Integrated KG-to-Matrix Data Figure
# Single shared-X canvas (7.20 in x 4.41 in, white vector, zero panel split):
#   - Lower ~35%: Full 4 x 44 compiled prior penalty matrix W + group brackets
#   - Upper ~65%: Full 70-node / 86-edge JSON-LD graph projecting onto W cols
# =============================================================================
def build_fig8_instantiated():
    kg_data = verify_jsonld_triples()
    mat_W, row_labels, col_groups, exog_cross_cols = load_real_compiled_prior()

    # Canvas: 7.20 in x 4.41 in (182.88 mm x 112.0 mm)
    W_MM = 7.20 * 25.4   # 182.88 mm
    H_MM = 112.0         # 4.41 in
    fig, ax = make_canvas(H_MM, w_mm=W_MM)

    # -------------------------------------------------------------------------
    # 1. Shared X-Axis Geometry for the 44 Matrix Columns (6 Channel Groups)
    # -------------------------------------------------------------------------
    mx0 = 22.8
    cw = 3.16            # 44 * 3.16 = 139.04 mm
    group_gap = 1.35     # 5 * 1.35 = 6.75 mm -> total span = 145.79 mm (mx1 = 168.59 mm)

    col_x = np.zeros(44, dtype=float)
    group_spans: list[tuple[str, int, int, float, float]] = []
    cur_x = mx0
    for g_idx, (gname, c0, c1) in enumerate(col_groups):
        if g_idx > 0:
            cur_x += group_gap
        gx0 = cur_x
        for c in range(c0, c1):
            col_x[c] = cur_x + (c - c0 + 0.5) * cw
        gx1 = cur_x + (c1 - c0) * cw
        group_spans.append((gname, c0, c1, gx0, gx1))
        cur_x = gx1
    mx1 = cur_x

    # -------------------------------------------------------------------------
    # 2. Lower Part (~35% height): Full 4 x 44 Prior Penalty Matrix W
    # -------------------------------------------------------------------------
    my0 = 24.4
    rh = 5.75
    mat_h = 4.0 * rh     # 23.0 mm -> matrix y in [24.4, 47.4]
    my1 = my0 + mat_h

    # Row labels (left) & prior link counts (right)
    prior_x = mx1 + 6.8
    ax.text(
        prior_x, my1 + 1.4, "Prior",
        fontsize=7.5, fontweight="bold", color=C_INK, ha="center", va="bottom", zorder=8,
    )

    for r in range(4):
        ry = my0 + (3 - r) * rh
        rcy = ry + 0.5 * rh
        ax.text(
            mx0 - 1.8, rcy, row_labels[r],
            fontsize=8.0, color=C_INK, ha="right", va="center",
            fontweight="normal",
            zorder=8,
        )
        n_prior = int((mat_W[r] <= 1.5).sum())
        ax.text(
            prior_x, rcy, f"{n_prior}/44",
            fontsize=7.6, color=C_INK, ha="center", va="center",
            fontweight="normal",
            zorder=8,
        )
        for c in range(44):
            fc = C_TEAL if mat_W[r, c] <= 1.5 else C_NONPRIOR
            ax.add_patch(Rectangle(
                (col_x[c] - 0.5 * cw + 0.16, ry + 0.34),
                cw - 0.32, rh - 0.68,
                facecolor=fc, edgecolor="none", zorder=4,
            ))

    # Crisp group frames around each of the 6 matrix blocks (clean vertical rhythm)
    for gname, c0, c1, gx0, gx1 in group_spans:
        for r in range(1, 4):
            ry = my0 + r * rh
            ax.plot([gx0, gx1], [ry, ry], color=WHITE, lw=0.75, zorder=5)
        ax.add_patch(Rectangle(
            (gx0 - 0.08, my0 - 0.08), (gx1 - gx0) + 0.16, mat_h + 0.16,
            facecolor="none", edgecolor=C_SLATE, linewidth=0.80, zorder=6,
        ))

        # Bottom group bracket + group name & channel count
        by_b = my0 - 1.4
        ax.plot(
            [gx0 + 0.25, gx0 + 0.25, gx1 - 0.25, gx1 - 0.25],
            [by_b + 0.85, by_b, by_b, by_b + 0.85],
            color=C_SLATE, lw=0.80, zorder=6,
        )
        gcx = 0.5 * (gx0 + gx1)
        ax.text(
            gcx, by_b - 2.3, gname,
            fontsize=7.6, fontweight="bold", color=C_INK,
            ha="center", va="center", zorder=7,
        )
        ax.text(
            gcx, by_b - 5.6, f"({c1 - c0})",
            fontsize=7.1, color=C_MUTED,
            ha="center", va="center", zorder=7,
        )

    # -------------------------------------------------------------------------
    # 3. Parse JSON-LD Entities & Assign Deterministic Shared-X Coordinates
    # -------------------------------------------------------------------------
    nodes_by_id = {n["@id"]: n for n in kg_data["nodes"]}
    edges = kg_data["edges"]

    comp_ids = [
        "comp:m1_motor",
        "comp:m3_reducer",
        "comp:gear_oil_tank",
        "comp:hydraulic_oil_tank",
    ]
    comp_to_row = {cid: idx for idx, cid in enumerate(comp_ids)}
    exog_to_col = {ch: 3 + idx for idx, ch in enumerate(exog_cross_cols)}

    # Target Component layer (upper-middle)
    Y_TOP = 100.8        # 5 Subsystems + 2 OperatingRegimes
    Y_MID_SENS = 86.4    # Non-auxiliary sensors (load, cooling, target_temp)
    Y_TARGET = 73.2      # 4 Core Target Components
    Y_ANCHOR = my1 + 0.15  # Exact top edge of matrix W

    pos: dict[str, tuple[float, float]] = {}

    # 3a. Top layer: 2 OperatingRegimes (left) + 5 Subsystems (aligned with columns)
    pos["regime:excavation"]    = (24.0,  Y_TOP)
    pos["regime:shutdown"]      = (41.5,  Y_TOP)
    pos["sub:main_drive"]       = (69.5,  Y_TOP)
    pos["sub:cooling"]          = (101.5, Y_TOP)
    pos["sub:gear_lubrication"] = (127.0, Y_TOP)
    pos["sub:auxiliary_shield"] = (146.5, Y_TOP)
    pos["sub:hydraulic"]        = (164.0, Y_TOP)

    # 3b. Target Component layer: 4 large nodes aligned above their column domains
    pos["comp:m1_motor"]           = (51.0,  Y_TARGET)
    pos["comp:m3_reducer"]         = (88.5,  Y_TARGET)
    pos["comp:gear_oil_tank"]      = (126.5, Y_TARGET)
    pos["comp:hydraulic_oil_tank"] = (160.5, Y_TARGET)

    # 3c. Non-auxiliary sensors grouped cleanly under their corresponding subsystem
    # Main Drive (5 load + 2 target_temp)
    pos["sensor:temp:M1电机温度"] = (44.0, Y_MID_SENS)
    pos["sensor:load:M1电机电流"] = (48.8, Y_MID_SENS)
    pos["sensor:load:M1电机扭矩"] = (53.6, Y_MID_SENS)
    pos["sensor:load:刀盘扭矩"]   = (65.5, Y_MID_SENS)
    pos["sensor:load:M3电机扭矩"] = (76.5, Y_MID_SENS)
    pos["sensor:load:M3电机电流"] = (81.3, Y_MID_SENS)
    pos["sensor:temp:M3减速机温度"] = (86.1, Y_MID_SENS)

    # Cooling Water (5 cooling sensors directly beneath sub:cooling)
    cool_ids = [
        "sensor:cool:内循环进水温度",
        "sensor:cool:外水进水温度",
        "sensor:cool:内循环出水温度",
        "sensor:cool:内循环流量",
        "sensor:cool:外水进水流量",
    ]
    for idx, cid in enumerate(cool_ids):
        pos[cid] = (93.5 + idx * 4.0, Y_MID_SENS)

    # Gear Lubrication (1 target_temp + 1 load)
    pos["sensor:temp:齿轮油箱温度"] = (123.5, Y_MID_SENS)
    pos["sensor:load:推力"]         = (130.5, Y_MID_SENS)

    # Hydraulic Actuation (1 target_temp + 3 load)
    pos["sensor:temp:液压油箱温度"] = (153.5, Y_MID_SENS)
    pos["sensor:load:推进泵压力"]   = (158.0, Y_MID_SENS)
    pos["sensor:load:辅助系统压力"] = (162.5, Y_MID_SENS)
    pos["sensor:load:撑靴泵压力"]   = (167.0, Y_MID_SENS)

    # 3d. Auxiliary sensors (all 41 aux nodes anchored directly on cols 3..43)
    for ch, c_idx in exog_to_col.items():
        pos[f"sensor:aux:{ch}"] = (float(col_x[c_idx]), Y_ANCHOR)

    # Verify all 70 JSON-LD nodes received coordinates
    missing_nodes = set(nodes_by_id.keys()) - set(pos.keys())
    assert not missing_nodes, f"Unpositioned JSON-LD nodes: {missing_nodes}"

    # -------------------------------------------------------------------------
    # 4. Draw 48 Deterministic Edges E_det (thin solid curves, alpha ~ 0.45)
    # -------------------------------------------------------------------------
    det_edges = [e for e in edges if e["category"] == "deterministic"]
    cand_edges = [e for e in edges if e["category"] == "candidate"]
    assert len(det_edges) == 48 and len(cand_edges) == 38

    for e in det_edges:
        src, tgt, rtype = e["source"], e["target"], e["relationType"]
        x0, y0 = pos[src]
        x1, y1 = pos[tgt]

        if rtype == "BELONGS_TO" and nodes_by_id[tgt]["entityType"] == "Subsystem":
            # Component -> Subsystem (sweeps gracefully upward around mid-sensor tier)
            dx = x1 - x0
            p0 = (x0, y0 + 2.8)
            p1 = (x0 + 0.15 * dx, y0 + 11.0)
            p2 = (x1 - 0.15 * dx, y1 - 11.0)
            p3 = (x1, y1 - 2.1)
            draw_bezier_curve(ax, p0, p1, p2, p3, color=C_SLATE, lw=0.95, ls="-", alpha=0.52, zorder=3)
        elif rtype == "GOVERNS_REGIME":
            # OperatingRegime -> Component (sweeps smoothly above mid-sensor row before dropping)
            dx = x1 - x0
            p0 = (x0, y0 - 2.1)
            p1 = (x0 + 0.30 * dx, y0 - 4.8)
            p2 = (x1 - 0.14 * dx, y1 + 17.5)
            p3 = (x1, y1 + 2.8)
            draw_bezier_curve(ax, p0, p1, p2, p3, color="#64748B", lw=0.72, ls="-", alpha=0.38, zorder=2)
        elif rtype == "REGULATES_COOLING":
            # Cooling sensor -> Component (symmetric gentle downward fan)
            p0 = (x0, y0 - 1.2)
            p1 = (x0, y0 - 6.0)
            p2 = (x1, y1 + 7.2)
            p3 = (x1, y1 + 2.8)
            draw_bezier_curve(ax, p0, p1, p2, p3, color="#64748B", lw=0.68, ls="-", alpha=0.34, zorder=2)
        else:
            # GENERATES_HEAT (load -> comp) & BELONGS_TO (target_temp -> comp)
            p0 = (x0, y0 - 1.2)
            p1 = (x0, y0 - 5.6)
            p2 = (x1, y1 + 6.4)
            p3 = (x1, y1 + 2.8)
            draw_bezier_curve(ax, p0, p1, p2, p3, color=C_SLATE, lw=0.82, ls="-", alpha=0.46, zorder=3)

    # -------------------------------------------------------------------------
    # 5. Draw 38 Candidate Edges E_cand (teal dashed Bézier curves -> Matrix W)
    # -------------------------------------------------------------------------
    # Map every candidate edge to its exact matrix cell (row, col) and verify W == 1
    cand_by_target: dict[str, list[tuple[int, dict]]] = {cid: [] for cid in comp_ids}
    linked_cols: set[int] = set()
    verified_cells: set[tuple[int, int]] = set()

    for e in cand_edges:
        src, tgt = e["source"], e["target"]
        r_idx = comp_to_row[tgt]
        if src.startswith("sensor:aux:"):
            ch_cn = src[len("sensor:aux:"):]
            c_idx = exog_to_col[ch_cn]
        else:
            # Cross-target component edge -> maps to exact slot in Tgt cols 0..2
            other_q = [q for q in range(4) if q != r_idx]
            c_idx = other_q.index(comp_to_row[src])
        assert mat_W[r_idx, c_idx] <= 1.5, f"Candidate edge {src}->{tgt} does not match prior cell ({r_idx},{c_idx})"
        cand_by_target[tgt].append((c_idx, e))
        linked_cols.add(c_idx)
        verified_cells.add((r_idx, c_idx))

    assert len(verified_cells) == int((mat_W <= 1.5).sum()) == 38

    # Emit smooth Bézier curves from each Target node down to exact matrix column top edge
    R_TGT = 3.05
    for cid in comp_ids:
        tx, ty = pos[cid]
        items = sorted(cand_by_target[cid], key=lambda kv: col_x[kv[0]])
        n_it = len(items)
        for k, (c_idx, _e) in enumerate(items):
            cx = float(col_x[c_idx])
            # Gently fan departure x across the lower arc of the target circle
            frac = (k / (n_it - 1) - 0.5) if n_it > 1 else 0.0
            x_dep = tx + frac * 3.0
            y_dep = ty - np.sqrt(max(R_TGT**2 - (x_dep - tx)**2, 0.25))
            dx_abs = abs(cx - tx)

            # Control points: smooth fan departure, strictly vertical entry onto matrix col top!
            p0 = (x_dep, y_dep)
            p1 = (x_dep + 0.10 * (cx - x_dep), ty - 11.2 - 0.025 * dx_abs)
            p2 = (cx, Y_ANCHOR + 11.0 + 0.025 * dx_abs)
            p3 = (cx, Y_ANCHOR)

            draw_bezier_curve(
                ax, p0, p1, p2, p3,
                color=C_TEAL, lw=0.82, ls=(0, (3.2, 1.9)), alpha=0.68, zorder=4,
            )

    # -------------------------------------------------------------------------
    # 6. Draw All 70 Entity Nodes (Layered on Top of Edges)
    # -------------------------------------------------------------------------
    # 6a. Matrix-top anchor dots (41 aux sensors + active Tgt landing column)
    for c_idx in range(44):
        cx = float(col_x[c_idx])
        is_linked = c_idx in linked_cols
        if c_idx >= 3:
            # Real JSON-LD auxiliary sensor node
            ax.add_patch(Circle(
                (cx, Y_ANCHOR),
                radius=0.72 if is_linked else 0.52,
                facecolor=C_TEAL if is_linked else "#CBD5E1",
                edgecolor=WHITE if is_linked else "#94A3B8",
                linewidth=0.45 if is_linked else 0.35,
                zorder=9 if is_linked else 8,
            ))
        elif is_linked:
            # Cross-target landing point in Tgt group (col 1)
            ax.add_patch(Circle(
                (cx, Y_ANCHOR),
                radius=0.72,
                facecolor=C_TEAL,
                edgecolor=WHITE,
                linewidth=0.45,
                zorder=9,
            ))

    # 6b. Non-auxiliary sensors (mid-upper tier: 9 load, 5 cooling, 4 target_temp)
    for nid, n in nodes_by_id.items():
        if n["entityType"] != "Sensor":
            continue
        role = n["sensorRole"]
        if role in ("aux_temp", "aux_flow_press"):
            continue
        nx, ny = pos[nid]
        if role == "load":
            fc, ec, rad = C_HEAT, WHITE, 1.45
        elif role == "cooling":
            fc, ec, rad = C_COOL, WHITE, 1.45
        else:  # target_temp
            fc, ec, rad = C_THERM_BG, C_THERM, 1.30
        ax.add_patch(Circle(
            (nx, ny), radius=rad,
            facecolor=fc, edgecolor=ec,
            linewidth=0.95 if role == "target_temp" else 0.70,
            zorder=10,
        ))

    # 6c. Top layer: 5 Subsystems & 2 OperatingRegimes (medium circles + clean labels above)
    top_specs = [
        ("regime:excavation",    "Excavation",    C_PLUM),
        ("regime:shutdown",      "Shutdown",      C_PLUM),
        ("sub:main_drive",       "Main drive",    C_SLATE),
        ("sub:cooling",          "Cooling water", C_SLATE),
        ("sub:gear_lubrication", "Gear lubr.",    C_SLATE),
        ("sub:auxiliary_shield", "Aux. & seal",   C_SLATE),
        ("sub:hydraulic",        "Hydraulic",     C_SLATE),
    ]
    R_TOP = 2.25
    for nid, lbl, col in top_specs:
        nx, ny = pos[nid]
        ax.add_patch(Circle(
            (nx, ny), radius=R_TOP,
            facecolor=col, edgecolor=WHITE, linewidth=0.95, zorder=11,
        ))
        ax.text(
            nx, ny + R_TOP + 2.2, lbl,
            fontsize=7.6, fontweight="bold", color=C_INK,
            ha="center", va="bottom", zorder=12,
        )

    # 6d. Core Target Components (4 large circles + crisp labels, zero overlap)
    tgt_labels = [
        ("comp:m1_motor",           "M1 Motor"),
        ("comp:m3_reducer",         "M3 Reducer"),
        ("comp:gear_oil_tank",      "Gear Tank"),
        ("comp:hydraulic_oil_tank", "Hydr. Tank"),
    ]
    for cid, lbl in tgt_labels:
        tx, ty = pos[cid]
        # Outer white halo ring for effortless legibility over curves
        ax.add_patch(Circle(
            (tx, ty), radius=R_TGT + 0.55,
            facecolor=WHITE, edgecolor="none", zorder=11,
        ))
        ax.add_patch(Circle(
            (tx, ty), radius=R_TGT,
            facecolor=C_THERM, edgecolor=WHITE, linewidth=0.85, zorder=12,
        ))
        # Snug opaque white-pill label right beneath target dot (zero stray dash gap)
        text_pill(
            ax, tx, ty - R_TGT - 1.75, lbl,
            fontsize=8.0, color=C_INK, ha="center", va="center",
            weight="bold", pad=0.32, alpha=0.98, zorder=14,
        )

    # -------------------------------------------------------------------------
    # 7. Concise Unified Bottom Legend (Centered, 2 Clean Balanced Rows)
    # -------------------------------------------------------------------------
    ax.plot([10.5, 178.5], [12.4, 12.4], color=C_LINE, lw=0.65, zorder=2)

    # Row 1 (y = 8.4): Node types (horizontally balanced)
    ly1 = 8.4
    node_leg = [
        (16.5,  2.10, C_THERM,    WHITE,   0.7,  "Target component"),
        (48.5,  1.65, C_SLATE,    WHITE,   0.7,  "Subsystem"),
        (71.5,  1.65, C_PLUM,     WHITE,   0.7,  "Operating regime"),
        (103.0, 1.30, C_HEAT,     WHITE,   0.6,  "Load sensor"),
        (127.5, 1.30, C_COOL,     WHITE,   0.6,  "Cooling sensor"),
        (154.5, 1.15, C_THERM_BG, C_THERM, 0.85, "Obs. sensor"),
    ]
    for lx, r_m, fc, ec, lw_m, lbl in node_leg:
        ax.add_patch(Circle((lx, ly1), radius=r_m, facecolor=fc, edgecolor=ec, linewidth=lw_m, zorder=10))
        ax.text(lx + r_m + 1.8, ly1, lbl, fontsize=7.3, color=C_INK, ha="left", va="center", zorder=10)

    # Row 2 (y = 3.2): Edge types + Matrix cells (horizontally centered)
    ly2 = 3.2
    ax.plot([23.5, 30.5], [ly2, ly2], color=C_SLATE, lw=1.15, ls="-", alpha=0.65, zorder=10)
    ax.text(32.2, ly2, r"$E_{\mathrm{det}}$ (48)", fontsize=7.5, color=C_INK, ha="left", va="center", zorder=10)

    ax.plot([56.5, 63.5], [ly2, ly2], color=C_TEAL, lw=1.15, ls=(0, (3.2, 1.9)), zorder=10)
    ax.text(65.2, ly2, r"$E_{\mathrm{cand}}$ (38)", fontsize=7.5, color=C_INK, ha="left", va="center", zorder=10)

    ax.add_patch(Rectangle((93.0, ly2 - 1.35), 3.6, 2.7, facecolor=C_TEAL, edgecolor="none", zorder=10))
    ax.text(98.0, ly2, r"Prior ($w_{\mathrm{low}} = 1$)", fontsize=7.5, color=C_INK, ha="left", va="center", zorder=10)

    ax.add_patch(Rectangle((128.5, ly2 - 1.35), 3.6, 2.7, facecolor=C_NONPRIOR, edgecolor=C_SLATE, lw=0.7, zorder=10))
    ax.text(133.5, ly2, r"Non-prior ($w_{\mathrm{high}} = 5$)", fontsize=7.5, color=C_INK, ha="left", va="center", zorder=10)

    return save_fig(fig, "Fig08_instantiated_kg_and_prior_matrix")


if __name__ == "__main__":
    audit_system_fonts()
    print("\n=== 2. Building & Auditing v15 Fig. 3 and Fig. 8 ===")
    build_fig3_conceptual()
    build_fig8_instantiated()
    print("\n=== ALL AUDITS PASSED ===")
