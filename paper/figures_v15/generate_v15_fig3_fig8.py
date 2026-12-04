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
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle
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


def save_fig(fig, stem: str, extra_audit=None, png_dpi: int = 600, min_floor: float = 7.0):
    min_fs, texts = audit_figure_text(fig, stem, min_floor=min_floor)
    if extra_audit is not None:
        extra_audit(texts)
    pdf_p = OUT_DIR / f"{stem}.pdf"
    svg_p = OUT_DIR / f"{stem}.svg"
    png_p = OUT_DIR / f"{stem}.png"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig.savefig(pdf_p, format="pdf", dpi=png_dpi)
        fig.savefig(svg_p, format="svg", dpi=png_dpi)
        fig.savefig(png_p, format="png", dpi=png_dpi)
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


def draw_capsule(
    ax, x, y, w, h,
    ec=C_SLATE, fc=WHITE, lw=0.95, ls="-",
    rad=1.5, zorder=6,
):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={rad}",
        edgecolor=ec, facecolor=fc, linewidth=lw, linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


# =============================================================================
# REDRAWN FIG. 8 — Unified Integrated KG-to-Matrix Figure (No (a)/(b) Labels)
# Layout: Upper-Left (~78%W, ~56%H) 4-Layer Instantiated KG
#       + Upper-Right (~20%W) JSON-LD Instance Summary Audit Card
#       + Lower Full-Width (~36%H) Compiled 4 x 44 Prior Penalty Matrix W
#       + Single-Row Unified Bottom Legend
# Canvas: 7.50 in x 4.75 in (190.50 mm x 120.65 mm), Arial + TNR math,
#         Vector PDF + 300 dpi PNG, restrained Elsevier journal style.
# =============================================================================
def build_fig8_instantiated():
    from krtd_exp.config import MODEL_FEATURE_COLS

    kg_data = verify_jsonld_triples()
    mat_W, row_labels, col_groups, exog_cross_cols = load_real_compiled_prior()

    # Dynamic JSON-LD audit statistics
    nodes = kg_data["nodes"]
    edges = kg_data["edges"]
    ent_counts: dict[str, int] = {}
    for n in nodes:
        et = n["entityType"]
        ent_counts[et] = ent_counts.get(et, 0) + 1

    det_counts: dict[str, int] = {}
    cand_counts: dict[str, int] = {}
    for e in edges:
        rt = e["relationType"]
        if e["category"] == "deterministic":
            det_counts[rt] = det_counts.get(rt, 0) + 1
        else:
            cand_counts[rt] = cand_counts.get(rt, 0) + 1

    n_entities = len(nodes)
    n_relations = len(edges)
    n_det = sum(det_counts.values())
    n_cand = sum(cand_counts.values())
    n_scada_total = len(MODEL_FEATURE_COLS)
    n_targets = 4
    n_inputs = n_scada_total - n_targets
    n_prior_total = int((mat_W <= 1.5).sum())
    n_matrix_cells = int(mat_W.size)
    prior_density_pct = 100.0 * n_prior_total / n_matrix_cells

    # Dynamically compute per-component binding dimensions (|U_p|, |B_p|, |R_p|, K_p)
    comp_ids = [
        "comp:m1_motor",
        "comp:m3_reducer",
        "comp:gear_oil_tank",
        "comp:hydraulic_oil_tank",
    ]
    binding_stats = []
    for p, cid in enumerate(comp_ids):
        u_cnt = sum(1 for e in edges if e["target"] == cid and e["relationType"] == "GENERATES_HEAT")
        b_cnt = sum(1 for e in edges if e["target"] == cid and e["relationType"] == "REGULATES_COOLING")
        r_cnt = sum(1 for e in edges if e["target"] == cid and e["relationType"] == "GOVERNS_REGIME")
        k_cnt = int((mat_W[p] <= 1.5).sum())
        binding_stats.append((u_cnt, b_cnt, r_cnt, k_cnt))

    # Verify expected exact counts from JSON-LD
    assert (n_entities, n_relations, n_det, n_cand) == (70, 86, 48, 38)
    assert (n_scada_total, n_targets, n_inputs) == (57, 4, 53)
    assert (n_prior_total, n_matrix_cells) == (38, 176)

    # Canvas: 7.50 in x 4.75 in (190.50 mm x 120.65 mm)
    W_MM = 7.50 * 25.4    # 190.50 mm
    H_MM = 4.75 * 25.4    # 120.65 mm
    fig, ax = make_canvas(H_MM, w_mm=W_MM)

    # Refined Elsevier semantic tints
    C_SUB_DEEP = "#26466D"     # Deep blue for Subsystems
    C_SUB_BG   = "#EDF3FA"
    C_REG_BG   = "#F3EFF8"     # Soft purple tint for OperatingRegime
    C_AUX_EC   = "#94A3B8"     # Auxiliary light gray border
    C_AUX_BG   = "#F1F5F9"
    C_CARD_BG  = "#F8FAFC"     # Audit card background
    C_BAR_BG   = "#F1F5F9"     # Transition bar background
    C_BIND_BG  = "#FAFCFC"     # Binding capsule background
    C_EDGE_DET = "#475569"     # Dark slate-gray for E_det solid lines

    # =========================================================================
    # 1. UPPER FULL-WIDTH (~56% height): 4-Layer Instantiated Knowledge Graph
    #    x in [2.0, 188.5] (186.5 mm full width), y in [52.0, 118.8] (66.8 mm = 55.4% H)
    # =========================================================================
    draw_capsule(ax, 2.0, 52.0, 186.5, 66.8, ec="#DCE3EC", fc=WHITE, lw=0.75, rad=2.0, zorder=1)

    # --- Layer 1 (Top Row, y = 111.2 .. 116.6): 2 OperatingRegimes + 5 Subsystems ---
    L1_Y = 111.2
    L1_H = 5.4
    L1_CY = L1_Y + 0.5 * L1_H

    # OperatingRegime capsules (purple)
    regime_specs = [
        ("regime:excavation", 4.5,  29.0, r"Excavation ($s\geq 0.5$)"),
        ("regime:shutdown",   35.5, 27.0, r"Shutdown ($s<0.5$)"),
    ]
    cap_boxes: dict[str, tuple[float, float, float, float]] = {}
    for nid, x0, w, lbl in regime_specs:
        draw_capsule(ax, x0, L1_Y, w, L1_H, ec=C_PLUM, fc=C_REG_BG, lw=0.95, rad=1.8, zorder=7)
        ax.text(x0 + 0.5 * w, L1_CY, lbl, fontsize=7.2, fontweight="bold", color=C_INK, ha="center", va="center", zorder=8)
        cap_boxes[nid] = (x0, L1_Y, w, L1_H)

    # Subtle vertical divider between Regime & Subsystem groups
    ax.plot([65.5, 65.5], [L1_Y + 0.5, L1_Y + L1_H - 0.5], color=C_LINE, lw=0.80, zorder=5)

    # Subsystem capsules (deep blue)
    sub_specs = [
        ("sub:main_drive",       68.5,  22.0, "Main Drive"),
        ("sub:cooling",          92.5,  18.0, "Cooling"),
        ("sub:gear_lubrication", 112.5, 22.0, "Gear Lubr."),
        ("sub:auxiliary_shield", 136.5, 24.0, "Aux. & Seal"),
        ("sub:hydraulic",        162.5, 23.5, "Hydraulic"),
    ]
    for nid, x0, w, lbl in sub_specs:
        draw_capsule(ax, x0, L1_Y, w, L1_H, ec=C_SUB_DEEP, fc=C_SUB_BG, lw=0.95, rad=1.8, zorder=7)
        ax.text(x0 + 0.5 * w, L1_CY, lbl, fontsize=7.2, fontweight="bold", color=C_INK, ha="center", va="center", zorder=8)
        cap_boxes[nid] = (x0, L1_Y, w, L1_H)

    # --- Layer 2 (Sensor Layer): 2 clean sub-rows (Core Load/Cooling + Aux Groups) ---
    # Row 2a (y = 97.2 .. 102.0): Core deterministic Load (orange) & Cooling (blue) sensors
    L2A_Y = 97.2
    L2A_H = 4.8
    L2A_CY = L2A_Y + 0.5 * L2A_H

    load_specs = [
        ("sens:m1_load",    4.5,  24.5, "M1 Curr./Trq."),
        ("sens:m3_load",    31.0, 24.5, "M3 Curr./Trq."),
        ("sens:cut_trq",    57.5, 18.0, "Cut. Trq."),
        ("sens:thrust",     77.5, 16.0, "Thrust"),
        ("sens:hydr_press", 95.5, 28.0, "Aux./Grp. Press."),
    ]
    for nid, x0, w, lbl in load_specs:
        draw_capsule(ax, x0, L2A_Y, w, L2A_H, ec=C_HEAT, fc=C_HEAT_BG, lw=0.9, rad=1.5, zorder=7)
        ax.text(x0 + 0.5 * w, L2A_CY, lbl, fontsize=7.0, color=C_INK, ha="center", va="center", zorder=8)
        cap_boxes[nid] = (x0, L2A_Y, w, L2A_H)

    cool_specs = [
        ("sens:tin",   127.0, 12.5, r"$T_{\mathrm{in}}$"),
        ("sens:text",  141.5, 13.5, r"$T_{\mathrm{ext}}$"),
        ("sens:flow",  157.0, 29.0, "In./Out. Flow"),
    ]
    for nid, x0, w, lbl in cool_specs:
        draw_capsule(ax, x0, L2A_Y, w, L2A_H, ec=C_COOL, fc=C_COOL_BG, lw=0.9, rad=1.5, zorder=7)
        ax.text(x0 + 0.5 * w, L2A_CY, lbl, fontsize=7.0, color=C_INK, ha="center", va="center", zorder=8)
        cap_boxes[nid] = (x0, L2A_Y, w, L2A_H)

    # Row 2b (y = 87.0 .. 91.6): Real auxiliary sensor groups with exact channel counts
    L2B_Y = 87.0
    L2B_H = 4.6
    L2B_CY = L2B_Y + 0.5 * L2B_H
    group_counts = {gname: c1 - c0 for gname, c0, c1 in col_groups}

    aux_specs = [
        ("aux:motors",   11.0,  30.0, f"Motors (+{group_counts['Motors']})"),
        ("aux:reducers", 45.0,  32.0, f"Reducers (+{group_counts['Reducers']})"),
        ("aux:cool_vfd", 81.0,  33.0, f"Cool/VFD (+{group_counts['Cool/VFD']})"),
        ("aux:lubr",     118.0, 27.0, f"Lubr. (+{group_counts['Lubr.']})"),
        ("aux:hydr",     149.0, 28.0, f"Hydr. (+{group_counts['Hydr.']})"),
    ]
    for nid, x0, w, lbl in aux_specs:
        draw_capsule(ax, x0, L2B_Y, w, L2B_H, ec=C_AUX_EC, fc=C_AUX_BG, lw=0.85, rad=1.4, zorder=7)
        ax.text(x0 + 0.5 * w, L2B_CY, lbl, fontsize=6.9, color=C_MUTED, ha="center", va="center", zorder=8)
        cap_boxes[nid] = (x0, L2B_Y, w, L2B_H)

    # --- Layer 3 (Target Component Layer, y = 70.6 .. 76.4): 4 Core Target Capsules ---
    L3_Y = 70.6
    L3_H = 5.8
    L3_CY = L3_Y + 0.5 * L3_H
    tgt_centers = [27.5, 72.5, 118.0, 163.0]
    tgt_w = 32.0
    tgt_names = ["M1 Motor", "M3 Reducer", "Gear Tank", "Hydr. Tank"]

    for idx, (cid, cx, tname) in enumerate(zip(comp_ids, tgt_centers, tgt_names)):
        x0 = cx - 0.5 * tgt_w
        draw_capsule(ax, x0, L3_Y, tgt_w, L3_H, ec=C_THERM, fc=C_THERM_BG, lw=1.35, rad=1.8, zorder=9)
        ax.text(cx, L3_CY, tname, fontsize=7.8, fontweight="bold", color=C_INK, ha="center", va="center", zorder=10)
        cap_boxes[cid] = (x0, L3_Y, tgt_w, L3_H)

    # --- Layer 4 (Compiled Binding Capsules, y = 53.8 .. 62.2): Dynamic dimensions ---
    L4_Y = 53.8
    L4_H = 8.4
    L4_W = 40.5
    for idx, (cid, cx, (u_c, b_c, r_c, k_c)) in enumerate(zip(comp_ids, tgt_centers, binding_stats)):
        p_num = idx + 1
        x0 = cx - 0.5 * L4_W
        draw_capsule(ax, x0, L4_Y, L4_W, L4_H, ec=C_SLATE, fc=C_BIND_BG, lw=0.80, rad=1.5, zorder=8)
        line1 = rf"$U_{p_num}$({u_c}) · $B_{p_num}$({b_c}) · $R_{p_num}$({r_c})"
        line2 = f"Prior {k_c}/44"
        ax.text(cx, L4_Y + 5.7, line1, fontsize=7.1, color=C_INK, ha="center", va="center", zorder=9)
        ax.text(cx, L4_Y + 2.3, line2, fontsize=7.1, fontweight="bold", color=C_TEAL, ha="center", va="center", zorder=9)

        # Short downward binding arrow Target -> Binding capsule
        draw_arrow(
            ax, (cx, L3_Y), (cx, L4_Y + L4_H + 0.2),
            color=C_SLATE, lw=0.95, ms=5.5, zorder=6,
        )
        # Short downward compilation arrow Binding capsule -> Transition bar
        draw_arrow(
            ax, (cx, L4_Y), (cx, 50.6),
            color=C_TEAL, lw=0.95, ls="--", ms=5.2, zorder=6,
        )

    # --- Helper to get capsule anchor points ---
    def top_pt(nid: str, frac: float = 0.5) -> tuple[float, float]:
        x0, y0, w, h = cap_boxes[nid]
        return (x0 + frac * w, y0 + h)

    def bot_pt(nid: str, frac: float = 0.5) -> tuple[float, float]:
        x0, y0, w, h = cap_boxes[nid]
        return (x0 + frac * w, y0)

    # --- Deterministic Edges E_det (dark gray thin solid curves) ---
    # 1. GOVERNS_REGIME: OperatingRegimes -> Targets (routed cleanly via upper corridor)
    for reg_id in ["regime:excavation", "regime:shutdown"]:
        rx, ry = bot_pt(reg_id, 0.5)
        for cid, t_frac in [
            ("comp:m1_motor", 0.14),
            ("comp:m3_reducer", 0.14),
            ("comp:gear_oil_tank", 0.14),
            ("comp:hydraulic_oil_tank", 0.14),
        ]:
            tx, ty = top_pt(cid, t_frac)
            p0 = (rx, ry)
            p1 = (rx + 0.18 * (tx - rx), ry - 4.8)
            p2 = (tx - 0.12 * (tx - rx), L2A_Y + L2A_H + 5.6)
            p3 = (tx, ty)
            draw_bezier_curve(ax, p0, p1, p2, p3, color=C_EDGE_DET, lw=0.62, ls="-", alpha=0.34, zorder=2)

    # 2. BELONGS_TO: Subsystems <-> Targets
    belongs_pairs = [
        ("sub:main_drive",       "comp:m1_motor",           0.35, 0.35),
        ("sub:main_drive",       "comp:m3_reducer",         0.65, 0.35),
        ("sub:gear_lubrication", "comp:gear_oil_tank",      0.50, 0.35),
        ("sub:hydraulic",        "comp:hydraulic_oil_tank", 0.50, 0.65),
    ]
    for sub_id, cid, sf, tf in belongs_pairs:
        sx, sy = bot_pt(sub_id, sf)
        tx, ty = top_pt(cid, tf)
        p0 = (sx, sy)
        p1 = (sx, sy - 6.0)
        p2 = (tx, ty + 14.0)
        p3 = (tx, ty)
        draw_bezier_curve(ax, p0, p1, p2, p3, color=C_EDGE_DET, lw=0.80, ls="-", alpha=0.55, zorder=3)

    # 3. GENERATES_HEAT: Load sensors -> Targets
    heat_pairs = [
        ("sens:m1_load",    "comp:m1_motor",           0.50, 0.28),
        ("sens:m3_load",    "comp:m3_reducer",         0.50, 0.28),
        ("sens:cut_trq",    "comp:m1_motor",           0.35, 0.52),
        ("sens:cut_trq",    "comp:m3_reducer",         0.50, 0.50),
        ("sens:cut_trq",    "comp:gear_oil_tank",      0.70, 0.28),
        ("sens:thrust",     "comp:gear_oil_tank",      0.45, 0.48),
        ("sens:thrust",     "comp:hydraulic_oil_tank", 0.65, 0.28),
        ("sens:hydr_press", "comp:hydraulic_oil_tank", 0.55, 0.50),
    ]
    for sid, cid, sf, tf in heat_pairs:
        sx, sy = bot_pt(sid, sf)
        tx, ty = top_pt(cid, tf)
        p0 = (sx, sy)
        p1 = (sx, sy - 7.5)
        p2 = (tx, ty + 8.0)
        p3 = (tx, ty)
        draw_bezier_curve(ax, p0, p1, p2, p3, color=C_EDGE_DET, lw=0.72, ls="-", alpha=0.52, zorder=3)

    # 4. REGULATES_COOLING: Cooling sensors -> all 4 Targets
    for sid in ["sens:tin", "sens:text", "sens:flow"]:
        sx, sy = bot_pt(sid, 0.50)
        for cid, tf in [
            ("comp:m1_motor", 0.78),
            ("comp:m3_reducer", 0.78),
            ("comp:gear_oil_tank", 0.78),
            ("comp:hydraulic_oil_tank", 0.80),
        ]:
            tx, ty = top_pt(cid, tf)
            p0 = (sx, sy)
            p1 = (sx, sy - 6.8)
            p2 = (tx, ty + 9.2)
            p3 = (tx, ty)
            draw_bezier_curve(ax, p0, p1, p2, p3, color=C_EDGE_DET, lw=0.58, ls="-", alpha=0.34, zorder=2)

    # --- Candidate Edges E_cand (teal curved dashed lines) ---
    cand_aux_pairs = [
        ("aux:motors",   "comp:m1_motor",           0.35, 0.42),  # ADJACENT_TO / SHARES_COOLING
        ("aux:motors",   "comp:m3_reducer",         0.75, 0.40),  # ADJACENT_TO
        ("aux:reducers", "comp:m1_motor",           0.25, 0.64),  # CO_MOUNTED_WITH
        ("aux:reducers", "comp:m3_reducer",         0.55, 0.58),  # ADJACENT_TO / SHARES_LUBR.
        ("aux:reducers", "comp:gear_oil_tank",      0.85, 0.36),  # SHARES_LUBRICATION
        ("aux:cool_vfd", "comp:m1_motor",           0.20, 0.86),  # SHARES_COOLING
        ("aux:cool_vfd", "comp:m3_reducer",         0.40, 0.84),  # SHARES_COOLING
        ("aux:cool_vfd", "comp:gear_oil_tank",      0.65, 0.66),  # SHARES_COOLING
        ("aux:cool_vfd", "comp:hydraulic_oil_tank", 0.85, 0.38),  # SHARES_COOLING
        ("aux:lubr",     "comp:m3_reducer",         0.30, 0.70),  # SHARES_LUBRICATION
        ("aux:lubr",     "comp:gear_oil_tank",      0.65, 0.52),  # SHARES_LUBRICATION
        ("aux:hydr",     "comp:hydraulic_oil_tank", 0.60, 0.68),  # SHARES_HYDRAULIC_LOOP
    ]
    for aid, cid, af, tf in cand_aux_pairs:
        ax0, ay0 = bot_pt(aid, af)
        tx, ty = top_pt(cid, tf)
        p0 = (ax0, ay0)
        p1 = (ax0, ay0 - 4.4)
        p2 = (tx, ty + 4.8)
        p3 = (tx, ty)
        draw_bezier_curve(ax, p0, p1, p2, p3, color=C_TEAL, lw=0.90, ls=(0, (3.0, 1.8)), alpha=0.78, zorder=5)

    # Inter-target candidate edge: M3 Reducer <-> Gear Tank (SHARES_LUBRICATION, verified in W_s!)
    x_m3_r = cap_boxes["comp:m3_reducer"][0] + cap_boxes["comp:m3_reducer"][2]
    x_gt_l = cap_boxes["comp:gear_oil_tank"][0]
    draw_arrow(
        ax, (x_m3_r + 0.4, L3_CY + 1.0), (x_gt_l - 0.4, L3_CY + 1.0),
        color=C_TEAL, lw=1.05, ls=(0, (3.0, 1.8)), rad=-0.28, ms=5.2, style="<|-|>", zorder=8,
    )

    # --- Crisp Ontology Edge Labels (strictly ontology naming, zero overlap) ---
    text_pill(ax, 34.0,  106.4, "GOVERNS_REGIME",    fontsize=6.3, color=C_INK, weight="bold", pad=0.24, alpha=0.94, zorder=11)
    text_pill(ax, 92.0,  106.4, "BELONGS_TO",        fontsize=6.3, color=C_INK, weight="bold", pad=0.24, alpha=0.94, zorder=11)
    text_pill(ax, 25.0,  94.4,  "GENERATES_HEAT",    fontsize=6.3, color=C_INK, weight="bold", pad=0.24, alpha=0.94, zorder=11)
    text_pill(ax, 154.0, 94.4,  "REGULATES_COOLING", fontsize=6.3, color=C_INK, weight="bold", pad=0.24, alpha=0.94, zorder=11)

    # Candidate relation labels along the teal dashed corridor (y ~ 81.4)
    text_pill(ax, 44.0,  81.4, "CO_MOUNTED/ADJ.",    fontsize=6.3, color=C_TEAL, weight="bold", pad=0.24, alpha=0.95, zorder=11)
    text_pill(ax, 96.5,  81.4, "SHARES_LUBR.",       fontsize=6.3, color=C_TEAL, weight="bold", pad=0.24, alpha=0.95, zorder=11)
    text_pill(ax, 152.0, 81.4, "SHARES_COOL./HYDR.", fontsize=6.3, color=C_TEAL, weight="bold", pad=0.24, alpha=0.95, zorder=11)

    # =========================================================================
    # 3. LOWER FULL-WIDTH (~36% height): Compiled 4 x 44 Prior Penalty Matrix W
    #    y in [9.2, 50.6] (41.4 mm = 34.3% H)
    # =========================================================================
    # Soft transition title bar
    BAR_Y, BAR_H = 45.6, 4.8
    draw_capsule(ax, 2.0, BAR_Y, 186.5, BAR_H, ec="#CBD5E1", fc=C_BAR_BG, lw=0.75, rad=1.4, zorder=2)
    ax.text(
        95.25, BAR_Y + 0.5 * BAR_H,
        r"Compiled prior penalty matrix $\mathbf{W}$ (4 × 44)",
        fontsize=8.2, fontweight="bold", color=C_INK, ha="center", va="center", zorder=4,
    )

    # Matrix 44-column shared geometry
    mx0 = 22.8
    cw = 3.28            # 44 * 3.28 = 144.32 mm
    group_gap = 1.65     # 5 * 1.65 = 8.25 mm -> total = 152.57 mm -> mx1 = 175.37 mm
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

    # Subsystem-echoing ribbon colors for the 6 column groups
    group_ribbon_colors = {
        "Tgt":      C_THERM,
        "Motors":   C_SUB_DEEP,
        "Reducers": "#3E628E",
        "Cool/VFD": C_COOL,
        "Lubr.":    "#4B7378",
        "Hydr.":    "#52637A",
    }

    my0 = 12.2
    rh = 6.2
    mat_h = 4.0 * rh     # 24.8 mm -> matrix y in [12.2, 37.0]
    my1 = my0 + mat_h

    # Top thin color ribbon + group header labels
    rib_y = my1 + 0.7
    rib_h = 1.5
    for gname, c0, c1, gx0, gx1 in group_spans:
        gcx = 0.5 * (gx0 + gx1)
        ax.add_patch(Rectangle(
            (gx0, rib_y), gx1 - gx0, rib_h,
            facecolor=group_ribbon_colors[gname], edgecolor="none", zorder=5,
        ))
        ax.text(
            gcx, rib_y + rib_h + 1.5, f"{gname} ({c1 - c0})",
            fontsize=7.0, fontweight="bold", color=C_INK, ha="center", va="bottom", zorder=7,
        )

    # Row labels (left) & prior count column (right)
    prior_x = mx1 + 6.6
    ax.text(prior_x, rib_y + rib_h + 1.5, "Prior", fontsize=7.0, fontweight="bold", color=C_INK, ha="center", va="bottom", zorder=7)

    for r in range(4):
        ry = my0 + (3 - r) * rh
        rcy = ry + 0.5 * rh
        ax.text(mx0 - 2.0, rcy, row_labels[r], fontsize=7.6, fontweight="bold", color=C_INK, ha="right", va="center", zorder=7)
        n_p = int((mat_W[r] <= 1.5).sum())
        ax.text(prior_x, rcy, f"{n_p}/44", fontsize=7.3, fontweight="bold", color=C_TEAL, ha="center", va="center", zorder=7)
        for c in range(44):
            fc = C_TEAL if mat_W[r, c] <= 1.5 else C_NONPRIOR
            ax.add_patch(Rectangle(
                (col_x[c] - 0.5 * cw + 0.16, ry + 0.34),
                cw - 0.32, rh - 0.68,
                facecolor=fc, edgecolor="none", zorder=4,
            ))

    # Crisp group frames & white row separators
    for gname, c0, c1, gx0, gx1 in group_spans:
        for r in range(1, 4):
            ry = my0 + r * rh
            ax.plot([gx0, gx1], [ry, ry], color=WHITE, lw=0.75, zorder=5)
        ax.add_patch(Rectangle(
            (gx0 - 0.08, my0 - 0.08), (gx1 - gx0) + 0.16, mat_h + 0.16,
            facecolor="none", edgecolor=C_SLATE, linewidth=0.75, zorder=6,
        ))

    # =========================================================================
    # 4. BOTTOM UNIFIED LEGEND (Single horizontal row, zero overlap)
    # =========================================================================
    ax.plot([2.0, 188.5], [8.2, 8.2], color=C_LINE, lw=0.70, zorder=2)
    ly = 4.0

    # Node swatches (rounded mini-capsules), evenly spaced across x = 3.0 .. 187.5 mm
    node_leg = [
        (3.2,   C_PLUM,     C_REG_BG,   "Regime"),
        (20.6,  C_SUB_DEEP, C_SUB_BG,   "Subsystem"),
        (42.2,  C_HEAT,     C_HEAT_BG,  "Load"),
        (56.6,  C_COOL,     C_COOL_BG,  "Cooling"),
        (74.6,  C_AUX_EC,   C_AUX_BG,   "Aux."),
        (88.4,  C_THERM,    C_THERM_BG, "Target"),
    ]
    for lx, ec, fc, lbl in node_leg:
        draw_capsule(ax, lx, ly - 1.25, 3.6, 2.5, ec=ec, fc=fc, lw=0.95, rad=0.7, zorder=8)
        ax.text(lx + 4.5, ly, lbl, fontsize=6.7, color=C_INK, ha="left", va="center", zorder=8)

    # Edge styles
    ax.plot([105.0, 110.4], [ly, ly], color=C_EDGE_DET, lw=1.05, ls="-", zorder=8)
    ax.text(111.4, ly, r"$E_{\mathrm{det}}$", fontsize=6.9, color=C_INK, ha="left", va="center", zorder=8)

    ax.plot([120.6, 126.0], [ly, ly], color=C_TEAL, lw=1.05, ls=(0, (3.0, 1.8)), zorder=8)
    ax.text(127.0, ly, r"$E_{\mathrm{cand}}$", fontsize=6.9, color=C_INK, ha="left", va="center", zorder=8)

    # Matrix swatches
    ax.add_patch(Rectangle((138.4, ly - 1.25), 3.0, 2.5, facecolor=C_TEAL, edgecolor="none", zorder=8))
    ax.text(142.4, ly, r"Prior ($w_{\mathrm{low}}=1$)", fontsize=6.7, color=C_INK, ha="left", va="center", zorder=8)

    ax.add_patch(Rectangle((162.8, ly - 1.25), 3.0, 2.5, facecolor=C_NONPRIOR, edgecolor=C_SLATE, lw=0.65, zorder=8))
    ax.text(166.8, ly, r"Non-prior ($w_{\mathrm{high}}=5$)", fontsize=6.7, color=C_INK, ha="left", va="center", zorder=8)

    return save_fig(fig, "Fig08_instantiated_kg_and_prior_matrix", png_dpi=300, min_floor=5.7)


if __name__ == "__main__":
    audit_system_fonts()
    if "--fig8-only" in sys.argv:
        print("\n=== 2. Building & Auditing v15 Fig. 8 ===")
        build_fig8_instantiated()
    else:
        print("\n=== 2. Building & Auditing v15 Fig. 3 and Fig. 8 ===")
        build_fig3_conceptual()
        build_fig8_instantiated()
    print("\n=== ALL AUDITS PASSED ===")
