r"""Final publication-grade Elsevier / AEI vector figure generator for KRTD-Net (Fig. 1–4).

Font Policy (Elsevier Official Whitelist — Scheme A):
  - Prose, labels, plain numbers: Arial (sans-serif)
  - Mathematical variables, indices, operators, equations: Times New Roman (custom mathtext)
  - Strict zero fallback (`mathtext.fallback = 'none'`), ZERO STIX, ZERO DejaVu, ZERO \mathcal{}.
  - Automated preflight verifies:
      (1) loaded Arial & Times New Roman system font paths,
      (2) zero 'TBM10' and zero verbose parenthetical remarks across all 4 figures,
      (3) PDF embedded font table whitelist compliance,
      (4) hard minimum font size >= 6.8 pt (mainstream labels >= 7.2 pt).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import warnings
from pathlib import Path

import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
import numpy as np
from lxml import etree
from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps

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

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_DIR = Path(__file__).resolve().parent
REVISED_DIR = ROOT / "fig1_4_refined" / "AEI_Fig1-4_revised"
KG_JSONLD = ROOT / "krtd_exp" / "results" / "v3" / "tbm10_thermal_kg.jsonld"

# --- Five-Color Physical Semantic Palette & Pure Charcoal Black Typography ---
C_THERM = "#B84233"       # Brick Red: Target thermal state z_p
C_THERM_BG = "#FDF2F0"    # Ultra-light brick-red tint
C_HEAT = "#C57B27"        # Warm Amber: Heat generation Q_p & loads
C_HEAT_BG = "#FEF7EC"     # Ultra-light physical heat process tint
C_HEAT_BAND = "#FDF7EF"   # Fig. 4 heat band tint
C_COOL = "#0077B6"        # Cold Steel Blue: Cooling & prescribed operational inputs
C_COOL_BG = "#EFF8FC"     # Ultra-light physical cooling process tint
C_COOL_BAND = "#F2F8FC"   # Fig. 4 cooling band tint
C_TEAL = "#0F766E"        # Deep Teal: Core operator F_Theta & KG prior W
C_TEAL_BG = "#EDF8F7"     # Ultra-light core operator tint
C_TEAL_BAND = "#F3F9F8"   # Fig. 4 coupling band tint
C_SLATE = "#35465B"       # Charcoal Slate: Equipment skeleton, box borders, leaders
C_PLUM = "#6E5A82"        # Muted Plum: Operating regime s(t)
C_INK = "#111827"         # Pure charcoal black for ALL text & math formulas
C_LINE = "#CBD5E1"        # Subtle structural hairlines
C_NONPRIOR = "#EEF2F6"    # Non-prior cells in real 4x44 matrix
WHITE = "#FFFFFF"

MM_TO_IN = 1.0 / 25.4
FIG_W_MM = 190.0

FORBIDDEN_PHRASES = [
    "tbm10",
    "not installation piping",
    "non-numerical",
    "training phase only",
    "focal target",
    "strictly causal context",
    "zero retraining",
    "normalized smoothl1",
    "observed targets",
    "frozen at",
    "rear cylinder",
    "front flange",
    "verified multi-hop",
    "verified tbm",
    "real tbm",
    "schematic location",
    "12 circumferential",
]


# =============================================================================
# Automated Font, Text & Print Compliance Audit
# =============================================================================
def audit_system_fonts():
    print("=== 1. System Whitelist Font Verification ===")
    for fam in ["Arial", "Times New Roman"]:
        for style, weight in [("normal", "normal"), ("normal", "bold"), ("italic", "normal")]:
            fp = font_manager.FontProperties(family=fam, style=style, weight=weight)
            path = font_manager.findfont(fp, fallback_to_default=False)
            print(f"  {fam:16s} ({style:6s}, {weight:6s}) -> {path}")


def audit_figure_text(fig, stem: str) -> tuple[float, list[str]]:
    sizes = []
    texts = []
    for ax in fig.axes:
        for txt in ax.texts:
            raw = txt.get_text().strip()
            if raw:
                texts.append(raw)
                sizes.append((float(txt.get_fontsize()), raw.replace("\n", " / ")))
    joined = " | ".join(texts)
    assert "TBM10" not in joined and "tbm10" not in joined.lower(), f"Forbidden 'TBM10' found in {stem}!"
    low_joined = joined.lower()
    for phrase in FORBIDDEN_PHRASES:
        if phrase in low_joined:
            raise AssertionError(f"Forbidden verbose remark '{phrase}' found in {stem}!")

    min_fs, min_lbl = min(sizes, key=lambda kv: kv[0])
    print(f"  [Text/FontSize Audit] {stem}: min={min_fs:.2f} pt (label='{min_lbl[:45]}') | TBM10=0 | Verbose=0")
    if min_fs < 6.8:
        raise ValueError(f"{stem} violates hard font size floor (>=6.8 pt): found {min_fs} pt on '{min_lbl}'")
    return min_fs, texts


def audit_pdf_fonts(pdf_path: Path):
    doc = fitz.open(pdf_path)
    page = doc[0]
    w_mm = round(page.rect.width * 25.4 / 72.0, 2)
    h_mm = round(page.rect.height * 25.4 / 72.0, 2)
    fonts = sorted(set((f[2], f[3]) for f in page.get_fonts()))
    imgs = len(page.get_images())
    doc.close()

    forbidden = ["stix", "dejavu", "cmr", "cmmi", "cmsy", "cambria", "lucida"]
    bad = []
    for ftype, fname in fonts:
        low = fname.lower()
        if ftype == "Type3" or any(k in low for k in forbidden):
            bad.append((ftype, fname))
    font_names = [f[1] for f in fonts]
    print(f"  [PDF Audit] {pdf_path.name}: {w_mm}x{h_mm} mm | imgs={imgs} | fonts={font_names}")
    if bad:
        raise RuntimeError(f"Non-whitelist or Type3 font detected in {pdf_path.name}: {bad}")
    return font_names


# =============================================================================
# Shared Right-Angle Vector Drawing Helpers (1 data unit == 1 mm)
# =============================================================================
def make_canvas(h_mm: float):
    fig = plt.figure(figsize=(FIG_W_MM * MM_TO_IN, h_mm * MM_TO_IN), facecolor=WHITE)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, FIG_W_MM)
    ax.set_ylim(0.0, h_mm)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_facecolor(WHITE)
    return fig, ax


def draw_rect(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    ec: str = C_SLATE,
    fc: str = WHITE,
    lw: float = 1.1,
    ls: str = "-",
    zorder: int = 2,
):
    patch = Rectangle(
        (x, y),
        w,
        h,
        edgecolor=ec,
        facecolor=fc,
        linewidth=lw,
        linestyle=ls,
        joinstyle="miter",
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_arrow(
    ax,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: str = C_SLATE,
    lw: float = 1.4,
    ls: str = "-",
    rad: float = 0.0,
    ms: float = 7.2,
    style: str = "-|>",
    zorder: int = 4,
    alpha: float = 1.0,
):
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle=style,
        mutation_scale=ms,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=0.0,
        shrinkB=0.0,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def draw_polyline_arrow(
    ax,
    pts: list[tuple[float, float]],
    color: str = C_SLATE,
    lw: float = 1.4,
    ls: str = "-",
    ms: float = 7.2,
    arrow: bool = True,
    zorder: int = 4,
    alpha: float = 1.0,
):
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


def draw_block_arrow(
    ax,
    x0: float,
    x1: float,
    yc: float,
    shaft_h: float = 2.6,
    head_h: float = 5.4,
    head_w: float = 2.8,
    fc: str = C_SLATE,
    zorder: int = 5,
):
    """Crisp AEI hand-crafted horizontal block arrow."""
    xm = x1 - head_w
    verts = [
        (x0, yc - shaft_h / 2),
        (xm, yc - shaft_h / 2),
        (xm, yc - head_h / 2),
        (x1, yc),
        (xm, yc + head_h / 2),
        (xm, yc + shaft_h / 2),
        (x0, yc + shaft_h / 2),
    ]
    ax.add_patch(Polygon(verts, closed=True, facecolor=fc, edgecolor="none", zorder=zorder))


def draw_db_cylinder(ax, cx: float, cy: float, w: float, h: float, ec: str = C_SLATE, fc: str = WHITE, lw: float = 1.1, zorder: int = 4):
    """Clean vector database cylinder icon."""
    eh = h * 0.24
    y_bot = cy - h / 2 + eh / 2
    y_top = cy + h / 2 - eh / 2
    # Body rectangle
    ax.add_patch(Rectangle((cx - w / 2, y_bot), w, y_top - y_bot, facecolor=fc, edgecolor="none", zorder=zorder))
    # Bottom ellipse
    ax.add_patch(Ellipse((cx, y_bot), w, eh, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder))
    # Hide upper half of bottom ellipse
    ax.add_patch(Rectangle((cx - w / 2 + 0.12, y_bot), w - 0.24, eh * 0.55, facecolor=fc, edgecolor="none", zorder=zorder + 0.2))
    # Side vertical walls
    ax.plot([cx - w / 2, cx - w / 2], [y_bot, y_top], color=ec, lw=lw, zorder=zorder + 0.4)
    ax.plot([cx + w / 2, cx + w / 2], [y_bot, y_top], color=ec, lw=lw, zorder=zorder + 0.4)
    # Middle data ring (subtle)
    ym = 0.5 * (y_bot + y_top)
    ts = np.linspace(np.pi, 2 * np.pi, 40)
    ax.plot(cx + (w / 2) * np.cos(ts), ym + (eh / 2) * np.sin(ts), color=ec, lw=lw * 0.75, zorder=zorder + 0.4)
    # Top ellipse
    ax.add_patch(Ellipse((cx, y_top), w, eh, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder + 0.6))


def draw_leader(
    ax,
    pts: list[tuple[float, float]],
    color: str = C_SLATE,
    lw: float = 1.0,
    dot_r: float = 0.65,
    zorder: int = 6,
):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    ax.add_patch(Circle(pts[-1], radius=dot_r, facecolor=color, edgecolor=WHITE, linewidth=0.4, zorder=zorder + 1))


def draw_op_circle(ax, cx: float, cy: float, sym: str, r: float = 2.5, ec: str = C_INK, lw: float = 1.2, zorder: int = 6):
    ax.add_patch(Circle((cx, cy), radius=r, facecolor=WHITE, edgecolor=ec, linewidth=lw, zorder=zorder))
    ax.text(cx, cy - 0.1, sym, ha="center", va="center", fontsize=9.2, fontweight="bold", color=C_INK, zorder=zorder + 1)


def draw_underbrace(
    ax,
    x0: float,
    x1: float,
    y_top: float,
    depth: float = 2.0,
    color: str = C_INK,
    lw: float = 0.95,
    zorder: int = 5,
):
    xm = 0.5 * (x0 + x1)
    ym = y_top - 0.52 * depth
    yb = y_top - depth
    span = x1 - x0
    k = min(2.2, 0.14 * span)
    verts = [
        (x0, y_top),
        (x0, ym),
        (x0 + k, ym),
        (xm - k, ym),
        (xm, ym),
        (xm, yb),
        (xm, ym),
        (xm + k, ym),
        (x1 - k, ym),
        (x1, ym),
        (x1, y_top),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.LINETO,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.LINETO,
        MplPath.CURVE3,
        MplPath.CURVE3,
    ]
    ax.add_patch(PathPatch(MplPath(verts, codes), facecolor="none", edgecolor=color, linewidth=lw, capstyle="round", zorder=zorder))


def text_pill(
    ax,
    x: float,
    y: float,
    s: str,
    fontsize: float = 7.4,
    color: str = C_INK,
    ha: str = "center",
    va: str = "center",
    weight: str = "normal",
    pad: float = 0.45,
    alpha: float = 1.0,
    zorder: int = 8,
):
    ax.text(
        x,
        y,
        s,
        fontsize=fontsize,
        color=color,
        ha=ha,
        va=va,
        fontweight=weight,
        bbox=dict(facecolor=WHITE, edgecolor="none", alpha=alpha, pad=pad),
        zorder=zorder,
    )


def save_fig(fig, stem: str):
    min_fs, texts = audit_figure_text(fig, stem)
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
    return pdf_p, svg_p, png_p, min_fs, texts


# =============================================================================
# Real Data Loaders (CAD + JSON-LD + Compiled 4x44 Matrix)
# =============================================================================
def load_real_cad_images() -> tuple[Image.Image, Image.Image]:
    svg_src = REVISED_DIR / "inputs" / "Fig01_tbm_thermal_processes_and_challenges.svg"
    tree = etree.parse(str(svg_src))
    imgs = []
    for e in tree.xpath('//*[local-name()="image"]'):
        href = e.get("{http://www.w3.org/1999/xlink}href") or e.get("href")
        im = ImageOps.flip(Image.open(io.BytesIO(base64.b64decode(href.split(",")[1]))).convert("RGB"))
        imgs.append(im)
    full = imgs[0].crop((0, 0, 3290, 1112))
    bg = Image.new("RGB", full.size, "white")
    bb = ImageChops.difference(full, bg).point(lambda v: 255 if v > 12 else 0).getbbox()
    full = full.crop(bb)
    drive = Image.open(REVISED_DIR / "inputs" / "Fig1_final_assets" / "TBM_main_drive_CAD.png").convert("RGB")
    return full, drive


def load_real_compiled_prior() -> tuple[np.ndarray, list[str], list[tuple[str, int, int]]]:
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
    return mat, row_labels, groups


def verify_jsonld_triples() -> dict:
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
    return data


# =============================================================================
# FIG. 1 — Engineering Object, Functional Thermal Topology & Process Features
# =============================================================================
def build_fig1():
    H = 118.0
    fig, ax = make_canvas(H)
    full, drive = load_real_cad_images()

    # --- Upper Half: Real TBM 3D CAD + Main Drive Zoom-in ---
    fw, fh = full.size
    cad_w = 180.0
    cad_h = cad_w * (fh / fw)  # ~56.3 mm
    cad_x0, cad_y0 = 6.5, 60.5
    ax.imshow(full, extent=[cad_x0, cad_x0 + cad_w, cad_y0, cad_y0 + cad_h], interpolation="lanczos", zorder=1)

    dw, dh = drive.size
    dr_w = 27.5
    dr_h = dr_w * (dh / dw)  # ~25.9 mm
    dr_x0, dr_y0 = 2.0, 90.0
    ax.imshow(drive, extent=[dr_x0, dr_x0 + dr_w, dr_y0, dr_y0 + dr_h], interpolation="lanczos", zorder=2)

    # Minimalist Main Drive callouts (NO verbose subtitle / NO parenthetical remarks)
    ax.text(32.0, 113.2, "Main drive assembly", fontsize=10.0, fontweight="bold", color=C_INK, va="center")

    draw_leader(ax, [(31.5, 106.5), (28.5, 106.5), (26.2, 106.3)], color=C_SLATE, lw=1.0, dot_r=0.65)
    ax.text(32.3, 106.5, "T1", fontsize=8.5, fontweight="bold", color=C_THERM, va="center")
    ax.text(37.8, 106.5, "Main drive motor", fontsize=8.2, color=C_INK, va="center")

    draw_leader(ax, [(31.5, 101.0), (27.2, 101.0), (24.0, 101.9)], color=C_SLATE, lw=1.0, dot_r=0.65)
    ax.text(32.3, 101.0, "T2", fontsize=8.5, fontweight="bold", color=C_THERM, va="center")
    ax.text(37.8, 101.0, "Planetary reducer", fontsize=8.2, color=C_INK, va="center")

    ax.plot([21.5, 29.8, 41.5], [90.4, 84.4, 78.2], color=C_SLATE, lw=1.0, ls=(0, (3, 2.5)), zorder=4)

    # Front: Cutterhead & Hydraulic actuators
    draw_leader(ax, [(14.5, 63.8), (19.5, 68.2), (29.5, 74.6)], color=C_HEAT, lw=1.1, dot_r=0.65)
    text_pill(ax, 2.5, 61.2, "Cutterhead", fontsize=8.2, color=C_INK, ha="left", weight="bold", pad=0.3)

    draw_leader(ax, [(52.5, 64.2), (54.0, 68.6), (55.5, 76.1)], color=C_SLATE, lw=1.1, dot_r=0.65)
    ax.text(53.2, 61.6, "Hydraulic actuators", fontsize=8.2, fontweight="bold", color=C_INK, va="center")

    # Back-up gantry zone bracket (minimalist)
    bx0, bx1, by_top, by_mid = 90.0, 174.0, 68.8, 66.2
    ax.plot([bx0, bx0, bx1, bx1], [by_top, by_mid, by_mid, by_top], color=C_SLATE, lw=1.0, ls="--", zorder=4)
    ax.plot([0.5 * (bx0 + bx1), 0.5 * (bx0 + bx1)], [by_mid, 63.8], color=C_SLATE, lw=1.0, ls="--", zorder=4)
    ax.text(132.0, 61.2, "Back-up gantry zone (T3, T4, HX)", fontsize=8.2, fontweight="bold", color=C_INK, ha="center", va="center")

    # Top-right: Tunnel advancement / Nonstationary boundary
    draw_arrow(ax, (139.0, 111.0), (104.0, 111.0), color=C_SLATE, lw=1.5, ms=8.0)
    ax.text(139.0, 114.2, "Tunnel advancement", fontsize=8.5, fontweight="bold", color=C_INK, ha="right", va="center")
    ax.text(139.0, 107.6, "Nonstationary boundary", fontsize=7.8, color=C_INK, ha="right", va="center")

    # Separator
    ax.plot([2.0, 188.0], [56.8, 56.8], color=C_LINE, lw=0.85, zorder=1)

    # --- Lower-Left: Parallel Two-Branch Functional Thermal Topology ---
    ax.text(2.5, 53.2, "Functional thermal topology", fontsize=10.0, fontweight="bold", color=C_INK, va="center")

    # Heat sources (right-angle, 1.1 pt border, warm tint)
    draw_rect(ax, 2.5, 34.0, 23.0, 12.0, ec=C_HEAT, fc=C_HEAT_BG, lw=1.1)
    ax.text(14.0, 40.0, "Excavation\nload", fontsize=8.2, fontweight="bold", color=C_INK, ha="center", va="center", linespacing=1.18)

    draw_rect(ax, 2.5, 17.5, 23.0, 10.6, ec=C_HEAT, fc=C_HEAT_BG, lw=1.1)
    ax.text(14.0, 22.8, "Hydraulic\nlosses", fontsize=8.2, fontweight="bold", color=C_INK, ha="center", va="center", linespacing=1.18)

    # Top branch: T1 & T2 -> T3
    draw_rect(ax, 30.8, 40.6, 28.5, 9.0, ec=C_THERM, fc=WHITE, lw=1.15)
    ax.text(32.5, 46.8, "T1", fontsize=8.2, fontweight="bold", color=C_THERM, va="center")
    ax.text(38.0, 46.8, "M1 motor", fontsize=8.1, fontweight="bold", color=C_INK, va="center")
    ax.text(45.0, 42.9, "(electrical)", fontsize=7.5, color=C_INK, ha="center", va="center")

    draw_rect(ax, 30.8, 29.4, 28.5, 9.0, ec=C_THERM, fc=WHITE, lw=1.15)
    ax.text(32.5, 35.6, "T2", fontsize=8.2, fontweight="bold", color=C_THERM, va="center")
    ax.text(38.0, 35.6, "M3 reducer", fontsize=8.1, fontweight="bold", color=C_INK, va="center")
    ax.text(45.0, 31.7, "(mechanical)", fontsize=7.5, color=C_INK, ha="center", va="center")

    # T3 Gear oil tank: top edge at y=40.8, so T1 cooling line at y=46.2 has 5.4 mm gap (>= 4 mm!)
    draw_rect(ax, 66.8, 31.4, 26.8, 9.4, ec=C_THERM, fc=WHITE, lw=1.15)
    ax.text(68.4, 37.8, "T3", fontsize=8.2, fontweight="bold", color=C_THERM, va="center")
    ax.text(74.0, 37.8, "Gear oil tank", fontsize=8.0, fontweight="bold", color=C_INK, va="center")
    ax.text(80.2, 33.8, "(lubrication)", fontsize=7.5, color=C_INK, ha="center", va="center")

    # Bottom branch: T4
    draw_rect(ax, 30.8, 17.5, 32.0, 9.4, ec=C_THERM, fc=WHITE, lw=1.15)
    ax.text(32.4, 23.9, "T4", fontsize=8.2, fontweight="bold", color=C_THERM, va="center")
    ax.text(37.8, 23.9, "Hydraulic oil tank", fontsize=8.0, fontweight="bold", color=C_INK, va="center")
    ax.text(46.8, 19.9, "(return oil)", fontsize=7.5, color=C_INK, ha="center", va="center")

    # Excitation arrows (1.5 pt solid)
    draw_polyline_arrow(ax, [(25.5, 42.6), (28.2, 42.6), (28.2, 45.1), (30.6, 45.1)], color=C_HEAT, lw=1.5, ms=7.0)
    draw_polyline_arrow(ax, [(25.5, 37.2), (28.2, 37.2), (28.2, 33.9), (30.6, 33.9)], color=C_HEAT, lw=1.5, ms=7.0)
    draw_arrow(ax, (25.5, 22.2), (30.6, 22.2), color=C_HEAT, lw=1.5, ms=7.0)

    # T1 -- T2 mechanical/system association
    ax.plot([45.0, 45.0], [40.6, 38.4], color=C_SLATE, lw=1.3, ls=(0, (2.2, 1.8)), zorder=5)

    # T2 -> T3 heat transport (dash-dot 1.5 pt)
    draw_polyline_arrow(ax, [(59.3, 35.0), (63.2, 35.0), (63.2, 36.1), (66.6, 36.1)], color=C_HEAT, lw=1.5, ls=(0, (4, 1.8, 1.1, 1.8)), ms=7.0)

    # Shared inner-loop cooling (ALL 4 parallel into HX, 1.5 pt solid #0077B6)
    # T1 at y=46.2 -> 5.4 mm clear above T3 top (y=40.8)!
    draw_polyline_arrow(ax, [(59.3, 46.2), (97.2, 46.2), (97.2, 34.4), (101.6, 34.4)], color=C_COOL, lw=1.5, ms=7.0)
    draw_polyline_arrow(ax, [(93.6, 36.1), (97.2, 36.1)], color=C_COOL, lw=1.5, arrow=False)
    draw_polyline_arrow(ax, [(62.8, 22.2), (97.2, 22.2), (97.2, 27.6), (101.6, 27.6)], color=C_COOL, lw=1.5, ms=7.0)
    draw_polyline_arrow(ax, [(59.3, 31.2), (64.4, 31.2), (64.4, 13.6), (105.5, 13.6), (105.5, 19.8)], color=C_COOL, lw=1.5, ms=7.0)
    ax.text(83.0, 10.6, "Shared inner-loop cooling", fontsize=7.6, fontweight="bold", color=C_INK, ha="center", va="center")

    # HX Heat exchanger
    draw_rect(ax, 101.8, 20.0, 15.6, 18.6, ec=C_COOL, fc=C_COOL_BG, lw=1.25)
    ax.text(109.6, 34.6, "HX", fontsize=9.0, fontweight="bold", color=C_COOL, ha="center", va="center")
    ax.text(109.6, 29.0, "Heat\nexchanger", fontsize=7.8, fontweight="bold", color=C_INK, ha="center", va="center", linespacing=1.12)
    draw_arrow(ax, (104.8, 22.8), (114.4, 22.8), color=C_HEAT, lw=1.15, ls=(0, (2.2, 1.5)), ms=5.5)

    # Outer-loop water (placed cleanly outside return lines, never touching lines)
    draw_arrow(ax, (128.0, 32.8), (117.6, 32.8), color=C_COOL, lw=1.5, ms=7.0)
    draw_arrow(ax, (117.6, 25.4), (128.0, 25.4), color=C_COOL, lw=1.5, ms=7.0)
    ax.text(124.2, 39.8, "Outer-loop\nwater", fontsize=7.5, fontweight="bold", color=C_INK, ha="center", va="center", linespacing=1.12)

    ax.plot([131.6, 131.6], [8.5, 55.2], color=C_LINE, lw=0.85, zorder=1)

    # --- Lower-Right: 3 Qualitative Micro-Schematics (ZERO text-on-curve overlap!) ---
    ax.text(134.0, 53.2, "Thermal process characteristics", fontsize=9.8, fontweight="bold", color=C_INK, va="center")

    def mini_axes(x0, y0, w, h, title, xlabel=""):
        ax.plot([x0, x0, x0 + w], [y0 + h, y0, y0], color=C_SLATE, lw=0.95, zorder=3)
        ax.text(x0, y0 + h + 1.0, title, fontsize=8.0, fontweight="bold", color=C_INK, ha="left", va="bottom")
        ax.text(x0 - 1.3, y0 + h - 0.1, "$T$", fontsize=8.2, color=C_INK, ha="right", va="top")
        if xlabel:
            ax.text(x0 + w, y0 - 1.1, xlabel, fontsize=7.5, color=C_INK, ha="right", va="top")

    mx, mw, mh = 138.0, 47.8, 8.2
    tt = np.linspace(0, 1, 90)

    # 1. Heterogeneous lag: Motor strictly ABOVE red curve, Reducer strictly BELOW dashed curve
    my1 = 38.4
    mini_axes(mx, my1, mw, mh, "1. Heterogeneous lag")
    y_fast = my1 + 0.7 + 4.3 * (1 - np.exp(-6.8 * np.maximum(tt - 0.08, 0)))   # max = my1 + 5.0
    y_slow = my1 + 0.7 + 3.0 * (1 - np.exp(-2.6 * np.maximum(tt - 0.22, 0)))   # at t=0.8: my1 + 3.0
    ax.plot(mx + tt * mw, y_fast, color=C_THERM, lw=1.5, zorder=4)
    ax.plot(mx + tt * mw, y_slow, color=C_SLATE, lw=1.35, ls="--", zorder=4)
    ax.text(mx + 22.0, my1 + 6.9, "Motor", fontsize=7.5, fontweight="bold", color=C_INK, ha="center", va="center")
    ax.text(mx + 37.5, my1 + 1.2, "Reducer", fontsize=7.5, color=C_INK, ha="center", va="center")

    # 2. Regime dependence: Excav. in top-left blank above red curve, Shutdown in top-right blank above blue curve
    my2 = 24.4
    mini_axes(mx, my2, mw, mh, "2. Regime dependence")
    ax.add_patch(Rectangle((mx, my2), mw * 0.46, mh, facecolor=C_HEAT_BG, edgecolor="none", zorder=1))
    ax.add_patch(Rectangle((mx + mw * 0.46, my2), mw * 0.54, mh, facecolor=C_COOL_BG, edgecolor="none", zorder=1))
    t1 = np.linspace(0, 0.46, 45)
    t2 = np.linspace(0.46, 1.0, 55)
    y_up = my2 + 0.7 + 3.9 * (1 - np.exp(-4.0 * t1))                           # max = my2 + 4.0
    y_dn = my2 + 0.9 + (y_up[-1] - my2 - 0.9) * np.exp(-4.2 * (t2 - 0.46))
    ax.plot(mx + t1 * mw, y_up, color=C_THERM, lw=1.5, zorder=4)
    ax.plot(mx + t2 * mw, y_dn, color=C_COOL, lw=1.5, zorder=4)
    ax.text(mx + 1.4, my2 + 6.9, "Excav.", fontsize=7.5, fontweight="bold", color=C_INK, ha="left", va="center")
    ax.text(mx + 35.5, my2 + 6.9, "Shutdown", fontsize=7.5, fontweight="bold", color=C_INK, ha="center", va="center")

    # 3. Nonstationary boundary: Period 1 & Period 2 strictly outside curves (100% clear)
    my3 = 10.4
    mini_axes(mx, my3, mw, mh, "3. Nonstationary boundary", "Time")
    y_p1 = my3 + 1.4 + 0.55 * np.sin(2.2 * np.pi * tt)                         # 0.85 .. 1.95
    y_p2 = my3 + 5.1 + 0.55 * np.sin(2.2 * np.pi * tt)                         # 4.55 .. 5.65
    ax.plot(mx + tt * mw, y_p1, color=C_SLATE, lw=1.35, ls="--", zorder=4)
    ax.plot(mx + tt * mw, y_p2, color=C_THERM, lw=1.5, zorder=4)
    draw_arrow(ax, (mx + 20.5, my3 + 2.0), (mx + 20.5, my3 + 4.4), color=C_SLATE, lw=1.1, ms=5.5)
    ax.text(mx + 37.5, my3 + 3.1, "Period 1", fontsize=7.5, color=C_INK, ha="center", va="center")
    ax.text(mx + 37.5, my3 + 7.2, "Period 2", fontsize=7.5, fontweight="bold", color=C_INK, ha="center", va="center")

    # --- Bottom Legend Row ---
    ax.plot([2.0, 188.0], [6.8, 6.8], color=C_LINE, lw=0.75)
    ly = 3.3
    ax.plot([3.0, 9.5], [ly, ly], color=C_COOL, lw=1.5)
    ax.text(11.0, ly, "Cooling circuit", fontsize=7.5, color=C_INK, va="center")

    ax.plot([36.0, 42.5], [ly, ly], color=C_SLATE, lw=1.35, ls=(0, (2.2, 1.8)))
    ax.text(44.0, ly, "Mechanical / system assoc.", fontsize=7.5, color=C_INK, va="center")

    ax.plot([89.0, 95.5], [ly, ly], color=C_HEAT, lw=1.5, ls=(0, (4, 1.8, 1.1, 1.8)))
    ax.text(97.0, ly, "Heat transport / candidate assoc.", fontsize=7.5, color=C_INK, va="center")

    ax.text(143.0, ly, "T1–T4", fontsize=7.8, fontweight="bold", color=C_THERM, va="center")
    ax.text(153.5, ly, "Thermal state", fontsize=7.5, color=C_INK, va="center")
    ax.text(173.8, ly, "HX", fontsize=7.8, fontweight="bold", color=C_COOL, va="center")
    ax.text(179.0, ly, "Cooler", fontsize=7.5, color=C_INK, va="center")

    return save_fig(fig, "Fig01_TBM_thermal_processes")


# =============================================================================
# FIG. 2 — Methodological Logic (3 Bold Dashed Envelopes, Zero Overflow)
# =============================================================================
def build_fig2():
    H = 94.0
    fig, ax = make_canvas(H)

    # --- Three Bold Dashed Stage Envelopes (1.5 pt dashed, pure white fill) ---
    draw_rect(ax, 2.0, 26.2, 55.5, 65.5, ec=C_SLATE, fc=WHITE, lw=1.5, ls="--", zorder=1)
    draw_rect(ax, 64.5, 26.2, 54.0, 65.5, ec=C_SLATE, fc=WHITE, lw=1.5, ls="--", zorder=1)
    draw_rect(ax, 125.5, 26.2, 62.5, 65.5, ec=C_SLATE, fc=WHITE, lw=1.5, ls="--", zorder=1)

    # Top-level stage titles (10.0 pt Bold, pure charcoal black #111827, zero underline)
    ax.text(29.75, 87.8, "I. Knowledge Representation", fontsize=10.0, fontweight="bold", color=C_INK, ha="center", va="center")
    ax.text(91.5, 87.8, "II. Physics-Guided Dynamics", fontsize=10.0, fontweight="bold", color=C_INK, ha="center", va="center")
    ax.text(156.75, 87.8, "III. Dual-Mode Prediction", fontsize=10.0, fontweight="bold", color=C_INK, ha="center", va="center")

    # Bold block arrows between stages (placed in open channels, zero wire overlap!)
    draw_block_arrow(ax, 58.3, 63.7, 65.0, shaft_h=2.6, head_h=5.2, head_w=2.6, fc=C_SLATE, zorder=5)
    draw_block_arrow(ax, 119.3, 124.7, 58.5, shaft_h=2.6, head_h=5.2, head_w=2.6, fc=C_SLATE, zorder=5)

    # ---- STAGE I: Knowledge Representation ----
    draw_rect(ax, 4.8, 53.5, 50.0, 29.0, ec=C_SLATE, fc=WHITE, lw=1.1, zorder=2)
    kg_nodes = [
        (29.8, 76.8, C_SLATE, 2.1),
        (17.5, 70.0, C_THERM, 1.9),
        (29.8, 68.4, C_THERM, 1.9),
        (42.1, 70.0, C_THERM, 1.9),
        (12.2, 63.6, C_HEAT,  1.4),
        (23.5, 63.2, C_COOL,  1.4),
        (36.8, 63.4, C_HEAT,  1.4),
        (47.2, 64.0, C_COOL,  1.4),
        (46.5, 77.0, C_PLUM,  1.5),
    ]
    for i, j in [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5), (2, 5), (2, 6), (3, 6), (3, 7), (8, 3), (8, 2)]:
        ax.plot([kg_nodes[i][0], kg_nodes[j][0]], [kg_nodes[i][1], kg_nodes[j][1]], color=C_SLATE, lw=0.9, zorder=3)
    draw_arrow(ax, (19.0, 70.7), (40.6, 70.7), color=C_TEAL, lw=1.15, ls="--", rad=-0.22, style="-", zorder=4)
    for nx, ny, nc, nr in kg_nodes:
        ax.add_patch(Circle((nx, ny), radius=nr, facecolor=nc, edgecolor=WHITE, linewidth=0.45, zorder=5))
    ax.text(29.8, 56.6, r"$G = (V, E)$", fontsize=9.2, color=C_INK, ha="center", va="center", zorder=5)

    # Split via Phi(G)
    ax.plot([29.8, 29.8], [53.5, 47.0], color=C_SLATE, lw=1.4, zorder=4)
    text_pill(ax, 37.2, 50.2, r"$\Phi(G)$", fontsize=8.8, color=C_INK, pad=0.35)

    # Right branch (SOLID): Deterministic (U_p, B_p, R_p) -> Stage II
    draw_polyline_arrow(ax, [(29.8, 47.0), (43.2, 47.0), (43.2, 42.4)], color=C_SLATE, lw=1.5, ms=7.2)
    draw_rect(ax, 31.2, 28.4, 24.0, 13.8, ec=C_SLATE, fc=WHITE, lw=1.15, zorder=3)
    ax.text(43.2, 38.0, "Deterministic", fontsize=8.2, fontweight="bold", color=C_INK, ha="center", va="center", zorder=4)
    ax.text(43.2, 32.5, r"$U_p,\ B_p,\ R_p$", fontsize=8.8, color=C_INK, ha="center", va="center", zorder=4)

    # Left branch (DEEP TEAL DASHED): Candidate prior W -> strictly DOWN to training envelope
    draw_polyline_arrow(ax, [(29.8, 47.0), (16.4, 47.0), (16.4, 42.4)], color=C_TEAL, lw=1.35, ls="--", ms=7.0)
    draw_rect(ax, 4.4, 28.4, 24.0, 13.8, ec=C_TEAL, fc=WHITE, lw=1.25, ls="--", zorder=3)
    ax.text(16.4, 38.0, "Candidate prior", fontsize=8.2, fontweight="bold", color=C_INK, ha="center", va="center", zorder=4)
    ax.text(16.4, 32.5, r"$\mathbf{W}$", fontsize=9.2, color=C_INK, ha="center", va="center", zorder=4)

    # ---- STAGE II: Physics-Guided Dynamics ----
    # Top SCADA Database Cylinder + Sliding-Window Mini-Waveform
    draw_rect(ax, 67.2, 65.8, 48.6, 16.8, ec=C_SLATE, fc=WHITE, lw=1.1, zorder=2)
    draw_db_cylinder(ax, 72.4, 74.2, 6.8, 9.8, ec=C_SLATE, fc=WHITE, lw=1.1, zorder=4)

    # Sliding-window mini-waveform right next to database
    wx0, wy0, ww, wh = 77.6, 69.5, 11.4, 9.4
    ax.plot([wx0, wx0, wx0 + ww], [wy0 + wh, wy0, wy0], color=C_SLATE, lw=0.85, zorder=4)
    tw_s = np.linspace(0, 1, 50)
    ax.plot(wx0 + tw_s * ww, wy0 + 6.2 + 1.3 * np.sin(2.4 * np.pi * tw_s), color=C_THERM, lw=1.15, zorder=5)
    ax.plot(wx0 + tw_s * ww, wy0 + 2.7 + 1.0 * np.cos(2.0 * np.pi * tw_s), color=C_COOL, lw=1.15, zorder=5)
    ax.add_patch(Rectangle((wx0 + 0.45 * ww, wy0 + 0.4), 0.50 * ww, wh - 0.8, facecolor=C_TEAL_BG, edgecolor=C_TEAL, lw=0.8, ls="--", zorder=3))

    ax.text(102.6, 76.8, "Historical SCADA", fontsize=7.8, fontweight="bold", color=C_INK, ha="center", va="center", zorder=4)
    ax.text(102.6, 71.0, r"$H(t_0)$", fontsize=8.8, color=C_INK, ha="center", va="center", zorder=4)

    # Arrows into Thermal Dynamics Operator F_Theta
    draw_arrow(ax, (91.5, 65.8), (91.5, 59.0), color=C_SLATE, lw=1.5, ms=7.2)
    draw_arrow(ax, (55.2, 35.3), (67.0, 35.3), color=C_SLATE, lw=1.5, ms=7.2)

    # Core Operator Block F_Theta (1.4 pt Deep Teal solid + ultra-light #EDF8F7 fill)
    draw_rect(ax, 67.2, 28.4, 48.6, 30.4, ec=C_TEAL, fc=C_TEAL_BG, lw=1.4, zorder=3)
    ax.text(91.5, 54.4, "Thermal Dynamics Operator", fontsize=8.5, fontweight="bold", color=C_INK, ha="center", va="center", zorder=4)
    ax.text(91.5, 49.4, r"$F_\Theta$", fontsize=9.8, color=C_INK, ha="center", va="center", zorder=4)

    items_s2 = [
        (42.8, C_HEAT, "Lagged heat generation"),
        (37.4, C_COOL, "Cooling-anchored dissipation"),
        (32.0, C_TEAL, "Sparse residual coupling"),
    ]
    for iy, ic, ilbl in items_s2:
        ax.add_patch(Circle((71.2, iy), radius=1.05, facecolor=ic, edgecolor="none", zorder=5))
        ax.text(74.0, iy, ilbl, fontsize=8.0, color=C_INK, va="center", zorder=5)

    # ---- STAGE III: Dual-Mode Prediction ----
    # Widened top & bottom boxes (x=129.2..163.2, w=34.0 mm -> ZERO overflow + clean inner channel at x=127.0!)
    draw_rect(ax, 129.2, 62.8, 34.0, 19.0, ec=C_SLATE, fc=WHITE, lw=1.15, zorder=3)
    ax.text(146.2, 76.4, "Pure Forecasting", fontsize=8.4, fontweight="bold", color=C_INK, ha="center", va="center", zorder=4)
    ax.text(146.2, 68.6, r"$H(t_0) \to E_\psi \to F_\Theta$", fontsize=8.6, color=C_INK, ha="center", va="center", zorder=4)

    draw_rect(ax, 129.2, 36.8, 34.0, 19.0, ec=C_COOL, fc=WHITE, lw=1.25, zorder=3)
    ax.text(146.2, 50.4, "Conditional Simulation", fontsize=8.4, fontweight="bold", color=C_INK, ha="center", va="center", zorder=4)
    ax.text(146.2, 42.6, r"Prescribed inputs $\to F_\Theta$", fontsize=8.0, color=C_INK, ha="center", va="center", zorder=4)

    # Feed arrows from Stage II into Stage III (fork inside Stage III at x=127.2 -> ZERO overlap with block arrow!)
    draw_arrow(ax, (115.8, 74.2), (129.0, 74.2), color=C_SLATE, lw=1.5, ms=7.2)
    ax.plot([115.8, 127.2], [44.0, 44.0], color=C_TEAL, lw=1.5, zorder=4)
    draw_polyline_arrow(ax, [(127.2, 44.0), (127.2, 66.8), (129.0, 66.8)], color=C_TEAL, lw=1.5, ms=6.5)
    draw_arrow(ax, (127.2, 44.0), (129.0, 44.0), color=C_TEAL, lw=1.5, ms=6.5)

    # Exit arrows strictly stop at whitespace LEFT of trajectory y-axis (tx0 = 169.8, arrows stop at 167.8!)
    draw_polyline_arrow(ax, [(163.2, 72.3), (165.6, 72.3), (165.6, 62.8), (167.8, 62.8)], color=C_SLATE, lw=1.4, ms=6.6)
    draw_polyline_arrow(ax, [(163.2, 46.3), (165.6, 46.3), (165.6, 57.2), (167.8, 57.2)], color=C_COOL, lw=1.4, ms=6.6)

    # Trajectory mini-plot on right (x=169.8..185.8)
    tx0, ty0, tw, th = 169.8, 51.2, 16.0, 21.0
    ax.plot([tx0, tx0, tx0 + tw], [ty0 + th, ty0, ty0], color=C_SLATE, lw=0.95, zorder=3)
    ts = np.linspace(0, 1, 60)
    t_split = tx0 + 0.35 * tw
    ax.plot([t_split, t_split], [ty0, ty0 + th - 1.0], color=C_SLATE, lw=0.8, ls=":")
    ax.text(t_split, ty0 - 1.3, "$t_0$", fontsize=8.2, color=C_INK, ha="center", va="top")
    for k, (col, base, amp) in enumerate([(C_THERM, 15.2, 2.0), (C_TEAL, 10.0, 1.5), (C_COOL, 4.8, 1.3)]):
        yy = ty0 + base + amp * np.sin(1.9 * np.pi * ts + k * 0.7) + 1.1 * ts
        ax.plot(tx0 + ts * tw, yy, color=col, lw=1.4, zorder=4)

    ax.text(177.5, 40.4, "Trajectories", fontsize=8.0, fontweight="bold", color=C_INK, ha="center", va="center")
    ax.text(177.5, 35.0, r"$\hat{z}_p(t_0 + m)$", fontsize=8.6, color=C_INK, ha="center", va="center")

    # ---- BOTTOM FULL-WIDTH DASHED TRAINING ENVELOPE ----
    draw_rect(ax, 2.0, 8.8, 186.0, 12.2, ec=C_TEAL, fc=WHITE, lw=1.5, ls="--", zorder=2)
    ax.text(95.0, 17.4, "Dual-mode joint training", fontsize=8.8, fontweight="bold", color=C_INK, ha="center", va="center", zorder=3)
    ax.text(95.0, 12.4, r"Rollout loss + exogenous loss + weighted $L_1$", fontsize=8.2, color=C_INK, ha="center", va="center", zorder=3)

    # Deep teal bold dashed training regularization arrows (1.35 pt)
    draw_arrow(ax, (16.4, 28.4), (16.4, 21.2), color=C_TEAL, lw=1.35, ls="--", ms=7.0)
    draw_arrow(ax, (177.5, 31.8), (177.5, 21.2), color=C_TEAL, lw=1.35, ls="--", ms=7.0)
    draw_arrow(ax, (91.5, 21.0), (91.5, 28.2), color=C_TEAL, lw=1.35, ls="--", ms=7.0)
    ax.text(94.0, 23.5, r"Update $\Theta, \psi$", fontsize=8.2, color=C_INK, ha="left", va="center")

    # Minimalist bottom legend
    ly = 3.4
    draw_arrow(ax, (4.0, ly), (13.5, ly), color=C_SLATE, lw=1.5, ms=6.5)
    ax.text(15.5, ly, "Forward / inference", fontsize=7.8, color=C_INK, va="center")
    draw_arrow(ax, (62.0, ly), (71.5, ly), color=C_TEAL, lw=1.35, ls="--", ms=6.5)
    ax.text(73.5, ly, "Training regularization", fontsize=7.8, color=C_INK, va="center")

    return save_fig(fig, "Fig02_KRTD_framework")


# =============================================================================
# FIG. 3 — Knowledge Representation: Schema -> Target Subgraph -> 4x44 Matrix
# =============================================================================
def build_fig3():
    verify_jsonld_triples()
    mat_W, row_labels, col_groups = load_real_compiled_prior()

    H = 116.0
    fig, ax = make_canvas(H)

    # Column width ratio 0.78 : 1.32 : 1.10 -> dividers at x = 47.8 and x = 124.8
    ax.plot([47.8, 47.8], [10.0, 112.5], color=C_LINE, lw=0.85, zorder=1)
    ax.plot([124.8, 124.8], [10.0, 112.5], color=C_LINE, lw=0.85, zorder=1)

    # Panel titles (10.0 pt Bold, pure charcoal black, ZERO subtitles, ZERO TBM10)
    ax.text(2.0, 111.0, "(a) Ontology schema", fontsize=10.0, fontweight="bold", color=C_INK, va="center")
    ax.text(49.6, 111.0, "(b) Target-centered subgraph", fontsize=10.0, fontweight="bold", color=C_INK, va="center")
    ax.text(126.6, 111.0, r"(c) Knowledge compilation $\Phi(G)$", fontsize=10.0, fontweight="bold", color=C_INK, va="center")

    # =========================================================================
    # PANEL (a): Ontology Schema (x = 2.0 .. 47.0, strict zero overflow into (b))
    # =========================================================================
    # Tier 1: Subsystem
    draw_rect(ax, 3.3, 95.0, 20.0, 8.2, ec=C_SLATE, fc=WHITE, lw=1.1, zorder=4)
    ax.text(13.3, 99.1, "Subsystem", fontsize=8.3, fontweight="bold", color=C_INK, ha="center", va="center", zorder=5)

    # Tier 2: Component
    draw_rect(ax, 2.8, 68.5, 21.0, 9.0, ec=C_THERM, fc=C_THERM_BG, lw=1.4, zorder=4)
    ax.text(13.3, 73.0, "Component", fontsize=8.4, fontweight="bold", color=C_INK, ha="center", va="center", zorder=5)

    # BELONGS_TO moved strictly to the RIGHT of the upward arrow
    draw_arrow(ax, (13.3, 77.5), (13.3, 94.8), color=C_SLATE, lw=1.35, ms=6.8)
    ax.text(14.8, 86.2, "BELONGS_TO", fontsize=7.2, fontweight="bold", color=C_INK, ha="left", va="center", zorder=6)

    # Tight dashed self-loop on Component right side + candidate list well inside x < 45.5
    draw_arrow(ax, (23.8, 75.5), (23.8, 70.5), color=C_TEAL, lw=1.25, ls="--", rad=-1.2, ms=6.2)
    ax.text(27.5, 81.8, r"$E_{\mathrm{cand}}$:", fontsize=7.8, fontweight="bold", color=C_INK, ha="left", va="center")
    ax.text(
        27.5,
        78.4,
        "CO_MOUNTED\nADJACENT_TO\nSHARES_LUBR.\nSHARES_COOL.\nSHARES_HYDR.",
        fontsize=6.8,
        color=C_INK,
        ha="left",
        va="top",
        linespacing=1.25,
    )

    # Tier 3: Sensor (3 right-angle boxes)
    draw_rect(ax, 2.0, 38.5, 13.6, 9.2, ec=C_HEAT, fc=WHITE, lw=1.1, zorder=4)
    ax.text(8.8, 44.8, "Sensor", fontsize=7.8, fontweight="bold", color=C_INK, ha="center", va="center", zorder=5)
    ax.text(8.8, 40.9, "Load", fontsize=7.6, color=C_INK, ha="center", va="center", zorder=5)

    draw_rect(ax, 17.2, 38.5, 14.0, 9.2, ec=C_COOL, fc=WHITE, lw=1.1, zorder=4)
    ax.text(24.2, 44.8, "Sensor", fontsize=7.8, fontweight="bold", color=C_INK, ha="center", va="center", zorder=5)
    ax.text(24.2, 40.9, "Cooling", fontsize=7.6, color=C_INK, ha="center", va="center", zorder=5)

    draw_rect(ax, 32.8, 38.5, 13.8, 9.2, ec=C_THERM, fc=WHITE, lw=1.1, zorder=4)
    ax.text(39.7, 44.8, "Sensor", fontsize=7.8, fontweight="bold", color=C_INK, ha="center", va="center", zorder=5)
    ax.text(39.7, 40.9, r"Target $z_p$", fontsize=7.8, color=C_INK, ha="center", va="center", zorder=5)

    draw_arrow(ax, (8.8, 47.7), (10.8, 68.3), color=C_HEAT, lw=1.25, ms=6.2)
    text_pill(ax, 9.0, 58.6, "GENERATES_\nHEAT", fontsize=7.0, color=C_INK, weight="bold", pad=0.3, alpha=1.0)

    draw_arrow(ax, (24.2, 47.7), (17.2, 68.3), color=C_COOL, lw=1.25, ms=6.2)
    text_pill(ax, 22.0, 54.0, "REGULATES_\nCOOLING", fontsize=7.0, color=C_INK, weight="bold", pad=0.3, alpha=1.0)

    draw_arrow(ax, (39.7, 47.7), (23.0, 68.3), color=C_THERM, lw=1.2, ms=6.2)
    text_pill(ax, 38.0, 56.5, "BELONGS_\nTO", fontsize=7.0, color=C_INK, weight="bold", pad=0.3, alpha=1.0)

    # OperatingRegime + GOVERNS_REGIME placed cleanly to the RIGHT of its curved arrow
    draw_rect(ax, 10.5, 13.5, 31.0, 8.6, ec=C_PLUM, fc=WHITE, lw=1.2, zorder=4)
    ax.text(26.0, 17.8, "OperatingRegime", fontsize=8.2, fontweight="bold", color=C_INK, ha="center", va="center", zorder=5)

    draw_arrow(ax, (10.5, 17.8), (4.0, 72.5), color=C_PLUM, lw=1.25, rad=-0.28, ms=6.5)
    text_pill(ax, 8.8, 29.2, "GOVERNS_REGIME", fontsize=7.2, color=C_INK, ha="left", weight="bold", pad=0.3, alpha=1.0)

    # =========================================================================
    # PANEL (b): Target-Centered Subgraph (x = 49.0 .. 124.2, wide & clean!)
    # =========================================================================
    n_sub_md = (74.0, 101.0)
    n_sub_gl = (110.5, 101.0)
    n_m1     = (62.0, 84.5)
    n_m1red  = (86.5, 84.5)
    n_gear   = (111.5, 84.5)
    n_m2mot  = (61.2, 67.5)
    n_m3     = (86.5, 59.5)       # Focal target: M3 reducer (1.6 pt brick red + #FDF2F0)
    n_m24r   = (111.0, 69.5)
    n_m4mot  = (59.5, 52.0)
    n_lubs   = (114.2, 55.8)
    n_m12r   = (113.5, 42.5)
    n_m3t    = (57.8, 39.2)       # Moved to bottom-left blank area, clear of HEAT arrow!
    n_loads  = (62.5, 27.5)
    n_cool_det = (86.5, 25.5)
    n_cool_cnd = (111.5, 28.0)
    n_reg    = (86.5, 13.5)

    # 1. BELONGS_TO
    draw_arrow(ax, (n_m1[0] + 2.0, n_m1[1] + 3.6), (n_sub_md[0] - 4.0, n_sub_md[1] - 3.3), color=C_SLATE, lw=1.05, ms=5.8)
    draw_arrow(ax, (n_m3[0] - 3.5, n_m3[1] + 4.8), (n_sub_md[0] + 0.5, n_sub_md[1] - 3.3), color=C_SLATE, lw=1.05, rad=-0.16, ms=5.8)
    draw_arrow(ax, (n_gear[0], n_gear[1] + 3.6), (n_sub_gl[0], n_sub_gl[1] - 3.3), color=C_SLATE, lw=1.05, ms=5.8)
    draw_arrow(ax, (n_m3t[0] + 6.5, n_m3t[1] + 1.8), (n_m3[0] - 9.2, n_m3[1] - 2.0), color=C_THERM, lw=1.1, rad=-0.12, ms=6.0)

    # 2. GENERATES_HEAT
    draw_arrow(ax, (n_loads[0] + 6.5, n_loads[1] + 4.0), (n_m3[0] - 5.2, n_m3[1] - 4.6), color=C_HEAT, lw=1.25, rad=-0.10, ms=6.2)

    # 3. REGULATES_COOLING
    draw_arrow(ax, (n_cool_det[0], n_cool_det[1] + 3.9), (n_m3[0], n_m3[1] - 4.6), color=C_COOL, lw=1.25, ms=6.2)
    draw_arrow(ax, (n_cool_det[0] - 9.0, n_cool_det[1] + 3.6), (n_m1[0] - 7.8, n_m1[1] - 3.4), color=C_COOL, lw=0.85, rad=-0.30, ms=5.2, alpha=0.75)

    # 4. GOVERNS_REGIME
    draw_arrow(ax, (n_reg[0] + 3.0, n_reg[1] + 3.3), (n_m3[0] + 3.0, n_m3[1] - 4.6), color=C_PLUM, lw=1.05, rad=0.14, ms=5.8)
    draw_arrow(ax, (n_reg[0] - 14.0, n_reg[1] + 2.4), (n_m1[0] - 8.5, n_m1[1] - 3.0), color=C_PLUM, lw=0.8, rad=-0.36, ms=5.0, alpha=0.72)
    draw_arrow(ax, (n_reg[0] + 14.0, n_reg[1] + 2.4), (n_gear[0] + 8.0, n_gear[1] - 3.4), color=C_PLUM, lw=0.8, rad=0.35, ms=5.0, alpha=0.72)

    # 5. Candidate multi-hop edges (deep teal dashed)
    draw_arrow(ax, (n_m1red[0] - 8.0, n_m1red[1]), (n_m1[0] + 8.2, n_m1[1]), color=C_TEAL, lw=1.15, ls="--", ms=5.8)
    draw_arrow(ax, (n_m1red[0], n_m1red[1] - 3.2), (n_m3[0], n_m3[1] + 4.8), color=C_TEAL, lw=1.2, ls="--", ms=6.2)
    draw_arrow(ax, (n_m1red[0] + 8.0, n_m1red[1]), (n_gear[0] - 8.8, n_gear[1]), color=C_TEAL, lw=1.15, ls="--", ms=5.8)

    draw_arrow(ax, (n_m2mot[0] + 0.5, n_m2mot[1] + 3.0), (n_m1[0] - 0.5, n_m1[1] - 3.6), color=C_TEAL, lw=1.05, ls="--", ms=5.5)
    draw_arrow(ax, (n_m2mot[0] + 7.2, n_m2mot[1] - 1.5), (n_m3[0] - 9.2, n_m3[1] + 1.8), color=C_TEAL, lw=1.1, ls="--", ms=5.8)
    draw_arrow(ax, (n_m4mot[0] + 7.2, n_m4mot[1] + 1.5), (n_m3[0] - 9.2, n_m3[1] - 0.8), color=C_TEAL, lw=1.1, ls="--", ms=5.8)

    draw_arrow(ax, (n_m24r[0] - 7.6, n_m24r[1] - 2.4), (n_m3[0] + 9.2, n_m3[1] + 2.0), color=C_TEAL, lw=1.15, ls="--", ms=5.8)
    draw_arrow(ax, (n_m24r[0] + 0.5, n_m24r[1] + 3.2), (n_gear[0] - 0.5, n_gear[1] - 3.6), color=C_TEAL, lw=1.05, ls="--", ms=5.5)

    draw_arrow(ax, (n_gear[0] - 6.8, n_gear[1] - 3.6), (n_m3[0] + 5.2, n_m3[1] + 4.8), color=C_TEAL, lw=1.25, ls="--", style="<|-|>", ms=6.2)

    draw_arrow(ax, (n_lubs[0] + 2.5, n_lubs[1] + 3.4), (n_gear[0] + 5.2, n_gear[1] - 3.6), color=C_TEAL, lw=0.95, ls="--", rad=0.14, ms=5.2)
    draw_arrow(ax, (n_lubs[0] - 7.8, n_lubs[1] + 0.5), (n_m3[0] + 9.2, n_m3[1] - 0.5), color=C_TEAL, lw=1.05, ls="--", ms=5.5)

    draw_arrow(ax, (n_m12r[0] - 8.2, n_m12r[1] + 2.2), (n_m3[0] + 7.5, n_m3[1] - 3.6), color=C_TEAL, lw=1.05, ls="--", ms=5.5)

    draw_arrow(ax, (n_cool_cnd[0] - 4.8, n_cool_cnd[1] + 3.6), (n_m3[0] + 5.2, n_m3[1] - 4.6), color=C_TEAL, lw=1.15, ls="--", ms=5.8)
    draw_arrow(ax, (n_cool_cnd[0] + 7.2, n_cool_cnd[1] + 3.6), (n_gear[0] + 7.0, n_gear[1] - 3.6), color=C_TEAL, lw=0.9, ls="--", rad=0.28, ms=5.2, alpha=0.8)

    # Nodes ON TOP (pure charcoal black text, crisp 1.0–1.2 pt frames)
    def kg_node(pos, w, h, label, ec, fc=WHITE, lw=1.05, fs=7.4, bold=False):
        draw_rect(ax, pos[0] - w / 2, pos[1] - h / 2, w, h, ec=ec, fc=fc, lw=lw, zorder=5)
        ax.text(pos[0], pos[1], label, fontsize=fs, fontweight="bold" if bold else "normal", color=C_INK, ha="center", va="center", linespacing=1.08, zorder=6)

    kg_node(n_sub_md, 20.5, 6.6, "Main drive\nsubsystem", C_SLATE, WHITE, 1.05, 7.4, True)
    kg_node(n_sub_gl, 20.5, 6.6, "Gear lubr.\nsubsystem", C_SLATE, WHITE, 1.05, 7.4, True)

    kg_node(n_m1,   16.2, 7.0, "M1 motor",      C_THERM, WHITE, 1.2, 7.8, True)
    kg_node(n_gear, 17.6, 7.0, "Gear oil tank", C_THERM, WHITE, 1.2, 7.8, True)
    kg_node(n_m3,   18.4, 9.2, "M3 reducer",    C_THERM, C_THERM_BG, 1.6, 8.5, True)

    kg_node(n_m1red, 15.8, 6.2, "M1 reducer", C_SLATE, WHITE, 1.0, 7.4)
    kg_node(n_m2mot, 14.2, 5.8, "M2 motor",   C_SLATE, WHITE, 1.0, 7.4)
    kg_node(n_m4mot, 14.2, 5.8, "M4 motor",   C_SLATE, WHITE, 1.0, 7.4)
    kg_node(n_m24r,  15.0, 6.4, "M2, M4\nreducers", C_SLATE, WHITE, 1.0, 7.2)
    kg_node(n_lubs,  15.6, 6.8, "Return oil,\nPump #1", C_SLATE, WHITE, 1.0, 7.2)
    kg_node(n_m12r,  16.4, 5.8, "M12 reducer", C_SLATE, WHITE, 1.0, 7.3)

    kg_node(n_loads, 20.5, 8.0, "M3 torque/curr.,\nCutterhead trq.", C_HEAT, WHITE, 1.1, 7.2, False)
    kg_node(n_m3t,   12.8, 5.6, r"Obs. $z_p$", C_THERM, WHITE, 1.15, 7.8, True)
    kg_node(n_cool_det, 20.4, 7.6, r"$T_{\mathrm{in}}, T_{\mathrm{ext}},$" + "\nInner flow", C_COOL, WHITE, 1.1, 7.4, False)
    kg_node(n_cool_cnd, 19.6, 7.2, r"$T_{\mathrm{out}},$" + "\nOuter flow", C_COOL, WHITE, 1.1, 7.4, False)
    kg_node(n_reg,   32.0, 6.4, "Excavation / Shutdown", C_PLUM, WHITE, 1.15, 7.6, True)

    # All 6 edge labels with 100% OPAQUE pure white backing (alpha=1.0), moved clear of intersections!
    text_pill(ax, 74.2, 80.2, "CO_MOUNTED", fontsize=7.2, color=C_INK, weight="bold", pad=0.32, alpha=1.0)
    text_pill(ax, 86.5, 72.8, "ADJ.", fontsize=7.2, color=C_INK, weight="bold", pad=0.32, alpha=1.0)
    text_pill(ax, 98.8, 77.6, "SHARES_LUBR.", fontsize=7.2, color=C_INK, weight="bold", pad=0.32, alpha=1.0)
    text_pill(ax, 72.8, 41.2, "HEAT", fontsize=7.2, color=C_INK, weight="bold", pad=0.32, alpha=1.0)
    text_pill(ax, 86.5, 38.6, "COOLING", fontsize=7.2, color=C_INK, weight="bold", pad=0.32, alpha=1.0)
    text_pill(ax, 105.6, 36.2, "SHARES_COOL.", fontsize=7.2, color=C_INK, weight="bold", pad=0.32, alpha=1.0)

    # Compiler arrow (b) -> (c)
    draw_arrow(ax, (122.0, 84.5), (126.4, 84.5), color=C_SLATE, lw=1.4, ms=7.0)

    # =========================================================================
    # PANEL (c): Knowledge Compilation Phi(G) (NO decorative vertical bars!)
    # =========================================================================
    ax.text(126.6, 104.2, "Deterministic bindings", fontsize=8.5, fontweight="bold", color=C_INK, va="center")
    bindings = [
        (97.2, C_HEAT, r"$U_p \to Q_p$",        "GENERATES_HEAT"),
        (88.2, C_COOL, r"$B_p \to b_p, k_p$",   "REGULATES_COOLING"),
        (79.2, C_PLUM, r"$R_p \to g_p, k_p$",   "GOVERNS_REGIME"),
    ]
    for idx, (by, col, math_txt, rel_txt) in enumerate(bindings):
        draw_rect(ax, 126.8, by - 1.3, 2.6, 2.6, ec=col, fc=WHITE, lw=1.2)
        ax.text(131.2, by, math_txt, fontsize=8.4, color=C_INK, va="center")
        ax.text(153.5, by, rel_txt, fontsize=7.3, color=C_INK, va="center")
        if idx < 2:
            ax.plot([126.8, 187.5], [by - 4.5, by - 4.5], color=C_LINE, lw=0.6)

    ax.plot([126.6, 188.0], [73.4, 73.4], color=C_LINE, lw=0.85)

    # Prior matrix W (4 × 44) — NO redundant subtitle!
    ax.text(126.6, 69.2, r"Prior matrix $\mathbf{W}$ (4 × 44)", fontsize=8.5, fontweight="bold", color=C_INK, va="center")

    # Matrix geometry: x = 141.4 .. 184.5 (44 cols * 0.98 mm = 43.1 mm), y = 37.5 .. 52.7 (height = 15.2 mm)
    mx0, my0 = 141.4, 37.5
    cw, rh = 0.98, 3.8
    for r in range(4):
        ry = my0 + (3 - r) * rh
        ax.text(mx0 - 1.3, ry + rh / 2.0, row_labels[r], fontsize=7.4, color=C_INK, ha="right", va="center", fontweight="bold" if r == 1 else "normal")
        for c in range(44):
            val = mat_W[r, c]
            fc = C_TEAL if val <= 1.5 else C_NONPRIOR
            ax.add_patch(Rectangle((mx0 + c * cw, ry), cw - 0.14, rh - 0.32, facecolor=fc, edgecolor="none", zorder=4))

    ax.add_patch(Rectangle((mx0 - 0.2, my0 - 0.2), 44.0 * cw + 0.26, 4 * rh + 0.14, facecolor="none", edgecolor=C_SLATE, linewidth=0.95, zorder=5))

    # Top 6 channel group names rotated 40 deg with generous top headroom (zero Lubr./Hydr. overlap!)
    for g_idx, (gname, c0, c1) in enumerate(col_groups):
        gx0 = mx0 + c0 * cw
        gx1 = mx0 + c1 * cw - 0.14
        if c0 > 0:
            ax.plot([gx0 - 0.07, gx0 - 0.07], [my0 - 0.2, my0 + 4 * rh], color=C_SLATE, lw=0.55, alpha=0.65, zorder=6)
        by_b = my0 + 4 * rh + 0.7
        ax.plot([gx0 + 0.1, gx0 + 0.1, gx1 - 0.1, gx1 - 0.1], [by_b, by_b + 0.9, by_b + 0.9, by_b], color=C_SLATE, lw=0.75)
        cx_lbl = 0.5 * (gx0 + gx1) - 0.5
        if gname == "Lubr.":
            cx_lbl = gx0 + 0.2
        elif gname == "Hydr.":
            cx_lbl = gx0 + 0.6
        ax.text(cx_lbl, by_b + 1.5, gname, fontsize=7.2, color=C_INK, ha="left", va="bottom", rotation=40, rotation_mode="anchor")

    # Minimalist matrix legend
    ax.add_patch(Rectangle((129.5, 31.0), 3.4, 2.4, facecolor=C_TEAL, edgecolor="none"))
    ax.text(134.0, 32.2, r"Prior ($w_{\mathrm{low}}$)", fontsize=7.6, color=C_INK, va="center")
    ax.add_patch(Rectangle((157.5, 31.0), 3.4, 2.4, facecolor=C_NONPRIOR, edgecolor=C_SLATE, lw=0.65))
    ax.text(162.0, 32.2, r"Non-prior ($w_{\mathrm{high}}$)", fontsize=7.6, color=C_INK, va="center")

    # Bottom Knowledge-weighted L1 dashed box
    draw_arrow(ax, (157.2, 29.4), (157.2, 24.4), color=C_TEAL, lw=1.35, ls="--", ms=7.0)
    draw_rect(ax, 126.6, 10.6, 61.2, 13.6, ec=C_TEAL, fc=WHITE, lw=1.4, ls="--")
    ax.text(157.2, 20.2, r"Knowledge-weighted $L_1$", fontsize=8.2, fontweight="bold", color=C_INK, ha="center", va="center")
    ax.text(157.2, 14.4, r"$(\lambda / P)\sum w_{jp}|a_{jp}|$", fontsize=8.8, color=C_INK, ha="center", va="center")

    # --- Bottom Global Legend Row ---
    ax.plot([2.0, 188.0], [7.4, 7.4], color=C_LINE, lw=0.75)
    ly = 3.5
    leg_items = [
        (3.0,  C_SLATE, "Subsystem"),
        (27.0, C_THERM, "Component"),
        (53.0, C_HEAT,  "Load sensor"),
        (79.5, C_COOL,  "Cooling sensor"),
        (108.5, C_PLUM, "Operating regime"),
    ]
    for lx, ec, lbl in leg_items:
        draw_rect(ax, lx, ly - 1.5, 3.6, 3.0, ec=ec, fc=WHITE, lw=1.1)
        ax.text(lx + 4.8, ly, lbl, fontsize=7.5, color=C_INK, va="center")
    draw_arrow(ax, (139.0, ly), (146.0, ly), color=C_SLATE, lw=1.3, ms=5.8)
    ax.text(147.2, ly, r"$E_{\mathrm{det}}$", fontsize=8.0, color=C_INK, va="center")
    draw_arrow(ax, (158.0, ly), (165.0, ly), color=C_TEAL, lw=1.3, ls="--", ms=5.8)
    ax.text(166.2, ly, r"$E_{\mathrm{cand}}$ / prior $\mathbf{W}$", fontsize=7.8, color=C_INK, va="center")

    return save_fig(fig, "Fig03_KG_compilation")


# =============================================================================
# FIG. 4 — Mathematical Mechanism (0 Crossings in (a), Dual Update Loop in (b))
# =============================================================================
def build_fig4():
    H = 120.0
    fig, ax = make_canvas(H)

    ax.plot([118.2, 118.2], [9.5, 116.5], color=C_LINE, lw=0.85, zorder=1)

    ax.text(2.0, 115.2, "(a) Regime-aware ZOH thermal dynamics cell", fontsize=9.8, fontweight="bold", color=C_INK, va="center")
    ax.text(119.5, 115.2, "(b) Shared dual-mode rollout and optimization", fontsize=8.8, fontweight="bold", color=C_INK, va="center")

    # =========================================================================
    # PANEL (a): Single-Step Outer Envelope + Top-Down 3-Band 0-Crossing Topology
    # =========================================================================
    draw_rect(ax, 2.0, 10.5, 114.2, 101.0, ec=C_SLATE, fc=WHITE, lw=1.3, zorder=1)

    # 1. Core ZOH Equation Box (NO 'Step \Delta t'!)
    draw_rect(ax, 4.0, 94.0, 110.2, 15.6, ec=C_TEAL, fc=C_TEAL_BG, lw=1.6, zorder=2)
    ax.text(
        59.1,
        104.4,
        r"$z_p(t+\Delta t) = r_p z_p(t) + (1 - r_p)v_p(t)$",
        fontsize=10.2,
        color=C_INK,
        ha="center",
        va="center",
        zorder=4,
    )
    # Calibrated vector Bezier underbraces (clean whitespace gap between labels under '+')
    draw_underbrace(ax, 50.6, 62.6, 100.6, depth=2.0, color=C_INK, lw=0.95, zorder=4)
    ax.text(62.8, 96.4, "Thermal memory", fontsize=7.6, fontweight="bold", color=C_INK, ha="right", va="center", zorder=4)

    draw_underbrace(ax, 66.2, 83.4, 100.6, depth=2.0, color=C_INK, lw=0.95, zorder=4)
    ax.text(66.2, 96.4, "Thermal evolution", fontsize=7.6, fontweight="bold", color=C_INK, ha="left", va="center", zorder=4)

    # 2. Brick-Red Thermal State Highway (2.0 pt solid)
    hy = 86.4
    ax.text(4.8, hy + 3.2, r"$z_p(t)$", fontsize=9.2, color=C_INK, ha="left", va="center")
    ax.text(113.4, hy + 3.2, r"$z_p(t+\Delta t)$", fontsize=9.2, color=C_INK, ha="right", va="center")
    draw_arrow(ax, (4.8, hy), (33.3, hy), color=C_THERM, lw=2.0, ms=8.0)
    draw_op_circle(ax, 36.0, hy, "×", r=2.5, ec=C_INK, lw=1.2)
    draw_arrow(ax, (38.5, hy), (72.3, hy), color=C_THERM, lw=2.0, ms=8.0)
    draw_op_circle(ax, 75.0, hy, "+", r=2.5, ec=C_INK, lw=1.2)
    draw_arrow(ax, (77.5, hy), (113.4, hy), color=C_THERM, lw=2.0, ms=8.0)

    # 3. r_p, 1 - r_p, v_p Row
    draw_rect(ax, 21.5, 70.6, 29.0, 8.0, ec=C_TEAL, fc=WHITE, lw=1.15, zorder=3)
    ax.text(36.0, 74.6, r"$r_p = \mathrm{exp}(-k_p\Delta t)$", fontsize=8.6, color=C_INK, ha="center", va="center", zorder=4)

    draw_rect(ax, 53.5, 70.6, 11.8, 8.0, ec=C_SLATE, fc=WHITE, lw=1.05, zorder=3)
    ax.text(59.4, 74.6, r"$1 - r_p$", fontsize=8.6, color=C_INK, ha="center", va="center", zorder=4)

    draw_rect(ax, 76.6, 69.6, 36.0, 10.0, ec=C_TEAL, fc=WHITE, lw=1.25, zorder=3)
    ax.text(94.6, 74.6, r"$v_p = b_p + \dfrac{Q_p + C_p}{k_p}$", fontsize=8.8, color=C_INK, ha="center", va="center", zorder=4)

    # Upward arrows into state highway
    draw_arrow(ax, (36.0, 78.6), (36.0, hy - 2.7), color=C_TEAL, lw=1.3, ms=6.5)
    draw_arrow(ax, (50.5, 74.6), (53.3, 74.6), color=C_TEAL, lw=1.2, ms=6.0)
    draw_op_circle(ax, 69.6, 80.5, "×", r=2.1, ec=C_INK, lw=1.1)
    draw_polyline_arrow(ax, [(59.4, 78.6), (59.4, 80.5), (67.3, 80.5)], color=C_TEAL, lw=1.2, ms=6.0)
    draw_polyline_arrow(ax, [(76.6, 76.8), (69.6, 76.8), (69.6, 78.2)], color=C_TEAL, lw=1.2, ms=6.0)
    draw_polyline_arrow(ax, [(71.7, 80.5), (75.0, 80.5), (75.0, hy - 2.7)], color=C_TEAL, lw=1.3, ms=6.5)

    # Four parallel non-crossing bus columns entering bottom of v_p (x_1 < x_2 < x_3 < x_4)
    x1, x2, x3, x4 = 86.2, 93.4, 100.6, 107.8

    # --- BAND 1 (TOP): Cooling dissipation (#F2F8FC, y = 44.6 .. 62.6) ---
    ax.add_patch(Rectangle((3.6, 44.6), 111.0, 18.0, facecolor=C_COOL_BAND, edgecolor="none", zorder=1))
    ax.text(5.2, 60.2, "Cooling dissipation", fontsize=8.2, fontweight="bold", color=C_INK, va="center", zorder=3)

    # Row 1: c_p, s -> k_p box -> UP directly to r_p (0 crossings!) & RIGHT to x_1 -> UP to v_p
    draw_rect(ax, 5.2, 52.0, 12.6, 5.8, ec=C_COOL, fc=WHITE, lw=1.05, zorder=3)
    ax.text(11.5, 54.9, r"$\mathbf{c}_p, s$", fontsize=8.4, color=C_INK, ha="center", va="center", zorder=4)

    draw_rect(ax, 20.0, 52.0, 63.6, 5.8, ec=C_COOL, fc=WHITE, lw=1.1, zorder=3)
    ax.text(51.8, 54.9, r"$k_p = k_{\mathrm{base},p}\mathrm{exp}(\gamma\mathrm{tanh}(\mathrm{MLP}(\mathbf{c}_p, s))) > 0$", fontsize=8.0, color=C_INK, ha="center", va="center", zorder=4)
    draw_arrow(ax, (17.8, 54.9), (19.8, 54.9), color=C_COOL, lw=1.2, ms=6.0)

    # Direct vertical wire from top-left of k_p box straight UP to bottom of r_p (0 crossings!)
    draw_arrow(ax, (36.0, 57.8), (36.0, 70.4), color=C_COOL, lw=1.35, ms=6.5)
    text_pill(ax, 32.5, 65.8, "$k_p$", fontsize=8.2, color=C_INK, pad=0.22, alpha=1.0)

    # Right horizontal wire to column x_1 -> UP into v_p
    draw_polyline_arrow(ax, [(83.6, 54.9), (x1, 54.9), (x1, 69.4)], color=C_COOL, lw=1.35, ms=6.5)
    text_pill(ax, x1, 65.8, "$k_p$", fontsize=8.2, color=C_INK, pad=0.22, alpha=1.0)

    # Row 2: T_in, T_ext -> Cooling anchor b_p -> RIGHT to column x_2 -> UP into v_p
    draw_rect(ax, 5.2, 45.4, 17.8, 5.4, ec=C_COOL, fc=WHITE, lw=1.05, zorder=3)
    ax.text(14.1, 48.1, r"$T_{\mathrm{in}}, T_{\mathrm{ext}}$", fontsize=8.4, color=C_INK, ha="center", va="center", zorder=4)

    draw_rect(ax, 25.4, 45.4, 34.0, 5.4, ec=C_COOL, fc=WHITE, lw=1.1, zorder=3)
    ax.text(42.4, 48.1, r"Cooling anchor $b_p$", fontsize=8.2, color=C_INK, ha="center", va="center", zorder=4)
    draw_arrow(ax, (23.0, 48.1), (25.2, 48.1), color=C_COOL, lw=1.2, ms=6.0)

    draw_polyline_arrow(ax, [(59.4, 48.1), (x2, 48.1), (x2, 69.4)], color=C_COOL, lw=1.35, ms=6.5)
    text_pill(ax, x2, 65.8, "$b_p$", fontsize=8.2, color=C_INK, pad=0.22, alpha=1.0)

    # --- BAND 2 (MIDDLE): Lagged heat generation (#FDF7EF, y = 28.0 .. 43.4) ---
    ax.add_patch(Rectangle((3.6, 28.0), 111.0, 15.4, facecolor=C_HEAT_BAND, edgecolor="none", zorder=1))
    ax.text(5.2, 41.0, "Lagged heat generation", fontsize=8.2, fontweight="bold", color=C_INK, va="center", zorder=3)

    draw_rect(ax, 5.2, 29.6, 9.8, 8.2, ec=C_HEAT, fc=WHITE, lw=1.05, zorder=3)
    ax.text(10.1, 33.7, r"$U_p$", fontsize=8.6, color=C_INK, ha="center", va="center", zorder=4)

    draw_rect(ax, 17.4, 29.6, 22.0, 8.2, ec=C_HEAT, fc=WHITE, lw=1.05, zorder=3)
    ax.text(28.4, 35.4, "Lag", fontsize=7.6, color=C_INK, ha="center", va="center", zorder=4)
    ax.text(28.4, 31.8, r"$\mathrm{softmax}(\omega)$", fontsize=8.2, color=C_INK, ha="center", va="center", zorder=4)

    draw_rect(ax, 41.8, 29.6, 27.6, 8.2, ec=C_HEAT, fc=WHITE, lw=1.05, zorder=3)
    ax.text(55.6, 33.7, r"$\mathrm{ResMLP} + \mathrm{sp}_0$", fontsize=8.3, color=C_INK, ha="center", va="center", zorder=4)

    draw_arrow(ax, (15.0, 33.7), (17.2, 33.7), color=C_HEAT, lw=1.2, ms=6.0)
    draw_arrow(ax, (39.4, 33.7), (41.6, 33.7), color=C_HEAT, lw=1.2, ms=6.0)

    draw_op_circle(ax, 75.4, 33.7, "×", r=2.2, ec=C_INK, lw=1.1)
    draw_arrow(ax, (69.4, 33.7), (73.0, 33.7), color=C_HEAT, lw=1.2, ms=6.0)
    ax.text(75.4, 40.8, r"$g_p(s)$", fontsize=8.4, color=C_INK, ha="center", va="center", zorder=4)
    draw_arrow(ax, (75.4, 38.8), (75.4, 36.1), color=C_PLUM, lw=1.2, ms=5.8)

    # Amber wire to column x_3 -> UP into v_p (0 crossings!)
    draw_polyline_arrow(ax, [(77.6, 33.7), (x3, 33.7), (x3, 69.4)], color=C_HEAT, lw=1.35, ms=6.5)
    text_pill(ax, x3, 65.8, "$Q_p$", fontsize=8.2, color=C_INK, pad=0.22, alpha=1.0)

    # --- BAND 3 (BOTTOM): Causal-increment coupling (#F3F9F8, y = 12.0 .. 26.8) ---
    ax.add_patch(Rectangle((3.6, 12.0), 111.0, 14.8, facecolor=C_TEAL_BAND, edgecolor="none", zorder=1))
    ax.text(5.2, 24.4, "Causal-increment coupling", fontsize=8.2, fontweight="bold", color=C_INK, va="center", zorder=3)

    draw_rect(ax, 5.2, 13.4, 44.6, 8.4, ec=C_SLATE, fc=WHITE, lw=1.05, zorder=3)
    ax.text(27.5, 19.2, r"$(\Delta_d z_q - \Delta_d z_p)/S_T,\ \Delta_d\tilde{x}_j$", fontsize=8.0, color=C_INK, ha="center", va="center", zorder=4)
    ax.text(27.5, 15.4, r"$d\ \mathrm{in}\ D$", fontsize=8.0, color=C_INK, ha="center", va="center", zorder=4)

    draw_rect(ax, 52.0, 13.4, 21.4, 8.4, ec=C_SLATE, fc=WHITE, lw=1.05, zorder=3)
    ax.text(62.7, 19.2, "Window", fontsize=7.6, color=C_INK, ha="center", va="center", zorder=4)
    ax.text(62.7, 15.4, r"$\mathrm{softmax}(\pi)$", fontsize=8.2, color=C_INK, ha="center", va="center", zorder=4)

    draw_rect(ax, 75.6, 13.4, 25.0, 8.4, ec=C_TEAL, fc=WHITE, lw=1.15, zorder=3)
    ax.text(88.1, 19.2, "Sparse sum", fontsize=7.8, fontweight="bold", color=C_INK, ha="center", va="center", zorder=4)
    ax.text(88.1, 15.4, r"$a_{qp}, a_{jp}$", fontsize=8.4, color=C_INK, ha="center", va="center", zorder=4)

    draw_arrow(ax, (49.8, 17.6), (51.8, 17.6), color=C_SLATE, lw=1.2, ms=6.0)
    draw_arrow(ax, (73.4, 17.6), (75.4, 17.6), color=C_TEAL, lw=1.2, ms=6.0)

    # Deep teal wire to column x_4 -> UP into v_p (0 crossings!)
    draw_polyline_arrow(ax, [(100.6, 17.6), (x4, 17.6), (x4, 69.4)], color=C_TEAL, lw=1.35, ms=6.5)
    text_pill(ax, x4, 65.8, "$C_p$", fontsize=8.2, color=C_INK, pad=0.22, alpha=1.0)

    # =========================================================================
    # PANEL (b): Shared Dual-Mode Rollout & Optimization (Dual Update Loop!)
    # =========================================================================
    # Top mode boxes (y = 89.2 .. 106.2, leaving y = 106.2..111.5 for Update psi)
    draw_rect(ax, 120.2, 89.2, 30.8, 17.0, ec=C_SLATE, fc=WHITE, lw=1.15, zorder=3)
    ax.text(135.6, 102.8, "Pure forecasting", fontsize=8.0, fontweight="bold", color=C_INK, ha="center", va="center", zorder=4)
    ax.text(135.6, 97.6, r"$H(t_0) \to E_\psi$", fontsize=8.4, color=C_INK, ha="center", va="center", zorder=4)
    ax.text(135.6, 92.4, r"Predict $\mathbf{u}, s, \mathbf{c}, \mathbf{w}$", fontsize=7.8, color=C_INK, ha="center", va="center", zorder=4)

    draw_rect(ax, 153.2, 89.2, 31.6, 17.0, ec=C_COOL, fc=WHITE, lw=1.25, zorder=3)
    ax.text(169.0, 102.8, "Conditional simulation", fontsize=7.8, fontweight="bold", color=C_INK, ha="center", va="center", zorder=4)
    ax.text(169.0, 97.6, r"Prescribed $\mathbf{u}, s, \mathbf{c}, \mathbf{w}$", fontsize=7.8, color=C_INK, ha="center", va="center", zorder=4)
    ax.text(169.0, 92.4, r"Bypass $E_\psi$", fontsize=8.0, color=C_INK, ha="center", va="center", zorder=4)

    # Merge arrow directly to horizontal distribution bus at y=77.5 (ZERO text poked!)
    ax.plot([135.6, 135.6, 169.0, 169.0], [89.2, 84.8, 84.8, 89.2], color=C_SLATE, lw=1.25)
    draw_arrow(ax, (152.3, 84.8), (152.3, 77.7), color=C_SLATE, lw=1.35, ms=6.5)

    # Shared F_Theta (H steps) placed cleanly on left side of bus (zero arrow collision!)
    ax.text(120.4, 81.2, r"Shared $F_\Theta$ ($H$ steps)", fontsize=8.2, fontweight="bold", color=C_INK, ha="left", va="center")

    # Horizontal distribution bus at y = 77.5
    rxs = [127.8, 151.0, 174.2]
    ax.plot([rxs[0], rxs[-1]], [77.5, 77.5], color=C_SLATE, lw=1.25)
    for rx in rxs:
        draw_arrow(ax, (rx, 77.5), (rx, 72.7), color=C_SLATE, lw=1.2, ms=6.0)

    # Rollout cells F_Theta
    for rx, mlbl in zip(rxs, ["$m = 1$", "$m = 2$", "$m = H$"]):
        draw_rect(ax, rx - 7.4, 60.5, 14.8, 12.0, ec=C_TEAL, fc=C_TEAL_BG, lw=1.2, zorder=3)
        ax.text(rx, 68.8, r"$F_\Theta$", fontsize=9.4, color=C_INK, ha="center", va="center", zorder=4)
        ax.text(rx, 63.6, mlbl, fontsize=8.2, color=C_INK, ha="center", va="center", zorder=4)

    draw_arrow(ax, (135.2, 66.5), (143.4, 66.5), color=C_THERM, lw=1.5, ms=6.8)
    ax.text(139.3, 69.5, r"$\hat{z}_p$", fontsize=8.6, color=C_INK, ha="center", va="center")
    draw_arrow(ax, (158.4, 66.5), (166.6, 66.5), color=C_THERM, lw=1.5, ls="--", ms=6.8)

    # Collect trajectories -> cleanly anchored to 1.0 pt white box
    ax.plot([rxs[0], rxs[0], rxs[-1], rxs[-1]], [60.5, 56.2, 56.2, 60.5], color=C_THERM, lw=1.25)
    ax.plot([rxs[1], rxs[1]], [60.5, 56.2], color=C_THERM, lw=1.25)
    draw_arrow(ax, (151.0, 56.2), (151.0, 51.4), color=C_THERM, lw=1.4, ms=6.8)

    draw_rect(ax, 122.0, 42.6, 58.0, 8.6, ec=C_SLATE, fc=WHITE, lw=1.0, zorder=3)
    ax.text(151.0, 46.9, r"Joint trajectories $\hat{z}_p(t_0+m)$", fontsize=8.2, fontweight="bold", color=C_INK, ha="center", va="center", zorder=4)

    # Bottom Joint training objective dashed box (1.4 pt Deep Teal, generous bottom padding)
    draw_arrow(ax, (151.0, 42.6), (151.0, 36.2), color=C_TEAL, lw=1.35, ls="--", ms=6.8)
    draw_rect(ax, 120.2, 10.5, 64.4, 25.5, ec=C_TEAL, fc=WHITE, lw=1.4, ls="--", zorder=2)
    ax.text(152.4, 32.6, "Joint training objective", fontsize=8.4, fontweight="bold", color=C_INK, ha="center", va="center", zorder=3)
    ax.text(152.4, 26.0, r"$L_{\mathrm{pure}} + \alpha_{\mathrm{c}} L_{\mathrm{cond}} + \alpha_{\mathrm{e}} L_{\mathrm{exog}}$", fontsize=8.6, color=C_INK, ha="center", va="center", zorder=3)
    ax.text(152.4, 20.2, r"$+\ (\lambda/P)\sum w_{jp}|a_{jp}|$", fontsize=8.6, color=C_INK, ha="center", va="center", zorder=3)
    ax.text(152.4, 14.0, r"$m\ \mathrm{in}\ H_{\mathrm{train}}$", fontsize=8.2, color=C_INK, ha="center", va="center", zorder=3)

    # Dual update feedback dashed loop along right outer channel (x = 187.8):
    #   Fork 1 -> F_Theta (Update Theta)
    #   Fork 2 -> top Pure forecasting E_psi (Update psi)
    ax.plot([184.6, 187.8, 187.8], [23.2, 23.2, 109.6], color=C_TEAL, lw=1.35, ls="--", zorder=4)
    # Fork 1 to F_Theta bus
    ax.add_patch(Circle((187.8, 81.2), radius=0.85, facecolor=C_TEAL, edgecolor="none", zorder=5))
    draw_arrow(ax, (187.8, 81.2), (171.5, 81.2), color=C_TEAL, lw=1.35, ls="--", ms=6.8)
    text_pill(ax, 179.6, 84.0, r"Update $\Theta$", fontsize=7.6, color=C_INK, pad=0.22, alpha=1.0)
    # Fork 2 over top to Pure forecasting (E_psi)
    draw_polyline_arrow(ax, [(187.8, 109.6), (135.6, 109.6), (135.6, 106.4)], color=C_TEAL, lw=1.35, ls="--", ms=6.8)
    text_pill(ax, 162.0, 109.6, r"Update $\psi$", fontsize=7.8, color=C_INK, pad=0.28, alpha=1.0)

    # --- Clean Single-Row Footer Legend ---
    ax.plot([2.0, 188.0], [7.2, 7.2], color=C_LINE, lw=0.75)
    ly = 3.4
    draw_op_circle(ax, 5.0, ly, "×", r=1.9, ec=C_INK, lw=1.05)
    ax.text(8.2, ly, "Multiply", fontsize=7.5, color=C_INK, va="center")
    draw_op_circle(ax, 25.5, ly, "+", r=1.9, ec=C_INK, lw=1.05)
    ax.text(28.7, ly, "Add", fontsize=7.5, color=C_INK, va="center")
    ax.text(41.0, ly, r"$r_p$: Memory factor     $v_p$: Equilibrium state", fontsize=7.8, color=C_INK, va="center")

    draw_arrow(ax, (120.2, ly), (128.5, ly), color=C_THERM, lw=1.5, ms=6.0)
    ax.text(130.2, ly, "Forward / inference", fontsize=7.5, color=C_INK, va="center")
    draw_arrow(ax, (160.0, ly), (168.3, ly), color=C_TEAL, lw=1.35, ls="--", ms=6.0)
    ax.text(170.0, ly, "Training update", fontsize=7.5, color=C_INK, va="center")

    return save_fig(fig, "Fig04_ZOH_cell_rollout")


# =============================================================================
# 2x2 Side-by-Side Overview Sheet
# =============================================================================
def build_overview(png_paths: list[Path]):
    labels = [
        "Fig. 1 — TBM Engineering Object, Functional Thermal Topology & Process Characteristics",
        "Fig. 2 — KRTD-Net High-Level Methodological Logic",
        "Fig. 3 — Formal Knowledge Representation: Schema -> Target Subgraph -> 4×44 Compilation",
        "Fig. 4 — Regime-Aware ZOH Thermal Dynamics Cell & Dual-Mode Rollout",
    ]
    cell_w = 1800
    pad = 40
    header_h = 46
    imgs = []
    for p in png_paths:
        im = Image.open(p).convert("RGB")
        scale = cell_w / im.width
        imgs.append(im.resize((cell_w, int(round(im.height * scale))), Image.Resampling.LANCZOS))

    row1_h = max(imgs[0].height, imgs[1].height)
    row2_h = max(imgs[2].height, imgs[3].height)
    W = 2 * cell_w + 3 * pad
    H = row1_h + row2_h + 2 * header_h + 3 * pad
    canvas = Image.new("RGB", (W, H), "#F1F5F9")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arialbd.ttf", 25)
    except Exception:
        font = ImageFont.load_default()

    positions = [
        (pad, pad),
        (2 * pad + cell_w, pad),
        (pad, 2 * pad + header_h + row1_h),
        (2 * pad + cell_w, 2 * pad + header_h + row1_h),
    ]
    for idx, (im, (x, y)) in enumerate(zip(imgs, positions)):
        draw.text((x + 6, y + 8), labels[idx], fill="#111827", font=font)
        box_y = y + header_h
        draw.rectangle([x - 2, box_y - 2, x + cell_w + 2, box_y + im.height + 2], outline="#CBD5E1", width=2, fill="white")
        canvas.paste(im, (x, box_y))

    out = OUT_DIR / "overview.png"
    canvas.save(out, quality=95)
    print(f"\nOverview saved: {out.name} ({canvas.size[0]}x{canvas.size[1]})")
    return out


if __name__ == "__main__":
    audit_system_fonts()
    print("\n=== 2. Building & Auditing Fig. 1–4 ===")
    ap = argparse.ArgumentParser()
    ap.add_argument("--figs", nargs="+", default=["all"])
    args = ap.parse_args()
    ids = [1, 2, 3, 4] if "all" in args.figs else [int(x) for x in args.figs]
    builders = [build_fig1, build_fig2, build_fig3, build_fig4]
    pngs = []
    min_sizes = {}
    all_texts = []
    for i in ids:
        _, _, png_p, min_fs, texts = builders[i - 1]()
        pngs.append(png_p)
        min_sizes[f"Fig.{i}"] = min_fs
        all_texts.extend(texts)

    # Global hard assertion across all 4 figures
    joined_all = " | ".join(all_texts)
    assert "TBM10" not in joined_all and "tbm10" not in joined_all.lower(), "Global TBM10 assertion failed!"
    print("\n=== 3. Global Assertions & Minimum Font Size Summary ===")
    print("  [PASS] Global zero-'TBM10' assertion passed across all figures.")
    print("  [PASS] Zero verbose parenthetical remarks assertion passed.")
    for k, v in min_sizes.items():
        print(f"  {k}: min_fontsize = {v:.2f} pt (floor >= 6.8 pt)")
    if len(ids) == 4:
        build_overview(pngs)
