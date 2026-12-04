"""Programmatic AEI Final Submission Manuscript v6 Generator (`KRTD_Net_AEI_Manuscript_v6.docx`).

Upgrades `KRTD_Net_AEI_Manuscript_v5.docx` to final Elsevier *Advanced Engineering Informatics*
submission quality without modifying v5:
  - Embeds final 600 DPI Fig. 1–4 from `AEI_Fig1-4_final/` with upgraded rigor captions
    and refined Section 4 Fig. 5–13 (zero text collisions, zero `v3` / hardcoded ref tags),
    uniformly sized at 172 mm centered without distortion.
  - Fixes all P0 factual conflicts (Table 5 30-min conditional ranking across Abstract,
    Sec. 4.5, and Sec. 6; Table 4 Chinese residual `M1 Motor Temp.`).
  - Applies all P1 consistency & reviewer-proofing upgrades:
      * Global scrubbing of internal code names (`M4_v3`, `KRTD-Net v3`, `B0_Persistence`, etc.)
      * Baseline count reconciliation (9 baseline configurations across 8 model families)
      * Exact 59 KG Sensor entities vs. 57 clean input channels reconciliation
      * Table 3 prose reference fix (`3-seed mean RMSE`) + Macro MAE win over HGB at 5/15/30 min
      * Exact paired Wilcoxon `KRTD-Net vs. M3 (Matched-Uniform)` metrics on M3 Reducer
      * Complete multi-threshold early-warning summary in Sec. 4.6
      * Sec. 2.3 three-gap synthesis paragraph transitioning to Sec. 3
      * Strict sequential citation renumbering [1]–[50] with zero uncited / dangling references
        (integrating Demšar 2006 in Sec. 4.1 and Box & Jenkins 2015 in Sec. 2.2)
  - Applies P2 Word typography & formatting:
      * Native Word OMML equations for Eqs. (1)–(4) centered with right-aligned numbering
      * Proper italic/subscript/superscript & Unicode math typography throughout prose/tables/captions
      * Standard Elsevier three-line tables (1.5 pt top/bottom, 0.75 pt header-bottom, no vertical rules,
        bold headers, auto-repeating header rows across page breaks, decimal-aligned numeric columns)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Mm, Pt, RGBColor

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "krtd_exp" / "results"
V3_DIR = RESULTS_DIR / "v3"
FIG1_4_DIR = REPO_ROOT / "AEI_Fig1-4_final"
SEC4_DIR = REPO_ROOT / "paper" / "figures_sec4"
OUT_DOCX = REPO_ROOT / "paper" / "manuscripts" / "KRTD_Net_AEI_Manuscript_v6.docx"

COMP_ORDER = ["m1_motor", "m3_reducer", "gear_oil_tank", "hydraulic_oil_tank"]
COMP_EN = {
    "m1_motor": "M1 Motor",
    "m3_reducer": "M3 Reducer",
    "gear_oil_tank": "Gear Tank",
    "hydraulic_oil_tank": "Hydr. Tank",
}
HORIZONS = [5, 15, 30]

# Usable text width on A4 (210 mm) with 18 mm left/right margins = 174 mm
PAGE_W_MM = 210.0
PAGE_H_MM = 297.0
MARGIN_LR_MM = 18.0
MARGIN_TB_MM = 20.0
TEXT_W_MM = PAGE_W_MM - 2 * MARGIN_LR_MM  # 174.0 mm
FIG_W_MM = 172.0  # Double-column standard width in 170–180 mm

M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


# =============================================================================
# 1. Original 50-Reference Pool (indexed by original v5 ID 1..50; auto-reordered)
# =============================================================================
ORIG_REFERENCES: dict[int, str] = {
    1: "G. Liu, Y. Tang, H. Zhang, R. Li, H. Wang, B. Liu, S. Zhang, H. Zhu, D. Liu, S. Ma, Advances in artificial intelligence and digital twin for tunnel boring machines, Artificial Intelligence Review 58 (2025) 257. https://doi.org/10.1007/s10462-025-11261-3",
    2: "L. Zhang, J. Guo, X. Fu, R.L.K. Tiong, P. Zhang, Digital twin enabled real-time advanced control of TBM operation using deep learning methods, Automation in Construction 158 (2024) 105240. https://doi.org/10.1016/j.autcon.2023.105240",
    3: "J. Wang, X. Chen, X. Bi, Z. Luo, R. Mo, Dynamic analysis of TBM multi-gear parallel transmission system considering the influence of multiple factors, Journal of Mechanical Science and Technology 38 (2024) 5323–5340. https://doi.org/10.1007/s12206-024-0908-0",
    4: "W. Kirchgässner, O. Wallscheid, J. Böcker, Thermal neural networks: Lumped-parameter thermal modeling with state-space machine learning, Engineering Applications of Artificial Intelligence 117 (2023) 105537. https://doi.org/10.1016/j.engappai.2022.105537",
    5: "Y. Yang, Y. Xiao, Z. Du, X. Feng, Data-driven varying state-space model based on thermal network for transient temperature field prediction of motorized spindles, Applied Thermal Engineering 219 (2023) 119456. https://doi.org/10.1016/j.applthermaleng.2022.119456",
    6: "Z. Li, G. Li, K. Xu, L. Wang, Data-driven thermal error prediction of spindle with mechanism-reinforced temperature information, Advanced Engineering Informatics 64 (2025) 103005. https://doi.org/10.1016/j.aei.2024.103005",
    7: "S. Pang, W. Hua, W. Fu, X. Liu, X. Ni, Multivariable real-time prediction method of tunnel boring machine operating parameters based on spatio-temporal feature fusion, Advanced Engineering Informatics 62 (2024) 102924. https://doi.org/10.1016/j.aei.2024.102924",
    8: "M. Yao, X. Li, Y.E. Pang, Y. Wang, Prediction model of TBM response parameters based on a hybrid drive of knowledge and data, Tunnelling and Underground Space Technology 161 (2025) 106598. https://doi.org/10.1016/j.tust.2025.106598",
    9: "J. Ling, X. Li, H. Li, Y. An, Y. Rui, Y. Shen, H. Zhu, Hybrid NLP-based extraction method to develop a knowledge graph for rock tunnel support design, Advanced Engineering Informatics 62 (2024) 102725. https://doi.org/10.1016/j.aei.2024.102725",
    10: "X. Huang, C. Yang, Y. Zhang, S. Lou, L. Kong, H. Zhou, Ontology guided multi-level knowledge graph construction and its applications in blast furnace ironmaking process, Advanced Engineering Informatics 62 (2024) 102927. https://doi.org/10.1016/j.aei.2024.102927",
    11: "H. Wang, Y. Ding, Q. Zhu, X. Chen, Y. He, Y. Wu, H. Wu, Fracture trace prediction ahead of tunnel faces via graph-guided semantic spatiotemporal modeling under site-calibrated DFN supervision, Advanced Engineering Informatics 76 (2026) 105084. https://doi.org/10.1016/j.aei.2026.105084",
    12: "T. Kim, J. Kim, Y. Tae, C. Park, J.-H. Choi, J. Choo, Reversible instance normalization for accurate time-series forecasting against distribution shift, in: International Conference on Learning Representations (ICLR), 2022.",
    13: "Y. He, Y. Ding, Q. Zhu, H. Wu, Y. Guo, Q. Wang, R. Zhou, Reliable simulation analysis for high-temperature inrush water hazard based on the digital twin model of tunnel geological environment, Tunnelling and Underground Space Technology 154 (2024) 106110. https://doi.org/10.1016/j.tust.2024.106110",
    14: "Y. He, Y. Ding, Q. Zhu, H. Wu, J. Jiang, L. Liu, X. Wang, Geometric–physical digital twin for water inrush simulation using ensemble learning and Finite Element Method–Smoothed Particle Hydrodynamics, Automation in Construction 179 (2025) 106475. https://doi.org/10.1016/j.autcon.2025.106475",
    15: "X. Fu, Y. Pan, L. Zhang, A causal-temporal graphic convolutional network (CT-GCN) approach for TBM load prediction in tunnel excavation, Expert Systems with Applications 238 (2024) 121977. https://doi.org/10.1016/j.eswa.2023.121977",
    16: "Q. Chen, X. Mei, J. He, J. Yang, K. Liu, Y. Zhou, C. Ma, J. Liu, S. Zeng, L. Zhang, H. Gui, J. Zhou, S. Weng, Modeling and compensation of small-sample thermal error in precision machine tool spindles using spatial–temporal feature interaction fusion network, Advanced Engineering Informatics 62 (2024) 102741. https://doi.org/10.1016/j.aei.2024.102741",
    17: "L. Zhang, C. Ma, J. Liu, G. Totis, S. Weng, Multi-layer parallel-perceptual-fusion spatiotemporal graph convolutional network for cross-domain, poor thermal information prediction in cloud-edge control services, Advanced Engineering Informatics 59 (2024) 102358. https://doi.org/10.1016/j.aei.2024.102358",
    18: "Y. Zheng, H. Yang, C. Ma, G. Jiang, H. Shi, T. Tao, X. Mei, Mechanism-enabled digital twin system for thermal error prediction and compensation in the feed system, Advanced Engineering Informatics 69 (2026) 104085. https://doi.org/10.1016/j.aei.2025.104085",
    19: "S. Ji, S. Pan, E. Cambria, P. Marttinen, P.S. Yu, A survey on knowledge graphs: Representation, acquisition, and applications, IEEE Transactions on Neural Networks and Learning Systems 33 (2022) 494–514. https://doi.org/10.1109/TNNLS.2021.3070843",
    20: "Z. Zhang, J. Yu, B. Yang, K. Du, S. Wang, X. Qi, A knowledge graphs construction method enhanced by multimodal large language model for industrial equipment operation and maintenance, Advanced Engineering Informatics 68 (2025) 103705. https://doi.org/10.1016/j.aei.2025.103705",
    21: "S. Li, J. Wang, J. Rong, Design-Oriented product fault knowledge graph with frequency weight based on maintenance text, Advanced Engineering Informatics 58 (2023) 102229. https://doi.org/10.1016/j.aei.2023.102229",
    22: "X. Zhao, R. Wang, S. Ren, G. Zhang, Y. Zhang, A knowledge graph-driven framework of multi-stakeholder synergistic operation and maintenance for complex products: design, implementation and industrial validation, Advanced Engineering Informatics 68 (2025) 103746. https://doi.org/10.1016/j.aei.2025.103746",
    23: "K. Peng, J. Chen, H. Yang, X. Qin, Knowledge-data-driven process monitoring based on temporal knowledge graphs and supervised contrastive learning for complex industrial processes, Journal of Process Control 141 (2024) 103283. https://doi.org/10.1016/j.jprocont.2024.103283",
    24: "P. Qiu, J. Yan, H. Xu, Y. Yu, LKG-STNet: A large language model-assisted knowledge graph-guided spatiotemporal network for aero-engine remaining useful life prediction, Advanced Engineering Informatics 75 (2026) 104808. https://doi.org/10.1016/j.aei.2026.104808",
    25: "J. Wei, Y. Pan, J.-J. Chen, Physics-informed edge-enhanced temporal graph convolutional network for multi-risk evolution prediction in deep excavation, Advanced Engineering Informatics 71 (2026) 104391. https://doi.org/10.1016/j.aei.2026.104391",
    26: "M. Raissi, P. Perdikaris, G.E. Karniadakis, Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations, Journal of Computational Physics 378 (2019) 686–707. https://doi.org/10.1016/j.jcp.2018.10.045",
    27: "G.E. Karniadakis, I.G. Kevrekidis, L. Lu, P. Perdikaris, S. Wang, L. Yang, Physics-informed machine learning, Nature Reviews Physics 3 (2021) 422–440. https://doi.org/10.1038/s42254-021-00314-5",
    28: "L. von Rueden, S. Mayer, K. Beckh, B. Georgiev, S. Giesselbach, R. Heese, B. Kirsch, J. Pfrommer, A. Pick, R. Ramamurthy, M. Walczak, J. Garcke, C. Bauckhage, J. Schuecker, Informed machine learning – A taxonomy and survey of integrating prior knowledge into learning systems, IEEE Transactions on Knowledge and Data Engineering 35 (2023) 614–633. https://doi.org/10.1109/TKDE.2021.3079836",
    29: "J. Willard, X. Jia, S. Xu, M. Steinbach, V. Kumar, Integrating scientific knowledge with machine learning for engineering and environmental systems, ACM Computing Surveys 55 (2022) 1–37. https://doi.org/10.1145/3514228",
    30: "R.T.Q. Chen, Y. Rubanova, J. Bettencourt, D.K. Duvenaud, Neural ordinary differential equations, in: Advances in Neural Information Processing Systems (NeurIPS) 31, 2018.",
    31: "F. Tao, H. Zhang, A. Liu, A.Y.C. Nee, Digital twin in industry: State-of-the-art, IEEE Transactions on Industrial Informatics 15 (2019) 2405–2415. https://doi.org/10.1109/TII.2018.2873186",
    32: "A. Rasheed, O. San, T. Kvamsdal, Digital twin: Values, challenges and enablers from a modeling perspective, IEEE Access 8 (2020) 21980–22012. https://doi.org/10.1109/ACCESS.2020.2970143",
    33: "W. Kirchgässner, O. Wallscheid, J. Böcker, Data-driven permanent magnet temperature estimation in synchronous motors with supervised machine learning: A benchmark, IEEE Transactions on Energy Conversion 36 (2021) 2059–2067. https://doi.org/10.1109/TEC.2021.3052546",
    34: "O. Wallscheid, Thermal monitoring of electric motors: State-of-the-art review and future challenges, IEEE Open Journal of Industry Applications 2 (2021) 204–223. https://doi.org/10.1109/OJIA.2021.3091870",
    35: "A. Zeng, M. Chen, L. Zhang, Q. Xu, Are transformers effective for time series forecasting?, in: Proceedings of the AAAI Conference on Artificial Intelligence 37 (2023) 11121–11128. https://doi.org/10.1609/aaai.v37i9.26317",
    36: "Y. Nie, N.H. Nguyen, P. Sinthong, J. Kalagnanam, A time series is worth 64 words: Long-term forecasting with transformers, in: International Conference on Learning Representations (ICLR), 2023.",
    37: "Y. Liu, T. Hu, H. Zhang, H. Wu, S. Wang, L. Ma, M. Long, iTransformer: Inverted transformers are effective for time series forecasting, in: International Conference on Learning Representations (ICLR), 2024.",
    38: "K. Cho, B. van Merriënboer, C. Gulcehre, D. Bahdanau, F. Bougares, H. Schwenk, Y. Bengio, Learning phrase representations using RNN encoder–decoder for statistical machine translation, in: EMNLP, 2014, pp. 1724–1734.",
    39: "J.H. Friedman, Greedy function approximation: A gradient boosting machine, Annals of Statistics 29 (2001) 1189–1232. https://doi.org/10.1214/aos/1013203451",
    40: "G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye, T.-Y. Liu, LightGBM: A highly efficient gradient boosting decision tree, in: Advances in Neural Information Processing Systems (NeurIPS) 30, 2017.",
    41: "R. Tibshirani, Regression shrinkage and selection via the lasso, Journal of the Royal Statistical Society: Series B 58 (1996) 267–288. https://doi.org/10.1111/j.2517-6161.1996.tb02080.x",
    42: "F. Wilcoxon, Individual comparisons by ranking methods, Biometrics Bulletin 1 (1945) 80–83. https://doi.org/10.2307/3001968",
    43: "S. Holm, A simple sequentially rejective multiple test procedure, Scandinavian Journal of Statistics 6 (1979) 65–70.",
    44: "J. Demšar, Statistical comparisons of classifiers over multiple data sets, Journal of Machine Learning Research 7 (2006) 1–30.",
    45: "G.E.P. Box, G.M. Jenkins, G.C. Reinsel, G.M. Ljung, Time Series Analysis: Forecasting and Control, 5th ed., John Wiley & Sons, Hoboken, NJ, 2015.",
    46: "H. Zhou, S. Zhang, J. Peng, S. Zhang, J. Li, H. Xiong, W. Zhang, Informer: Beyond efficient transformer for long sequence time-series forecasting, in: AAAI Conference on Artificial Intelligence 35 (2021) 11106–11115.",
    47: "H. Wu, J. Xu, J. Wang, M. Long, Autoformer: Decomposition transformers with auto-correlation for long-term series forecasting, in: Advances in Neural Information Processing Systems (NeurIPS) 34, 2021.",
    48: "A. Hogan, E. Blomqvist, M. Cochez, C. d'Amato, G. de Melo, C. Gutierrez, S. Kirrane, J.E. Labra Gayo, R. Navigli, S. Neumaier, A.-C. Ngonga Ngomo, A. Polleres, S.M. Rashid, A. Rula, L. Schmelzeisen, J. Sequeda, S. Staab, A. Zimmermann, Knowledge graphs, ACM Computing Surveys 54 (2021) 1–37. https://doi.org/10.1145/3447772",
    49: "L. Ljung, System Identification: Theory for the User, 2nd ed., Prentice Hall, Upper Saddle River, NJ, 1999.",
    50: "T.L. Bergman, A.S. Lavine, F.P. Incropera, D.P. DeWitt, Fundamentals of Heat and Mass Transfer, 8th ed., John Wiley & Sons, Hoboken, NJ, 2017.",
}


# =============================================================================
# 2. Inline Math & Rich Typography Renderer for Word Runs
# =============================================================================
LATEX_SYMBOLS = {
    r"\Theta": ("Θ", False),
    r"\Phi": ("Φ", False),
    r"\Delta": ("Δ", False),
    r"\alpha": ("α", True),
    r"\beta": ("β", True),
    r"\lambda": ("λ", True),
    r"\omega": ("ω", True),
    r"\tau": ("τ", True),
    r"\rho": ("ρ", True),
    r"\pi": ("π", True),
    r"\psi": ("ψ", True),
    r"\ell": ("ℓ", True),
    r"\leq": ("≤", False),
    r"\geq": ("≥", False),
    r"\neq": ("≠", False),
    r"\in": ("∈", False),
    r"\to": ("→", False),
    r"\rightarrow": ("→", False),
    r"\times": ("×", False),
    r"\pm": ("±", False),
    r"\cdot": ("·", False),
    r"\sim": ("~", False),
    r"\approx": ("≈", False),
    r"\dots": ("…", False),
    r"\ldots": ("…", False),
}

HAT_MAP = {"z": "ẑ", "u": "û", "s": "ŝ", "w": "ŵ", "c": "ĉ"}
TILDE_MAP = {"u": "ũ", "x": "x\u0303"}
BAR_MAP = {"w": "w\u0304"}


def _emit_run(
    p,
    text: str,
    font_size: float,
    bold: bool = False,
    italic: bool = False,
    sub: bool = False,
    sup: bool = False,
    color: RGBColor | None = None,
) -> None:
    if not text:
        return
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(font_size)
    r.bold = bold
    r.italic = italic
    if sub:
        r.font.subscript = True
    if sup:
        r.font.superscript = True
    if color is not None:
        r.font.color.rgb = color


def _read_braced(expr: str, pos: int) -> tuple[str, int]:
    """Read `{...}` starting at pos, returning (inner, next_pos)."""
    assert expr[pos] == "{"
    depth = 0
    start = pos + 1
    i = pos
    while i < len(expr):
        if expr[i] == "{":
            depth += 1
        elif expr[i] == "}":
            depth -= 1
            if depth == 0:
                return expr[start:i], i + 1
        i += 1
    return expr[start:], len(expr)


def _render_math_expr(
    p,
    expr: str,
    font_size: float,
    base_bold: bool = False,
    sub: bool = False,
    sup: bool = False,
    force_upright: bool = False,
    force_bold: bool = False,
) -> None:
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch == " ":
            _emit_run(p, " ", font_size, bold=base_bold or force_bold, italic=False, sub=sub, sup=sup)
            i += 1
        elif ch == "_":
            if i + 1 < n and expr[i + 1] == "{":
                inner, i = _read_braced(expr, i + 1)
                _render_math_expr(p, inner, font_size, base_bold=base_bold, sub=True, sup=sup, force_upright=force_upright, force_bold=force_bold)
            elif i + 1 < n:
                _render_math_expr(p, expr[i + 1], font_size, base_bold=base_bold, sub=True, sup=sup, force_upright=force_upright, force_bold=force_bold)
                i += 2
            else:
                i += 1
        elif ch == "^":
            if i + 1 < n and expr[i + 1] == "{":
                inner, i = _read_braced(expr, i + 1)
                _render_math_expr(p, inner, font_size, base_bold=base_bold, sub=sub, sup=True, force_upright=force_upright, force_bold=force_bold)
            elif i + 1 < n:
                _render_math_expr(p, expr[i + 1], font_size, base_bold=base_bold, sub=sub, sup=True, force_upright=force_upright, force_bold=force_bold)
                i += 2
            else:
                i += 1
        elif ch == "\\":
            m = re.match(r"\\[A-Za-z]+", expr[i:])
            if not m:
                i += 1
                continue
            cmd = m.group(0)
            i += len(cmd)
            if cmd in (r"\text", r"\mathrm"):
                if i < n and expr[i] == "{":
                    inner, i = _read_braced(expr, i)
                    _emit_run(p, inner, font_size, bold=base_bold or force_bold, italic=False, sub=sub, sup=sup)
            elif cmd == r"\mathbf":
                if i < n and expr[i] == "{":
                    inner, i = _read_braced(expr, i)
                    _render_math_expr(p, inner, font_size, base_bold=base_bold, sub=sub, sup=sup, force_upright=True, force_bold=True)
            elif cmd == r"\hat":
                if i < n and expr[i] == "{":
                    inner, i = _read_braced(expr, i)
                    sym = HAT_MAP.get(inner, inner + "\u0302")
                    _emit_run(p, sym, font_size, bold=base_bold or force_bold, italic=not force_upright, sub=sub, sup=sup)
            elif cmd == r"\tilde":
                if i < n and expr[i] == "{":
                    inner, i = _read_braced(expr, i)
                    sym = TILDE_MAP.get(inner, inner + "\u0303")
                    _emit_run(p, sym, font_size, bold=base_bold or force_bold, italic=not force_upright, sub=sub, sup=sup)
            elif cmd == r"\bar":
                if i < n and expr[i] == "{":
                    inner, i = _read_braced(expr, i)
                    sym = BAR_MAP.get(inner, inner + "\u0304")
                    _emit_run(p, sym, font_size, bold=base_bold or force_bold, italic=not force_upright, sub=sub, sup=sup)
            elif cmd in LATEX_SYMBOLS:
                sym, is_it = LATEX_SYMBOLS[cmd]
                _emit_run(
                    p,
                    sym,
                    font_size,
                    bold=base_bold or force_bold,
                    italic=(is_it and not force_upright),
                    sub=sub,
                    sup=sup,
                )
            else:
                _emit_run(p, cmd[1:], font_size, bold=base_bold or force_bold, italic=False, sub=sub, sup=sup)
        elif ch == "-":
            _emit_run(p, "−", font_size, bold=base_bold or force_bold, italic=False, sub=sub, sup=sup)
            i += 1
        elif ch.isalpha():
            # Multi-letter standard functions stay upright (exp, tanh, sigmoid, std, min)
            m_fn = re.match(r"(exp|tanh|sigmoid|min|max|std|sin|cos|log)\b", expr[i:])
            if m_fn and not sub and not sup:
                fn = m_fn.group(1)
                _emit_run(p, fn, font_size, bold=base_bold or force_bold, italic=False, sub=sub, sup=sup)
                i += len(fn)
            else:
                _emit_run(p, ch, font_size, bold=base_bold or force_bold, italic=not force_upright, sub=sub, sup=sup)
                i += 1
        else:
            _emit_run(p, ch, font_size, bold=base_bold or force_bold, italic=False, sub=sub, sup=sup)
            i += 1


def add_rich_runs(p, text: str, font_size: float = 10.5, base_bold: bool = False, base_italic: bool = False) -> None:
    """Render prose containing inline `$...$` math and `**...**` bold segments cleanly."""
    parts = re.split(r"(\$[^$]+\$)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("$") and part.endswith("$"):
            _render_math_expr(p, part[1:-1], font_size=font_size, base_bold=base_bold)
        else:
            # Handle optional **bold** spans inside prose
            bparts = re.split(r"(\*\*[^*]+\*\*)", part)
            for bp in bparts:
                if not bp:
                    continue
                if bp.startswith("**") and bp.endswith("**"):
                    _emit_run(p, bp[2:-2], font_size, bold=True, italic=base_italic)
                else:
                    _emit_run(p, bp, font_size, bold=base_bold, italic=base_italic)


# =============================================================================
# 3. Native Word OMML Equation Builder (Centered Equation + Flush-Right Number)
# =============================================================================
def _xml_esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def mr(text: str, italic: bool = True, bold: bool = False) -> str:
    """OMML math run (`m:r`)."""
    sty = ""
    if not italic and not bold:
        sty = '<m:rPr><m:sty m:val="p"/></m:rPr>'
    elif bold and not italic:
        sty = '<m:rPr><m:sty m:val="b"/></m:rPr>'
    elif bold and italic:
        sty = '<m:rPr><m:sty m:val="bi"/></m:rPr>'
    return f'<m:r>{sty}<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/><w:sz w:val="21"/></w:rPr><m:t xml:space="preserve">{_xml_esc(text)}</m:t></m:r>'


def msub(base: str, sub: str) -> str:
    return f"<m:sSub><m:e>{base}</m:e><m:sub>{sub}</m:sub></m:sSub>"


def msup(base: str, sup: str) -> str:
    return f"<m:sSup><m:e>{base}</m:e><m:sup>{sup}</m:sup></m:sSup>"


def msubsup(base: str, sub: str, sup: str) -> str:
    return f"<m:sSubSup><m:e>{base}</m:e><m:sub>{sub}</m:sub><m:sup>{sup}</m:sup></m:sSubSup>"


def mfrac(num: str, den: str) -> str:
    return f"<m:f><m:num>{num}</m:num><m:den>{den}</m:den></m:f>"


def md(inner: str, beg: str = "(", end: str = ")") -> str:
    return f'<m:d><m:dPr><m:begChr m:val="{_xml_esc(beg)}"/><m:endChr m:val="{_xml_esc(end)}"/></m:dPr><m:e>{inner}</m:e></m:d>'


def macc(base: str, chr_val: str = "\u0302") -> str:
    return f'<m:acc><m:accPr><m:chr m:val="{chr_val}"/></m:accPr><m:e>{base}</m:e></m:acc>'


def mnary(sym: str, sub: str, sup: str, expr: str) -> str:
    hide_sup = "<m:supHide m:val=\"1\"/>" if not sup else ""
    return (
        f'<m:nary><m:naryPr><m:chr m:val="{sym}"/><m:limLoc m:val="subSup"/>{hide_sup}</m:naryPr>'
        f"<m:sub>{sub}</m:sub><m:sup>{sup}</m:sup><m:e>{expr}</m:e></m:nary>"
    )


def add_omml_equation(doc: Document, omml_body: str, eq_num: str) -> None:
    """Insert a native Word OMML display equation centered with right-aligned `(eq_num)`."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.tab_stops.add_tab_stop(Mm(TEXT_W_MM / 2.0), WD_TAB_ALIGNMENT.CENTER)
    p.paragraph_format.tab_stops.add_tab_stop(Mm(TEXT_W_MM), WD_TAB_ALIGNMENT.RIGHT)

    r_tab1 = p.add_run()
    r_tab1.add_tab()

    omath = parse_xml(f'<m:oMath xmlns:m="{M_NS}" xmlns:w="{W_NS}">{omml_body}</m:oMath>')
    p._p.append(omath)

    r_tab2 = p.add_run()
    r_tab2.add_tab()
    r_num = p.add_run(f"({eq_num})")
    r_num.font.name = "Times New Roman"
    r_num.font.size = Pt(10.5)


def build_eq1_omml() -> str:
    # dz_p(t)/dt = Q_p(t) - k_p(t)[z_p(t) - b_p(t)] + C_p(t)
    lhs = mfrac(
        mr("d", italic=False) + msub(mr("z"), mr("p")) + md(mr("t")),
        mr("d", italic=False) + mr("t"),
    )
    rhs = (
        msub(mr("Q"), mr("p")) + md(mr("t"))
        + mr(" − ", italic=False)
        + msub(mr("k"), mr("p")) + md(mr("t"))
        + md(msub(mr("z"), mr("p")) + md(mr("t")) + mr(" − ", italic=False) + msub(mr("b"), mr("p")) + md(mr("t")), "[", "]")
        + mr(" + ", italic=False)
        + msub(mr("C"), mr("p")) + md(mr("t"))
    )
    return lhs + mr(" = ", italic=False) + rhs


def build_eq2_omml() -> str:
    # C_p(k) = sum_{q!=p} a_{qp} sum_{d in D} pi_{qp,d} [Delta_d z_q(k) - Delta_d z_p(k)] / S_T
    #        + sum_{j=1}^{41} a_{jp} sum_{d in D} pi_{jp,d} Delta_d x_tilde_j(k)
    lhs = msub(mr("C"), mr("p")) + md(mr("k"))
    frac_diff = mfrac(
        msub(mr("Δ", italic=False), mr("d")) + msub(mr("z"), mr("q")) + md(mr("k"))
        + mr(" − ", italic=False)
        + msub(mr("Δ", italic=False), mr("d")) + msub(mr("z"), mr("p")) + md(mr("k")),
        msub(mr("S"), mr("T")),
    )
    inner1 = msub(mr("π"), mr("qp,d")) + frac_diff
    term1 = mnary(
        "∑",
        mr("q") + mr("≠", italic=False) + mr("p"),
        "",
        msub(mr("a"), mr("qp")) + mnary("∑", mr("d") + mr("∈", italic=False) + mr("D"), "", inner1),
    )
    x_tilde_j = msub(macc(mr("x"), "\u0303"), mr("j"))
    inner2 = msub(mr("π"), mr("jp,d")) + msub(mr("Δ", italic=False), mr("d")) + x_tilde_j + md(mr("k"))
    term2 = mnary(
        "∑",
        mr("j") + mr("=", italic=False) + mr("1", italic=False),
        mr("41", italic=False),
        msub(mr("a"), mr("jp")) + mnary("∑", mr("d") + mr("∈", italic=False) + mr("D"), "", inner2),
    )
    return lhs + mr(" = ", italic=False) + term1 + mr(" + ", italic=False) + term2


def build_eq3_omml() -> str:
    # z_p(t + Delta t) = exp(-k_p(t) Delta t) z_p(t) + [1 - exp(-k_p(t) Delta t)][b_p(t) + (Q_p(t) + C_p(t))/k_p(t)]
    exp_arg = md(mr("−", italic=False) + msub(mr("k"), mr("p")) + md(mr("t")) + mr("Δ", italic=False) + mr("t"))
    exp_term = mr("exp", italic=False) + exp_arg
    lhs = msub(mr("z"), mr("p")) + md(mr("t") + mr(" + ", italic=False) + mr("Δ", italic=False) + mr("t"))
    rhs1 = exp_term + mr(" ", italic=False) + msub(mr("z"), mr("p")) + md(mr("t"))
    eq_frac = mfrac(
        msub(mr("Q"), mr("p")) + md(mr("t")) + mr(" + ", italic=False) + msub(mr("C"), mr("p")) + md(mr("t")),
        msub(mr("k"), mr("p")) + md(mr("t")),
    )
    rhs2 = (
        md(mr("1", italic=False) + mr(" − ", italic=False) + exp_term, "[", "]")
        + md(msub(mr("b"), mr("p")) + md(mr("t")) + mr(" + ", italic=False) + eq_frac, "[", "]")
    )
    return lhs + mr(" = ", italic=False) + rhs1 + mr(" + ", italic=False) + rhs2


def build_eq4_omml() -> str:
    # L(Theta, psi) = L_pure(z_hat^pure, z) + alpha_c L_cond(z_hat^cond, z)
    #               + alpha_e L_exog(u_hat, s_hat, w_hat, c_hat) + (lambda/P) sum_{p=1}^P sum_{j=1}^{44} w_{jp} |a_{jp}|
    lhs = mr("L") + md(mr("Θ", italic=False) + mr(", ", italic=False) + mr("ψ"))
    z_hat_pure = msup(macc(mr("z", italic=False, bold=True), "\u0302"), mr("pure", italic=False))
    z_hat_cond = msup(macc(mr("z", italic=False, bold=True), "\u0302"), mr("cond", italic=False))
    z_vec = mr("z", italic=False, bold=True)
    t1 = msub(mr("L"), mr("pure", italic=False)) + md(z_hat_pure + mr(", ", italic=False) + z_vec)
    t2 = msub(mr("α"), mr("c")) + msub(mr("L"), mr("cond", italic=False)) + md(z_hat_cond + mr(", ", italic=False) + z_vec)
    exog_args = (
        macc(mr("u", italic=False, bold=True), "\u0302") + mr(", ", italic=False)
        + macc(mr("s", italic=False, bold=True), "\u0302") + mr(", ", italic=False)
        + macc(mr("w", italic=False, bold=True), "\u0302") + mr(", ", italic=False)
        + macc(mr("c", italic=False, bold=True), "\u0302")
    )
    t3 = msub(mr("α"), mr("e")) + msub(mr("L"), mr("exog", italic=False)) + md(exog_args)
    reg = mfrac(mr("λ"), mr("P")) + mnary(
        "∑",
        mr("p") + mr("=", italic=False) + mr("1", italic=False),
        mr("P"),
        mnary(
            "∑",
            mr("j") + mr("=", italic=False) + mr("1", italic=False),
            mr("44", italic=False),
            msub(mr("w"), mr("jp")) + md(msub(mr("a"), mr("jp")), "|", "|"),
        ),
    )
    return lhs + mr(" = ", italic=False) + t1 + mr(" + ", italic=False) + t2 + mr(" + ", italic=False) + t3 + mr(" + ", italic=False) + reg


# =============================================================================
# 4. Elsevier Three-Line Table & Document Styling Helpers
# =============================================================================
def _set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def _set_cell_margins(cell, top: int = 45, bottom: int = 45, left: int = 70, right: int = 70) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f"</w:tcMar>"
    )
    tcPr.append(tcMar)


def _set_cell_bottom_border(cell, sz: int = 6, color: str = "000000") -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f"</w:tcBorders>"
    )
    tcPr.append(tcBorders)


def _set_table_borders_elsevier_three_line(table) -> None:
    """Standard Elsevier three-line table: 1.5 pt top (sz=12), 1.5 pt bottom (sz=12), no vertical rules."""
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:left w:val="none"/>'
        '<w:right w:val="none"/>'
        '<w:insideH w:val="none"/>'
        '<w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def _set_row_header(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))


def _set_row_cant_split(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))


def _set_table_col_widths(table, col_widths_mm: list[float]) -> None:
    tblPr = table._tbl.tblPr
    tblLayout = parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>')
    tblPr.append(tblLayout)
    total_dxa = int(round(sum(col_widths_mm) * 56.6929))
    tblW = parse_xml(f'<w:tblW {nsdecls("w")} w:w="{total_dxa}" w:type="dxa"/>')
    tblPr.append(tblW)
    for row in table.rows:
        for idx, w_mm in enumerate(col_widths_mm):
            cell = row.cells[idx]
            cell.width = Mm(w_mm)
            tcPr = cell._tc.get_or_add_tcPr()
            tcW = parse_xml(f'<w:tcW {nsdecls("w")} w:w="{int(round(w_mm * 56.6929))}" w:type="dxa"/>')
            tcPr.append(tcW)


def add_heading_1(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(13)
    r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)


def add_heading_2(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(9)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(11.5)
    r.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)


def add_body(doc: Document, text: str, bold_prefix: str | None = None, space_after: float = 5.0) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(space_after)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if bold_prefix:
        _emit_run(p, bold_prefix, 10.5, bold=True)
    add_rich_runs(p, text, font_size=10.5)


def add_figure(doc: Document, img_path: Path, caption: str, width_mm: float = FIG_W_MM) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Mm(width_mm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_cap.paragraph_format.line_spacing = 1.10
    p_cap.paragraph_format.space_after = Pt(8)
    m = re.match(r"^(Fig\.\s+\d+\.)(.*)$", caption, flags=re.DOTALL)
    if m:
        _emit_run(p_cap, m.group(1), 9.5, bold=True)
        add_rich_runs(p_cap, m.group(2), font_size=9.5)
    else:
        add_rich_runs(p_cap, caption, font_size=9.5)


def add_table(
    doc: Document,
    title: str,
    headers: list[str],
    rows: list[list[str]],
    col_widths_mm: list[float],
    numeric_cols: set[int] | None = None,
    center_cols: set[int] | None = None,
    highlight_rows: set[int] | None = None,
    group_break_after_rows: set[int] | None = None,
    font_size: float = 8.4,
) -> None:
    p_t = doc.add_paragraph()
    p_t.paragraph_format.space_before = Pt(7)
    p_t.paragraph_format.space_after = Pt(2.5)
    p_t.paragraph_format.keep_with_next = True
    p_t.alignment = WD_ALIGN_PARAGRAPH.LEFT
    m_t = re.match(r"^(Table\s+\d+\.)(.*)$", title, flags=re.DOTALL)
    if m_t:
        _emit_run(p_t, m_t.group(1), 9.5, bold=True)
        add_rich_runs(p_t, m_t.group(2), font_size=9.5, base_bold=False)
    else:
        add_rich_runs(p_t, title, font_size=9.5, base_bold=True)

    numeric_cols = numeric_cols or set()
    center_cols = center_cols or set()
    group_break_after_rows = group_break_after_rows or set()

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders_elsevier_three_line(tbl)

    # Header row: bold, 0.75 pt bottom border (sz=6), repeats across page breaks
    _set_row_header(tbl.rows[0])
    hdr_cells = tbl.rows[0].cells
    for j, htxt in enumerate(headers):
        _set_cell_margins(hdr_cells[j], top=55, bottom=55, left=55, right=55)
        _set_cell_bottom_border(hdr_cells[j], sz=6, color="000000")
        hdr_cells[j].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = hdr_cells[j].paragraphs[0]
        if j in numeric_cols or j in center_cols:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        else:
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        add_rich_runs(p, htxt, font_size=font_size, base_bold=True)

    # Body rows
    for i, row in enumerate(rows):
        _set_row_cant_split(tbl.rows[i + 1])
        cells = tbl.rows[i + 1].cells
        is_hi = highlight_rows is not None and i in highlight_rows
        is_grp_end = i in group_break_after_rows
        for j, val in enumerate(row):
            _set_cell_margins(cells[j], top=38, bottom=38, left=55, right=55)
            cells[j].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if is_hi:
                _set_cell_shading(cells[j], "F0FDFA")
            if is_grp_end:
                _set_cell_bottom_border(cells[j], sz=4, color="CBD5E1")
            p = cells[j].paragraphs[0]
            p.paragraph_format.space_before = Pt(0.5)
            p.paragraph_format.space_after = Pt(0.5)
            sval = str(val)
            if j in numeric_cols:
                # Decimal-aligned numeric column via DECIMAL tab stop
                usable_col_mm = max(col_widths_mm[j] - 2.0, 4.0)
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.tab_stops.add_tab_stop(Mm(usable_col_mm * 0.50), WD_TAB_ALIGNMENT.DECIMAL)
                r_tab = p.add_run()
                r_tab.add_tab()
                add_rich_runs(p, sval, font_size=font_size, base_bold=is_hi)
            elif j in center_cols:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                add_rich_runs(p, sval, font_size=font_size, base_bold=is_hi)
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                add_rich_runs(p, sval, font_size=font_size, base_bold=is_hi)

    _set_table_col_widths(tbl, col_widths_mm)

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_after = Pt(4)


# =============================================================================
# 5. Verified Experimental Artifact Loader
# =============================================================================
def _load_all_v3_metrics() -> dict[str, Any]:
    b_old = pd.read_csv(RESULTS_DIR / "baselines_summary.csv")
    b_new_p = pd.read_csv(V3_DIR / "aei_baselines_pure_summary.csv")
    b_new_c = pd.read_csv(V3_DIR / "aei_baselines_cond_summary.csv")
    v3_p = pd.read_csv(V3_DIR / "krtd_v3_pure_summary.csv")
    v3_c = pd.read_csv(V3_DIR / "krtd_v3_cond_ctrl_summary.csv")
    v3_f = pd.read_csv(V3_DIR / "krtd_v3_cond_full_summary.csv")
    wilc = pd.read_csv(V3_DIR / "krtd_v3_wilcoxon_holm.csv")
    alarm = pd.read_csv(V3_DIR / "overheating_alarm_eval.csv")

    with open(V3_DIR / "krtd_v3_meta.json", "r", encoding="utf-8") as f:
        v3_meta = json.load(f)
    with open(V3_DIR / "aei_baselines_meta.json", "r", encoding="utf-8") as f:
        b_meta = json.load(f)
    with open(V3_DIR / "tbm10_thermal_kg_stats.json", "r", encoding="utf-8") as f:
        kg_stats = json.load(f)
    with open(V3_DIR / "counterfactual_summary.json", "r", encoding="utf-8") as f:
        cf_sum = json.load(f)

    pure_all = pd.concat([b_old, b_new_p, v3_p], ignore_index=True)
    cond_all = pd.concat([b_new_c, v3_c], ignore_index=True)

    return {
        "pure_all": pure_all,
        "cond_all": cond_all,
        "v3_p": v3_p,
        "v3_c": v3_c,
        "v3_f": v3_f,
        "wilc": wilc,
        "alarm": alarm,
        "v3_meta": v3_meta,
        "b_meta": b_meta,
        "kg_stats": kg_stats,
        "cf_sum": cf_sum,
    }


def _macro(df: pd.DataFrame, model: str, h: int, col: str = "overall_rmse") -> float:
    return float(df[(df["model"] == model) & (df["horizon"] == h)][col].mean())


def _comp_val(df: pd.DataFrame, model: str, ck: str, h: int, col: str = "overall_rmse") -> float:
    return float(df[(df["model"] == model) & (df["component"] == ck) & (df["horizon"] == h)][col].iloc[0])


def _fmt_sci_math(p_val: float) -> str:
    """Format a small p-value like 6.48e-13 into inline math `6.48 \\times 10^{-13}`."""
    s = f"{p_val:.2e}"
    mant, exp = s.split("e")
    return f"{mant} \\times 10^{{{int(exp)}}}"


# =============================================================================
# 6. Two-Pass Document Plan + Strict First-Appearance Citation Renumbering
# =============================================================================
REF_TOKEN_RE = re.compile(r"\[REF:([0-9,\s]+)\]")


def _collect_and_renumber(blocks: list[dict[str, Any]]) -> tuple[dict[int, int], list[str]]:
    """Scan all blocks in exact document reading order, assign sequential IDs 1..N,
    rewrite all `[REF:...]` tokens in-place, and return (old_to_new, ordered_refs).
    """
    old_to_new: dict[int, int] = {}

    def _register_text(txt: str) -> None:
        for m in REF_TOKEN_RE.finditer(txt):
            for tok in m.group(1).split(","):
                oid = int(tok.strip())
                if oid not in old_to_new:
                    old_to_new[oid] = len(old_to_new) + 1

    def _replace_text(txt: str) -> str:
        def _sub(m: re.Match) -> str:
            new_ids = sorted({old_to_new[int(t.strip())] for t in m.group(1).split(",")})
            return "[" + ", ".join(str(x) for x in new_ids) + "]"
        return REF_TOKEN_RE.sub(_sub, txt)

    # Pass 1: register in exact reading order
    for blk in blocks:
        kind = blk["kind"]
        if kind in ("body", "bullet", "h1", "h2"):
            _register_text(blk["text"])
        elif kind == "figure":
            _register_text(blk["caption"])
        elif kind == "table":
            _register_text(blk["title"])
            for h in blk["headers"]:
                _register_text(h)
            for row in blk["rows"]:
                for cell in row:
                    _register_text(str(cell))

    # Strict completeness check
    expected_ids = set(ORIG_REFERENCES.keys())
    cited_ids = set(old_to_new.keys())
    uncited = sorted(expected_ids - cited_ids)
    unknown = sorted(cited_ids - expected_ids)
    assert not uncited, f"Uncited references found: {uncited}"
    assert not unknown, f"Unknown reference IDs found: {unknown}"

    # Pass 2: rewrite tokens
    for blk in blocks:
        kind = blk["kind"]
        if kind in ("body", "bullet", "h1", "h2"):
            blk["text"] = _replace_text(blk["text"])
        elif kind == "figure":
            blk["caption"] = _replace_text(blk["caption"])
        elif kind == "table":
            blk["title"] = _replace_text(blk["title"])
            blk["headers"] = [_replace_text(h) for h in blk["headers"]]
            blk["rows"] = [[_replace_text(str(c)) for c in row] for row in blk["rows"]]

    # Build ordered bibliography [1]..[N]
    new_to_old = {v: k for k, v in old_to_new.items()}
    ordered_refs = [f"[{nid}] {ORIG_REFERENCES[new_to_old[nid]]}" for nid in range(1, len(ORIG_REFERENCES) + 1)]
    return old_to_new, ordered_refs


# =============================================================================
# 7. Main Manuscript Assembly
# =============================================================================
def main() -> None:
    D = _load_all_v3_metrics()
    pure_all = D["pure_all"]
    cond_all = D["cond_all"]
    v3_p, v3_c, v3_f = D["v3_p"], D["v3_c"], D["v3_f"]
    wilc, alarm = D["wilc"], D["alarm"]
    v3_meta, b_meta = D["v3_meta"], D["b_meta"]
    kg_stats, cf_sum = D["kg_stats"], D["cf_sum"]

    m4_meta = v3_meta["models"]["M4_v3_KRTD_Net"]
    phys_params = m4_meta["physics_params"]
    exog_params = m4_meta["exog_forecaster_params"]
    tot_params = m4_meta["n_params"]
    m4_phys = m4_meta["per_seed"][0]["physics"]["components"]

    # Verified summary numbers
    p5, p15, p30 = [_macro(v3_p, "M4_v3_KRTD_Net", h) for h in HORIZONS]
    c5, c15, c30 = [_macro(v3_c, "M4_v3_KRTD_Net", h) for h in HORIZONS]
    f30 = _macro(v3_f, "M4_v3_KRTD_Net", 30)
    pm5, pm15, pm30 = [_macro(v3_p, "M4_v3_KRTD_Net", h, "overall_mae") for h in HORIZONS]
    hgb_m5, hgb_m15, hgb_m30 = [_macro(pure_all, "B1_HGB", h, "overall_mae") for h in HORIZONS]
    g5, g15, g30 = [_macro(pure_all, "B2_GRU", h) for h in HORIZONS]
    rg15, rg30 = _macro(pure_all, "B3_RevIN_GRU", 15), _macro(pure_all, "B3_RevIN_GRU", 30)
    tnn5, tnn15, tnn30 = [_macro(pure_all, "B5_TNN", h) for h in HORIZONS]
    tnn_c5, tnn_c15, tnn_c30 = [_macro(cond_all, "C0_TNN_Cond", h) for h in HORIZONS]
    m5_c30 = _macro(cond_all, "M5_v3_DisjointKG", 30)
    tmae_m4_c30 = _macro(cond_all, "M4_v3_KRTD_Net", 30, "trans_mae")
    tmae_tnn_c30 = _macro(cond_all, "C0_TNN_Cond", 30, "trans_mae")
    m3_chgb_30 = _comp_val(cond_all, "C1_Cond_HGB", "m3_reducer", 30)
    m3_tnnc_30 = _comp_val(cond_all, "C0_TNN_Cond", "m3_reducer", 30)
    m3_m4c_30 = _comp_val(v3_c, "M4_v3_KRTD_Net", "m3_reducer", 30)
    m3_gain_chgb_30 = (m3_chgb_30 - m3_m4c_30) / m3_chgb_30 * 100.0
    m3_gain_tnnc_30 = (m3_tnnc_30 - m3_m4c_30) / m3_tnnc_30 * 100.0
    diff_tnnc_30 = abs(c30 - tnn_c30)
    gain_c15 = (p15 - c15) / p15 * 100.0
    gain_c30 = (p30 - c30) / p30 * 100.0
    gain_f30 = (p30 - f30) / p30 * 100.0
    cpu_ms = cf_sum["latency"]["cpu_ms_per_single_sample"]
    d30 = cf_sum["mean_delta_T_30min_C"]

    # Verified Wilcoxon stats: KRTD-Net vs. M3 (Matched-Uniform) on M3 Reducer
    w_m3_rows = {
        int(r["horizon"]): r
        for _, r in wilc[(wilc["reference"] == "M3_v3_MatchedUniform") & (wilc["component"] == "m3_reducer")].iterrows()
    }
    w_m5_rows = {
        int(r["horizon"]): r
        for _, r in wilc[(wilc["reference"] == "M5_v3_DisjointKG") & (wilc["component"] == "m3_reducer")].iterrows()
    }

    # Verified multi-threshold early-warning metrics
    def _al(model: str, comp: str, thr: float, h: int) -> pd.Series:
        return alarm[
            (alarm["model"] == model)
            & (alarm["component"] == comp)
            & (alarm["threshold_c"] == thr)
            & (alarm["horizon"] == h)
        ].iloc[0]

    al_m1_65_p15 = _al("M4_v3_KRTD_Net", "m1_motor", 65.0, 15)
    al_m1_65_c15 = _al("M4_v3_KRTD_Net_Cond", "m1_motor", 65.0, 15)
    al_m1_65_p30 = _al("M4_v3_KRTD_Net", "m1_motor", 65.0, 30)
    al_m1_65_c30 = _al("M4_v3_KRTD_Net_Cond", "m1_motor", 65.0, 30)
    al_m3_38_p15 = _al("M4_v3_KRTD_Net", "m3_reducer", 38.0, 15)
    al_m3_38_c15 = _al("M4_v3_KRTD_Net_Cond", "m3_reducer", 38.0, 15)
    al_m3_38_c30 = _al("M4_v3_KRTD_Net_Cond", "m3_reducer", 38.0, 30)
    al_hy_45_p15 = _al("M4_v3_KRTD_Net", "hydraulic_oil_tank", 45.0, 15)
    al_hy_45_c15 = _al("M4_v3_KRTD_Net_Cond", "hydraulic_oil_tank", 45.0, 15)
    al_hy_45_p30 = _al("M4_v3_KRTD_Net", "hydraulic_oil_tank", 45.0, 30)
    al_hy_45_c30 = _al("M4_v3_KRTD_Net_Cond", "hydraulic_oil_tank", 45.0, 30)
    al_gr_40_p15 = _al("M4_v3_KRTD_Net", "gear_oil_tank", 40.0, 15)
    al_gr_40_c15 = _al("M4_v3_KRTD_Net_Cond", "gear_oil_tank", 40.0, 15)

    # -------------------------------------------------------------------------
    # Build Structured Document Plan (for Two-Pass Citation Renumbering)
    # -------------------------------------------------------------------------
    blocks: list[dict[str, Any]] = []

    def B_h1(text: str) -> None:
        blocks.append({"kind": "h1", "text": text})

    def B_h2(text: str) -> None:
        blocks.append({"kind": "h2", "text": text})

    def B_body(text: str, bold_prefix: str | None = None, space_after: float = 5.0) -> None:
        blocks.append({"kind": "body", "text": text, "bold_prefix": bold_prefix, "space_after": space_after})

    def B_bullet(text: str) -> None:
        blocks.append({"kind": "bullet", "text": text})

    def B_eq(omml_body: str, eq_num: str) -> None:
        blocks.append({"kind": "eq", "omml": omml_body, "num": eq_num})

    def B_fig(img_path: Path, caption: str) -> None:
        blocks.append({"kind": "figure", "path": img_path, "caption": caption})

    def B_tbl(
        title: str,
        headers: list[str],
        rows: list[list[str]],
        col_widths_mm: list[float],
        numeric_cols: set[int] | None = None,
        center_cols: set[int] | None = None,
        highlight_rows: set[int] | None = None,
        group_break_after_rows: set[int] | None = None,
        font_size: float = 8.4,
    ) -> None:
        blocks.append(
            {
                "kind": "table",
                "title": title,
                "headers": headers,
                "rows": rows,
                "col_widths_mm": col_widths_mm,
                "numeric_cols": numeric_cols,
                "center_cols": center_cols,
                "highlight_rows": highlight_rows,
                "group_break_after_rows": group_break_after_rows,
                "font_size": font_size,
            }
        )

    # Highlights
    B_h1("Highlights")
    B_bullet(
        f"A formal TBM thermal-process knowledge graph ({kg_stats['n_entities']} entities, "
        f"{kg_stats['n_relations']} typed relations) separates deterministic input bindings from sparse candidate priors."
    )
    B_bullet(
        "Sign-consistent causal-increment coupling and decoupled expectation-dynamics eliminate cross-year drift "
        "and sign-inversion artifacts in dual-mode rollouts."
    )
    B_bullet(
        f"On 120 blind 2024 TBM segments (995,386 SCADA rows), KRTD-Net outperforms GRU, RevIN-GRU (15–30 min), "
        f"and TNN across horizons using {phys_params:,} physics parameters."
    )
    B_bullet(
        f"Controllable conditional rollouts cut macro RMSE by {gain_c15:.1f}% (15 min) and {gain_c30:.1f}% (30 min) "
        f"without retraining, outperforming Cond-HGB by {m3_gain_chgb_30:.1f}% on the lagged M3 reducer."
    )
    B_bullet(
        f"Early-warning evaluation and counterfactual thermal-control simulations quantify peak-temperature reductions "
        f"({-d30['A_derate_20pct']['m1_motor']:.1f}–{-d30['B_shutdown_at_10m']['m1_motor']:.1f} °C) at {cpu_ms:.2f} ms CPU inference latency."
    )

    # Abstract (P0 FIXED: accurate 5/15/30-min conditional ranking!)
    B_h1("Abstract")
    B_body(
        f"Thermal state evolution in tunnel boring machines (TBMs) couples heterogeneous heat generation, "
        f"delayed conduction and oil transport, shared cooling circuits, and nonstationary underground boundary "
        f"conditions across multiple engineering subsystems. This study presents KRTD-Net, a Knowledge-guided "
        f"Regime-aware Thermal Dynamics Network that compiles structured engineering knowledge into a lightweight, "
        f"dual-mode state-space dynamics model. First, a formal four-tier thermal-process knowledge graph "
        f"({kg_stats['n_entities']} entities and {kg_stats['n_relations']} typed relations) partitions established "
        f"equipment–process pathways from candidate cross-system associations. Deterministic relations define "
        f"role-specific inputs to a continuous-time lumped-parameter formulation discretized via exact zero-order "
        f"hold (ZOH) exponential integration, while candidate relations parameterize a sparse, budget-matched "
        f"knowledge prior over sign-consistent causal increments. Second, a decoupled expectation-dynamics "
        f"architecture separates a shared {phys_params:,}-parameter physics operator from a causal exogenous "
        f"forecaster ({exog_params:,} parameters, active only in pure forecasting), calibrated jointly via "
        f"dual-mode consistency training so the same physical weights support both real-time forecasting and "
        f"controllable 'what-if' scenario simulation without retraining. Field validation on 995,386 audited SCADA "
        f"records from an open-type hard-rock TBM (TBM10) enforces a strict 2023–2024 chronological blind test "
        f"(120 segments under 3.7–9.9 °C cross-year baseline drift) across three random seeds. In pure forecasting, "
        f"KRTD-Net achieves macro-average RMSE of {p5:.4f}, {p15:.4f}, and {p30:.4f} °C at 5, 15, and 30 min, "
        f"outperforming Persistence, vanilla GRU, and Thermal Neural Network (TNN) across all horizons, and surpassing "
        f"RevIN-GRU at 15 and 30 min, while reproducing physically positive neighbor couplings and the empirical "
        f"thermal inertia hierarchy. Under exact $L_1$-budget-matched ablations, the formal knowledge prior "
        f"significantly improves lagged main-drive dynamics over both uniform regularization and 0%-overlap disjoint "
        f"priors (Holm–Bonferroni corrected paired Wilcoxon tests). In controllable conditional simulation, KRTD-Net "
        f"reduces macro RMSE by {gain_c15:.1f}% (15 min) and {gain_c30:.1f}% (30 min) to {c15:.4f} and {c30:.4f} °C—"
        f"ranking first among all dual-mode physics variants at 5 and 15 min, matching TNN-Cond within {diff_tnnc_30:.3f} °C "
        f"in 30-min macro RMSE while retaining lower start–stop transition MAE ({tmae_m4_c30:.4f} vs. {tmae_tnn_c30:.4f} °C), "
        f"and substantially outperforming both TNN-Cond (−{m3_gain_tnnc_30:.1f}%) and Cond-HGB (−{m3_gain_chgb_30:.1f}%) "
        f"on the strongly lagged M3 reducer—while enabling high-temperature early warning and counterfactual "
        f"thermal-control analysis at {cpu_ms:.2f} ms per CPU inference."
    )
    B_body(
        "Tunnel boring machine; Thermal dynamics modeling; Engineering knowledge graph; Regime-aware forecasting; "
        "Physics-guided machine learning; Digital twin; Cross-year generalization",
        bold_prefix="Keywords: ",
        space_after=8,
    )

    # 1. Introduction
    B_h1("1. Introduction")
    B_body(
        "Tunnel boring machines (TBMs) serve as mobile, multi-system engineering platforms in deep and long-distance "
        "tunnel construction. Recent advances in intelligent tunneling integrate equipment health management, "
        "geological perception, and automated operation within unified digital-twin frameworks [REF:1,2,31,32]. "
        "During sustained hard-rock excavation, the thermal states of main drive motors, planetary reducers, gear "
        "lubrication oil tanks, and hydraulic oil tanks directly govern lubrication film stability, transmission "
        "dynamics [REF:3], and construction continuity. Excessive temperature rise accelerates lubricant oxidation, "
        "increases seal degradation risk, and triggers unscheduled excavation interruptions. Proactive multi-step "
        "prediction and scenario-based thermal simulation therefore provide essential operational support beyond "
        "reactive single-point threshold alarms."
    )
    B_body(
        "Unlike near-instantaneous mechanical excavation responses such as cutterhead torque or total thrust [REF:7,8], "
        "TBM thermal evolution is a coupled dynamical process governed by heterogeneous heat generation, multi-scale "
        "thermal accumulation and transport lag, regime-dependent cooling dissipation, and nonstationary underground "
        "thermal boundaries. Specifically, four engineering characteristics distinguish multi-system TBM thermal "
        "modeling from generic multivariate time-series regression: (1) heterogeneous monitoring channels play "
        "asymmetric physical roles—load proxies inject heat, cooling channels anchor dissipation, and neighboring "
        "assemblies introduce selective residual couplings; (2) components span nearly an order of magnitude in "
        "thermal inertia and response delay, while frequent excavation–shutdown–regrip transitions alter the balance "
        "between heating and cooling; (3) prolonged tunnel advancement across seasons and varying burial depths "
        "induces substantial cross-period thermal baseline drift (3.7–9.9 °C between 2023 and 2024 in the present "
        "case study); and (4) field digital twins require not only causal real-time forecasting from historical SCADA "
        "windows, but also physics-consistent counterfactual ('what-if') simulation under planned excavation or "
        "cooling interventions [REF:4,5,28,29]."
    )
    B_fig(
        FIG1_4_DIR / "Fig01_TBM_thermal_processes.png",
        "Fig. 1. Conceptual overview of multi-system TBM thermal processes and modeling challenges. Top: open-type "
        "hard-rock TBM layout highlighting the main-drive assembly (T1 main drive motor, T2 planetary reducer), "
        "hydraulic actuators, and back-up gantry zone (T3 gear oil tank, T4 hydraulic oil tank, and heat exchanger HX) "
        "under nonstationary tunnel advancement. Bottom left: schematic functional thermal topology linking excitation, "
        "lubrication/hydraulic return pathways, and shared inner-/outer-loop cooling circuits (schematic functional "
        "topology, not verified installation piping). Bottom right: qualitative schematic (non-numerical) illustrating "
        "the three core modeling challenges—heterogeneous response lag, operating-regime dependence, and nonstationary "
        "cross-period boundary drift.",
    )
    B_body(
        "As illustrated in Fig. 1, addressing these challenges demands a principled bridge between structured "
        "engineering knowledge representation and continuous-time thermal state-space learning. Purely black-box "
        "sequence models treat high-dimensional SCADA channels symmetrically and degrade under cross-year baseline "
        "drift [REF:12], whereas tabular tree ensembles excel at local regression [REF:39,40] yet expose no explicit "
        "state-evolution operator for counterfactual thermal control. Existing physics-informed thermal neural "
        "networks [REF:4,5,33,34] embed lumped-parameter heat-transfer equations into recurrent updates, but typically "
        "assume instantaneous excitation, omit formal multi-system knowledge priors, and conflate unpredictable "
        "future operating transitions with underlying thermal physics during pure forecasting."
    )
    B_body(
        "To resolve these limitations, this paper introduces KRTD-Net (Knowledge-guided Regime-aware Thermal "
        "Dynamics Network). Its main contributions are fourfold: (1) a formal four-tier TBM thermal-process "
        "knowledge graph (exported in machine-readable JSON-LD) that separates deterministic physical pathways "
        "(equipment membership, heat excitation, cooling regulation, and regime governance) from tight candidate "
        "cross-system associations, compiled into role-specific operator inputs and an exact $L_1$-budget-matched soft "
        "sparsity prior; (2) a sign-consistent, zero-drift causal-increment coupling formulation integrated into "
        "a continuous-time ZOH lumped-parameter thermal operator, ensuring translation invariance across seasonal "
        "drift and physically consistent coupling signs across both historical and future rollouts; (3) a decoupled "
        "expectation-dynamics architecture calibrated via dual-mode consistency training, which pairs a shared "
        f"{phys_params:,}-parameter physical dynamics operator with a lightweight causal exogenous forecaster so a "
        "single trained checkpoint performs both real-time forecasting and controllable what-if simulation without "
        "retraining; and (4) comprehensive field validation on nearly one million audited TBM10 SCADA records "
        "against nine pure and conditional baseline configurations across eight model families (including "
        "RevIN-GRU [REF:12], DLinear [REF:35], TNN [REF:4], and same-information Cond-HGB/Cond-GRU), complemented by "
        "Holm–Bonferroni paired significance testing, high-temperature early-warning evaluation, and counterfactual "
        "thermal-control simulations."
    )

    # 2. Related works
    B_h1("2. Related works")
    B_h2("2.1. TBM operational monitoring and tunnel digital twins")
    B_body(
        "Intelligent tunnel construction increasingly leverages continuous SCADA monitoring and digital twins to "
        "link field sensing with predictive analytics and operational control [REF:1,2,31,32]. In tunnel geological "
        "hazard analysis, geometric–physical digital twins couple site-calibrated simulation with machine learning "
        "for high-temperature water-inrush forecasting [REF:13,14]. For machine operational states, recent studies "
        "combine spatiotemporal feature fusion [REF:7], rock-fragmentation knowledge hybrids [REF:8], and causal-temporal "
        "graph convolutions [REF:15] to predict cutterhead torque, total thrust, and advance rate. However, multi-system "
        "equipment thermal state evolution remains underexplored compared with mechanical load parameters. Thermal "
        "states integrate past excitation over tens of minutes, couple through shared cooling loops, and exhibit "
        "pronounced seasonal drift, necessitating explicit dynamical state-space representations rather than static "
        "feature regression."
    )
    B_h2("2.2. Physics-informed and neural state-space thermal modeling")
    B_body(
        "Physics-informed machine learning embeds governing physical structure into trainable models to improve "
        "extrapolation, sample efficiency, and interpretability [REF:26,27,28,29,30]. In industrial thermal "
        "monitoring, Kirchgässner et al. [REF:4,33] proposed Thermal Neural Networks (TNNs) that parameterize lumped "
        "thermal conductances and power losses inside a state-space recurrence for electric motor temperature "
        "estimation [REF:34]. Yang et al. [REF:5] formulated varying state-space thermal networks for transient spindle "
        "prediction, while subsequent precision-manufacturing studies fused mechanistic temperature priors [REF:6], "
        "spatiotemporal interaction learning [REF:16], cross-domain graph transfer [REF:17], and mechanism-enabled digital "
        "twins [REF:18] for thermal error compensation. Extending these paradigms to field TBMs requires handling "
        "multi-scale transport lags (up to 20–25 min in main-drive reducers), frequent start–stop regime switches, "
        "and cross-year cooling-boundary drift. Unlike classical linear time-series forecasting models [REF:45], modern "
        "sequence architectures targeting distribution shift—such as instance normalization (RevIN [REF:12]) and "
        "decomposition-linear models (DLinear [REF:35], alongside long-horizon transformers [REF:36,37,46,47])—mitigate "
        "level drift, yet still lack an explicit physical state-space interface for controllable scenario simulation."
    )
    B_h2("2.3. Engineering knowledge graphs and knowledge-guided learning")
    B_body(
        "Knowledge graphs (KGs) provide formal, structured representations of engineering entities, taxonomies, and "
        "functional relationships [REF:19,48]. Recent engineering informatics research has constructed domain KGs for "
        "rock tunnel support design [REF:9], blast-furnace ironmaking [REF:10], multimodal industrial O&M [REF:20], "
        "TBM fault diagnosis [REF:21], collaborative complex-product maintenance [REF:22], and temporal process "
        "monitoring [REF:23]. Moving beyond descriptive storage, semantic and mechanistic graphs have been compiled "
        "directly into spatiotemporal predictors for tunnel fracture traces [REF:11], aero-engine remaining useful "
        "life [REF:24], and deep-excavation multi-risk evolution [REF:25]. In multi-system TBM thermal modeling, "
        "structural equipment–sensor bindings carry deterministic physical certainty, whereas cross-system thermal "
        "influences depend on field boundary conditions and must be verified from data. Distinguishing deterministic "
        "structural compilation from soft sparsity priors over candidate relations therefore aligns knowledge "
        "representation with system identifiability [REF:49]."
    )
    # P1.5: Concise 3-4 sentence literature gap synthesis paragraph
    B_body(
        "In summary, three interrelated research gaps remain across existing TBM monitoring, thermal state-space "
        "modeling, and engineering knowledge-graph studies. First, no formal TBM thermal-process knowledge graph "
        "explicitly separates deterministic equipment–process pathways from sparse candidate cross-system associations "
        "for direct mathematical compilation. Second, existing lumped-parameter thermal networks lack sign-consistent, "
        "drift-invariant coupling operators capable of simultaneously capturing multi-scale heating lags and multi-degree "
        "cross-year cooling-boundary shifts. Third, current data-driven and physics-informed models rarely unify "
        "strictly causal real-time forecasting and controllable counterfactual scenario simulation within a single "
        "zero-retraining parameter set. Section 3 addresses these three gaps through the proposed three-stage KRTD-Net "
        "framework."
    )

    # 3. Methodology
    B_h1("3. Methodology")
    B_h2("3.1. Problem formulation and overall three-stage framework")
    B_body(
        "Let $P = 4$ denote the target TBM thermal components with measured temperature state vector "
        "$\\mathbf{z}(t) = [z_1(t), \\dots, z_P(t)]^T$ in °C, and let $\\mathbf{X}(t)$ denote the monitored load, "
        "cooling, operating-regime, and auxiliary cross-system SCADA channels sampled at uniform 1-min intervals "
        "($\\Delta t = 1$ min). Given strictly causal historical observations "
        "$H(t_0) = \\{\\mathbf{z}(t), \\mathbf{X}(t) : t_0 - L + 1 \\leq t \\leq t_0\\}$ with window length $L = 30$ min, "
        "the objective is to predict multi-horizon joint thermal trajectories $\\{\\hat{\\mathbf{z}}(t_0 + m)\\}$ over "
        "$m = 1, \\dots, H$ ($H = 30$ min, evaluated at 5, 15, and 30 min) under two complementary operational modes "
        "sharing identical physical parameters: (i) Pure Forecasting Mode using strictly $H(t_0)$ with zero future "
        "information, and (ii) Conditional Scenario Simulation Mode given a prescribed future controllable trajectory "
        "of loads, operating regime, and cooling boundary inputs $\\{(\\mathbf{u}, s, \\mathbf{c}, \\mathbf{w})(t_0 + m)\\}$ "
        "while keeping target states 100% autoregressive and non-controllable auxiliary temperatures strictly causal."
    )
    B_fig(
        FIG1_4_DIR / "Fig02_KRTD_framework.png",
        "Fig. 2. Three-stage methodological framework of KRTD-Net illustrating the transformation from (I) formal "
        "four-tier thermal-process knowledge representation and compilation $\\Phi(G)$ into deterministic bindings "
        "($U_p, B_p, R_p$) and candidate prior matrix $\\mathbf{W}$, through (II) the physics-guided continuous-time "
        "thermal dynamics operator $F_\\Theta$ conditioned on historical SCADA observations $H(t_0)$, to (III) "
        "dual-mode multi-step thermal prediction (pure forecasting via $E_\\psi \\to F_\\Theta$ and conditional "
        "scenario simulation via prescribed inputs $\\to F_\\Theta$). Solid lines denote forward inference pathways, "
        "whereas dashed lines strictly denote training-time parameter updates and knowledge-weighted $L_1$ regularization.",
    )
    B_body(
        "As shown in Fig. 2, KRTD-Net operates through three tightly coupled stages: Stage I encodes equipment "
        "hierarchy, sensor roles, and thermal pathways in a formal knowledge graph $G_{\\text{TBM10}}$ and compiles it "
        "into role-specific input sets and a sparsity penalty matrix; Stage II embeds these compiled pathways into a "
        "continuous-time ZOH lumped-parameter thermal operator $F_\\Theta$; and Stage III couples $F_\\Theta$ with a "
        "decoupled causal exogenous forecaster $E_\\psi$ for pure forecasting while allowing planned controllable "
        "trajectories to drive $F_\\Theta$ directly for counterfactual scenario analysis."
    )

    B_h2("3.2. Formal thermal-process knowledge graph construction and compilation")
    B_body(
        f"We formalize TBM thermal-process knowledge as a directed attributed graph $G = (V, E)$ instantiated for "
        f"TBM10 and exported in W3C JSON-LD format (tbm10_thermal_kg.jsonld). The graph contains {kg_stats['n_entities']} "
        f"typed entities organized across four semantic tiers—{kg_stats['entity_counts']['Subsystem']} Subsystems, "
        f"{kg_stats['entity_counts']['Component']} target thermal Components, {kg_stats['entity_counts']['Sensor']} "
        f"role-typed Sensors (target temperature, load excitation, cooling control, and 41 audited auxiliary channels), "
        f"and {kg_stats['entity_counts']['OperatingRegime']} OperatingRegimes—connected by {kg_stats['n_relations']} "
        f"typed directed relations ({kg_stats['n_deterministic_relations']} deterministic $E_{{\\text{{det}}}}$ and "
        f"{kg_stats['n_candidate_relations']} candidate $E_{{\\text{{cand}}}}$), as summarized in Table 1 and Fig. 3."
    )
    B_fig(
        FIG1_4_DIR / "Fig03_KG_compilation.png",
        "Fig. 3. Formal TBM thermal-process knowledge graph and deterministic compilation $\\Phi(G)$: (a) four-tier "
        "ontology schema separating deterministic relations ($E_{\\text{det}}$, solid) from candidate cross-system "
        "associations ($E_{\\text{cand}}$, dashed); (b) TBM10 target-centered instantiated subgraph around the M3 "
        "planetary reducer showing membership, heating, cooling, regime, and candidate cross-system pathways; and "
        "(c) deterministic input bindings ($U_p, B_p, R_p$) together with the compiled $4 \\times 44$ soft-prior "
        "penalty matrix $\\mathbf{W}$ governing knowledge-weighted $L_1$ regularization.",
    )

    # Table 1: Formal KG Schema & Instantiated Counts
    t1_rows = [
        ["Entity", "Subsystem", str(kg_stats["entity_counts"]["Subsystem"]), "Hierarchical TBM assemblies (Main Drive, Gear Lubr., Hydraulic, Cooling, Aux.)"],
        ["Entity", "Component", str(kg_stats["entity_counts"]["Component"]), "Target lumped thermal-mass units (M1 Motor, M3 Reducer, Gear Tank, Hydr. Tank)"],
        ["Entity", "Sensor (Role-typed)", str(kg_stats["entity_counts"]["Sensor"]), "4 target temps, 9 load proxies, 5 cooling channels, 41 clean auxiliary channels"],
        ["Entity", "OperatingRegime", str(kg_stats["entity_counts"]["OperatingRegime"]), "Excavation vs. Shutdown/Regrip operational states"],
        ["Deterministic ($E_{\\text{det}}$)", "BELONGS_TO", str(kg_stats["relation_counts"]["deterministic:BELONGS_TO"]), "Component-to-subsystem and target-sensor ownership $\\to$ state indexing"],
        ["Deterministic ($E_{\\text{det}}$)", "GENERATES_HEAT", str(kg_stats["relation_counts"]["deterministic:GENERATES_HEAT"]), "Load-to-component mechanical/electrical dissipation $\\to$ $Q_p$ input set $U_p$"],
        ["Deterministic ($E_{\\text{det}}$)", "REGULATES_COOLING", str(kg_stats["relation_counts"]["deterministic:REGULATES_COOLING"]), "Inner/outer cooling-circuit pathways $\\to$ $b_p, k_p$ input set $B_p$"],
        ["Deterministic ($E_{\\text{det}}$)", "GOVERNS_REGIME", str(kg_stats["relation_counts"]["deterministic:GOVERNS_REGIME"]), "Excavation/shutdown state modulation $\\to$ regime set $R_p$"],
        ["Candidate ($E_{\\text{cand}}$)", "CO_MOUNTED / ADJACENT_TO", str(kg_stats["relation_counts"].get("candidate:CO_MOUNTED_WITH", 0) + kg_stats["relation_counts"].get("candidate:ADJACENT_TO", 0)), "Direct shaft/housing proximity across ring-adjacent drive units $\\to$ $w_{\\text{low}}$"],
        ["Candidate ($E_{\\text{cand}}$)", "SHARES_LUBRICATION", str(kg_stats["relation_counts"].get("candidate:SHARES_LUBRICATION", 0)), "Shared gear-oil sump and return circulation manifold $\\to$ $w_{\\text{low}}$"],
        ["Candidate ($E_{\\text{cand}}$)", "SHARES_COOLING / HYDR.", str(kg_stats["relation_counts"].get("candidate:SHARES_COOLING", 0) + kg_stats["relation_counts"].get("candidate:SHARES_HYDRAULIC_LOOP", 0)), "Shared inner/outer water heat exchangers & auxiliary hydraulic bay $\\to$ $w_{\\text{low}}$"],
    ]
    B_tbl(
        "Table 1. Formal four-tier schema and instantiated entity/relation counts of the TBM10 thermal-process knowledge graph ($G_{\\text{TBM10}}$).",
        ["Category", "Element / Relation", "Count", "Engineering Semantics & Computational Role in KRTD-Net"],
        t1_rows,
        col_widths_mm=[31.0, 41.0, 14.0, 88.0],
        center_cols={2},
        group_break_after_rows={3, 7},
    )

    B_body(
        "A deterministic compiler $\\Phi(G) = (\\{U_p, B_p, R_p\\}_{p=1}^P, \\mathbf{W})$ translates $G$ into operator "
        "inputs and a component-wise soft-prior penalty matrix $\\mathbf{W} = [w_{jp}]$ over all 44 candidate coupling "
        "channels per target (the 3 other target states plus 41 clean auxiliary channels). Unlike overly permissive "
        "priors, $G_{\\text{TBM10}}$ assigns low penalty ($w_{\\text{low}} = 1.0$) strictly to physically tight candidate "
        "relations—10/44 (22.7%) for M1 Motor, 11/44 (25.0%) for M3 Reducer, 10/44 (22.7%) for Gear Tank, and 7/44 "
        "(15.9%) for Hydraulic Tank—and high penalty ($w_{\\text{high}} = 5.0$) to all non-prior channels. Crucially, "
        "this tight sparsity enables strictly $L_1$-budget-matched ablation controls: a Matched-Uniform control (M3) "
        "sets every weight of component $p$ to its exact row mean $\\bar{w}_p$, and a Disjoint-KG control (M5) places "
        "the exact same count $K_p$ of $w_{\\text{low}}$ weights exclusively onto non-KG channels (0% overlap), "
        "isolating knowledge quality from regularization magnitude."
    )

    B_h2("3.3. Regime-aware ZOH thermal dynamics with sign-consistent causal coupling")
    B_body(
        "Following heat-capacity-normalized lumped-parameter heat transfer [REF:4,50], the temperature state $z_p(t)$ "
        "(°C) of each target component $p$ evolves according to the continuous-time ordinary differential equation:"
    )
    B_eq(build_eq1_omml(), "1")
    B_body(
        "where $Q_p(t) \\geq 0$ (°C/min) is the effective lagged heating rate, $k_p(t) > 0$ ($\\text{min}^{-1}$) is the "
        "regime- and cooling-modulated effective dissipation rate (defining effective time constant "
        "$\\tau_p(t) = 1/k_p(t)$), $b_p(t)$ (°C) is the cooling-anchored equilibrium reference temperature, and "
        "$C_p(t)$ (°C/min) is the sparse cross-system residual coupling rate. Three methodological safeguards preserve "
        "engineering rigor: (i) shutdown intervals identify effective cooling dynamics under active water circulation "
        "rather than uncooled natural convection; (ii) heat-capacity-normalized rates enforce dynamical structure "
        "without claiming closed-system energy conservation across unmeasured branches; and (iii) retained residual "
        "couplings represent predictive thermal associations rather than proven physical causation."
    )
    B_body(
        "Component-specific lagged heat generation. Each load channel $j \\in U_p$ is convolved with a "
        "softmax-normalized causal lag kernel $\\omega_{p,j,\\ell}$ over $\\ell = 0, \\dots, 25$ min (kernel length 26) "
        "to produce lagged excitation $\\tilde{u}_{p,j}(t)$. A zero-anchored shifted-Softplus residual MLP "
        "$f_p(\\tilde{\\mathbf{u}}_p)$ multiplied by a regime gate $g_p(s(t)) = 2\\,\\text{sigmoid}(w_g s(t) + b_g)$ "
        "ensures nonnegativity and exact zero heating at zero load ($Q_p(\\mathbf{0}) = 0$)."
    )
    B_body(
        "Cooling-anchored dissipation. To accommodate cross-year seasonal and underground advance drift, the "
        "equilibrium reference is anchored linearly to real-time inner- and outer-loop cooling-water inlet "
        "temperatures: $b_p(t) = \\alpha_p + \\beta_{p,1} T_{\\text{in}}(t) + \\beta_{p,2} T_{\\text{ext}}(t)$ with "
        "softplus-constrained $\\beta_{p,1}, \\beta_{p,2} > 0$. The positive dissipation rate is formulated with "
        "physically bounded multiplicative convective modulation, "
        "$k_p(t) = k_{\\text{base},p} \\exp(0.7\\tanh(\\Delta k_p(\\mathbf{c}_p(t), s(t))))$, keeping $k_p(t)$ "
        "strictly within $[0.50, 2.01]\\,k_{\\text{base},p}$ under out-of-distribution cooling-flow shifts across years "
        "while preserving modulation by inner/outer flow, water temperature rise $\\Delta T_{\\text{cw}}$, and "
        "operating regime $s(t)$."
    )
    B_body(
        "Sign-consistent, zero-drift causal-increment sparse coupling. A subtle failure mode of anchor-centered "
        "differences $x_j(s) - x_j(t_0)$ is sign inversion across the forecast anchor: during warming, historical "
        "deviations ($s < t_0$) are negative while future deviations ($s > t_0$) are positive, forcing learned weights "
        "to invert sign and destabilizing multi-step conditional rollouts. We resolve this fundamentally by "
        "formulating $C_p(k)$ over time-translation-invariant causal local increments "
        "$\\Delta_d x_j(k) = x_j(k) - x_j(k - d)$ across multi-scale differencing windows "
        "$d \\in D = \\{3, 5, 10, 15, 20\\}$ min:"
    )
    B_eq(build_eq2_omml(), "2")
    B_body(
        "where $S_T = 10.0$ °C preserves physical scale invariance, $\\pi_{*,d}$ are softmax-normalized window weights, "
        "and $\\tilde{x}_j$ denotes raw temperature divided by $S_T$ (or Train-standardized flow/pressure). Eq. (2) "
        "guarantees exact cancellation of any additive cross-year DC offset, identical physical sign in both "
        "historical ($k \\leq t_0$) and future ($k > t_0$) steps, smooth decay to zero once historical pulses pass "
        "under causal persistence of auxiliary sensors, and physically positive coupling weights for warming neighbor units."
    )
    B_body(
        "Exact ZOH exponential discretization. Treating $Q_p$, $k_p$, $b_p$, and $C_p$ as constant over each "
        "$\\Delta t = 1$ min step yields the unconditionally bounded analytical exponential integrator:"
    )
    B_eq(build_eq3_omml(), "3")

    B_h2("3.4. Decoupled expectation-dynamics and dual-mode consistency training")
    B_fig(
        FIG1_4_DIR / "Fig04_ZOH_cell_rollout.png",
        "Fig. 4. (a) Regime-aware ZOH thermal dynamics cell combining thermal memory $r_p z_p(t)$ and thermal "
        "evolution $(1 - r_p)v_p(t)$ driven by cooling-anchored dissipation, lagged heat generation, and "
        "sign-consistent causal-increment sparse coupling; (b) shared dual-mode multi-step rollout and joint "
        "optimization objective, in which non-controllable auxiliary channels $\\mathbf{x}$ remain causally frozen at "
        "the forecast anchor $t_0$ and both pure forecasting (via $E_\\psi$) and conditional scenario simulation share "
        "identical physical dynamics parameters $\\Theta$ without retraining.",
    )
    B_body(
        f"In pure forecasting, future excavation–shutdown transitions over $[t_0 + 1, t_0 + 30]$ are unknown. Naively "
        f"freezing anchor loads or decaying toward the recent 30-min mean causes severe overshoot during imminent "
        f"shutdowns and prevents predicting restart warming from shutdown states; conversely, training the physics "
        f"operator solely on pure forecasting biases $Q_p$ and $k_p$ to hedge against unknown transitions. As shown in "
        f"Fig. 4(b), KRTD-Net decouples the shared {phys_params:,}-parameter physics operator $F_\\Theta$ from a "
        f"lightweight {exog_params:,}-parameter Causal Exogenous Forecaster $E_\\psi(H(t_0))$. Strictly using historical "
        f"features up to $t_0$ (current regime, 5/15/30-min duty ratios, consecutive state run-length hazard, recent "
        f"temperature/water slopes, and anchor load trends), $E_\\psi$ outputs smooth 3-basis expected future "
        f"controllable trajectories $(\\hat{{\\mathbf{{u}}}}, \\hat{{s}}, \\hat{{\\mathbf{{w}}}}, \\hat{{\\mathbf{{c}}}})$ "
        f"anchored to Train-only stationary climatology. In Conditional Scenario Simulation, $E_\\psi$ is bypassed and "
        f"planned/realized controllable inputs $(\\mathbf{{u}}, s, \\mathbf{{c}}, \\mathbf{{w}})$ drive $F_\\Theta$ "
        f"directly while non-controllable auxiliary temperatures $\\mathbf{{x}}$ remain causally frozen at $t_0$."
    )
    B_body(
        "All parameters are trained end-to-end strictly on the 2023 training set via multi-horizon rollout "
        "supervision at $H_{\\text{train}} = \\{1, 5, 10, 15, 20, 30\\}$ min using the dual-mode objective:"
    )
    B_eq(build_eq4_omml(), "4")
    B_body(
        "where $L_{\\text{pure}}$ and $L_{\\text{cond}}$ are scale-normalized SmoothL1 losses ($\\beta = 0.5$, scaled "
        "by Train-only increment standard deviations), $L_{\\text{exog}}$ calibrates $E_\\psi$ against 2023-Train "
        "realized controllable trajectories, $\\alpha_c = 0.7$, $\\alpha_e = 0.25$, and $\\lambda = 0.025$. Validation "
        "early stopping monitors strictly $L_{\\text{pure}}$ on the 2023 validation set, ensuring zero future leakage "
        "into validation or the 2024 blind test set."
    )

    # 4. Engineering case study
    B_h1("4. Engineering case study and experimental validation")
    B_h2("4.1. Field dataset audit, chronological split, and baseline protocol")
    B_body(
        "Field SCADA monitoring data were collected from an open-type hard-rock TBM (TBM10) excavating a deep, "
        "long-distance railway tunnel in western China (Boshulaling Left Line) over 14 consecutive months "
        "(September 2023–November 2024). A comprehensive data quality audit quarantined two cross-machine duplicate "
        "files (overlapping with TBM9) and excluded eight persistently faulty or zero-dropout sensor channels "
        "(e.g., M3 motor temperature stuck at 655.34 °C, return-oil/seal sentinels at −9999 °C), retaining 273 valid "
        "SCADA files totaling 995,386 rows with irregular native sampling (10/20/30 s). Breaking segments at gaps "
        ">60 s without cross-gap interpolation and resampling to 1-min intervals yielded 233 qualified active "
        "segments across 57 clean model input channels (4 target temperatures, 2 cooling-water inlets, 1 operating "
        "regime flag, 9 unique load proxies, and 41 clean auxiliary channels). Note that the 59 role-typed Sensor "
        "entities in the formal knowledge graph (Table 1) reconcile deterministically with these 57 unique input "
        "channels: three physical cooling sensors (inner-loop outlet temperature, inner-loop cooling flow, and "
        "outer-loop inlet flow) serve dual semantic roles as both deterministic cooling-regulation nodes and candidate "
        "auxiliary coupling channels ($59 - 3 = 56$ unique physical sensor channels), whereas the binary "
        "excavation-status channel is represented via the two OperatingRegime entities rather than as a Sensor node "
        "($56 + 1 = 57$ input channels). As shown in Fig. 5, the chronological split assigns the first 85% of 2023 "
        "segments to Train (96 segments, 47,782 samples), the final 15% of 2023 to Val (17 segments, 11,005 samples), "
        "and all of 2024 to an independent blind Test set (120 segments, 61,021 samples) exhibiting real seasonal and "
        "tunnel-advance thermal baseline shifts of +0.4 to +8.6 °C across component and cooling-water medians "
        "(3.7–9.9 °C across operational regimes)."
    )
    B_fig(
        SEC4_DIR / "Fig05_dataset_split_and_baseline_shift.png",
        "Fig. 5. (a) Chronological 2023–2024 segmentation across 233 active TBM10 operational segments and regime "
        "composition; (b) cross-year thermal baseline shift between 2023 (Train/Val) and 2024 (Blind Test).",
    )
    B_body(
        "We benchmark KRTD-Net against six Pure Forecasting baselines—Persistence (B0), HistGradientBoosting with "
        "engineered multi-lag features (HGB [REF:39]), 2-layer GRU (GRU [REF:38]), RevIN+GRU (RevIN-GRU [REF:12]), "
        "DLinear [REF:35], and Thermal Neural Network (TNN [REF:4])—three same-information Conditional Simulation "
        "baselines—TNN-Cond, Cond-HGB, and Conditional Encoder–Decoder GRU (Cond-GRU)—and five progressive or "
        "budget-matched KRTD-Net ablations: M0 (Base Lumped), M1 (Lagged Thermal), M2 (Regime Dynamics), "
        "M3 (Matched-Uniform), and M5 (Disjoint-KG). All neural models are trained across three random seeds "
        "(42, 1024, and 2025) on an NVIDIA RTX 3070 Ti GPU; paired Wilcoxon signed-rank tests [REF:42] across the "
        "120 independent 2024 segments are corrected for multiple comparisons via the Holm–Bonferroni step-down "
        "procedure [REF:43], following established nonparametric benchmarking methodology [REF:44]."
    )

    B_h2("4.2. Empirical verification of thermal modeling assumptions")
    B_body(
        "Before network training, three pilot identifiability analyses verified the physical premises of Eqs. (1)–(3) "
        "directly on field data (Figs. 6–7). First, fitting single-exponential relaxation curves across 1,054 valid "
        "shutdown cooling segments (Fig. 6) yielded median $R^2$ of 0.954–0.966 for the M1 motor, M3 reducer, and gear "
        "oil tank, establishing a clear thermal-inertia hierarchy (median $\\tau_p$: 20.2 min < 65.0 min < 110.0 min) "
        "and strong cooling-water asymptote anchoring (Spearman $\\rho = 0.915$, $p < 10^{-170}$ for M1 motor), while "
        "the hydraulic tank exhibited lower single-exponential $R^2$ (0.725) due to intermittent auxiliary pump "
        "operation during main-drive shutdowns. Notably, the inner-loop cooling pump remained active >95% of shutdown "
        "time, confirming effective circulated cooling rather than uncooled natural convection."
    )
    B_fig(
        SEC4_DIR / "Fig06_shutdown_relaxation_and_cooling_anchor.png",
        "Fig. 6. Empirical verification of cooling dynamics: (a) representative shutdown exponential relaxation fits; "
        "(b) component thermal time-constant hierarchy; (c) strong linear correlation between fitted M1 motor "
        "equilibrium asymptotes and inner-loop cooling-water inlet temperature across 2023 and 2024.",
    )
    B_body(
        "Second, conditional partial-correlation lag spectra across the 233 active segments (Fig. 7(a)) revealed "
        "cross-year-consistent component-specific heating delays: 0–1 min for the M1 motor, dual-scale 0–1 min "
        "(thrust) and 3 min (auxiliary pressure) for the hydraulic tank, 5–8 min for the gear oil tank, and "
        "16–20 min for the M3 reducer. Third, cross-year residual predictability testing from 2023 to 2024 (Fig. 7(b)) "
        "demonstrated that dense 176-dimensional Ridge regression degraded on M1 motor and hydraulic tank due to "
        "collinearity drift, whereas $L_1$-sparse Lasso [REF:41] achieved positive median RMSE gains across all four "
        "components (improving 81.7%–92.5% of segments), directly motivating sparse cross-system regularization."
    )
    B_fig(
        SEC4_DIR / "Fig07_lag_spectra_and_cross_year_sparsity.png",
        "Fig. 7. (a) Cross-year load–temperature conditional partial-correlation lag spectra confirming heterogeneous "
        "heating delays; (b) 2023 → 2024 cross-system residual gain comparison between dense Ridge and sparse Lasso.",
    )

    B_h2("4.3. Multi-system pure forecasting performance")
    B_body(
        f"Table 2 summarizes cross-component macro-average forecasting performance across 5, 15, and 30 min on the "
        f"2024 blind test set, while Table 3 details per-component 3-seed mean RMSE (with 3-seed standard deviations "
        f"visualized in Fig. 9(b)) and Figs. 8–9 visualize per-segment distributions, Holm–Bonferroni paired "
        f"significance, horizon growth, and seed stability. In pure forecasting, KRTD-Net achieves macro RMSE of "
        f"{p5:.4f}, {p15:.4f}, and {p30:.4f} °C (macro MAE: {pm5:.4f}, {pm15:.4f}, and {pm30:.4f} °C), consistently "
        f"outperforming Persistence (B0), vanilla GRU ({g5:.4f} / {g15:.4f} / {g30:.4f} °C), and TNN "
        f"({tnn5:.4f} / {tnn15:.4f} / {tnn30:.4f} °C) across all horizons, and surpassing RevIN-GRU at both 15 min "
        f"({p15:.4f} vs. {rg15:.4f} °C) and 30 min ({p30:.4f} vs. {rg30:.4f} °C). Notably, KRTD-Net attains lower "
        f"macro MAE than HGB across all three horizons—5 min ({pm5:.4f} vs. {hgb_m5:.4f} °C), 15 min "
        f"({pm15:.4f} vs. {hgb_m15:.4f} °C), and 30 min ({pm30:.4f} vs. {hgb_m30:.4f} °C)—while exhibiting "
        f"dramatically tighter 3-seed variance than unconstrained recurrent models (Fig. 9(b))."
    )

    # Table 2: Pure Forecasting Macro Summary (scrubbed internal names, synced citations)
    pure_models_order = [
        ("B0_Persistence", "Persistence (B0)"),
        ("B1_HGB", "HGB [REF:39]"),
        ("B2_GRU", "GRU [REF:38]"),
        ("B3_RevIN_GRU", "RevIN-GRU [REF:12]"),
        ("B4_DLinear", "DLinear [REF:35]"),
        ("B5_TNN", "TNN [REF:4]"),
        ("M0_v3_BaseLumped", "M0 (Base Lumped)"),
        ("M1_v3_LaggedThermal", "M1 (+CoolAnchor & Lag)"),
        ("M2_v3_RegimeDynamics", "M2 (+Regime & $E_\\psi$)"),
        ("M3_v3_MatchedUniform", "M3 (Matched-Uniform)"),
        ("M4_v3_KRTD_Net", "KRTD-Net (Formal KG)"),
        ("M5_v3_DisjointKG", "M5 (Disjoint-KG)"),
    ]
    t2_rows: list[list[str]] = []
    t2_hi: set[int] = set()
    t2_breaks: set[int] = set()
    for hi, h in enumerate(HORIZONS):
        b0_r = _macro(pure_all, "B0_Persistence", h)
        for mkey, mlbl in pure_models_order:
            if pure_all[(pure_all["model"] == mkey) & (pure_all["horizon"] == h)].empty:
                continue
            mae = _macro(pure_all, mkey, h, "overall_mae")
            rmse = _macro(pure_all, mkey, h, "overall_rmse")
            emae = _macro(pure_all, mkey, h, "excav_mae")
            tmae = _macro(pure_all, mkey, h, "trans_mae")
            gain = "—" if mkey == "B0_Persistence" else f"{(b0_r - rmse) / b0_r * 100:+.2f}%".replace("-", "−")
            if mkey == "M4_v3_KRTD_Net":
                t2_hi.add(len(t2_rows))
            t2_rows.append([f"{h} min", mlbl, f"{mae:.4f}", f"{rmse:.4f}", f"{emae:.4f}", f"{tmae:.4f}", gain])
        if hi < len(HORIZONS) - 1:
            t2_breaks.add(len(t2_rows) - 1)
    B_tbl(
        "Table 2. Cross-component macro-average Pure Forecasting performance on the 2024 blind test set (120 segments, 3-seed mean, °C).",
        ["Horizon", "Model", "Macro MAE", "Macro RMSE", "Excav. MAE", "Trans. MAE", "vs. Pers. RMSE"],
        t2_rows,
        col_widths_mm=[16.0, 50.0, 21.0, 22.0, 21.0, 21.0, 23.0],
        numeric_cols={2, 3, 4, 5, 6},
        center_cols={0},
        highlight_rows=t2_hi,
        group_break_after_rows=t2_breaks,
        font_size=8.2,
    )

    # Table 3: Per-component Pure RMSE
    t3_models = [
        "B0_Persistence",
        "B1_HGB",
        "B2_GRU",
        "B3_RevIN_GRU",
        "B4_DLinear",
        "B5_TNN",
        "M3_v3_MatchedUniform",
        "M4_v3_KRTD_Net",
        "M5_v3_DisjointKG",
    ]
    t3_hdr = ["Comp.", "H", "Pers.", "HGB", "GRU", "RevIN", "DLin.", "TNN", "M3 Unif.", "KRTD-Net", "M5 Disj."]
    t3_rows: list[list[str]] = []
    t3_breaks: set[int] = set()
    for ci, ck in enumerate(COMP_ORDER):
        for h in HORIZONS:
            row = [COMP_EN[ck], f"{h}m"]
            for mk in t3_models:
                v = _comp_val(pure_all, mk, ck, h)
                row.append(f"{v:.4f}")
            t3_rows.append(row)
        if ci < len(COMP_ORDER) - 1:
            t3_breaks.add(len(t3_rows) - 1)
    B_tbl(
        "Table 3. Per-component Pure Forecasting RMSE (3-seed mean, °C) across baselines and budget-matched KRTD-Net ablations.",
        t3_hdr,
        t3_rows,
        col_widths_mm=[21.0, 10.0, 15.5, 15.5, 15.5, 15.5, 15.5, 15.5, 16.5, 17.0, 16.5],
        numeric_cols={2, 3, 4, 5, 6, 7, 8, 9, 10},
        center_cols={1},
        group_break_after_rows=t3_breaks,
        font_size=8.0,
    )

    B_fig(
        SEC4_DIR / "Fig08_blind_test_distributions_and_wilcoxon.png",
        "Fig. 8. Blind 2024 test evaluation: (a) per-segment 15-min RMSE distributions across 120 independent segments; "
        "(b) paired median segment-level RMSE reduction (%) of KRTD-Net against GRU, RevIN-GRU [REF:12], TNN [REF:4], "
        "and the 0%-overlap Disjoint-KG control (M5) with Holm–Bonferroni corrected Wilcoxon significance.",
    )
    B_fig(
        SEC4_DIR / "Fig09_regime_error_growth_and_seed_stability.png",
        "Fig. 9. (a) Cross-year macro-average RMSE growth across 5-, 15-, and 30-min horizons for Pure Forecasting "
        "models (Persistence, GRU, TNN [REF:4], RevIN-GRU [REF:12], HGB, KRTD-Net) and KRTD-Net Conditional "
        "Simulation; (b) 3-seed training stability (30-min RMSE ± std).",
    )
    B_body(
        "Component-level comparisons (Table 3 and Fig. 8) highlight clear physical differentiation. On the slow, "
        "transport-lagged M3 reducer, KRTD-Net achieves the lowest 15-min RMSE among all models including HGB, "
        "DLinear, RevIN-GRU, and TNN, delivering substantial Holm-corrected paired reductions over GRU, RevIN-GRU, "
        "and TNN across all three horizons. While pure-regression baselines such as HGB and DLinear remain highly "
        "competitive on single-horizon historical extrapolation for the fast-responding M1 motor, they lack an "
        "explicit physical state-evolution operator and cannot perform zero-retraining counterfactual thermal "
        "simulation—a capability evaluated directly in Section 4.5."
    )

    B_h2("4.4. Budget-matched knowledge ablation and learned thermal physics")
    B_body(
        "Because M3 (Matched-Uniform), KRTD-Net (Formal KG), and M5 (0%-overlap Disjoint-KG) share identical "
        "architecture, identical parameter counts, and identical component-wise $L_1$ penalty budgets $\\bar{w}_p$, "
        "any performance difference isolates purely the structural value of engineering knowledge placement. Table 4 "
        "reports the learned physical parameters and retained causal-increment couplings ($|a| > 0.015$) for KRTD-Net "
        "(seed 42), visualized alongside the learned lag kernels in Fig. 10."
    )
    B_fig(
        SEC4_DIR / "Fig10_learned_physics_and_sparse_couplings.png",
        "Fig. 10. Learned physical interpretability of KRTD-Net: (a) component-specific causal heating lag kernels "
        "$\\omega_{p,j,\\ell}$; (b) retained sparse causal-increment couplings ($|a| > 0.015$) exhibiting physically "
        "consistent positive warming and negative cooling-flow signs; (c) agreement between field shutdown median and "
        "learned baseline thermal time constants $\\tau_p$.",
    )

    # Table 4: Learned Physics & Positive Sparse Couplings (P0 FIXED: M1 Motor Temp., zero Chinese!)
    cn_load_map = [
        ("M1电机电流", "M1 Curr."),
        ("M1电机扭矩", "M1 Trq."),
        ("刀盘扭矩", "Cut. Trq."),
        ("M3电机扭矩", "M3 Trq."),
        ("M3电机电流", "M3 Curr."),
        ("推力", "Thrust"),
        ("推进泵压力", "Thr. Pump"),
        ("辅助系统压力", "Aux. Press."),
        ("撑靴泵压力", "Grp. Pump"),
    ]
    cn_edge_map = [
        ("M11电机温度", "M11 Motor Temp."),
        ("M12电机温度", "M12 Motor Temp."),
        ("M14电机温度", "M14 Motor Temp."),
        ("M1电机温度", "M1 Motor Temp."),
        ("M2电机温度", "M2 Motor Temp."),
        ("M4电机温度", "M4 Motor Temp."),
        ("M4减速机温度", "M4 Reduc."),
        ("M2减速机温度", "M2 Reduc."),
        ("M12减速机温度", "M12 Reduc."),
        ("M3减速机温度", "M3 Reduc."),
        ("M1减速机温度", "M1 Reduc."),
        ("内循环出水温度", "In. Water Out"),
        ("外水进水流量", "Out. Flow"),
        ("内循环流量", "In. Flow"),
        ("内循环压力", "In. Press."),
        ("齿轮1#油泵压力", "Gear Pump #1"),
        ("齿轮油箱温度", "Gear Tank"),
        ("液压油箱温度", "Hydr. Tank"),
        ("冷水箱温度", "Cold Tank"),
        ("回油流量", "Ret. Oil Flow"),
    ]
    t4_rows: list[list[str]] = []
    for ck in COMP_ORDER:
        info = m4_phys[ck]
        lags_str = ", ".join(f"{k}: {v}m" for k, v in info.get("load_lags", {}).items())
        for cn, en in cn_load_map:
            lags_str = lags_str.replace(cn, en)
        edges_clean = []
        for e in info.get("top_edges", [])[:4]:
            if abs(e["weight"]) > 0.015:
                src_en = e["source"]
                for cn, en in cn_edge_map:
                    src_en = src_en.replace(cn, en)
                w_str = f"{e['weight']:+.3f}".replace("-", "−")
                edges_clean.append(f"{src_en} ({w_str}@{e['peak_window_min']}m, $w={e['prior_w']:.0f}$)")
        t4_rows.append(
            [
                COMP_EN[ck],
                f"{info['tau_base_min']:.1f}",
                f"({info['b_alpha']:.2f}, {info['b_beta_in']:.3f}, {info['b_beta_ext']:.3f})",
                lags_str,
                f"{info.get('n_active_edges_gt_1e2', 0)}/44",
                "; ".join(edges_clean) or "—",
            ]
        )
    B_tbl(
        "Table 4. Learned physical thermal parameters and retained causal-increment sparse couplings for KRTD-Net (seed 42).",
        [
            "Component",
            "Base $\\tau_p$ (min)",
            "Cooling $b_p$ ($\\alpha$, $\\beta_{\\text{in}}$, $\\beta_{\\text{ext}}$)",
            "Peak Heating Lags",
            "Active Edges",
            "Retained Sparse Couplings (weight@window, prior)",
        ],
        t4_rows,
        col_widths_mm=[20.0, 17.0, 31.0, 34.0, 14.0, 58.0],
        numeric_cols={1},
        center_cols={2, 4},
        font_size=8.0,
    )

    # P1.4: Include exact KRTD-Net vs. M3 (Matched-Uniform) Wilcoxon stats on M3 Reducer
    m3_d5 = w_m3_rows[5]["median_seg_rmse_drop_pct"]
    m3_d15 = w_m3_rows[15]["median_seg_rmse_drop_pct"]
    m3_d30 = w_m3_rows[30]["median_seg_rmse_drop_pct"]
    m3_p5 = _fmt_sci_math(w_m3_rows[5]["p_holm"])
    m3_p15 = _fmt_sci_math(w_m3_rows[15]["p_holm"])
    m3_p30 = _fmt_sci_math(w_m3_rows[30]["p_holm"])
    m5_d5 = w_m5_rows[5]["median_seg_rmse_drop_pct"]
    m5_d15 = w_m5_rows[15]["median_seg_rmse_drop_pct"]
    m5_d30 = w_m5_rows[30]["median_seg_rmse_drop_pct"]
    m5_p5 = _fmt_sci_math(w_m5_rows[5]["p_holm"])
    m5_p15 = _fmt_sci_math(w_m5_rows[15]["p_holm"])
    m5_p30 = _fmt_sci_math(w_m5_rows[30]["p_holm"])

    B_body(
        f"Three physical discoveries emerge from Table 4 and Fig. 10. First, the learned baseline time constants "
        f"(M1 Motor: {m4_phys['m1_motor']['tau_base_min']:.1f} min < M3 Reducer: "
        f"{m4_phys['m3_reducer']['tau_base_min']:.1f} min < Gear Tank: "
        f"{m4_phys['gear_oil_tank']['tau_base_min']:.1f} min) closely recover the independent field shutdown "
        f"relaxation hierarchy (20.2 < 65.0 < 110.0 min; Fig. 10(c)). Second, resolving the anchor-centered "
        f"sign-inversion artifact yields physically faithful coupling signs: warming neighboring reducers M4 and M2 "
        f"positively couple into M3 Reducer, warming inner-loop return water positively couples into downstream oil "
        f"tanks, and increased inner-loop cooling flow and cold-tank changes carry negative cooling weights. Third, "
        f"knowledge effectiveness is subsystem-specific: on the structurally well-defined main-drive reducer M3, "
        f"KRTD-Net delivers statistically significant Holm-corrected paired improvements over both M3 (Matched-Uniform) "
        f"(paired median RMSE reductions of +{m3_d5:.2f}% at 5 min [$p_{{\\text{{Holm}}}} = {m3_p5}$], "
        f"+{m3_d15:.2f}% at 15 min [$p_{{\\text{{Holm}}}} = {m3_p15}$], and +{m3_d30:.2f}% at 30 min "
        f"[$p_{{\\text{{Holm}}}} = {m3_p30}$]) and M5 (0%-overlap Disjoint-KG) (+{m5_d5:.2f}%, +{m5_d15:.2f}%, and "
        f"+{m5_d30:.2f}% at 5, 15, and 30 min; $p_{{\\text{{Holm}}}} = {m5_p5}$, ${m5_p15}$, and ${m5_p30}$; "
        f"Fig. 8(b)), whereas multi-circuit oil tanks exhibit smaller or mixed pure-forecasting differences because "
        f"branch-level hydraulic and lubrication flows remain unmeasured."
    )

    # 4.5 Conditional Scenario Simulation (P0 FIXED: accurate 30-min ranking!)
    B_h2("4.5. Controllable conditional scenario simulation and same-information baselines")
    B_body(
        f"Table 5 and Fig. 11 evaluate Conditional Scenario Simulation using realized future controllable trajectories "
        f"$(\\mathbf{{u}}, s, \\mathbf{{c}}, \\mathbf{{w}})$ over 30 min without retraining, benchmarked directly "
        f"against same-information conditional baselines (TNN-Cond, Cond-HGB, and Cond-GRU). Supplying controllable "
        f"inputs reduces KRTD-Net macro RMSE from {p5:.4f} to {c5:.4f} °C at 5 min, from {p15:.4f} to {c15:.4f} °C at "
        f"15 min (−{gain_c15:.1f}%), and from {p30:.4f} to {c30:.4f} °C at 30 min (−{gain_c30:.1f}%), with "
        f"full-exogenous diagnostic rollouts reaching {f30:.4f} °C (−{gain_f30:.1f}%). Among all dual-mode physics "
        f"variants, KRTD-Net ranks first at both 5 min ({c5:.4f} °C vs. {tnn_c5:.4f} °C for TNN-Cond) and 15 min "
        f"({c15:.4f} °C vs. {tnn_c15:.4f} °C for TNN-Cond), while at 30 min its macro RMSE ({c30:.4f} °C) is virtually "
        f"on par with TNN-Cond ({tnn_c30:.4f} °C, differing by only {diff_tnnc_30:.3f} °C) and M5 (Disjoint-KG, "
        f"{m5_c30:.4f} °C) while achieving lower start–stop transition MAE than TNN-Cond ({tmae_m4_c30:.4f} vs. "
        f"{tmae_tnn_c30:.4f} °C), outperforming TNN-Cond by {m3_gain_tnnc_30:.1f}% on the lagged M3 reducer "
        f"({m3_m4c_30:.4f} vs. {m3_tnnc_30:.4f} °C), and eliminating the gear-tank instability previously caused by "
        f"anchor-centered sign inversion."
    )

    # Table 5: Conditional Scenario Simulation Comparison (scrubbed internal names, synced citations)
    t5_models = [
        ("C1_Cond_HGB", "Cond-HGB (Dedicated single-mode)"),
        ("C2_Cond_GRU", "Cond-GRU (Dedicated single-mode)"),
        ("C0_TNN_Cond", "TNN-Cond [REF:4] (Dual-mode, zero retrain)"),
        ("M2_v3_RegimeDynamics", "M2 (Dual-mode, zero retrain)"),
        ("M3_v3_MatchedUniform", "M3 (Matched-Uniform, Dual-mode)"),
        ("M5_v3_DisjointKG", "M5 (Disjoint-KG, Dual-mode)"),
        ("M4_v3_KRTD_Net", "KRTD-Net (Dual-mode, Formal KG)"),
    ]
    t5_rows: list[list[str]] = []
    t5_hi: set[int] = set()
    t5_breaks: set[int] = set()
    for hi, h in enumerate(HORIZONS):
        for mk, mlbl in t5_models:
            if cond_all[(cond_all["model"] == mk) & (cond_all["horizon"] == h)].empty:
                continue
            m_rmse = _macro(cond_all, mk, h, "overall_rmse")
            m_tmae = _macro(cond_all, mk, h, "trans_mae")
            r_m1 = _comp_val(cond_all, mk, "m1_motor", h)
            r_m3 = _comp_val(cond_all, mk, "m3_reducer", h)
            r_gr = _comp_val(cond_all, mk, "gear_oil_tank", h)
            r_hy = _comp_val(cond_all, mk, "hydraulic_oil_tank", h)
            if mk == "M4_v3_KRTD_Net":
                t5_hi.add(len(t5_rows))
            t5_rows.append([f"{h} min", mlbl, f"{m_rmse:.4f}", f"{m_tmae:.4f}", f"{r_m1:.4f}", f"{r_m3:.4f}", f"{r_gr:.4f}", f"{r_hy:.4f}"])
        if hi < len(HORIZONS) - 1:
            t5_breaks.add(len(t5_rows) - 1)
    B_tbl(
        "Table 5. Conditional Scenario Simulation RMSE (°C) under identical controllable future trajectories ($\\mathbf{u}, s, \\mathbf{c}, \\mathbf{w}$) on the 2024 blind test set.",
        ["Horizon", "Model (Mode)", "Macro RMSE", "Trans. MAE", "M1 Motor", "M3 Reduc.", "Gear Tank", "Hydr. Tank"],
        t5_rows,
        col_widths_mm=[15.0, 59.0, 17.5, 17.5, 16.2, 16.3, 16.2, 16.3],
        numeric_cols={2, 3, 4, 5, 6, 7},
        center_cols={0},
        highlight_rows=t5_hi,
        group_break_after_rows=t5_breaks,
        font_size=8.0,
    )

    B_fig(
        SEC4_DIR / "Fig11_conditional_scenario_simulation_gains.png",
        "Fig. 11. Conditional Scenario Simulation on the 2024 blind test set: (a) dual-mode macro RMSE across "
        "horizons; (b) M3 reducer comparison against same-information Cond-HGB, Cond-GRU, and TNN-Cond; "
        "(c) start–stop transition MAE reductions.",
    )
    B_fig(
        SEC4_DIR / "Fig12_transition_trajectory_case_study.png",
        "Fig. 12. Representative 30-min excavation-to-shutdown transition trajectory from the 2024 blind test set "
        "comparing measured temperatures, Pure RevIN-GRU, KRTD-Net (Pure), and KRTD-Net (Cond.) alongside "
        "synchronized motor current and cooling-water inlet inputs.",
    )
    B_body(
        f"Comparison with dedicated single-mode conditional black-box models reveals a vital engineering insight. "
        f"While dedicated Cond-HGB and Cond-GRU achieve lower macro RMSE on the fast M1 motor by training exclusively "
        f"on future-input supervision (sacrificing pure forecasting capability and requiring 10×–100× more parameters), "
        f"Cond-HGB suffers severe cross-year overfitting on the lagged M3 reducer (30-min RMSE worsening to "
        f"{m3_chgb_30:.4f} °C, worse than pure Persistence). In stark contrast, KRTD-Net's physics-guided ZOH "
        f"integration achieves {m3_m4c_30:.4f} °C on M3 Reducer—a {m3_gain_chgb_30:.1f}% reduction over Cond-HGB and "
        f"a {m3_gain_tnnc_30:.1f}% reduction over TNN-Cond—and tracks sharp excavation-to-shutdown cooling transients "
        f"smoothly across all four subsystems (Fig. 12)."
    )

    # 4.6 Early warning, counterfactual control, and edge efficiency (P1.2: complete threshold summary!)
    B_h2("4.6. High-temperature early warning, counterfactual control, and edge efficiency")
    B_body(
        f"To assess operational decision value beyond aggregate RMSE, Fig. 13 and Table 6 evaluate (i) high-temperature "
        f"threshold early-warning performance—highlighting M1 Motor ≥ 60 °C in Table 6 and Fig. 13(a) alongside "
        f"secondary alarm thresholds for M1 Motor ≥ 65 °C, M3 Reducer ≥ 38 °C, Hydraulic Tank ≥ 45 °C, and Gear Tank "
        f"≥ 40 °C—and (ii) counterfactual thermal-control simulations across all {cf_sum['n_hot_excavation_anchors']:,} "
        f"sustained peak-heating excavation anchors in 2024 (evaluated against the 65 °C intervention threshold in "
        f"Fig. 13(b)). For M1 Motor ≥ 60 °C, KRTD-Net achieves strong pure-forecasting F1 with low false-alarm rates "
        f"(FAR = 2.59% at 15 min), while supplying planned operational schedules boosts 15- and 30-min warning F1 to "
        f"0.817 (FAR = 0.99%) and 0.699 (FAR = 0.95%). Consistent early-warning gains hold across the remaining "
        f"component thresholds: for M1 Motor ≥ 65 °C, conditional rollouts raise 15-min F1 from "
        f"{al_m1_65_p15['f1']:.3f} to {al_m1_65_c15['f1']:.3f} (cutting FAR from {al_m1_65_p15['far_pct']:.2f}% to "
        f"{al_m1_65_c15['far_pct']:.2f}%) and 30-min F1 from {al_m1_65_p30['f1']:.3f} to {al_m1_65_c30['f1']:.3f}; "
        f"for M3 Reducer ≥ 38 °C, 15-min F1 reaches {al_m3_38_p15['f1']:.3f} (Pure) and {al_m3_38_c15['f1']:.3f} "
        f"(Cond., FAR = {al_m3_38_c15['far_pct']:.2f}%) with 30-min conditional F1 of {al_m3_38_c30['f1']:.3f}; for "
        f"Hydraulic Tank ≥ 45 °C, F1 rises from {al_hy_45_p15['f1']:.3f} to {al_hy_45_c15['f1']:.3f} at 15 min and "
        f"from {al_hy_45_p30['f1']:.3f} to {al_hy_45_c30['f1']:.3f} at 30 min; and for Gear Tank ≥ 40 °C, 15-min F1 "
        f"reaches {al_gr_40_p15['f1']:.3f} (Pure) and {al_gr_40_c15['f1']:.3f} (Cond., cutting FAR from "
        f"{al_gr_40_p15['far_pct']:.2f}% to {al_gr_40_c15['far_pct']:.2f}%). In counterfactual what-if analysis "
        f"(Fig. 13(b)–(c)), applying −20% excavation load derating reduces 30-min M1 motor peak temperature by an "
        f"average of {-d30['A_derate_20pct']['m1_motor']:.2f} °C; enhanced cooling (−2 °C inlet water and +1 std outer "
        f"flow) contributes {-d30['C_enhanced_cooling']['m1_motor']:.2f} °C; combining both yields "
        f"{-d30['D_combined']['m1_motor']:.2f} °C; and scheduling an early shutdown at +10 min yields "
        f"{-d30['B_shutdown_at_10m']['m1_motor']:.2f} °C. Finally, single-sample CPU inference takes only "
        f"{cpu_ms:.2f} ms ({tot_params:,} total parameters; {phys_params:,} in the shared physics operator), "
        f"confirming direct deployability on resource-constrained TBM onboard industrial PCs."
    )
    B_fig(
        SEC4_DIR / "Fig13_overheating_warning_and_counterfactual_control.png",
        "Fig. 13. Engineering decision-support evaluation on 2024 blind test data: (a) M1 motor overheating "
        "early-warning F1 (≥ 60 °C) across 5–30 min lead times; (b) counterfactual 30-min what-if thermal-control "
        "trajectories on a real peak-heating excavation episode (65 °C intervention threshold); (c) mean 30-min M1 "
        "peak-temperature reduction across all sustained hot excavation anchors.",
    )

    # Table 6: Early-Warning F1 & Efficiency Summary (scrubbed ALL code names + 12 GBDTs (4×3)!)
    t6_rows: list[list[str]] = []
    sub_a15 = alarm[(alarm["component"] == "m1_motor") & (alarm["threshold_c"] == 60.0) & (alarm["horizon"] == 15)]
    sub_a30 = alarm[(alarm["component"] == "m1_motor") & (alarm["threshold_c"] == 60.0) & (alarm["horizon"] == 30)]
    t6_name_map = {
        "B0_Persistence": "Persistence (B0)",
        "B1_HGB": "HGB",
        "B2_GRU": "GRU",
        "B3_RevIN_GRU": "RevIN-GRU",
        "B5_TNN": "TNN",
        "M4_v3_KRTD_Net": "KRTD-Net (Pure)",
        "C0_TNN_Cond": "TNN-Cond",
        "C1_Cond_HGB": "Cond-HGB",
        "C2_Cond_GRU": "Cond-GRU",
        "M4_v3_KRTD_Net_Cond": "KRTD-Net (Cond.)",
    }
    param_lookup = {
        "B0_Persistence": "0",
        "B1_HGB": "12 GBDTs (4×3)",
        "B2_GRU": "~58,000",
        "B3_RevIN_GRU": f"{b_meta['models']['B3_RevIN_GRU']['n_params']:,}",
        "B5_TNN": f"{b_meta['models']['B5_TNN']['n_params']:,}",
        "M4_v3_KRTD_Net": f"{tot_params:,} ({phys_params:,} phys.)",
        "C0_TNN_Cond": f"{b_meta['models']['B5_TNN']['n_params']:,}",
        "C1_Cond_HGB": "12 GBDTs (4×3)",
        "C2_Cond_GRU": f"{b_meta['models']['C2_Cond_GRU']['n_params']:,}",
        "M4_v3_KRTD_Net_Cond": f"{phys_params:,} (zero retrain)",
    }
    t6_hi: set[int] = set()
    t6_order = [
        "B0_Persistence",
        "B1_HGB",
        "B2_GRU",
        "B3_RevIN_GRU",
        "B5_TNN",
        "M4_v3_KRTD_Net",
        "C0_TNN_Cond",
        "C1_Cond_HGB",
        "C2_Cond_GRU",
        "M4_v3_KRTD_Net_Cond",
    ]
    t6_pure_last_idx = -1
    for mk in t6_order:
        r15 = sub_a15[sub_a15["model"] == mk]
        r30 = sub_a30[sub_a30["model"] == mk]
        if r15.empty or r30.empty:
            continue
        r15, r30 = r15.iloc[0], r30.iloc[0]
        if "M4_v3" in mk:
            t6_hi.add(len(t6_rows))
        if r15["mode"] == "Pure":
            t6_pure_last_idx = len(t6_rows)
        t6_rows.append(
            [
                t6_name_map[mk],
                str(r15["mode"]),
                param_lookup.get(mk, "—"),
                f"{r15['precision']:.3f} / {r15['recall']:.3f}",
                f"{r15['f1']:.3f}",
                f"{r15['far_pct']:.2f}%",
                f"{r30['f1']:.3f}",
            ]
        )
    B_tbl(
        "Table 6. High-temperature early-warning performance (M1 Motor ≥ 60 °C) and parameter footprint on the 2024 blind test set.",
        ["Model", "Mode", "Parameters", "15m Prec. / Rec.", "15m F1", "15m FAR", "30m F1"],
        t6_rows,
        col_widths_mm=[34.0, 15.0, 39.0, 29.0, 18.0, 21.0, 18.0],
        numeric_cols={4, 5, 6},
        center_cols={1, 2, 3},
        highlight_rows=t6_hi,
        group_break_after_rows={t6_pure_last_idx} if t6_pure_last_idx >= 0 else None,
        font_size=8.2,
    )

    # 5. Discussion
    B_h1("5. Discussion")
    B_h2("5.1. Eliminating cross-period drift and anchor sign inversion")
    B_body(
        "Two methodological findings generalize broadly to physics-guided industrial forecasting. First, combining "
        "cooling-reference anchoring $b_p(t)$ with causal local increments $\\Delta_d x_j(k)$ removes cross-year DC "
        "shifts without distorting dynamical signs across the forecast anchor $t_0$. Whereas anchor-centered "
        "differences $x_j(s) - x_j(t_0)$ invert sign between historical conditioning and future rollout—causing "
        "negative neighbor weights and severe conditional divergence—causal local increments remain strictly "
        "time-translation invariant and recover physically positive heat-transfer associations. Second, decoupling "
        "the causal exogenous forecaster $E_\\psi$ from the shared physical operator $F_\\Theta$ via dual-mode "
        "consistency training resolves the fundamental tension between pure forecasting under unpredictable "
        "start–stop transitions and unbiased physical parameter identification for counterfactual simulation."
    )
    B_h2("5.2. Subsystem-dependent knowledge identifiability and engineering boundaries")
    B_body(
        "Our strictly $L_1$-budget-matched comparison of Formal KG (KRTD-Net), Matched-Uniform (M3), and 0%-overlap "
        "Disjoint-KG (M5) reveals an important boundary condition for knowledge-guided engineering informatics: "
        "prior knowledge delivers its strongest gains where equipment topology is fine-grained and adequately "
        "instrumented (such as the circumferential main-drive reducer ring around M3, where M2/M4 adjacency and "
        "lubrication pathways yield consistent Holm-corrected improvements), whereas lumped oil sumps integrating "
        "multiple unmeasured hydraulic branches show weaker sensitivity to static priors. Similarly, pure tabular "
        "models (HGB) and linear decomposition baselines (DLinear) remain strong benchmarks when only unconstrained "
        "historical regression is required, whereas KRTD-Net provides decisive advantages whenever interpretability, "
        "cross-year stability on lagged dynamics, and unified zero-retraining counterfactual simulation are required."
    )
    B_h2("5.3. Limitations and pathways toward multi-TBM digital-twin deployment")
    B_body(
        "Several limitations define clear avenues for future work. First, although our audit inspected multi-machine "
        "datasets across five TBMs, complete multi-subsystem thermal instrumentation over multi-year continuous "
        "operation was available only for TBM10; transferring the JSON-LD thermal-process ontology to shield TBMs "
        "and double-shield machines will test structural reusability across equipment architectures. Second, "
        "incorporating tunnel geological logs (rock mass class, overburden depth, ambient rock-mass temperature) "
        "and ring-by-ring excavation schedules into $E_\\psi$ can further reduce start–stop transition uncertainty "
        "and link equipment thermal load directly to ground conditions. Third, embedding KRTD-Net into closed-loop "
        "model predictive cooling control (MPC) represents a natural next step toward autonomous TBM thermal management."
    )

    # 6. Conclusions (P0 FIXED: accurate 5/15/30-min conditional ranking!)
    B_h1("6. Conclusions")
    B_body(
        f"This study proposed KRTD-Net, a knowledge-guided regime-aware thermal dynamics network for multi-system "
        f"TBM thermal state prediction and scenario simulation. A formal four-tier thermal-process knowledge graph "
        f"({kg_stats['n_entities']} entities, {kg_stats['n_relations']} relations) compiles deterministic pathways "
        f"into a continuous-time ZOH lumped-parameter operator ({phys_params:,} parameters) and guides sparse "
        f"sign-consistent causal-increment coupling. Decoupling a lightweight causal exogenous forecaster from the "
        f"shared physics operator via dual-mode consistency training enables real-time forecasting and controllable "
        f"what-if simulation from a single checkpoint without retraining."
    )
    B_body(
        f"Field evaluation on 995,386 audited TBM10 SCADA records across 120 blind 2024 test segments established "
        f"four conclusions: (1) KRTD-Net outperforms Persistence, GRU, and TNN across 5–30 min pure forecasting, "
        f"beats RevIN-GRU at 15–30 min, and attains lower macro MAE than HGB across all three horizons while "
        f"recovering physically positive couplings and empirical thermal time constants; (2) exact $L_1$-budget-matched "
        f"ablations confirm significant Holm-corrected gains of the formal knowledge prior over uniform (M3) and "
        f"disjoint (M5) controls on structurally well-instrumented main-drive dynamics; (3) controllable conditional "
        f"simulation reduces KRTD-Net macro RMSE by {gain_c15:.1f}% (15 min) and {gain_c30:.1f}% (30 min), ranking "
        f"first among all dual-mode physics variants at 5 and 15 min, matching TNN-Cond within {diff_tnnc_30:.3f} °C "
        f"at 30 min with lower transition MAE ({tmae_m4_c30:.4f} vs. {tmae_tnn_c30:.4f} °C), and outperforming "
        f"TNN-Cond (−{m3_gain_tnnc_30:.1f}%) and Cond-HGB (−{m3_gain_chgb_30:.1f}%) on the strongly lagged M3 "
        f"reducer; and (4) multi-threshold early-warning evaluation and counterfactual thermal-control simulations "
        f"demonstrate practical digital-twin decision value at {cpu_ms:.2f} ms CPU latency. Future work will extend "
        f"the ontology across multiple TBM fleets and couple thermal state evolution with geological conditions and "
        f"closed-loop cooling optimization."
    )

    # Standard Elsevier End Matter (retain submission placeholders per instructions)
    B_h1("CRediT authorship contribution statement")
    B_body(
        "Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, "
        "Writing – original draft, Writing – review & editing, Visualization, Supervision: "
        "[To be assigned per author order upon submission]."
    )

    B_h1("Declaration of competing interest")
    B_body(
        "The authors declare that they have no known competing financial interests or personal relationships "
        "that could have appeared to influence the work reported in this paper."
    )

    B_h1("Data availability")
    B_body(
        "The formal TBM10 thermal-process knowledge graph (JSON-LD), experimental scripts, model checkpoints, "
        "and aggregated evaluation metrics will be made publicly available upon publication. Raw project SCADA "
        "logs are subject to engineering project confidentiality agreements and may be requested from the "
        "corresponding author upon reasonable academic inquiry."
    )

    B_h1("Declaration of generative AI and AI-assisted technologies in the writing process")
    B_body(
        "During the preparation of this work the authors used AI-assisted tools for language polishing and code "
        "verification. After using these tools, the authors reviewed and edited all content as needed and take "
        "full responsibility for the content of the published article."
    )

    # -------------------------------------------------------------------------
    # Execute Two-Pass Strict First-Appearance Citation Renumbering
    # -------------------------------------------------------------------------
    old_to_new, ordered_refs = _collect_and_renumber(blocks)

    # -------------------------------------------------------------------------
    # Render Word Document (A4, Clean Elsevier Margins & Typography)
    # -------------------------------------------------------------------------
    doc = Document()
    for sec in doc.sections:
        sec.page_width = Mm(PAGE_W_MM)
        sec.page_height = Mm(PAGE_H_MM)
        sec.top_margin = Mm(MARGIN_TB_MM)
        sec.bottom_margin = Mm(MARGIN_TB_MM)
        sec.left_margin = Mm(MARGIN_LR_MM)
        sec.right_margin = Mm(MARGIN_LR_MM)

    # Set default Normal font
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(10.5)

    # Title + Author/Affiliation placeholders
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_title.paragraph_format.space_after = Pt(6)
    rt = p_title.add_run(
        "Multi-system thermal state prediction for tunnel boring machines via knowledge-guided "
        "regime-aware dynamics modeling"
    )
    rt.bold = True
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(15.5)
    rt.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    add_body(doc, "Author Name(s) [Author List for Submission]", space_after=2)
    add_body(doc, "Affiliation(s), Address, Email [Affiliation Details for Submission]", space_after=8)

    # Emit all blocks
    for blk in blocks:
        kind = blk["kind"]
        if kind == "h1":
            add_heading_1(doc, blk["text"])
        elif kind == "h2":
            add_heading_2(doc, blk["text"])
        elif kind == "body":
            add_body(doc, blk["text"], bold_prefix=blk.get("bold_prefix"), space_after=blk.get("space_after", 5.0))
        elif kind == "bullet":
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.12
            add_rich_runs(p, blk["text"], font_size=10.0)
        elif kind == "eq":
            add_omml_equation(doc, blk["omml"], blk["num"])
        elif kind == "figure":
            add_figure(doc, blk["path"], blk["caption"], width_mm=FIG_W_MM)
        elif kind == "table":
            add_table(
                doc,
                blk["title"],
                blk["headers"],
                blk["rows"],
                col_widths_mm=blk["col_widths_mm"],
                numeric_cols=blk.get("numeric_cols"),
                center_cols=blk.get("center_cols"),
                highlight_rows=blk.get("highlight_rows"),
                group_break_after_rows=blk.get("group_break_after_rows"),
                font_size=blk.get("font_size", 8.4),
            )

    # References section
    add_heading_1(doc, "References")
    for ref in ordered_refs:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(2.5)
        p.paragraph_format.line_spacing = 1.08
        p.paragraph_format.left_indent = Mm(8.5)
        p.paragraph_format.first_line_indent = Mm(-8.5)
        r = p.add_run(ref)
        r.font.name = "Times New Roman"
        r.font.size = Pt(9.0)

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    print(f"[build_manuscript_v6] Successfully generated {OUT_DOCX} ({OUT_DOCX.stat().st_size / 1024:.1f} KB)")

    # Print Old -> New Citation Renumbering Map
    print("\n=== Citation Renumbering Map (Old v5 -> New v6, First-Appearance Order) ===")
    new_to_old = {v: k for k, v in old_to_new.items()}
    for nid in range(1, len(ORIG_REFERENCES) + 1):
        oid = new_to_old[nid]
        short_ref = ORIG_REFERENCES[oid][:78] + "..."
        print(f"  [{oid:2d}] -> [{nid:2d}]  {short_ref}")


if __name__ == "__main__":
    main()
