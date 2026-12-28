"""Generate 3 publication-grade vector PDF figures for Paper X using pure Python PDF 1.4."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import relativistic_keldysh_chem as rkc  # noqa: E402

PAPER_DIR = ROOT / "paper"
RES_DIR = ROOT / "results"


class PDFCanvas:
    """Minimal zero-dependency vector PDF 1.4 canvas (Helvetica / Helvetica-Bold)."""

    def __init__(self, width: float, height: float) -> None:
        self.w = width
        self.h = height
        self.cmds: list[str] = []

    @staticmethod
    def _esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    def set_stroke(self, r: float, g: float, b: float, lw: float = 1.0) -> None:
        self.cmds.append(f"{r:.3f} {g:.3f} {b:.3f} RG {lw:.2f} w")

    def set_fill(self, r: float, g: float, b: float) -> None:
        self.cmds.append(f"{r:.3f} {g:.3f} {b:.3f} rg")

    def set_dash(self, dash: str = "") -> None:
        self.cmds.append(f"[{dash}] 0 d")

    def line(self, x1: float, y1: float, x2: float, y2: float) -> None:
        self.cmds.append(f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")

    def polyline(self, pts: list[tuple[float, float]]) -> None:
        if len(pts) < 2:
            return
        seg = [f"{pts[0][0]:.2f} {pts[0][1]:.2f} m"]
        for x, y in pts[1:]:
            seg.append(f"{x:.2f} {y:.2f} l")
        seg.append("S")
        self.cmds.append(" ".join(seg))

    def rect(self, x: float, y: float, w: float, h: float, fill: bool = False, stroke: bool = True) -> None:
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.cmds.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re {op}")

    def circle(self, cx: float, cy: float, r: float, fill: bool = True, stroke: bool = True) -> None:
        k = 0.55228475 * r
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.cmds.append(
            f"{cx + r:.2f} {cy:.2f} m "
            f"{cx + r:.2f} {cy + k:.2f} {cx + k:.2f} {cy + r:.2f} {cx:.2f} {cy + r:.2f} c "
            f"{cx - k:.2f} {cy + r:.2f} {cx - r:.2f} {cy + k:.2f} {cx - r:.2f} {cy:.2f} c "
            f"{cx - r:.2f} {cy - k:.2f} {cx - k:.2f} {cy - r:.2f} {cx:.2f} {cy - r:.2f} c "
            f"{cx + k:.2f} {cy - r:.2f} {cx + r:.2f} {cy - k:.2f} {cx + r:.2f} {cy:.2f} c {op}"
        )

    def text(
        self,
        x: float,
        y: float,
        s: str,
        size: float = 8.5,
        bold: bool = False,
        align: str = "left",
        rotate: float = 0.0,
    ) -> None:
        font = "F2" if bold else "F1"
        est_w = len(s) * size * 0.50
        dx = -est_w if align == "right" else (-0.5 * est_w if align == "center" else 0.0)
        if abs(rotate) < 1e-3:
            self.cmds.append(f"BT /{font} {size:.1f} Tf 1 0 0 1 {x + dx:.2f} {y:.2f} Tm ({self._esc(s)}) Tj ET")
        else:
            rad = math.radians(rotate)
            c, sn = math.cos(rad), math.sin(rad)
            self.cmds.append(
                f"BT /{font} {size:.1f} Tf {c:.4f} {sn:.4f} {-sn:.4f} {c:.4f} "
                f"{x + dx * c:.2f} {y + dx * sn:.2f} Tm ({self._esc(s)}) Tj ET"
            )

    def save(self, path: Path) -> None:
        stream = ("\n".join(self.cmds) + "\n").encode("latin-1")
        objs = [
            b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
            b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
            f"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w:.1f} {self.h:.1f}] "
            f"/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >> endobj\n".encode(),
            b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
            b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >> endobj\n",
            f"6 0 obj << /Length {len(stream)} >> stream\n".encode() + stream + b"endstream endobj\n",
        ]
        out = bytearray(b"%PDF-1.4\n")
        offsets = [0]
        for o in objs:
            offsets.append(len(out))
            out.extend(o)
        xref_pos = len(out)
        out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode())
        out.extend(
            f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(out))


def draw_axes(
    c: PDFCanvas,
    x0: float,
    y0: float,
    pw: float,
    ph: float,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    xticks: list[float],
    yticks: list[float],
    xlabel: str,
    ylabel: str,
    title: str,
    xtick_labels: list[str] | None = None,
) -> tuple:
    def mx(x: float) -> float:
        return x0 + (x - xmin) / (xmax - xmin) * pw

    def my(y: float) -> float:
        return y0 + (y - ymin) / (ymax - ymin) * ph

    c.set_fill(0.99, 0.99, 0.995)
    c.set_stroke(0.2, 0.2, 0.25, 0.9)
    c.rect(x0, y0, pw, ph, fill=True, stroke=True)

    # Grid lines & ticks
    c.set_stroke(0.88, 0.88, 0.90, 0.5)
    for xt in xticks:
        gx = mx(xt)
        c.line(gx, y0, gx, y0 + ph)
    for yt in yticks:
        gy = my(yt)
        c.line(x0, gy, x0 + pw, gy)

    c.set_stroke(0.2, 0.2, 0.25, 0.9)
    c.set_fill(0.1, 0.1, 0.15)
    for i, xt in enumerate(xticks):
        gx = mx(xt)
        c.line(gx, y0, gx, y0 - 3.5)
        lbl = xtick_labels[i] if xtick_labels is not None else f"{xt:g}"
        c.text(gx, y0 - 12.0, lbl, size=7.5, align="center")
    for yt in yticks:
        gy = my(yt)
        c.line(x0, gy, x0 - 3.5, gy)
        c.text(x0 - 6.0, gy - 2.5, f"{yt:g}", size=7.5, align="right")

    c.text(x0 + 0.5 * pw, y0 - 25.0, xlabel, size=8.5, bold=True, align="center")
    c.text(x0 - 31.0, y0 + 0.5 * ph, ylabel, size=8.5, bold=True, align="center", rotate=90.0)
    c.text(x0 + 0.5 * pw, y0 + ph + 8.0, title, size=9.0, bold=True, align="center")
    return mx, my


def make_fig1() -> None:
    exp01 = json.loads((RES_DIR / "01_so_kna_validation_and_suncat_derivation.json").read_text())
    c = PDFCanvas(540.0, 230.0)

    # Panel (a): Parity plot on N=20 SUNCAT (111)+(211)
    mx, my = draw_axes(
        c, 48, 36, 205, 165, -1.0, 1.5, -1.0, 1.5,
        [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5], [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5],
        "Microscopic SO-KNA Prediction (eV)", "SUNCAT RPBE E_OH Proxy (eV)",
        "(a) N=20 Unseen SUNCAT Surfaces (dBIC = +14.68)",
    )
    # 1:1 line
    c.set_stroke(0.45, 0.45, 0.5, 0.9)
    c.set_dash("3 2")
    c.line(mx(-1.0), my(-1.0), mx(1.5), my(1.5))
    c.set_dash("")

    beta_m4 = exp01["suncat_20_audit"]["M4_Classical_plus_SO_KNA_microscopic"]["coeffs"]
    for d in exp01["suncat_surface_details"]:
        yhat = beta_m4[0] + beta_m4[1] * d["dft_e_co"] + beta_m4[2] * d["kna_so_oh"]
        px, py = mx(yhat), my(d["dft_e_oh"])
        if d["facet"] == "111":
            c.set_fill(0.12, 0.36, 0.78)
            c.set_stroke(0.05, 0.15, 0.40, 0.7)
            c.circle(px, py, 3.3, fill=True, stroke=True)
        else:
            c.set_fill(0.84, 0.28, 0.14)
            c.set_stroke(0.45, 0.12, 0.05, 0.7)
            c.rect(px - 3.0, py - 3.0, 6.0, 6.0, fill=True, stroke=True)
        if d["metal"] in ("Au", "Ag", "Pt", "Ir", "Re"):
            c.set_fill(0.15, 0.15, 0.2)
            c.text(px + 4.5, py - 2.0, f"{d['metal']}({d['facet']})", size=6.0)

    # Legend box
    c.set_fill(0.12, 0.36, 0.78)
    c.circle(mx(-0.85), my(1.32), 3.0, fill=True, stroke=False)
    c.set_fill(0.1, 0.1, 0.15)
    c.text(mx(-0.76), my(1.29), "(111) CN=9 (RMS 0.18 eV)", size=6.8)
    c.set_fill(0.84, 0.28, 0.14)
    c.rect(mx(-0.88), my(1.13) - 2.8, 5.6, 5.6, fill=True, stroke=False)
    c.set_fill(0.1, 0.1, 0.15)
    c.text(mx(-0.76), my(1.10), "(211) CN=7 (RMS 0.26 eV)", size=6.8)
    c.text(mx(-0.88), my(0.92), "All 20: 0.228 eV vs 0.355 Cl.", size=6.6, bold=True)

    # Panel (b): Microscopic Step-Edge Quenching (111 -> 100 -> 211)
    mx2, my2 = draw_axes(
        c, 312, 36, 205, 165, 6.6, 9.4, -0.05, 1.05,
        [7.0, 8.0, 9.0], [0.0, 0.25, 0.50, 0.75, 1.0],
        "Surface Coordination Number CN", "5d - 4d E_OH Contrast (eV)",
        "(b) Microscopic CN-d-Hole Step Quenching",
        xtick_labels=["7 (211)", "8 (100)", "9 (111)"],
    )
    palette = {
        "Ag->Au": (0.85, 0.58, 0.05),
        "Pd->Pt": (0.12, 0.42, 0.78),
        "Rh->Ir": (0.78, 0.22, 0.18),
        "Ru->Os": (0.18, 0.58, 0.32),
    }
    for row in exp01["step_edge_quenching"]:
        pair = row["pair"]
        col = palette[pair]
        pts = [
            (mx2(9.0), my2(row["facets"]["111"]["dE_OH_5d_minus_4d_ev"])),
            (mx2(8.0), my2(row["facets"]["100"]["dE_OH_5d_minus_4d_ev"])),
            (mx2(7.0), my2(row["facets"]["211"]["dE_OH_5d_minus_4d_ev"])),
        ]
        c.set_stroke(*col, 1.8)
        c.polyline(pts)
        c.set_fill(*col)
        for px, py in pts:
            c.circle(px, py, 3.2, fill=True, stroke=False)
        c.text(mx2(7.08), pts[-1][1] + (5.0 if pair != "Ru->Os" else -8.0), f"{pair} (h_d={row['h_d']:.1f})", size=6.8, bold=True)

    c.set_fill(0.35, 0.25, 0.0)
    c.text(mx2(8.0), my2(0.84), "Closed d10: 100% step-immune (-0.002 eV)", size=6.5, align="center")
    c.save(PAPER_DIR / "fig1_so_kna_suncat_and_step_quenching.pdf")


def make_fig2() -> None:
    exp01 = json.loads((RES_DIR / "01_so_kna_validation_and_suncat_derivation.json").read_text())
    exp02 = json.loads((RES_DIR / "02_saa_finite_bandwidth_sabatier_wall.json").read_text())
    c = PDFCanvas(540.0, 230.0)

    # Panel (a): Spin-Orbit Fano Doublet Fission in Pt(111) vs Pt@Ag(111) vs Au@Ag(111)
    mx, my = draw_axes(
        c, 48, 36, 205, 165, -6.5, 1.5, 0.0, 0.95,
        [-6, -4, -2, 0], [0.0, 0.3, 0.6, 0.9],
        "Energy Relative to E_F (eV)", "Projected d-DOS rho_d (eV^-1)",
        "(a) Spin-Orbit Fano Doublet Fission in 5d SAAs",
    )
    w_grid = np.linspace(-6.5, 1.5, 400)
    # Fermi level line
    c.set_stroke(0.35, 0.35, 0.4, 0.8)
    c.set_dash("3 2")
    c.line(mx(0.0), my(0.0), mx(0.0), my(0.95))
    c.set_dash("")

    xi_pt = exp01["dks_metals"]["Pt"]["xi_d_ev"]
    xi_au = exp01["dks_metals"]["Au"]["xi_d_ev"]
    curves = [
        ("Bulk Pt(111) R_SO=0.23", rkc.SpinOrbitBand(-2.25, 5.20, xi_pt, 0.90, 1.077), (0.35, 0.35, 0.40)),
        ("Pt@Ag(111) R_SO=1.13", rkc.SpinOrbitBand(-1.05, 1.04, xi_pt, 0.95, 1.077), (0.12, 0.38, 0.80)),
        ("Au@Ag(111) R_SO=1.39", rkc.SpinOrbitBand(-3.86, 0.98, xi_au, 1.00, 1.077), (0.85, 0.50, 0.08)),
    ]
    for idx_c, (lbl, band, col) in enumerate(curves):
        dos = band.dos(w_grid)
        pts = [(mx(float(x)), my(min(0.93, float(y)))) for x, y in zip(w_grid, dos)]
        c.set_stroke(*col, 1.6)
        c.polyline(pts)
        c.set_fill(*col)
        c.text(mx(-6.2), my(0.86 - 0.095 * idx_c), lbl, size=6.7, bold=True)
    c.set_fill(0.1, 0.1, 0.15)
    c.text(mx(0.15), my(0.85), "E_F", size=7.0, bold=True)

    # Panel (b): *OOH vs *OH Scaling Wall (Pure Metals vs Single-Site SAA vs Dual-Site SAA)
    mx2, my2 = draw_axes(
        c, 312, 36, 205, 165, -0.4, 1.8, 2.7, 5.1,
        [-0.4, 0.0, 0.4, 0.8, 1.2, 1.6], [2.8, 3.4, 4.0, 4.6, 5.0],
        "dG_*OH (eV)", "dG_*OOH (eV)",
        "(b) 3.20 eV Wall: Pure Metals vs. SAA Bounds",
    )
    # 3.20 eV universal wall line & ideal 2.46 eV thermodynamic line
    c.set_stroke(0.25, 0.25, 0.3, 1.0)
    c.set_dash("4 2")
    c.line(mx2(-0.4), my2(2.80), mx2(1.8), my2(5.00))
    c.set_stroke(0.15, 0.62, 0.30, 0.9)
    c.set_dash("2 2")
    c.line(mx2(0.25), my2(2.71), mx2(1.8), my2(4.26))
    c.set_dash("")

    # Pure metals (blue circles)
    for m in exp02["pure_metal_summary"]["metals"]:
        px, py = mx2(m["dg_oh_ev"]), my2(m["dg_ooh_ev"])
        if -0.4 <= m["dg_oh_ev"] <= 1.8 and 2.7 <= m["dg_ooh_ev"] <= 5.1:
            c.set_fill(0.14, 0.40, 0.80)
            c.circle(px, py, 2.8, fill=True, stroke=False)
            if m["metal"] in ("Pt", "Au", "Ir", "Ru"):
                c.set_fill(0.1, 0.1, 0.2)
                c.text(px + 4.0, py - 2.0, m["metal"], size=6.2)

    # Highlight single-site electronic SAAs (orange squares) & dual-site Cu-host SAAs (green diamonds/circles)
    for s in exp02["saa_36_matrix"]:
        if -0.35 <= s["dg_oh_ev"] <= 1.75:
            px, py = mx2(s["dg_oh_ev"]), my2(s["dg_ooh_elec_ev"])
            if 2.75 <= s["dg_ooh_elec_ev"] <= 5.05:
                c.set_fill(0.88, 0.42, 0.12)
                c.rect(px - 2.0, py - 2.0, 4.0, 4.0, fill=True, stroke=False)
            if s["host"] == "Cu":
                py_d = my2(s["dg_oh_ev"] + s["diff_dual_site_ev"])
                if 2.75 <= (s["dg_oh_ev"] + s["diff_dual_site_ev"]) <= 5.05:
                    c.set_fill(0.12, 0.62, 0.28)
                    c.circle(px, py_d, 2.6, fill=True, stroke=False)
                    if s["catalyst"] in ("Pd@Cu(111)", "Au@Cu(111)"):
                        c.set_fill(0.05, 0.35, 0.15)
                        c.text(px + 4.0, py_d - 6.0, s["catalyst"].replace("(111)", ""), size=6.2, bold=True)

    c.set_fill(0.2, 0.2, 0.25)
    c.text(mx2(-0.32), my2(4.88), "Pure (111): 3.27 +/- 0.07 eV", size=6.5, bold=True)
    c.set_fill(0.80, 0.35, 0.08)
    c.text(mx2(-0.32), my2(4.68), "1-Site SAA: >= 3.21 eV (Thm A)", size=6.5, bold=True)
    c.set_fill(0.10, 0.52, 0.22)
    c.text(mx2(-0.32), my2(4.48), "Dual-Site Cu SAA: 2.97-3.02 eV", size=6.5, bold=True)
    c.text(mx2(0.85), my2(2.86), "Ideal 2.46 eV", size=6.3)
    c.save(PAPER_DIR / "fig2_saa_doublet_fission_and_sabatier_wall.pdf")


def make_fig3() -> None:
    exp03 = json.loads((RES_DIR / "03_dks_qed_superheavy_au111_adsorption.json").read_text())
    elems = exp03["elements"]
    p6 = [e for e in elems if e["period"] == 6]
    p7 = [e for e in elems if e["period"] == 7]
    c = PDFCanvas(540.0, 230.0)

    # Panel (a): Au(111) Adsorption Enthalpy across Groups 12-18 (P6 cal vs P7 100% blind)
    mx, my = draw_axes(
        c, 48, 36, 215, 165, 11.5, 18.5, 0.0, 310.0,
        [12, 13, 14, 15, 16, 17, 18], [0, 50, 100, 150, 200, 250, 300],
        "Periodic Group (12 -> 18)", "-Delta H_ads on Au(111) (kJ/mol)",
        "(a) Period 6 (Cal.) vs. 100% Blind Period 7 (Cn-Og)",
    )

    # Plot P6 (grey dashed) & P7 lit band (shaded error bars) + P7 blind DKS+QED+SO-KNA (red solid)
    p6_pts = [(mx(e["group"]), my(e["dh_au_qed_kj"])) for e in p6]
    c.set_stroke(0.42, 0.46, 0.54, 1.3)
    c.set_dash("3 2")
    c.polyline(p6_pts)
    c.set_dash("")
    for e in p6:
        px, py = mx(e["group"]), my(e["dh_au_qed_kj"])
        c.set_fill(0.42, 0.46, 0.54)
        c.circle(px, py, 2.7, fill=True, stroke=False)
        # Literature marker for P6
        c.set_stroke(0.25, 0.25, 0.30, 0.8)
        c.circle(mx(e["group"]), my(e["dh_au_lit_kj"]), 3.5, fill=False, stroke=True)

    # P7 literature range bars
    for e in p7:
        gx = mx(e["group"])
        y_lo, y_hi = my(e["dh_au_range_kj"][0]), my(e["dh_au_range_kj"][1])
        c.set_fill(0.92, 0.80, 0.78)
        c.set_stroke(0.75, 0.42, 0.38, 0.8)
        c.rect(gx - 5.5, y_lo, 11.0, max(3.0, y_hi - y_lo), fill=True, stroke=True)

    p7_pts = [(mx(e["group"]), my(e["dh_au_qed_kj"])) for e in p7]
    c.set_stroke(0.82, 0.16, 0.14, 2.0)
    c.polyline(p7_pts)
    for e in p7:
        px, py = mx(e["group"]), my(e["dh_au_qed_kj"])
        c.set_fill(0.82, 0.16, 0.14)
        c.circle(px, py, 3.4, fill=True, stroke=False)
        dy_txt = -11.0 if e["symbol"] in ("Cn", "Fl", "Og") else 7.0
        c.set_fill(0.55, 0.05, 0.05)
        c.text(px, py + dy_txt, e["symbol"], size=7.0, bold=True, align="center")

    c.set_fill(0.30, 0.34, 0.40)
    c.text(mx(12.2), my(288), "Dashed: P6 (Hg-Rn, Cal.)", size=6.5, bold=True)
    c.set_fill(0.82, 0.16, 0.14)
    c.text(mx(12.2), my(268), "Solid: P7 (Cn-Og, 100% Blind)", size=6.5, bold=True)
    c.set_fill(0.55, 0.25, 0.22)
    c.text(mx(12.2), my(248), "Boxes: Exp./Periodic-DFT Range", size=6.3)

    # Panel (b): Au(111) vs SiO2 GSI/TASCA Deposition Temperature T_dep (K) for Cn-Og
    mx2, my2 = draw_axes(
        c, 318, 36, 200, 165, 11.4, 18.6, 0.0, 950.0,
        [12, 13, 14, 15, 16, 17, 18], [0, 200, 400, 600, 800],
        "Superheavy Element (Z = 112-118)", "TASCA Deposition Temp. T_dep (K)",
        "(b) Cryodetector T_dep: Au(111) vs. SiO2",
        xtick_labels=["Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"],
    )
    # Room temperature dashed line (300 K)
    c.set_stroke(0.3, 0.3, 0.35, 0.8)
    c.set_dash("3 2")
    c.line(mx2(11.4), my2(300.0), mx2(18.6), my2(300.0))
    c.set_dash("")
    c.set_fill(0.3, 0.3, 0.35)
    c.text(mx2(18.45), my2(315.0), "300 K", size=6.5, align="right")

    for e in p7:
        gx = mx2(e["group"])
        # Au(111) bar (gold)
        h_au = my2(min(940.0, e["t_dep_au_qed_k"])) - my2(0.0)
        c.set_fill(0.86, 0.62, 0.12)
        c.set_stroke(0.52, 0.36, 0.04, 0.7)
        c.rect(gx - 8.5, my2(0.0), 8.0, h_au, fill=True, stroke=True)
        # SiO2 bar (slate blue)
        h_si = my2(min(940.0, e["dh_sio2_qed_kj"] / 0.235)) - my2(0.0)
        c.set_fill(0.28, 0.50, 0.76)
        c.set_stroke(0.14, 0.28, 0.48, 0.7)
        c.rect(gx + 0.5, my2(0.0), 8.0, h_si, fill=True, stroke=True)

    c.set_fill(0.75, 0.50, 0.05)
    c.rect(mx2(11.7), my2(865), 8.0, 6.0, fill=True, stroke=False)
    c.set_fill(0.1, 0.1, 0.15)
    c.text(mx2(12.2), my2(863), "Au(111) detector", size=6.6, bold=True)
    c.set_fill(0.28, 0.50, 0.76)
    c.rect(mx2(11.7), my2(790), 8.0, 6.0, fill=True, stroke=False)
    c.set_fill(0.1, 0.1, 0.15)
    c.text(mx2(12.2), my2(788), "SiO2 (quartz)", size=6.6, bold=True)
    c.save(PAPER_DIR / "fig3_dks_qed_superheavy_au111_adsorption.pdf")


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated all 3 vector PDF figures in paper/.")


if __name__ == "__main__":
    main()
