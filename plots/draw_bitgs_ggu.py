#!/usr/bin/env python3
"""Draw the SCARF GGU Array (x32 PEs) & R_Regs Bypass microarchitecture diagram
strictly in the visual style of BitGS (MICRO '27 Figs. 5-7):
  - Serif (Times/DejaVu Serif) typography, crisp 0.7-1.0pt dark borders
  - High-density pastel functional containers (#DCEAFB, #E2F0D9, #FFF2CC, #FCE4D6, #EAE2F8)
  - Explicit register/bit-field tables, SRAM bank grids, trapezoid MUXes, circle ALU icons
  - Compact top horizontal signal-type legend bar and orthogonal color-coded routing
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle, Circle, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
OUT_PNG = ROOT / "docs" / "diagrams" / "ggu_pipeline.png"
OUT_PDF = ROOT / "docs" / "diagrams" / "ggu_pipeline.pdf"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#222222",
})

# BitGS pastel palette
C_BLUE   = "#DCEAFB"
C_BLUE_H = "#BDD7EE"
C_GREEN  = "#E2F0D9"
C_GRN_H  = "#C5E0B4"
C_CREAM  = "#FFF2CC"
C_CRM_H  = "#FFE699"
C_PEACH  = "#FCE4D6"
C_PCH_H  = "#F8CBAD"
C_LAV    = "#EAE2F8"
C_LAV_H  = "#D5C6F0"
C_ROSE   = "#F8CECC"
C_GRAY   = "#F2F2F2"
C_WHITE  = "#FFFFFF"

# Signal colors (BitGS Fig. 5/6/7 convention)
S_DATA   = "#1D5CA8"  # Blue: Dataflow
S_BYPASS = "#C02929"  # Crimson: R_Regs bypass / critical path
S_CTRL   = "#2B7A3B"  # Green: Control / dispatch
S_BUS    = "#1A1A1A"  # Black thick: 256b AXI4 / SRAM bus


def box(ax, x, y, w, h, fc=C_WHITE, ec="#222222", lw=0.85, ls="-", r=0.0, z=2):
    if r > 0:
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                           facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z)
    else:
        p = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z)
    ax.add_patch(p)
    return p


def hdr_box(ax, x, y, w, h, title, fc=C_WHITE, hfc=C_GRAY, hh=0.38, fs=8.2, ec="#222222", lw=0.85, z=2):
    box(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, z=z)
    box(ax, x, y + h - hh, w, hh, fc=hfc, ec=ec, lw=lw * 0.85, z=z + 0.2)
    ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center",
            fontsize=fs, fontweight="bold", color="#111111", zorder=z + 0.5)


def txt(ax, x, y, s, fs=7.2, fw="normal", ha="center", va="center", color="#111111", z=5):
    ax.text(x, y, s, ha=ha, va=va, fontsize=fs, fontweight=fw, color=color, zorder=z)


def arrow(ax, x0, y0, x1, y1, col=S_DATA, lw=1.05, ls="-", ms=7.5, z=6, style="-|>"):
    a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms,
                        color=col, linewidth=lw, linestyle=ls, zorder=z,
                        shrinkA=0, shrinkB=0)
    ax.add_patch(a)


def poly_arrow(ax, pts, col=S_DATA, lw=1.05, ls="-", ms=7.5, z=6):
    for (x0, y0), (x1, y1) in zip(pts[:-2], pts[1:-1]):
        ax.plot([x0, x1], [y0, y1], color=col, linewidth=lw, linestyle=ls, zorder=z, solid_capstyle="butt")
    arrow(ax, pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], col=col, lw=lw, ls=ls, ms=ms, z=z)


def op_circ(ax, cx, cy, label, r=0.14, fc=C_WHITE, ec="#222222", fs=7.5, z=5):
    c = Circle((cx, cy), r, facecolor=fc, edgecolor=ec, linewidth=0.75, zorder=z)
    ax.add_patch(c)
    txt(ax, cx, cy - 0.01, label, fs=fs, fw="bold", z=z + 0.3)


def draw_table(ax, x, y, w, h, headers, rows, hfc=C_CRM_H, rfc=C_WHITE, col_ratios=None, fs=6.4, z=3):
    n_cols = len(headers)
    if col_ratios is None:
        col_ratios = [1.0 / n_cols] * n_cols
    n_rows = len(rows) + 1
    rh = h / n_rows
    # Header
    cx = x
    for i, hdr in enumerate(headers):
        cw = w * col_ratios[i]
        box(ax, cx, y + h - rh, cw, rh, fc=hfc, ec="#333333", lw=0.6, z=z)
        txt(ax, cx + cw / 2, y + h - rh / 2, hdr, fs=fs, fw="bold", z=z + 0.3)
        cx += cw
    # Body rows
    for r_idx, rvals in enumerate(rows):
        ry = y + h - (r_idx + 2) * rh
        cx = x
        for i, val in enumerate(rvals):
            cw = w * col_ratios[i]
            fc_cell = rfc if isinstance(rfc, str) else rfc[r_idx % len(rfc)]
            box(ax, cx, ry, cw, rh, fc=fc_cell, ec="#444444", lw=0.55, z=z)
            txt(ax, cx + cw / 2, ry + rh / 2, val, fs=fs - 0.2, z=z + 0.3)
            cx += cw


def main():
    fig, ax = plt.subplots(figsize=(13.5, 5.15), dpi=300)
    ax.set_xlim(0, 16.0)
    ax.set_ylim(0, 6.1)
    ax.axis("off")

    # ── Outer BitGS-style container frame ──
    box(ax, 0.08, 0.08, 15.84, 5.94, fc="#FCFCFC", ec="#1A1A1A", lw=1.15, z=0)

    # Top title banner + compact horizontal legend (BitGS Fig. 5/6 style)
    box(ax, 0.08, 5.60, 15.84, 0.42, fc="#F0F3F8", ec="#1A1A1A", lw=1.0, z=1)
    txt(ax, 0.22, 5.81, "GGU Array Architecture (×32 PEs) with R_Regs Rotation Bypass & SRAM-Backed Tile Overlap",
        fs=9.3, fw="bold", ha="left", z=5)

    # Legend items (top right inside header bar)
    leg_items = [
        (10.15, S_DATA,   1.2, "-", "Geometry / Dataflow"),
        (11.88, S_BYPASS, 1.3, "-", r"$R_{\mathrm{Regs}}$ Bypass"),
        (13.22, S_CTRL,   1.1, "-", "Dispatch / Ctrl"),
        (14.55, S_BUS,    1.7, "-", "256b AXI4"),
    ]
    for lx, col, lw, ls, lbl in leg_items:
        arrow(ax, lx, 5.81, lx + 0.36, 5.81, col=col, lw=lw, ls=ls, ms=6.5, z=6)
        txt(ax, lx + 0.42, 5.81, lbl, fs=6.9, ha="left", z=6)

    # ═══════════════════════════════════════════════════════════════
    # ZONE 1 (LEFT): Decoupled Tile Handoff & Descriptor SRAM (x=0.22..3.65)
    # ═══════════════════════════════════════════════════════════════
    hdr_box(ax, 0.22, 0.22, 3.40, 5.24, "Decoupled Tile Handoff & Dispatch",
            fc="#F7FAFE", hfc=C_BLUE_H, hh=0.34, fs=8.0, z=1.5)

    # Input from TileEngine (S3)
    box(ax, 0.34, 4.54, 3.16, 0.48, fc=C_GREEN, ec="#2B7A3B", lw=0.8, z=2.5)
    txt(ax, 1.92, 4.86, "From TileEngine (SAES Retained Primitives)", fs=6.9, fw="bold", color="#184D23", z=3)
    txt(ax, 1.92, 4.66, r"L0: 4 | L1: 8 | Full: 16 Gaussians/tile (1 desc/cyc)", fs=6.3, z=3)

    # Job Header FIFO (4x47b)
    hdr_box(ax, 0.34, 3.14, 3.16, 1.18, "Job Header Queue (4 × 47b FFs)",
            fc=C_WHITE, hfc=C_GRN_H, hh=0.28, fs=7.1, z=2.5)
    draw_table(ax, 0.42, 3.22, 3.00, 0.78,
               headers=["Slot", "#G", "SH", "outAddr", "Base"],
               rows=[
                   ["J0 (act)", "4", "2", "0x4000", "0"],
                   ["J1 (ovl)", "16", "2", "0x4180", "16"],
               ],
               hfc=C_CRM_H, rfc=[C_BLUE, C_WHITE],
               col_ratios=[0.24, 0.12, 0.12, 0.34, 0.18], fs=6.1, z=3)

    # Descriptor SRAM (64 x 597b = 4-Tile Ring)
    hdr_box(ax, 0.34, 1.38, 3.16, 1.56, "Descriptor SRAM (64 × 597b, 4-Tile Ring)",
            fc=C_WHITE, hfc=C_BLUE_H, hh=0.28, fs=7.0, z=2.5)
    draw_table(ax, 0.42, 1.82, 3.00, 0.76,
               headers=["x, y (20b)", "d (Q8.8)", "s, q (112b)", r"$\alpha$, SH$_{0..2}$ (448b)"],
               rows=[
                   ["Tile 0", "d_0", "s_0, q_0", "o_0, SH(27×16b)"],
                   ["Tile 1", "d_1", "s_1, q_1", "o_1, SH(27×16b)"],
               ],
               hfc=C_PEACH, rfc=[C_WHITE, "#F4F8FD"],
               col_ratios=[0.20, 0.17, 0.25, 0.38], fs=5.8, z=3)
    txt(ax, 1.92, 1.58, "10 × TSMC28 DP-SRAM (256×64) • 1-cyc Pipe Isolation", fs=5.9, color="#333333", z=3.5)

    # Round-Robin Dispatcher + Camera Intrinsics/Extrinsics Regs
    box(ax, 0.34, 0.34, 1.56, 0.86, fc=C_CREAM, ec="#222222", lw=0.75, z=2.5)
    txt(ax, 1.12, 1.02, "RR Dispatcher", fs=6.9, fw="bold", z=3)
    txt(ax, 1.12, 0.78, r"$\mathrm{lane}=(b+i)\;\mathrm{mod}\;32$", fs=6.2, z=3)
    txt(ax, 1.12, 0.52, "Active PE Strobe", fs=6.0, color="#444444", z=3)

    box(ax, 2.00, 0.34, 1.50, 0.86, fc=C_LAV, ec="#222222", lw=0.75, z=2.5)
    txt(ax, 2.75, 1.02, "Camera Regs", fs=6.9, fw="bold", z=3)
    txt(ax, 2.75, 0.77, r"$f_x^{-1}, f_y^{-1}, c_x, c_y$", fs=6.4, z=3)
    txt(ax, 2.75, 0.52, r"$[R_c\,|\,t_c]$ (12×Q16.16)", fs=6.0, z=3)

    # Internal Zone 1 arrows (clean non-overlapping routing around Job Header Queue)
    arrow(ax, 1.12, 4.54, 1.12, 4.32, col=S_CTRL, lw=0.95)
    poly_arrow(ax, [(3.32, 4.54), (3.56, 4.54), (3.56, 3.04), (2.75, 3.04), (2.75, 2.94)], col=S_DATA, lw=0.95)
    arrow(ax, 1.12, 3.14, 1.12, 2.94, col=S_CTRL, lw=0.95)
    arrow(ax, 1.12, 1.38, 1.12, 1.20, col=S_CTRL, lw=0.95)

    # ═══════════════════════════════════════════════════════════════
    # ZONE 2 (CENTER): ×32 Stacked GGUPE Array (x=3.92..11.45)
    # ═══════════════════════════════════════════════════════════════
    # Stacked depth cards behind PE 0 (BitGS Fig. 5 "x16" stacked array look!)
    for off in (0.18, 0.09):
        box(ax, 3.94 + off, 0.24 + off, 7.32, 4.96, fc="#F0F0F0", ec="#666666", lw=0.75, ls="--", z=1.0)
    box(ax, 5.20, 5.31, 4.65, 0.23, fc="#FCFCFC", ec="none", lw=0, z=5.5)
    txt(ax, 7.52, 5.42, "5.55 mm² @ 28 nm (32×PE + SRAM) • 1.0 GHz (0 viol.)", fs=6.8, color="#333333", ha="center", z=6)
    box(ax, 10.62, 5.31, 0.78, 0.23, fc="#FCFCFC", ec="none", lw=0, z=5.5)
    txt(ax, 11.34, 5.42, "×32 PEs", fs=8.3, fw="bold", color=S_BYPASS, ha="right", z=6)

    # Front GGUPE card
    hdr_box(ax, 3.94, 0.24, 7.32, 4.96, "GGUPE (Pipelined 12-Cycle Latency, II = 1 Gaussian/cyc)",
            fc="#FFFFFF", hfc="#E5E9F0", hh=0.32, fs=7.9, lw=0.95, z=1.6)

    # ── Sub-block 2A: PositionCalc (top-left of GGUPE) ──
    hdr_box(ax, 4.08, 2.74, 3.36, 1.98, "PositionCalc (8-Stage Pipe, Q16.16)",
            fc="#FFF8F4", hfc=C_PCH_H, hh=0.27, fs=7.1, z=2.2)

    # UnprojUnit inside PositionCalc
    box(ax, 4.18, 3.60, 1.44, 0.76, fc=C_PEACH, ec="#222222", lw=0.75, z=2.8)
    txt(ax, 4.90, 4.20, "UnprojUnit", fs=6.8, fw="bold", z=3.2)
    txt(ax, 4.90, 3.97, r"$p_x=(u-c_x)f_x^{-1}d$", fs=6.0, z=3.2)
    txt(ax, 4.90, 3.76, r"$p_y=(v-c_y)f_y^{-1}d$", fs=6.0, z=3.2)

    # 3x3 FMA TransformUnit grid
    box(ax, 5.80, 3.46, 1.54, 0.94, fc=C_ROSE, ec="#222222", lw=0.75, z=2.8)
    txt(ax, 6.57, 4.27, "TransformUnit", fs=6.7, fw="bold", z=3.2)
    # 3x3 mini FMA array (BitGS/SCARF style!)
    for r in range(3):
        for c in range(3):
            fx = 5.95 + c * 0.43
            fy = 3.55 + r * 0.21
            box(ax, fx, fy, 0.35, 0.16, fc="#F4B6B2", ec="#552222", lw=0.5, z=3.2)
            txt(ax, fx + 0.175, fy + 0.08, "FMA", fs=4.7, fw="bold", z=3.5)

    # Output world position + 4-cyc delay alignment
    box(ax, 4.18, 2.86, 1.84, 0.44, fc=C_WHITE, ec="#333333", lw=0.65, z=2.8)
    txt(ax, 5.10, 3.08, r"$\mu = R_c p_c + t_c \in \mathbb{R}^3$", fs=6.6, z=3.2)
    box(ax, 6.18, 2.86, 1.16, 0.44, fc=C_BLUE, ec="#222222", lw=0.7, z=2.8)
    txt(ax, 6.76, 3.14, "4-Cyc Shift", fs=6.1, fw="bold", z=3.2)
    txt(ax, 6.76, 2.96, r"$\mu[2:0]$ (96b)", fs=5.8, z=3.2)

    arrow(ax, 5.62, 3.98, 5.80, 3.98, col=S_DATA, lw=0.95, ms=6.5)
    poly_arrow(ax, [(6.57, 3.46), (6.57, 3.37), (5.10, 3.37), (5.10, 3.30)], col=S_DATA, lw=0.9, ms=6.0)
    arrow(ax, 6.02, 3.08, 6.18, 3.08, col=S_DATA, lw=0.95, ms=6.5)

    # ── Sub-block 2B: CovBuilder (bottom-left of GGUPE) ──
    hdr_box(ax, 4.08, 0.36, 3.36, 2.24, "CovBuilder (8-Stage Split-16b Pipe, Q16.16)",
            fc="#FFFCF2", hfc=C_CRM_H, hh=0.27, fs=7.0, z=2.2)

    # QuatToRot -> R_Regs -> SymCov
    box(ax, 4.18, 1.72, 1.44, 0.52, fc=C_CREAM, ec="#222222", lw=0.75, z=2.8)
    txt(ax, 4.90, 2.07, "QuatToRot", fs=6.7, fw="bold", z=3.2)
    txt(ax, 4.90, 1.86, r"$q_{wxyz} \rightarrow R_{3\times3}$", fs=6.2, z=3.2)

    # Prominent R_Regs register file (source of bypass!)
    box(ax, 5.80, 1.72, 1.54, 0.52, fc="#F9CB9C", ec=S_BYPASS, lw=1.15, z=2.9)
    txt(ax, 6.57, 2.07, r"$R_{\mathrm{Regs}}$ (9×Q16.16)", fs=6.7, fw="bold", color="#7A1212", z=3.3)
    txt(ax, 6.57, 1.86, "On-Chip Rot. Matrix", fs=5.9, color="#7A1212", z=3.3)

    # Sym. Cov. Unit (M = R*diag(s), Sigma = M*M^T, x6 upper-tri)
    box(ax, 4.18, 0.48, 1.98, 1.04, fc=C_CREAM, ec="#222222", lw=0.75, z=2.8)
    txt(ax, 5.17, 1.38, r"$M=R\cdot\mathrm{diag}(s),\;\Sigma=MM^\top$", fs=6.1, fw="bold", z=3.2)
    # 3 multiply + add tree circles (BitGS/SCARF icon!)
    for idx, cx in enumerate((4.50, 5.02, 5.54)):
        op_circ(ax, cx, 1.07, "×", r=0.11, fc=C_GREEN, fs=7.0, z=3.3)
    op_circ(ax, 5.02, 0.71, "+", r=0.12, fc=C_PEACH, fs=7.5, z=3.3)
    for cx in (4.50, 5.02, 5.54):
        arrow(ax, cx, 0.96, 5.02, 0.83, col="#333333", lw=0.65, ms=5.0)
    txt(ax, 5.92, 0.78, "×6\nSym.", fs=6.0, fw="bold", color="#333333", z=3.3)

    box(ax, 6.28, 0.48, 1.06, 1.04, fc=C_BLUE, ec="#222222", lw=0.7, z=2.8)
    txt(ax, 6.81, 1.20, "4-Cyc", fs=6.3, fw="bold", z=3.2)
    txt(ax, 6.81, 0.99, "ShiftReg", fs=6.2, fw="bold", z=3.2)
    txt(ax, 6.81, 0.71, r"$\Sigma_{0..5}$ (192b)", fs=5.8, z=3.2)

    arrow(ax, 5.62, 1.98, 5.80, 1.98, col=S_DATA, lw=0.95, ms=6.5)
    poly_arrow(ax, [(6.57, 1.72), (6.57, 1.61), (5.17, 1.61), (5.17, 1.52)], col=S_DATA, lw=0.95, ms=6.5)
    arrow(ax, 6.16, 1.00, 6.28, 1.00, col=S_DATA, lw=0.95, ms=6.5)

    # ── Sub-block 2C: SH_OPGenerator (right half of GGUPE) ──
    hdr_box(ax, 7.86, 0.36, 3.26, 4.36, "SH_OPGenerator (4-Stage Pipe, Q4.12)",
            fc="#FAF8FE", hfc=C_LAV_H, hh=0.27, fs=7.1, z=2.2)

    # 8-cycle descriptor delay alignment bar at top
    box(ax, 7.98, 3.94, 3.02, 0.42, fc=C_BLUE, ec="#222222", lw=0.7, z=2.8)
    txt(ax, 9.49, 4.21, "8-Cyc Attribute Align ShiftReg", fs=6.4, fw="bold", z=3.2)
    txt(ax, 9.49, 4.03, r"logit $o$ (16b) | $\mathrm{SH}_0$ (3) | $\mathrm{SH}_1$ (9) | $\mathrm{SH}_2$ (15)", fs=5.8, z=3.2)

    # Opacity Sigmoid LUT + SH_0 Passthrough
    box(ax, 7.98, 3.10, 1.44, 0.66, fc=C_GREEN, ec="#222222", lw=0.75, z=2.8)
    txt(ax, 8.70, 3.58, "Sigmoid LUT", fs=6.7, fw="bold", z=3.2)
    txt(ax, 8.70, 3.38, "256×16b ROM", fs=5.9, z=3.2)
    txt(ax, 8.70, 3.20, r"$\alpha=\sigma(o)$ Q0.15", fs=5.9, z=3.2)

    box(ax, 9.56, 3.10, 1.44, 0.66, fc=C_GRAY, ec="#222222", lw=0.75, z=2.8)
    txt(ax, 10.28, 3.58, r"Band-0 $\mathrm{SH}_0$", fs=6.7, fw="bold", z=3.2)
    txt(ax, 10.28, 3.38, "Invariant DC", fs=6.0, z=3.2)
    txt(ax, 10.28, 3.20, "3×Q4.12 Pass", fs=5.9, z=3.2)

    # Wigner-D Band-1 (3x3 FMA)
    box(ax, 7.98, 1.80, 3.02, 1.12, fc=C_LAV, ec="#222222", lw=0.75, z=2.8)
    txt(ax, 9.49, 2.78, r"Band-1 Rotation: $\mathrm{SH}_1' = D^{(1)}(R)\cdot\mathrm{SH}_1$ (3 ch)", fs=6.2, fw="bold", z=3.2)
    for r in range(3):
        for c in range(3):
            fx = 8.12 + c * 0.42
            fy = 1.90 + r * 0.24
            box(ax, fx, fy, 0.34, 0.18, fc=C_ROSE, ec="#552222", lw=0.5, z=3.2)
            txt(ax, fx + 0.17, fy + 0.09, "FMA", fs=4.7, fw="bold", z=3.5)
    box(ax, 9.54, 1.94, 1.34, 0.66, fc=C_WHITE, ec="#333333", lw=0.65, z=3.2)
    txt(ax, 10.21, 2.41, "Balanced Add", fs=6.2, fw="bold", z=3.5)
    txt(ax, 10.21, 2.20, "Tree (×3 RGB)", fs=5.9, z=3.5)
    txt(ax, 10.21, 2.03, "9×Q4.12 Out", fs=5.7, color="#333333", z=3.5)
    arrow(ax, 9.34, 2.27, 9.54, 2.27, col=S_DATA, lw=0.9, ms=6.0)

    # Wigner-D Band-2 (5x5 Rotator + Degree Gate)
    box(ax, 7.98, 0.48, 3.02, 1.14, fc=C_PEACH, ec="#222222", lw=0.75, z=2.8)
    txt(ax, 9.49, 1.48, r"Band-2 Wigner-D: $\mathrm{SH}_2' = D^{(2)}(R)\cdot\mathrm{SH}_2$", fs=6.2, fw="bold", z=3.2)
    box(ax, 8.10, 0.60, 1.36, 0.72, fc=C_CREAM, ec="#333333", lw=0.65, z=3.2)
    txt(ax, 8.78, 1.12, r"$R \rightarrow D^{(2)}$", fs=6.4, fw="bold", z=3.5)
    txt(ax, 8.78, 0.90, "Quad. Basis", fs=5.9, z=3.5)
    txt(ax, 8.78, 0.71, "(5×5 Basis)", fs=5.7, z=3.5)
    box(ax, 9.62, 0.60, 1.26, 0.72, fc=C_WHITE, ec="#333333", lw=0.65, z=3.2)
    txt(ax, 10.25, 1.12, "5-Tap Dot ×3", fs=6.2, fw="bold", z=3.5)
    txt(ax, 10.25, 0.90, "shDeg Gate", fs=5.9, color="#2B7A3B", z=3.5)
    txt(ax, 10.25, 0.71, "15×Q4.12 Out", fs=5.7, z=3.5)
    arrow(ax, 9.46, 0.96, 9.62, 0.96, col=S_DATA, lw=0.9, ms=6.0)

    # Internal SH_OP arrows
    arrow(ax, 8.70, 3.94, 8.70, 3.76, col=S_DATA, lw=0.9, ms=6.0)
    arrow(ax, 10.28, 3.94, 10.28, 3.76, col=S_DATA, lw=0.9, ms=6.0)

    # ── BOLD CRIMSON R_REGS BYPASS ARROW (CovBuilder -> SH_OPGenerator!) ──
    poly_arrow(ax, [(7.34, 1.98), (7.65, 1.98), (7.65, 2.30), (7.98, 2.30)], col=S_BYPASS, lw=1.65, ms=8.0, z=7)
    poly_arrow(ax, [(7.65, 1.98), (7.65, 0.96), (7.98, 0.96)], col=S_BYPASS, lw=1.65, ms=8.0, z=7)
    # Bypass callout pill cleanly centered in the whitespace gap (zero overlap!)
    box(ax, 7.20, 2.58, 0.90, 0.25, fc="#FDE8E8", ec=S_BYPASS, lw=0.85, r=0.05, z=8)
    txt(ax, 7.65, 2.705, r"$R$ Bypass", fs=5.9, fw="bold", color=S_BYPASS, z=8.5)

    # ── Dispatch arrows from Zone 1 -> Zone 2 (clean gap at y=4.80, zero header crossings!) ──
    poly_arrow(ax, [(3.50, 2.20), (3.74, 2.20), (3.74, 3.98), (4.18, 3.98)], col=S_DATA, lw=1.1, ms=7.0)
    poly_arrow(ax, [(3.74, 2.20), (3.74, 1.98), (4.18, 1.98)], col=S_DATA, lw=1.1, ms=7.0)
    poly_arrow(ax, [(3.74, 3.98), (3.74, 4.80), (9.49, 4.80), (9.49, 4.72)], col=S_DATA, lw=1.0, ms=6.5)
    poly_arrow(ax, [(3.50, 0.77), (3.84, 0.77), (3.84, 3.80), (4.18, 3.80)], col=S_CTRL, lw=0.95, ls="--", ms=6.5)

    # ═══════════════════════════════════════════════════════════════
    # ZONE 3 (RIGHT): 32:1 Collector, Compact Beat Packer & AXI4 WB (x=11.68..15.78)
    # ═══════════════════════════════════════════════════════════════
    hdr_box(ax, 11.68, 0.22, 4.10, 5.24, "Collector, Beat Packer & AXI4 Writeback",
            fc="#F7FAFE", hfc=C_BLUE_H, hh=0.34, fs=7.8, z=1.5)

    # 2-Stage Balanced 32->8->1 OR-Collector (Trapezoid MUX/Tree icon)
    trap = Polygon([(11.82, 4.92), (12.66, 4.66), (12.66, 3.66), (11.82, 3.40)],
                   closed=True, facecolor=C_LAV, edgecolor="#222222", linewidth=0.85, zorder=2.8)
    ax.add_patch(trap)
    txt(ax, 12.22, 4.32, "32→8→1", fs=6.3, fw="bold", z=3.2)
    txt(ax, 12.22, 4.08, "2-Stg OR", fs=6.0, z=3.2)
    txt(ax, 12.22, 3.86, "Collector", fs=5.9, z=3.2)

    # Compact Beat Packer
    hdr_box(ax, 12.88, 3.40, 2.76, 1.52, "Compact Beat Packer (32 B/beat)",
            fc=C_WHITE, hfc=C_CRM_H, hh=0.28, fs=6.8, z=2.5)
    draw_table(ax, 12.95, 3.48, 2.62, 1.12,
               headers=["Beat", "Packed Fields (256b)"],
               rows=[
                   ["B0", r"$\mu[0..2]$ (96b) | $\Sigma[0..4]$ (160b)"],
                   ["B1", r"$\Sigma[5]$ | $\alpha$ | $\mathrm{SH}_0$ | $\mathrm{SH}_1$"],
                   ["B2+", r"$\mathrm{SH}_2[0..14]$ (3b@SH2, 6b@SH4)"],
               ],
               hfc=C_PEACH, rfc=[C_WHITE, "#F4F8FD", C_WHITE],
               col_ratios=[0.18, 0.82], fs=5.6, z=3)

    # Output Beat Staging SRAM (128 x 256b = 4 KB)
    hdr_box(ax, 11.82, 1.84, 3.82, 1.24, "Output Beat SRAM (128 × 256b = 4 KB)",
            fc=C_WHITE, hfc=C_BLUE_H, hh=0.28, fs=7.0, z=2.5)
    # 4 SRAM column bank blocks (BitGS Fig. 5 bank grid look!)
    for c in range(4):
        bx = 11.94 + c * 0.90
        box(ax, bx, 2.18, 0.82, 0.56, fc=C_BLUE, ec="#222222", lw=0.7, z=3.0)
        txt(ax, bx + 0.41, 2.54, f"Col {c}", fs=6.3, fw="bold", z=3.3)
        txt(ax, bx + 0.41, 2.33, "256×64b", fs=5.6, z=3.3)
    txt(ax, 13.73, 1.98, "4 × TSMC28 DP-SRAM • Stall-Proof Prefetch", fs=5.9, color="#333333", z=3.3)

    # AXI4 Burst Writeback Engine -> LPDDR4X
    box(ax, 11.82, 0.96, 3.82, 0.64, fc=C_GREEN, ec="#2B7A3B", lw=0.85, z=2.5)
    txt(ax, 13.73, 1.40, "256-bit AXI4 Burst Writeback FSM", fs=7.1, fw="bold", color="#184D23", z=3.2)
    txt(ax, 13.73, 1.14, "Burst Len = #G × (3 / 5 / 6) beats • 0% S2/S3 Stall", fs=6.0, z=3.2)

    # Dark DRAM bar (BitGS Fig. 5 DRAM bar style!)
    box(ax, 11.82, 0.34, 3.82, 0.42, fc="#1F242D", ec="#000000", lw=1.0, z=2.5)
    txt(ax, 13.73, 0.55, "LPDDR4X-4266 Off-Chip DRAM (99.8% S4 Overlap)", fs=6.9, fw="bold", color="#FFFFFF", z=3.2)

    # Routing arrows Zone 2 -> Zone 3 & internal Zone 3
    poly_arrow(ax, [(11.26, 4.16), (11.82, 4.16)], col=S_DATA, lw=1.2, ms=7.5)
    txt(ax, 11.53, 4.34, "×32", fs=6.2, fw="bold", color=S_DATA, z=7)
    arrow(ax, 12.66, 4.16, 12.88, 4.16, col=S_DATA, lw=1.05, ms=7.0)
    poly_arrow(ax, [(14.26, 3.40), (14.26, 3.08)], col=S_BUS, lw=1.4, ms=7.5)
    arrow(ax, 13.73, 1.84, 13.73, 1.60, col=S_BUS, lw=1.5, ms=7.5)
    arrow(ax, 13.73, 0.96, 13.73, 0.76, col=S_BUS, lw=1.7, ms=8.0)

    # Footnote inside bottom border
    txt(ax, 7.98, 0.14, "Zero DRAM reload of R via CovBuilder->SH_OPGenerator register bypass; 32-PE array overlaps S4 writeback behind next tile's S2/S3.",
        fs=6.1, color="#444444", z=5)

    plt.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300, facecolor="white")
    fig.savefig(OUT_PDF, facecolor="white")
    plt.close(fig)
    print(f"Saved BitGS-style GGU diagram -> {OUT_PNG} & {OUT_PDF}")


if __name__ == "__main__":
    main()
