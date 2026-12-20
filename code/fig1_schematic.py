# -*- coding: utf-8 -*-
"""Fig 1：问题与框架示意图（hero=ANQI_BLUE 系，600 dpi + 矢量导出）。

v2（出版合规版）：按 IEEE 双栏 textwidth（7.16 in ≈ 182 mm）原寸绘制，
图内字号 5.2–7.2 pt（印刷=源码，旧版 11 in 缩至 3.5 in 时印刷约 2.7–3.5 pt，
低于 5 pt 底线）；mathtext 上下标全部替换为 Unicode（R²/ΔR²/•/≥），
消除缩放字形跌破 5 pt 的风险。单面板，对齐门记录 NOT APPLICABLE。
输出：results/fig1_schematic.{png,pdf,svg,tiff}
"""
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_panel_alignment import require_matplotlib_panel_alignment

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
})

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
NAVY, BLUE, LBLUE = "#1B3B71", "#3F85D5", "#C5E2FE"
RED, ORANGE, GREEN, GRAY = "#C44E52", "#DD8452", "#55A868", "#6E6E6E"

fig, ax = plt.subplots(figsize=(7.10, 4.00))
ax.set_position([0, 0, 1, 1])   # 示意图坐标全手工定位，画布铺满，去掉 subplots 默认边距
ax.set_xlim(0, 100)
ax.set_ylim(0, 58)
ax.axis("off")


def box(x, y, w, h, fc, text, fs=5.5, tc="white", ec="none", lw=0, weight="bold"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4",
                                fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, weight=weight, zorder=3, linespacing=1.35)


def arrow(x1, y1, x2, y2, c=NAVY, lw=1.6, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=10, color=c, lw=lw,
                                 linestyle=ls, zorder=1))


# ===== 上行：问题（三部署场景失效）=====
ax.text(3, 55, "Problem: retrieval models fail at deployment", fontsize=7.2,
        weight="bold", color=NAVY)
box(3, 43, 28, 8.5, LBLUE, "Cross-sensor\nL8 OLI → S2 MSI\nR²: 0.33 → 0.09–0.17",
    fs=5.5, tc=NAVY)
box(36, 43, 28, 8.5, LBLUE, "Cross-region\nMN+WI ↔ FL\nR²: 0.33 → 0.17–0.19",
    fs=5.5, tc=NAVY)
box(69, 43, 28, 8.5, LBLUE, "Sensor succession\nL8-era → S2-era\n(temporal + sensor shift)",
    fs=5.5, tc=NAVY)
box(12, 34.8, 76, 5.6, RED, "Ungated test-time adaptation can REVERSE:\n"
    "ΔR² from +0.045 to −0.069 across scenarios and operators", fs=5.5)

# ===== 下行：框架 =====
ax.text(3, 29.5, "Our framework: gated three-state deployment", fontsize=7.2,
        weight="bold", color=NAVY)

box(2, 16, 15, 9, GRAY, "Deployment\nbatch stream\n(unlabeled)", fs=5.5)
arrow(18, 20.5, 23, 20.5)
box(23, 16, 20, 9, BLUE, "Label-free signals\n• drift (Fréchet)\n"
    "• coherence audit\n• gain-explained ratio", fs=5.2)
arrow(44, 20.5, 49, 20.5)
box(49, 16, 14, 9, NAVY, "GATE\n(three-state)", fs=6.5)

# 三出口
arrow(63, 24.5, 70, 27.5, c=GREEN)
box(70, 25, 27, 5.5, GREEN, "ACCEPT  (drift negligible)\nfrozen model answers", fs=5.5)
arrow(63, 20.5, 70, 20.5, c=BLUE)
box(70, 17.5, 27, 5.5, BLUE, "ADAPT  (trusted segment)\nAdaBN + guardrail rollback", fs=5.5)
arrow(63, 16.5, 70, 13.5, c=RED)
box(70, 10, 27, 5.5, RED, "REJECT  (input corrupted)\nno output / operator alarm", fs=5.5)

# 段级审计反馈回路
arrow(56, 15.5, 56, 8.6, c=ORANGE, lw=1.4)
box(30, 3.0, 52, 5.6, "white", "Segment trust audit:\n"
    "coherence c < τ_c AND gain ratio ≥ κ  →  adapt;  else frozen",
    fs=5.2, tc=ORANGE, ec=ORANGE, lw=1.2, weight="normal")
arrow(30, 5.8, 27, 15.5, c=ORANGE, lw=1.4, ls="--")

# 单面板：对齐门记录 NOT APPLICABLE（出口码 0）
require_matplotlib_panel_alignment(
    fig,
    json_out=str(RES / "fig1_schematic.alignment.json"),
    overlay_svg=str(RES / "fig1_schematic.alignment.svg"),
    tolerance_pt=1.5,
    gutter_tolerance_pt=1.5,
    require_panel_labels=False,
    strict=True,
)
fig.savefig(RES / "fig1_schematic.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
fig.savefig(RES / "fig1_schematic.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(RES / "fig1_schematic.svg", bbox_inches="tight", pad_inches=0.02)
fig.savefig(RES / "fig1_schematic.tiff", dpi=600, bbox_inches="tight", pad_inches=0.02)
print("fig1 saved (600 dpi PNG/TIFF + PDF/SVG)")
