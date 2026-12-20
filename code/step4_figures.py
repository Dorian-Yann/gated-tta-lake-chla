# -*- coding: utf-8 -*-
"""
Fig 7（门控端到端）+ Fig 8（漂移分型信任判决）——泄漏受控协议层（step4）版本
数据源：results/step4_gate_batches.csv / step4_gate_runs.csv
相对 step3 版的修订：
  1) 数据切换至协议层（10 km 缓冲 + 时间单向流），rej 标注与 Tab III 口径一致；
  2) fig7(b) 图例移至图底部（原与柱体/rej 标注碰撞）；
  3) fig8(a) TRUSTED 标注移出图例区，图例移至左下空区；
  4) fig8(b) y 轴改为无门适应的批级危害率（与全文安全性口径一致）。
v2（出版合规版）：
  - 按 IEEE 双栏 textwidth（7.16 in ≈ 182 mm）原寸绘制，不再经 \\columnwidth 缩放
    （旧版 10.5 in 图缩至 3.5 in，印刷字号约 2.8 pt，低于 5 pt 底线）；
  - 图内字号 6–8 pt（印刷=源码），加粗小写面板字母 a/b；
  - 含 mathtext 上下标的标签字号 ≥7.5，保证缩放后字形 ≥5 pt；
  - 导出 PNG/TIFF（600 dpi）+ PDF/SVG（可编辑文字），PNG 供论文 \\includegraphics 使用；
  - 每次布局变更后强制渲染时对齐门（audit_panel_alignment, strict）。
输出：results/fig7_gate_e2e.{png,pdf,svg,tiff}、results/fig8_drift_typing.{png,pdf,svg,tiff}
"""
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_panel_alignment import require_matplotlib_panel_alignment

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",     # SVG 文字可编辑
    "pdf.fonttype": 42,         # PDF 嵌入 TrueType，可编辑
    "font.size": 7,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
})

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

DEEP = ["#4C72B0", "#C44E52", "#55A868", "#DD8452"]
ANQI = ["#1B3B71", "#2D60A3", "#3F85D5", "#59A9F1", "#7CB8F6"]
GRAY = "#8C8C8C"

TEXTWIDTH_IN = 7.16  # IEEE 双栏 \textwidth（约 182 mm），按自然尺寸绘制


def style_ax(ax):
    ax.tick_params(labelsize=6)
    ax.yaxis.label.set_size(7)
    ax.xaxis.label.set_size(7)
    ax.title.set_size(7)


def panel_letter(ax, s):
    # 固定点偏移（非轴分数），保证高矮面板字母物理位移一致
    ax.annotate(s, xy=(0, 1), xycoords="axes fraction",
                xytext=(-18, 3), textcoords="offset points",
                fontsize=8, fontweight="bold", ha="left", va="bottom")


def save_pub(fig, stem):
    # 布局定型后、导出前强制对齐门；未通过会抛异常阻断交付
    require_matplotlib_panel_alignment(
        fig,
        json_out=str(RES / f"{stem}.alignment.json"),
        overlay_svg=str(RES / f"{stem}.alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )
    fig.savefig(RES / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(RES / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(RES / f"{stem}.svg", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(RES / f"{stem}.tiff", dpi=600, bbox_inches="tight", pad_inches=0.02)
    print(f"{stem} saved (600 dpi PNG/TIFF + PDF/SVG, alignment gate PASS)")


b = pd.read_csv(RES / "step4_gate_batches.csv")
r = pd.read_csv(RES / "step4_gate_runs.csv")
clean = b[~b["corrupt"]].copy()
print(f"clean batches: {len(clean)}/{len(b)} (corrupt batches excluded from e2e view)")

# ---------- Fig 7 ----------
fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 3.15))
ax = axes[0]
arms = [("rmse_frozen", "Frozen", GRAY, "-"),
        ("rmse_uncond", "Ungated TTA (AdaBN)", DEEP[1], "-"),
        ("rmse_screen", "Screen-only", DEEP[2], "--"),
        ("rmse_gated", "Gated (ours)", ANQI[0], "-")]
for col, lab, c, ls in arms:
    d = clean.dropna(subset=[col]).sort_values("fd", ascending=False)
    print(f"fig7a {col}: {len(d)}/{len(clean)} clean batches kept (dropna on {col})")
    cover, rms = [], []
    for frac in np.linspace(1.0, 0.3, 29):
        k = max(10, int(len(d) * frac))
        dd = d.tail(k)          # 已按风险降序 → 尾部=最低风险 retained
        w = np.repeat(dd[col].to_numpy() ** 2, dd["n"].to_numpy())
        cover.append(frac)
        rms.append(float(np.sqrt(w.mean())))
    ax.plot(np.array(cover) * 100, rms, ls, color=c, lw=1.6 if "ours" in lab else 1.2,
            label=lab, alpha=1 if "ours" in lab else 0.85)
ax.set_ylabel("Pooled RMSE (log10 µg/L)")
ax.set_title("Risk–coverage curves (all scenarios pooled)")
panel_letter(ax, "a")
style_ax(ax)
ax.set_xlabel("Coverage (% lowest-risk batches retained; risk = drift $s_{\\mathrm{FD}}$)",
              fontsize=8)   # 含 mathtext 下标：PDF 实测缩放 ≈0.7，父级 8 → 下标 ≈5.6 pt（须在 style_ax 之后设置）

ax = axes[1]
scen_order = ["L8->S2", "S2->L8", "MN+WI->FL", "FL->MN+WI"]
x = np.arange(len(scen_order))
w = 0.19
ymax = 0.0
for i, (col, lab, c, _) in enumerate(arms):
    vals = []
    for sc in scen_order:
        dd = clean[clean["scenario"] == sc].dropna(subset=[col])
        ww = np.repeat(dd[col].to_numpy() ** 2, dd["n"].to_numpy())
        vals.append(float(np.sqrt(ww.mean())))
    ymax = max(ymax, max(vals))
    ax.bar(x + (i - 1.5) * w, vals, w * 0.9, color=c, label=lab,
           alpha=1 if "ours" in lab else 0.75)
ax.set_ylim(0, ymax * 1.14)
for i, sc in enumerate(scen_order):
    rr = r[r["scenario"] == sc]
    ax.text(i, ymax * 1.05, f"rej {rr['reject_rate_gated_clean'].mean():.1%}",
            ha="center", va="bottom", fontsize=6, color=ANQI[0])
ax.set_xticks(x)
ax.set_xticklabels(scen_order, fontsize=6)
ax.set_ylabel("Pooled RMSE (log10 µg/L)")
ax.set_title("Per-scenario RMSE by arm (gate rejection annotated)")
panel_letter(ax, "b")
style_ax(ax)
handles, labels = ax.get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=6.5, frameon=False)
fig.tight_layout(rect=[0, 0.09, 1, 1])
save_pub(fig, "fig7_gate_e2e")

# ---------- Fig 8 ----------
fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 3.0))
ax = axes[0]
scen_style = {"L8->S2": (ANQI[0], "o"), "S2->L8": (ANQI[2], "s"),
              "MN+WI->FL": (DEEP[3], "^"), "FL->MN+WI": (DEEP[1], "v")}
for sc, (c, mk) in scen_style.items():
    d = r[r["scenario"] == sc]
    ax.scatter(d["coherence"], d["seg_gain_ratio"], c=c, marker=mk, s=45,
               edgecolors="k", linewidths=0.5, label=sc, zorder=3)
ax.axvline(0.65, color="#C44E52", ls="--", lw=1.2)
ax.axhline(0.4, color="#DD8452", ls="--", lw=1.2)
ax.text(0.47, 0.78, "TRUSTED\n(adapt)", fontsize=6.5, color=ANQI[0],
        ha="center", fontweight="bold")
ax.text(0.86, 0.015, "UNTRUSTED\n(freeze)", fontsize=6.5, color="#C44E52",
        ha="center", fontweight="bold")
ax.text(0.67, 0.90, r"$\tau_c$=0.65", fontsize=7.5, color="#C44E52", ha="left")
ax.text(0.02, 0.425, r"$\kappa$=0.4", fontsize=7.5, color="#DD8452", ha="left")
ax.set_xlabel("Movement coherence  $c$ (segment audit)")
ax.set_ylabel("Median gain-explained ratio")
ax.set_title("Segment trust verdict: two-signal AND rule\n(20 segments = 4 scenarios × 5 seeds)")
panel_letter(ax, "a")
ax.legend(fontsize=6.5, frameon=False, loc="lower left")
ax.set_xlim(0, 1.02)
ax.set_ylim(-0.05, 1.0)
style_ax(ax)

ax = axes[1]
for trusted, mk, lab in [(True, "o", "trusted"), (False, "x", "untrusted")]:
    dd = r[r["trusted"] == trusted]
    kw = dict(edgecolors="k", linewidths=0.5) if mk != "x" else {}
    ax.scatter(dd["coherence"], dd["harm_rate_uncond"], marker=mk, s=45,
               c=[scen_style[s][0] for s in dd["scenario"]],
               label=lab, zorder=3, **kw)
ax.axvline(0.65, color="#C44E52", ls="--", lw=1.2)
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel("Movement coherence  $c$ (segment audit)")
ax.set_ylabel("Batch harm rate of ungated AdaBN")
ax.set_title("Audit signal vs. true adaptation outcome\n(harm rate under ungated adaptation)")
panel_letter(ax, "b")
# 图例只解释形状（信任状态），颜色由场景决定（见 panel a），故代理色用中性灰避免误导
from matplotlib.lines import Line2D
status_handles = [Line2D([], [], marker="o", ls="", c="0.35", label="trusted"),
                  Line2D([], [], marker="x", ls="", c="0.35", label="untrusted")]
ax.legend(handles=status_handles, fontsize=6.5, frameon=False, loc="upper left",
          title="marker = status; color = scenario (panel a)", title_fontsize=6)
ax.set_ylim(-0.03, 0.6)
style_ax(ax)
fig.tight_layout()
save_pub(fig, "fig8_drift_typing")
