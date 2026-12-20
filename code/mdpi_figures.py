# -*- coding: utf-8 -*-
"""MDPI 版全部 6 张图（Remote Sensing 投稿包）。

版心：MDPI A4 左右各 2.7 cm → textwidth = 15.6 cm = 6.1417 in，全部按自然尺寸绘制。
数据源（全部只读既有产物，不重算实验）：
  fig1  示意图（无数据）                        —— 移植自 code/fig1_schematic.py
  fig2  基线迁移失效        results/step1_metrics.csv
  fig4  无门适应符号反转    results/step2_nn_tta_summary.csv + results/step15_tta_reversal.csv
  fig6  阈值稳健性          results/step5_ablation_grid.csv
  fig7  门控端到端          results/step4_gate_batches.csv + step4_gate_runs.csv
  fig8  段级信任判决        results/step4_gate_runs.csv
输出：results/mdpi/<stem>.{png,pdf,svg,tiff} + 对齐/碰撞 QA 产物。PNG 600 dpi 供 main_mdpi.tex。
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
OUT = RES / "mdpi"
OUT.mkdir(exist_ok=True)

DEEP = ["#4C72B0", "#C44E52", "#55A868", "#DD8452"]
ANQI = ["#1B3B71", "#2D60A3", "#3F85D5", "#59A9F1", "#7CB8F6"]
GRAY = "#8C8C8C"
TEXTWIDTH_IN = 6.1417  # MDPI A4：21 cm − 2×2.7 cm = 15.6 cm


def style_ax(ax):
    ax.tick_params(labelsize=6)
    ax.yaxis.label.set_size(7)
    ax.xaxis.label.set_size(7)
    ax.title.set_size(7)


def panel_letter(ax, s):
    ax.annotate(s, xy=(0, 1), xycoords="axes fraction",
                xytext=(-18, 3), textcoords="offset points",
                fontsize=8, fontweight="bold", ha="left", va="bottom")


def save_pub(fig, stem):
    require_matplotlib_panel_alignment(
        fig,
        json_out=str(OUT / f"{stem}.alignment.json"),
        overlay_svg=str(OUT / f"{stem}.alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )
    fig.savefig(OUT / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{stem}.tiff", dpi=600, bbox_inches="tight", pad_inches=0.02)
    print(f"{stem} saved (MDPI width, alignment gate PASS)")


# =====================================================================
# Fig 1：问题与框架示意图
# =====================================================================
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

NAVY, BLUE, LBLUE = "#1B3B71", "#3F85D5", "#C5E2FE"
RED, ORANGE, GREEN, GGRAY = "#C44E52", "#DD8452", "#55A868", "#6E6E6E"

fig, ax = plt.subplots(figsize=(TEXTWIDTH_IN, 3.56))
ax.set_position([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 58)
ax.axis("off")


def box(x, y, w, h, fc, text, fs=5.5, tc="white", ec="none", lw=0, weight="bold"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4",
                                fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, weight=weight, zorder=3, linespacing=1.35)


def arrow(x1, y1, x2, y2, c=NAVY, lw=1.4, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=9, color=c, lw=lw,
                                 linestyle=ls, zorder=1))


ax.text(2, 55, "Problem: retrieval models fail at deployment", fontsize=7.2,
        weight="bold", color=NAVY)
box(2, 43, 30, 8.5, LBLUE, "Cross-sensor\nL8 OLI -> S2 MSI\nR²: 0.33 -> 0.09–0.17",
    fs=5.5, tc=NAVY)
box(35, 43, 30, 8.5, LBLUE, "Cross-region\nMN+WI <-> FL\nR²: 0.33 -> 0.17–0.19",
    fs=5.5, tc=NAVY)
box(68, 43, 30, 8.5, LBLUE, "Sensor succession\nL8-era -> S2-era\n(temporal + sensor shift)",
    fs=5.5, tc=NAVY)
box(6, 34.8, 88, 5.6, RED, "Ungated test-time adaptation can REVERSE:\n"
    "ΔR² from +0.045 to −0.069 across scenarios and operators", fs=5.5)

ax.text(2, 29.5, "Our framework: gated three-state deployment", fontsize=7.2,
        weight="bold", color=NAVY)

box(2, 16, 15, 9, GGRAY, "Deployment\nbatch stream\n(unlabeled)", fs=5.5)
arrow(18, 20.5, 23, 20.5)
box(23, 16, 20, 9, BLUE, "Label-free signals\n• drift (Fréchet)\n"
    "• coherence audit\n• gain-explained ratio", fs=5.2)
arrow(44, 20.5, 49, 20.5)
box(49, 16, 14, 9, NAVY, "GATE\n(three-state)", fs=6.5)

arrow(63, 24.5, 70, 27.5, c=GREEN)
box(70, 25, 27, 5.5, GREEN, "ACCEPT  (drift negligible)\nfrozen model answers", fs=5.5)
arrow(63, 20.5, 70, 20.5, c=BLUE)
box(70, 17.5, 27, 5.5, BLUE, "ADAPT  (trusted segment)\nAdaBN + guardrail rollback", fs=5.5)
arrow(63, 16.5, 70, 13.5, c=RED)
box(70, 10, 27, 5.5, RED, "REJECT  (input corrupted)\nno output / operator alarm", fs=5.5)

arrow(56, 15.5, 56, 8.6, c=ORANGE, lw=1.2)
box(27, 3.0, 58, 5.6, "white", "Segment trust audit:\n"
    "coherence c < τ_c AND gain ratio ≥ κ  ->  adapt;  else frozen",
    fs=5.2, tc=ORANGE, ec=ORANGE, lw=1.2, weight="normal")
arrow(30, 5.8, 27, 15.5, c=ORANGE, lw=1.2, ls="--")

require_matplotlib_panel_alignment(
    fig, json_out=str(OUT / "fig1_schematic.alignment.json"),
    overlay_svg=str(OUT / "fig1_schematic.alignment.svg"),
    tolerance_pt=1.5, gutter_tolerance_pt=1.5, require_panel_labels=False, strict=True)
for ext, kw in (("png", dict(dpi=600)), ("pdf", {}), ("svg", {}), ("tiff", dict(dpi=600))):
    fig.savefig(OUT / f"fig1_schematic.{ext}", bbox_inches="tight", pad_inches=0.02, **kw)
print("fig1_schematic saved (MDPI width)")
plt.close(fig)

# =====================================================================
# Fig 2：基线迁移失效（step1_metrics.csv）
# =====================================================================
m = pd.read_csv(RES / "step1_metrics.csv")
order = [("within_sensor", "Landsat", "within L8\n(n=2,219)"),
         ("within_sensor", "Sentinel-2", "within S2\n(n=2,219)"),
         ("cross_sensor", "Landsat -> Sentinel-2", "L8->S2\n(n=2,219)"),
         ("cross_sensor", "Sentinel-2 -> Landsat", "S2->L8\n(n=2,219)"),
         ("spatial_transfer", "Landsat: MN+WI -> FL", "MN+WI->FL\n(n=1,295)"),
         ("spatial_transfer", "Landsat: FL -> MN+WI", "FL->MN+WI\n(n=3,625)")]
group_color = {"within_sensor": ANQI[2], "cross_sensor": RED, "spatial_transfer": ORANGE}
group_name = {"within_sensor": "within-sensor (GroupKFold by lake)",
              "cross_sensor": "cross-sensor (same-scene pairs)",
              "spatial_transfer": "cross-region (Landsat)"}

fig, ax = plt.subplots(figsize=(4.6, 2.7))
vals, cols, labs = [], [], []
for exp, setting, lab in order:
    row = m[(m["experiment"] == exp) & (m["setting"] == setting)]
    assert len(row) == 1, f"missing row: {exp}/{setting}"
    vals.append(float(row["r2"].iloc[0]))
    cols.append(group_color[exp])
    labs.append(lab)
x = np.arange(len(vals))
ax.bar(x, vals, 0.62, color=cols)
for xi, v in zip(x, vals):
    ax.text(xi, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=6)
ax.set_xticks(x)
ax.set_xticklabels(labs, fontsize=6)
ax.set_ylim(0, 0.40)
ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
ax.set_ylabel("R² (log10 chl-a)")
from matplotlib.lines import Line2D
gh = [Line2D([], [], marker="s", ls="", c=group_color[k], label=group_name[k])
      for k in ("within_sensor", "cross_sensor", "spatial_transfer")]
ax.legend(handles=gh, fontsize=6, loc="upper right")
style_ax(ax)
fig.tight_layout()
save_pub(fig, "fig2_transfer_failure")
plt.close(fig)

# =====================================================================
# Fig 4：无门适应符号反转（step2 MDN 载体 + step15 RF 载体）
# =====================================================================
s2 = pd.read_csv(RES / "step2_nn_tta_summary.csv")       # n_harmful_sig
s15 = pd.read_csv(RES / "step15_tta_reversal.csv")
r2runs = pd.read_csv(RES / "step2_nn_tta_runs.csv")        # 逐种子 ΔR²（min/max）
r15runs = pd.read_csv(RES / "step15_tta_runs.csv")
scen = ["L8->S2", "S2->L8", "MN+WI->FL", "FL->MN+WI"]
meth_a = [("adabn", "AdaBN", ANQI[0]), ("coral", "CORAL", RED),
          ("tent", "Tent", ORANGE), ("srtta", "SR-TTA (frozen enc.)", GRAY),
          ("srtta_theta", "SR-TTA (full update)", DEEP[0])]
meth_b = [("coral", "CORAL", RED), ("pl_single", "PL (single)", "#1F7289"),
          ("pl_iter", "PL (iterative)", GREEN)]

fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 2.9))
for ax, summ, runs, meths, ttl in (
        (axes[0], s2, r2runs, meth_a, "MDN carrier (5 operators × 4 scenarios × 5 seeds)"),
        (axes[1], s15, r15runs, meth_b, "RF carrier (3 operators × 4 scenarios × 5 seeds)")):
    xs = np.arange(len(scen))
    w = 0.8 / len(meths)
    for j, (key, lab, c) in enumerate(meths):
        mus, los, his, sigs = [], [], [], []
        for sc in scen:
            g = summ[(summ["scenario"] == sc) & (summ["method"] == key)]
            rr = runs[(runs["scenario"] == sc) & (runs["method"] == key)]["delta_r2"]
            assert len(g) == 1 and len(rr) == 5, f"{sc}/{key}: {len(g)}/{len(rr)}"
            mu = float(g["mean_delta_r2"].iloc[0])
            mus.append(mu)
            los.append(mu - float(rr.min()))
            his.append(float(rr.max()) - mu)
            sigs.append(int(g["n_harmful_sig"].iloc[0]))
        ax.bar(xs + (j - (len(meths) - 1) / 2) * w, mus, w * 0.92, color=c, label=lab,
               yerr=[los, his], capsize=1.5, error_kw=dict(lw=0.7))
        for xi, (mu, lo, sg) in enumerate(zip(mus, los, sigs)):
            if sg > 0:
                ax.text(xi + (j - (len(meths) - 1) / 2) * w, mu - lo - 0.012,
                        f"{sg}/5", ha="center", va="top", fontsize=5.5, color=RED)
    ax.axhline(0, color="k", lw=0.8)
    ax.axhline(-0.02, color=RED, ls="--", lw=0.9)
    # 自动 y 范围已含全部须线；底部再留 0.035 放显著性标注
    _lo, _hi = ax.get_ylim()
    ax.set_ylim(_lo - 0.035, _hi)
    ax.set_xticks(xs)
    ax.set_xticklabels(scen, fontsize=6)
    ax.set_ylabel("ΔR² (adapted − frozen)")
    ax.set_title(ttl)
    if ax is axes[0]:
        ax.legend(fontsize=5.8, loc="upper right")
    else:
        # panel b 轴内无可放空区（−0.02 虚线横穿顶部、柱体占满中下部）→ 图例移到 x 轴下方
        ax.legend(fontsize=5.8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    style_ax(ax)
panel_letter(axes[0], "a")
panel_letter(axes[1], "b")
fig.tight_layout()
save_pub(fig, "fig4_tta_reversal")
plt.close(fig)

# =====================================================================
# Fig 6：阈值稳健性（step5_ablation_grid.csv；κ∈[0.3,0.5] 不变，按 τ_c 展示）
# =====================================================================
g = pd.read_csv(RES / "step5_ablation_grid.csv")
per_tau = g.groupby("tau_c").agg(harm=("harm_rate", "max"),
                                 trusted=("n_trusted", "max")).reset_index()
assert per_tau.shape[0] == 7

fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 2.2))
axes[0].bar(per_tau["tau_c"].astype(str), per_tau["harm"] * 100, 0.55, color=RED)
axes[0].set_ylim(0, 3)
axes[0].axvline(2.5, color="k", ls="--", lw=0.9)
axes[0].text(2.62, 2.6, "degrades at τ_c ≥ 0.75", fontsize=6, color="k")
for i, v in enumerate(per_tau["harm"] * 100):
    if v > 0:
        axes[0].text(i, v + 0.12, f"{v:.1f}%", ha="center", fontsize=6, color=RED)
axes[0].set_xlabel("trust threshold τ_c (κ-invariant over [0.3, 0.5])")
axes[0].set_ylabel("Batch harm rate (%)")
axes[0].set_title("Harm rate vs. threshold")
panel_letter(axes[0], "a")
axes[1].bar(per_tau["tau_c"].astype(str), per_tau["trusted"], 0.55, color=ANQI[2])
axes[1].set_ylim(0, 8)
axes[1].axvline(2.5, color="k", ls="--", lw=0.9)
axes[1].annotate("adopted τ_c = 0.65", xy=(3, 4.15), xytext=(3.8, 6.3),
                 fontsize=6, color=GREEN,
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=0.9))
for i, v in enumerate(per_tau["trusted"]):
    axes[1].text(i, v / 2, str(int(v)), ha="center", va="center",
                 fontsize=6, color="white", fontweight="bold")
axes[1].set_xlabel("trust threshold τ_c")
axes[1].set_ylabel("Segments trusted (of 20)")
axes[1].set_title("Trusted segments vs. threshold")
panel_letter(axes[1], "b")
for ax in axes:
    style_ax(ax)
fig.tight_layout()
save_pub(fig, "fig6_threshold_robustness")
plt.close(fig)

# =====================================================================
# Fig 7：门控端到端（step4 协议层）——MDPI 宽度移植
# =====================================================================
b = pd.read_csv(RES / "step4_gate_batches.csv")
r = pd.read_csv(RES / "step4_gate_runs.csv")
clean = b[~b["corrupt"]].copy()

fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 2.85))
ax = axes[0]
arms = [("rmse_frozen", "Frozen", GRAY, "-"),
        ("rmse_uncond", "Ungated TTA (AdaBN)", RED, "-"),
        ("rmse_screen", "Screen-only", GREEN, "--"),
        ("rmse_gated", "Gated (ours)", ANQI[0], "-")]
for col, lab, c, ls in arms:
    d = clean.dropna(subset=[col]).sort_values("fd", ascending=False)
    cover, rms = [], []
    for frac in np.linspace(1.0, 0.3, 29):
        k = max(10, int(len(d) * frac))
        dd = d.tail(k)
        w_ = np.repeat(dd[col].to_numpy() ** 2, dd["n"].to_numpy())
        cover.append(frac)
        rms.append(float(np.sqrt(w_.mean())))
    ax.plot(np.array(cover) * 100, rms, ls, color=c, lw=1.6 if "ours" in lab else 1.2,
            label=lab, alpha=1 if "ours" in lab else 0.85)
ax.set_ylabel("Pooled RMSE (log10 µg/L)")
ax.set_title("Drift-ranked coverage curves (all scenarios pooled)")
panel_letter(ax, "a")
style_ax(ax)
ax.set_xlabel("Coverage (% batches retained, ranked by drift $s_{\\mathrm{FD}}$)",
              fontsize=8)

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
fig.tight_layout(rect=[0, 0.10, 1, 1])
save_pub(fig, "fig7_gate_e2e")
plt.close(fig)

# =====================================================================
# Fig 8：段级信任判决（step4 协议层）——MDPI 宽度移植
# =====================================================================
fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 2.7))
ax = axes[0]
scen_style = {"L8->S2": (ANQI[0], "o"), "S2->L8": (ANQI[2], "s"),
              "MN+WI->FL": (ORANGE, "^"), "FL->MN+WI": (RED, "v")}
for sc, (c, mk) in scen_style.items():
    d = r[r["scenario"] == sc]
    ax.scatter(d["coherence"], d["seg_gain_ratio"], c=c, marker=mk, s=40,
               edgecolors="k", linewidths=0.5, label=sc, zorder=3)
ax.axvline(0.65, color=RED, ls="--", lw=1.2)
ax.axhline(0.4, color=ORANGE, ls="--", lw=1.2)
ax.text(0.47, 0.78, "TRUSTED\n(adapt)", fontsize=6.5, color=ANQI[0],
        ha="center", fontweight="bold")
# 底部中带 x∈(0.33,0.72)、y<0.18 为无散点空区（见 step4_gate_runs.csv）；va=bottom 使文本块从 y 向上延展
ax.text(0.52, 0.008, "UNTRUSTED\n(freeze)", fontsize=6.5, color=RED,
        ha="center", va="bottom", fontweight="bold")
ax.text(0.67, 0.90, r"$\tau_c$=0.65", fontsize=7.5, color=RED, ha="left")
ax.text(0.02, 0.425, r"$\kappa$=0.4", fontsize=7.5, color=ORANGE, ha="left")
ax.set_xlabel("Movement coherence  $c$ (segment audit)")
ax.set_ylabel("Median gain-explained ratio")
ax.set_title("Segment trust verdict: two-signal AND rule\n(20 segments = 4 scenarios × 5 seeds)")
panel_letter(ax, "a")
ax.set_xlim(0, 1.02)
ax.set_ylim(-0.05, 1.0)
style_ax(ax)

ax = axes[1]
for trusted, mk, lab in [(True, "o", "trusted"), (False, "x", "untrusted")]:
    dd = r[r["trusted"] == trusted]
    kw = dict(edgecolors="k", linewidths=0.5) if mk != "x" else {}
    ax.scatter(dd["coherence"], dd["harm_rate_uncond"], marker=mk, s=40,
               c=[scen_style[s][0] for s in dd["scenario"]],
               label=lab, zorder=3, **kw)
ax.axvline(0.65, color=RED, ls="--", lw=1.2)
ax.axhline(0, color="k", lw=0.8)
# R1-m7：标注文稿引用的 c≈0.75 保守冻结点（L8->S2 seed 1, harm 7.7%）；
# ha=right 使文本块锚定在右下角 (0.52,0.04)，箭头自块外出发、不回穿文字；
# 文本块 x∈(0.18,0.52)、y∈(0.04,0.10) 经 step4_gate_runs.csv 验证为空区
# （y=0 的 trusted 圆点顶缘 ≤0.013；最近的 FL 点在 y≥0.13）
ax.annotate("L8->S2 seed 1\n(conservatively frozen)", xy=(0.7496, 0.077),
            xytext=(0.52, 0.04), fontsize=6, color=ANQI[0], ha="right",
            va="bottom", arrowprops=dict(arrowstyle="->", lw=0.7, color="0.3"))
ax.set_xlabel("Movement coherence  $c$ (segment audit)")
ax.set_ylabel("Batch harm rate of ungated AdaBN")
ax.set_title("Audit signal vs. true adaptation outcome\n(harm rate under ungated adaptation)")
panel_letter(ax, "b")
status_handles = [Line2D([], [], marker="o", ls="", c="0.35", label="trusted"),
                  Line2D([], [], marker="x", ls="", c="0.35", label="untrusted")]
ax.legend(handles=status_handles, fontsize=6.5, frameon=False, loc="upper left")
ax.set_ylim(-0.03, 0.6)
style_ax(ax)
# 场景图例移至图底部（轴内图例在窄版心下与散点碰撞）
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4,
           fontsize=6.5, frameon=False)
fig.tight_layout(rect=[0, 0.10, 1, 1])
save_pub(fig, "fig8_drift_typing")
plt.close(fig)

# =====================================================================
# Fig 9：补实验汇总（step7 LOSO 阈值重推 / step8 执行器 / step9 合成漂移）
# =====================================================================
loso = pd.read_csv(RES / "step7_threshold_loso.csv")
exe = pd.read_csv(RES / "step8_executor_runs.csv")
synth = pd.read_csv(RES / "step9_synth_drift_v2.csv")      # 4 受信种子 × 14 批 × 9 条件
mpairs = pd.read_csv(RES / "step9_matched_pairs_v2.csv")   # 16 对等幅度配对

fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH_IN, 2.8))

# (a) LOSO 派生工作点 vs 采纳点
ax = axes[0]
dv = loso[loso["point"] == "derived"]
ax.scatter(dv["tau_c"], dv["kappa"], s=42, c=ANQI[0], edgecolors="k",
           linewidths=0.5, zorder=3, label="LOSO-derived point (5 folds)")
for (tc, kp), g in dv.groupby([dv["tau_c"].round(4), dv["kappa"].round(4)]):
    lab = ",".join(f"s{int(s_)}" for s_ in sorted(g["heldout_seed"]))
    ax.annotate(lab, (tc, kp), textcoords="offset points", xytext=(4, 3),
                fontsize=5.5, color="0.3")
ax.scatter([0.65], [0.4], marker="*", s=110, c=RED, edgecolors="k",
           linewidths=0.5, zorder=4, label="adopted (0.65, 0.40)")
ax.set_xlim(0.28, 0.72)
ax.set_ylim(0.36, 0.45)
ax.set_xlabel("coherence threshold τ_c")
ax.set_ylabel("gain-ratio threshold κ")
ax.set_title("LOSO threshold re-derivation")
ax.legend(fontsize=5.5, loc="upper left")
panel_letter(ax, "a")
style_ax(ax)

# (b) 执行器间的审计信号（x=AdaBN，y=CORAL/Tent；红圈=该执行器下产害却被信任）
ax = axes[1]
scen_c = {"L8->S2": ANQI[0], "S2->L8": ANQI[2], "MN+WI->FL": ORANGE, "FL->MN+WI": RED}
base = exe[exe["executor"] == "adabn"].set_index(["scenario", "seed"])
for op, mk in [("coral", "o"), ("tent", "^")]:
    d = exe[exe["executor"] == op].set_index(["scenario", "seed"])
    ax.scatter(base["coherence"], d["coherence"], marker=mk, s=38,
               c=[scen_c[s] for s in d.index.get_level_values(0)],
               edgecolors="k", linewidths=0.5, zorder=3)
# CORAL 反例圈注：L8->S2 seed4（coh 0.038 却产害 15.4%）
ax.scatter([0.104434], [0.038114], s=260, facecolors="none",
           edgecolors=RED, linewidths=1.4, zorder=4)
ax.plot([0, 1.05], [0, 1.05], ls=":", lw=0.8, color="0.5")
ax.axvline(0.65, color="0.6", ls="--", lw=0.8)
ax.axhline(0.65, color="0.6", ls="--", lw=0.8)
# 左上区 x<0.35,y>0.82 经 step8_executor_runs.csv 验证为空区
ax.text(0.03, 0.97, "red circle: CORAL adapts\nharmfully (15.4%) yet\nincoherently (trusted)",
        transform=ax.transAxes, fontsize=5.5, color=RED, ha="left", va="top",
        linespacing=1.5)
ax.set_xlim(-0.03, 1.06)
ax.set_ylim(-0.03, 1.06)
ax.set_xlabel("Coherence with AdaBN executor")
ax.set_ylabel("Coherence with alt. executor")
ax.set_title("Audit signal across executors")
handles_op = [Line2D([], [], marker="o", ls="", c="0.35", label="CORAL executor"),
              Line2D([], [], marker="^", ls="", c="0.35", label="Tent executor")]
panel_letter(ax, "b")
style_ax(ax)

# (c) 合成漂移：连贯度 vs 漂移幅度（按条件聚合 4 种子 56 批）
ax = axes[2]
def _agg(d):
    return pd.Series({"mean_fd": d["fd"].mean(),
                      "coherence": abs(d["shift_mean"].mean()) / (d["shift_absmean"].mean() + 1e-12)})
csum = synth.groupby(["cond_type", "level"]).apply(_agg, include_groups=False).reset_index()
for ct, mk, c_, lab in [("gain", "o", ANQI[0], "gain drift (calibration)"),
                        ("noise", "^", ORANGE, "noise drift (sample-specific)")]:
    d = csum[csum["cond_type"] == ct]
    ax.scatter(d["mean_fd"], d["coherence"], marker=mk, s=42, c=c_,
               edgecolors="k", linewidths=0.5, label=lab, zorder=3)
d0 = csum[csum["cond_type"] == "none"]
ax.scatter(d0["mean_fd"], d0["coherence"], marker="D", s=38, c="0.4",
           edgecolors="k", linewidths=0.5, label="no injection", zorder=3)
# 16 对等幅度配对连接线（v2：逐种子 fd 匹配 gain vs noise）
for _, p in mpairs.iterrows():
    ax.plot([p["fd_gain"], p["fd_noise"]], [p["coh_gain"], p["coh_noise"]],
            ls="--", lw=0.7, color="0.65", zorder=2)
ax.axhline(0.65, color="0.6", ls="--", lw=0.8)
ax.text(0.845, 0.665, "τ_c = 0.65", fontsize=6, color="0.35", ha="left", va="bottom")
ax.text(1.32, 0.02, "noise > gain in 11/16\nmatched pairs (median 1.2x)",
        fontsize=5.5, color="0.25", ha="right", va="bottom", linespacing=1.8)
ax.set_xlim(0.82, 1.34)
ax.set_ylim(-0.02, 0.72)
ax.set_xlabel("Mean drift magnitude s_FD")
ax.set_ylabel("Coherence (56 batches)")
ax.set_title("Synthetic drift injection\n(L8$\\to$S2, seeds 0--3)")
ax.legend(fontsize=5.5, loc="upper right", bbox_to_anchor=(1.0, 0.88))
panel_letter(ax, "c")
style_ax(ax)

fig.legends.clear()
handles_scen = [Line2D([], [], marker="o", ls="", c=v, markeredgecolor="k",
                       markeredgewidth=0.5, label=k) for k, v in scen_c.items()]
fig.legend(handles=handles_op, loc="lower center", ncol=2, fontsize=6,
           frameon=False, bbox_to_anchor=(0.5, 0.072))
fig.legend(handles=handles_scen, loc="lower center", ncol=4, fontsize=6,
           frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=[0, 0.13, 1, 1])
save_pub(fig, "fig9_supp_experiments")
plt.close(fig)
print("all MDPI figures done")
