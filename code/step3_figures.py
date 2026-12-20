# -*- coding: utf-8 -*-
"""
Fig 7（门控端到端）+ Fig 8（漂移分型信任判决）绘制
数据源：results/step3_gate_batches.csv / step3_gate_runs.csv / step3_gate_c1.csv
色板：hero=ANQI_BLUE（门控），DEEP 灰阶对照基线；阈值线红/橙虚线（路由规范）。
输出：results/fig7_gate_e2e.png、results/fig8_drift_typing.png（300 dpi）
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

DEEP = ["#4C72B0", "#C44E52", "#55A868", "#DD8452"]
ANQI = ["#1B3B71", "#2D60A3", "#3F85D5", "#59A9F1", "#7CB8F6"]
GRAY = "#8C8C8C"


def style_ax(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8.5)
    ax.yaxis.label.set_size(10)
    ax.xaxis.label.set_size(10)
    ax.title.set_size(10.5)


b = pd.read_csv(RES / "step3_gate_batches.csv")
r = pd.read_csv(RES / "step3_gate_runs.csv")
clean = b[~b["corrupt"]].copy()

# ---------- Fig 7 ----------
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
ax = axes[0]
arms = [("rmse_frozen", "Frozen", GRAY, "-"),
        ("rmse_uncond", "Ungated TTA (AdaBN)", DEEP[1], "-"),
        ("rmse_adapt_only", "Adapt-only (patent style)", DEEP[3], "--"),
        ("rmse_screen", "Screen-only", DEEP[2], "--"),
        ("rmse_gated", "Gated (ours)", ANQI[0], "-")]
for col, lab, c, ls in arms:
    d = clean.dropna(subset=[col]).sort_values("fd", ascending=False)
    cover, rms = [], []
    for frac in np.linspace(1.0, 0.3, 29):
        k = max(10, int(len(d) * frac))
        dd = d.tail(k)          # 已按风险降序 → 尾部=最低风险 retained
        w = np.repeat(dd[col].to_numpy() ** 2, dd["n"].to_numpy())
        cover.append(frac)
        rms.append(float(np.sqrt(w.mean())))
    ax.plot(np.array(cover) * 100, rms, ls, color=c, lw=2 if "ours" in lab else 1.4,
            label=lab, alpha=1 if "ours" in lab else 0.85)
ax.set_xlabel("Coverage (% lowest-risk batches retained)")
ax.set_ylabel("Pooled RMSE (log10 µg/L)")
ax.set_title("(a) Risk–coverage curves (all scenarios pooled)")
ax.legend(fontsize=8, frameon=False)
style_ax(ax)

ax = axes[1]
scen_order = ["L8->S2", "S2->L8", "MN+WI->FL", "FL->MN+WI"]
x = np.arange(len(scen_order))
w = 0.16
for i, (col, lab, c, _) in enumerate(arms):
    vals = []
    for sc in scen_order:
        dd = clean[clean["scenario"] == sc].dropna(subset=[col])
        ww = np.repeat(dd[col].to_numpy() ** 2, dd["n"].to_numpy())
        vals.append(float(np.sqrt(ww.mean())))
    ax.bar(x + (i - 2) * w, vals, w * 0.9, color=c, label=lab,
           alpha=1 if "ours" in lab else 0.75)
for i, sc in enumerate(scen_order):
    rr = r[r["scenario"] == sc]
    ax.text(i, ax.get_ylim()[1] * 0.99, f"rej {rr['reject_rate_gated_clean'].mean():.1%}",
            ha="center", va="top", fontsize=7.5, color=ANQI[0])
ax.set_xticks(x)
ax.set_xticklabels(scen_order, fontsize=8.5)
ax.set_ylabel("Pooled RMSE (log10 µg/L)")
ax.set_title("(b) Per-scenario RMSE by arm (gate rejection annotated)")
ax.legend(fontsize=7.5, frameon=False, ncol=2)
style_ax(ax)
fig.tight_layout()
fig.savefig(RES / "fig7_gate_e2e.png", dpi=300, bbox_inches="tight")
print("fig7 saved")

# ---------- Fig 8：漂移分型信任判决象限 ----------
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
ax = axes[0]
scen_style = {"L8->S2": (ANQI[0], "o"), "S2->L8": (ANQI[2], "s"),
              "MN+WI->FL": (DEEP[3], "^"), "FL->MN+WI": (DEEP[1], "v")}
for sc, (c, mk) in scen_style.items():
    d = r[r["scenario"] == sc]
    ax.scatter(d["coherence"], d["seg_gain_ratio"], c=c, marker=mk, s=70,
               edgecolors="k", linewidths=0.5, label=sc, zorder=3)
ax.axvline(0.65, color="#C44E52", ls="--", lw=1.4)
ax.axhline(0.4, color="#DD8452", ls="--", lw=1.4)
ax.text(0.30, 0.72, "TRUSTED\n(adapt)", fontsize=9, color=ANQI[0],
        ha="center", fontweight="bold")
ax.text(0.86, 0.22, "UNTRUSTED\n(freeze)", fontsize=9, color="#C44E52",
        ha="center", fontweight="bold")
ax.text(0.655, 1.02, r"$\tau_c$=0.65", fontsize=8, color="#C44E52")
ax.text(1.0, 0.405, r"$\kappa$=0.4", fontsize=8, color="#DD8452", ha="right")
ax.set_xlabel("Movement coherence  $c$ (segment audit)")
ax.set_ylabel("Median gain-explained ratio")
ax.set_title("(a) Segment trust verdict: two-signal AND rule\n(20 segments = 4 scenarios × 5 seeds)")
ax.legend(fontsize=8, frameon=False, loc="upper left")
ax.set_xlim(0, 1.02)
ax.set_ylim(-0.05, 1.0)
style_ax(ax)

ax = axes[1]
# 段级净效应 vs 信任判决：trusted 段 ΔRMSE<0，untrusted 段 ΔRMSE>0
rows = []
for (sc, seed), g in clean.groupby(["scenario", "seed"]):
    dd = g.dropna(subset=["rmse_uncond"])
    w_ = dd["n"].to_numpy()
    d_un = float(np.sqrt((dd["rmse_uncond"] ** 2 * w_).sum() / w_.sum()) -
                 np.sqrt((dd["rmse_frozen"] ** 2 * w_).sum() / w_.sum()))
    rows.append({"scenario": sc, "seed": seed, "d_rmse_uncond": d_un})
dr = pd.DataFrame(rows)
m = r.merge(dr, on=["scenario", "seed"])
for trusted, mk, lab in [(True, "o", "trusted"), (False, "x", "untrusted")]:
    dd = m[m["trusted"] == trusted]
    ax.scatter(dd["coherence"], dd["d_rmse_uncond"], marker=mk, s=70,
               c=[scen_style[s][0] for s in dd["scenario"]],
               edgecolors="k", linewidths=0.5, label=lab, zorder=3)
ax.axvline(0.65, color="#C44E52", ls="--", lw=1.4)
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel("Movement coherence  $c$ (segment audit)")
ax.set_ylabel(r"$\Delta$RMSE of ungated AdaBN (log10 µg/L)")
ax.set_title("(b) Audit signal vs. true adaptation outcome\n(negative = adaptation would have helped)")
ax.legend(fontsize=8, frameon=False)
style_ax(ax)
fig.tight_layout()
fig.savefig(RES / "fig8_drift_typing.png", dpi=300, bbox_inches="tight")
print("fig8 saved")
