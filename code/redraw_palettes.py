"""用技能色板路由表重绘验证门三张图：A 版=路由规范版(PALETTE_DEEP)，B 版=代号鸢版。
输出到 results/palette_demo/（各 3 张，共 6 张，300 dpi）。
样式规范（design-theory.md）：只留左/下轴脊、无网格、tight_layout、阈值线红/橙虚线。
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DEMO = RES / "palette_demo"
DEMO.mkdir(exist_ok=True)

DEEP = ["#4C72B0", "#C44E52", "#55A868", "#DD8452"]
LIUZHANG = {"teal": "#1F7289", "red": "#9D2B26", "navy": "#2E3879",
            "aqua": "#8DCECA", "khaki": "#E5CE8A"}
ACHAN = {"crimson": "#D85467", "purple": "#7D71A6", "teal": "#829294",
         "apricot": "#E9BD8A", "salmon": "#FFAFA8"}
ANQI_BLUE = ["#1B3B71", "#2D60A3", "#3F85D5", "#59A9F1", "#7CB8F6",
             "#9FCEFC", "#C5E2FE", "#ECF5FE"]

CMAP_ANQI_SEQ = LinearSegmentedColormap.from_list("anqi_seq", ANQI_BLUE[::-1])
CMAP_ACHAN_SEQ = LinearSegmentedColormap.from_list(
    "achan_seq", [ACHAN["salmon"], ACHAN["crimson"], "#7A1E33"])


def style_ax(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8.5)
    ax.yaxis.label.set_size(10)
    ax.xaxis.label.set_size(10)
    ax.title.set_size(10.5)


# ---------- 数据 ----------
m1 = pd.read_csv(RES / "step1_metrics.csv")
h1 = pd.read_csv(RES / "h1_signals.csv")

# fig3 需要重算双星分歧与误差
from sklearn.ensemble import RandomForestRegressor
l1 = pd.read_csv(ROOT / "data" / "data" / "matchups_all.csv", parse_dates=["date"])
s2 = pd.read_csv(ROOT / "data" / "data" / "s2_matchups.csv", parse_dates=["date"])
paired = l1.merge(s2, on=["site_id", "date"], how="inner", suffixes=("_l1", "_s2"))


def feats(b, g, r, n):
    eps = 1e-4
    b = np.clip(b, eps, None); g = np.clip(g, eps, None)
    r = np.clip(r, eps, None); n = np.clip(n, eps, None)
    return np.column_stack([b, g, r, n, (n - r) / (n + r), (g - n) / (g + n),
                            g / r, r / b, n / r, n - r,
                            np.log10(b), np.log10(g), np.log10(r), np.log10(n)])


X_l1 = feats(paired["refl_blue"], paired["refl_green"], paired["refl_red"], paired["refl_nir08"])
X_s2 = feats(paired["s2_B02"], paired["s2_B03"], paired["s2_B04"], paired["s2_B08"])
y = np.log10(paired["chla_l1"].clip(lower=0.1).to_numpy())
rf = RandomForestRegressor(n_estimators=400, min_samples_leaf=2, n_jobs=-1, random_state=0).fit(X_l1, y)
pred_s2 = rf.predict(X_s2)
err = np.abs(pred_s2 - y)
dual = np.abs(pred_s2 - rf.predict(X_l1))


# ---------- 图 1：传感器内 vs 跨传感器 ----------
w = m1[m1["experiment"] == "within_sensor"]
c = m1[m1["experiment"] == "cross_sensor"]

for tag, colors in (("deep", (DEEP[0], DEEP[1])),
                    ("dhy", (LIUZHANG["teal"], LIUZHANG["red"]))):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), sharey=True)
    axes[0].bar(range(len(w)), w["r2"], color=colors[0], width=0.62)
    axes[0].set_xticks(range(len(w)))
    axes[0].set_xticklabels(w["setting"], fontsize=8.5)
    axes[0].set_title("(a) Within-sensor (GroupKFold by lake)")
    axes[0].set_ylabel("R$^2$ (log$_{10}$ Chl-a)")
    axes[1].bar(range(len(c)), c["r2"], color=colors[1], width=0.62)
    axes[1].set_xticks(range(len(c)))
    axes[1].set_xticklabels([s.replace(" -> ", "\n$\\to$") for s in c["setting"]], fontsize=8)
    axes[1].set_title("(b) Cross-sensor transfer")
    for ax in axes:
        style_ax(ax)
        for i, v in enumerate(ax.containers[0].datavalues):
            ax.text(i, v + 0.008, f"{v:.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(DEMO / f"fig1_transfer_{tag}.png", dpi=300)
    plt.close(fig)

# ---------- 图 2：H1 信号 ----------
hh = h1[h1["signal"] != "COMBINED_oof"].reset_index(drop=True)
comb = h1[h1["signal"] == "COMBINED_oof"].reset_index(drop=True)
labels = list(hh["signal"]) + [f"COMBINED ({r['scenario'].split('_')[0]})" for _, r in comb.iterrows()]
vals = list(hh["spearman_rho"]) + list(comb["spearman_rho"])
isA = [s.startswith("A") for s in hh["scenario"]] + [s.startswith("A") for s in comb["scenario"]]
isComb = [False] * len(hh) + [True] * len(comb)

for tag in ("deep", "dhy"):
    fig, ax = plt.subplots(figsize=(9.2, 3.8))
    for i, (v, a, cb) in enumerate(zip(vals, isA, isComb)):
        if tag == "deep":
            col = DEEP[3] if cb else (DEEP[0] if a else DEEP[2])
        else:
            col = LIUZHANG["red"] if cb else (LIUZHANG["teal"] if a else LIUZHANG["navy"])
        ax.bar(i, v, color=col, width=0.66)
    ax.axhline(0.3, color="red", ls="--", lw=1)
    ax.axhline(0.15, color="orange", ls="--", lw=1)
    ax.text(-0.45, 0.322, "gate $\\rho$=0.3 (continue)", color="red",
            fontsize=7.5, ha="left")
    ax.text(-0.45, 0.172, "gate $\\rho$=0.15 (stop)", color="darkorange",
            fontsize=7.5, ha="left")
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, fontsize=7, rotation=45, ha="right")
    ax.set_ylabel("Spearman $\\rho$ (signal vs |error|)")
    style_ax(ax)
    fig.tight_layout()
    fig.savefig(DEMO / f"fig2_h1_signals_{tag}.png", dpi=300)
    plt.close(fig)

# ---------- 图 3：双星一致性 ----------
bins = np.quantile(dual, np.linspace(0, 1, 11))
idx = np.digitize(dual, bins[1:-1])
bx = [np.median(dual[idx == i]) for i in range(10)]
by = [np.mean(err[idx == i]) for i in range(10)]

for tag, (cmap1, cmap2) in (("deep", ("viridis", "plasma")),
                            ("dhy", (CMAP_ANQI_SEQ, CMAP_ACHAN_SEQ))):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0))
    hb = axes[0].hexbin(dual, err, gridsize=40, cmap=cmap1, mincnt=1, bins="log")
    axes[0].plot(bx, by, "r-o", lw=1.4, ms=3.5, label="binned mean")
    axes[0].set_xlabel("dual-sensor disagreement |pred(S2) $-$ pred(L8)|")
    axes[0].set_ylabel("deployment |error| (log$_{10}$ Chl-a)")
    axes[0].set_title("(a) L8 model deployed on S2")
    axes[0].legend(fontsize=8, frameon=False)
    cb = plt.colorbar(hb, ax=axes[0]); cb.set_label("log$_{10}$ count", fontsize=8)
    from matplotlib.colors import PowerNorm
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=np.quantile(dual, 0.99)) if tag == "dhy" else None
    sc = axes[1].scatter(10 ** y, 10 ** np.clip(pred_s2, -2, 4), s=7, alpha=0.45,
                         c=dual, cmap=cmap2, norm=norm, edgecolor="none")
    axes[1].plot([0.3, 3000], [0.3, 3000], "k--", lw=1)
    axes[1].set_xscale("log"); axes[1].set_yscale("log")
    axes[1].set_xlabel("observed Chl-a ($\\mu$g/L)")
    axes[1].set_ylabel("predicted (L8 model on S2)")
    axes[1].set_title("(b) predictions colored by disagreement")
    cb2 = plt.colorbar(sc, ax=axes[1]); cb2.set_label("dual disagreement", fontsize=8)
    for ax in axes:
        style_ax(ax)
    fig.tight_layout()
    fig.savefig(DEMO / f"fig3_dual_scatter_{tag}.png", dpi=300)
    plt.close(fig)

print("done ->", DEMO)
for p in sorted(DEMO.glob("*.png")):
    print(" ", p.name)
