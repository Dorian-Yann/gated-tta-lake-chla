"""步骤 1.5 + 1.6：无门控 TTA 反转证据 + 物理违反度信号 AUC（同脚本批次）

步骤 1.5 判据（预先写死）：≥1 个场景下，某无门控适应显著劣于冻结模型
  （按样本绝对误差配对 Wilcoxon，p<0.05 且中位误差上升）。
步骤 1.6 判据：物理信号标记"有害适应"（ΔR² < -0.02）的 AUC ≥ 0.7 → P2 成立；
  0.6–0.7 降级为辅助；<0.6 撤下 P2。

TTA 家族（全部无标签、source-free，numpy/sklearn 实现）：
  coral     : 目标特征向源域统计对齐（whiten-recolor）后用冻结模型
  pl_single : 伪标签自训练（单轮，置信度 top50%）
  pl_iter   : 迭代伪标签（3 轮 30/50/70%）——专利式 TTA 循环的回归版复现

场景（4）：L8→S2、S2→L8（配对集）；MN+WI→FL、FL→MN+WI（Landsat 全量）。
每场景 × 每方法 × 5 种子 = 60 次适应运行。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import roc_auc_score, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "data"
OUT = ROOT / "results"
DEEP = ["#4C72B0", "#C44E52", "#55A868", "#DD8452"]
LZ = {"teal": "#1F7289", "red": "#9D2B26", "navy": "#2E3879"}
EPS = 1e-4
SEEDS = [0, 1, 2, 3, 4]


def feats(b, g, r, n):
    b = np.clip(np.asarray(b, float), EPS, None)
    g = np.clip(np.asarray(g, float), EPS, None)
    r = np.clip(np.asarray(r, float), EPS, None)
    n = np.clip(np.asarray(n, float), EPS, None)
    return np.column_stack([b, g, r, n, (n - r) / (n + r), (g - n) / (g + n),
                            g / r, r / b, n / r, n - r,
                            np.log10(b), np.log10(g), np.log10(r), np.log10(n)])


def rf(seed):
    return RandomForestRegressor(n_estimators=400, min_samples_leaf=2,
                                 n_jobs=-1, random_state=seed)


def r2_log(y, p):
    p = np.clip(p, -2, 4)
    ss = 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
    return float(ss)


def tree_std(model, X):
    return np.stack([t.predict(X) for t in model.estimators_]).std(axis=0)


# ---------------- TTA 方法（全部无标签） ----------------

def tta_coral(Xs, ys, Xt, seed):
    """目标特征向源域对齐（whiten-recolor），模型不动。"""
    lam = 1e-3
    Cs = np.cov(Xs.T) + lam * np.eye(Xs.shape[1])
    Ct = np.cov(Xt.T) + lam * np.eye(Xt.shape[1])
    def sqrtinv(C):
        w, V = np.linalg.eigh(C)
        return V @ np.diag(1 / np.sqrt(np.clip(w, 1e-12, None))) @ V.T
    def sqrt(C):
        w, V = np.linalg.eigh(C)
        return V @ np.diag(np.sqrt(np.clip(w, 1e-12, None))) @ V.T
    A = sqrtinv(Ct) @ sqrt(Cs)
    Xt_al = (Xt - Xt.mean(0)) @ A + Xs.mean(0)
    m = rf(seed).fit(Xs, ys)
    return m.predict(Xt_al), m


def tta_pl(Xs, ys, Xt, seed, rounds=(0.5,)):
    """伪标签自训练：冻结模型预测目标域，取置信度 top-q 重新训练。"""
    m0 = rf(seed).fit(Xs, ys)
    X_cur, y_cur = Xs.copy(), ys.copy()
    m = m0
    for q in rounds:
        pred_t = m.predict(Xt)
        conf = tree_std(m, Xt)
        thr = np.quantile(conf, 1 - q)
        sel = conf <= thr
        m = rf(seed).fit(np.vstack([X_cur, Xt[sel]]),
                         np.concatenate([y_cur, pred_t[sel]]))
        X_cur = np.vstack([Xs, Xt[sel]])
        y_cur = np.concatenate([ys, pred_t[sel]])
    return m.predict(Xt), m


TTA = {
    "coral": lambda Xs, ys, Xt, s: tta_coral(Xs, ys, Xt, s),
    "pl_single": lambda Xs, ys, Xt, s: tta_pl(Xs, ys, Xt, s, rounds=(0.5,)),
    "pl_iter": lambda Xs, ys, Xt, s: tta_pl(Xs, ys, Xt, s, rounds=(0.3, 0.5, 0.7)),
}


# ---------------- 物理信号（无标签） ----------------

def physics_anchor(Xs, ys):
    """OC 型物理锚：ndci -> log10 chla 三次多项式（源域标签拟合，部署期只依赖光谱）。"""
    ndci_s = Xs[:, 4]
    coef = np.polyfit(ndci_s, ys, 3)
    return np.poly1d(coef)


def phys_signals(pred_before, pred_after, Xt, anchor):
    ndci_t = Xt[:, 4]
    phys = anchor(ndci_t)
    s1 = np.mean(np.abs(pred_after - phys)) - np.mean(np.abs(pred_before - phys))  # 锚偏离增量
    sb = stats.spearmanr(pred_before, ndci_t).statistic
    sa = stats.spearmanr(pred_after, ndci_t).statistic
    s2 = sb - sa  # 生物光学单调性破坏度（越大越坏）
    move = np.abs(pred_after - pred_before)
    s3 = float(np.mean(move))  # 适应移动总量
    return {"anchor_dev": float(s1), "mono_drop": float(s2), "move_total": s3}


def main():
    sys.stdout.reconfigure(line_buffering=True)
    l1 = pd.read_csv(DATA / "matchups_all.csv", parse_dates=["date"])
    s2 = pd.read_csv(DATA / "s2_matchups.csv", parse_dates=["date"])
    paired = l1.merge(s2, on=["site_id", "date"], how="inner", suffixes=("_l1", "_s2"))
    y_pair = np.log10(paired["chla_l1"].clip(lower=0.1).to_numpy())
    X_l1 = feats(paired["refl_blue"], paired["refl_green"], paired["refl_red"], paired["refl_nir08"])
    X_s2 = feats(paired["s2_B02"], paired["s2_B03"], paired["s2_B04"], paired["s2_B08"])

    df = l1.dropna(subset=["chla", "refl_blue", "refl_green", "refl_red", "refl_nir08"])
    X_all = feats(df["refl_blue"], df["refl_green"], df["refl_red"], df["refl_nir08"])
    y_all = np.log10(df["chla"].clip(lower=0.1).to_numpy())
    state = df["state"].astype(str).to_numpy()

    scenarios = {
        "L8->S2": (X_l1, y_pair, X_s2, y_pair),
        "S2->L8": (X_s2, y_pair, X_l1, y_pair),
        "MN+WI->FL": (X_all[np.isin(state, ["MN", "WI"])], y_all[np.isin(state, ["MN", "WI"])],
                      X_all[state == "FL"], y_all[state == "FL"]),
        "FL->MN+WI": (X_all[state == "FL"], y_all[state == "FL"],
                      X_all[np.isin(state, ["MN", "WI"])], y_all[np.isin(state, ["MN", "WI"])]),
    }

    runs = []
    for sc_name, (Xs, ys, Xt, yt) in scenarios.items():
        anchor = physics_anchor(Xs, ys)
        for seed in SEEDS:
            m0 = rf(seed).fit(Xs, ys)
            pred0 = m0.predict(Xt)
            r2_0 = r2_log(yt, pred0)
            for meth, fn in TTA.items():
                pred_a, _ = fn(Xs, ys, Xt, seed)
                r2_a = r2_log(yt, pred_a)
                sig = phys_signals(pred0, pred_a, Xt, anchor)
                # 配对 Wilcoxon（按样本绝对误差）
                e0, ea = np.abs(pred0 - yt), np.abs(pred_a - yt)
                wp = stats.wilcoxon(e0, ea).pvalue
                runs.append({"scenario": sc_name, "method": meth, "seed": seed,
                             "r2_frozen": r2_0, "r2_adapted": r2_a,
                             "delta_r2": r2_a - r2_0,
                             "median_err_frozen": float(np.median(e0)),
                             "median_err_adapted": float(np.median(ea)),
                             "wilcoxon_p": float(wp), **sig})
                print(f"{sc_name:<10} {meth:<10} seed{seed}  "
                      f"R2 {r2_0:+.3f} -> {r2_a:+.3f} (d={r2_a - r2_0:+.3f})  p={wp:.2e}")
    R = pd.DataFrame(runs)
    R.to_csv(OUT / "step15_tta_runs.csv", index=False)

    # ---------------- 步骤 1.5 判定：反转证据 ----------------
    verdict15 = []
    for (sc, meth), g in R.groupby(["scenario", "method"]):
        harmful = g[(g["delta_r2"] < -0.02) & (g["wilcoxon_p"] < 0.05)]
        verdict15.append({"scenario": sc, "method": meth,
                          "mean_delta_r2": float(g["delta_r2"].mean()),
                          "min_delta_r2": float(g["delta_r2"].min()),
                          "n_harmful_sig": int(len(harmful)), "n_runs": int(len(g))})
    V = pd.DataFrame(verdict15)
    V.to_csv(OUT / "step15_tta_reversal.csv", index=False)
    gate15 = bool((V["n_harmful_sig"] > 0).any())
    print("\n=== 步骤 1.5 ===")
    print(V.to_string(index=False))
    print(f"gate 1.5 (>=1 scenario-method with significant harmful runs): {gate15}")

    # ---------------- 步骤 1.6 判定：物理信号 AUC ----------------
    R["harmful"] = (R["delta_r2"] < -0.02).astype(int)
    auc_rows = []
    if R["harmful"].sum() >= 5 and (1 - R["harmful"]).sum() >= 5:
        for sig in ["anchor_dev", "mono_drop", "move_total"]:
            auc = roc_auc_score(R["harmful"], R[sig])
            auc_rows.append({"signal": sig, "auc": float(auc)})
    A = pd.DataFrame(auc_rows)
    A.to_csv(OUT / "step16_physics_auc.csv", index=False)
    best_auc = float(A["auc"].max()) if len(A) else float("nan")
    gate16 = "PASS" if best_auc >= 0.7 else ("WEAK" if best_auc >= 0.6 else "FAIL")
    print("\n=== 步骤 1.6 ===")
    print(A.to_string(index=False))
    print(f"harmful runs: {int(R['harmful'].sum())}/{len(R)}, best AUC={best_auc:.3f} -> {gate16}")

    # ---------------- 图 5：TTA ΔR² 分布 ----------------
    fig, ax = plt.subplots(figsize=(9.2, 3.8))
    methods = list(TTA.keys())
    scs = list(scenarios.keys())
    width = 0.26
    for j, meth in enumerate(methods):
        xs, mus, los, his = [], [], [], []
        for i, sc in enumerate(scs):
            g = R[(R["scenario"] == sc) & (R["method"] == meth)]["delta_r2"]
            xs.append(i + (j - 1) * width)
            mus.append(g.mean())
            los.append(g.mean() - g.min())
            his.append(g.max() - g.mean())
        ax.bar(xs, mus, width=width, yerr=[los, his], capsize=2.5,
               color=[LZ["teal"], LZ["red"], LZ["navy"]][j], label=meth,
               error_kw=dict(lw=0.8))
    ax.axhline(0, color="k", lw=0.8)
    ax.axhline(-0.02, color="red", ls="--", lw=1)
    ax.text(3.35, -0.028, "harmful threshold (-0.02)", color="red", fontsize=7.5)
    ax.set_xticks(range(len(scs)))
    ax.set_xticklabels(scs, fontsize=8.5)
    ax.set_ylabel("$\\Delta$R$^2$ (adapted $-$ frozen)")
    ax.legend(fontsize=8, frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_tta_reversal.png", dpi=300)
    plt.close(fig)

    # ---------------- 图 6：物理信号 ----------------
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9))
    if len(A):
        for k, sig in enumerate(["anchor_dev", "mono_drop", "move_total"]):
            fpr, tpr, _ = roc_curve(R["harmful"], R[sig])
            axes[0].plot(fpr, tpr, color=DEEP[k], lw=1.6,
                         label=f"{sig} (AUC={A.loc[A['signal']==sig,'auc'].iloc[0]:.2f})")
        axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
        axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR")
        axes[0].set_title("(a) physics signals flag harmful adaptation")
        axes[0].legend(fontsize=8, frameon=False)
    best_sig = A.loc[A["auc"].idxmax(), "signal"] if len(A) else "anchor_dev"
    for h, col, lab in ((1, LZ["red"], "harmful"), (0, LZ["teal"], "benign")):
        g = R[R["harmful"] == h]
        axes[1].scatter(g[best_sig], g["delta_r2"], s=16, alpha=0.75, color=col,
                        edgecolor="none", label=lab)
    axes[1].axhline(-0.02, color="red", ls="--", lw=1)
    axes[1].axvline(0, color="k", lw=0.6)
    axes[1].set_xlabel(best_sig)
    axes[1].set_ylabel("$\\Delta$R$^2$")
    axes[1].set_title(f"(b) {best_sig} vs adaptation outcome")
    axes[1].legend(fontsize=8, frameon=False)
    for ax in axes:
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig6_physics_auc.png", dpi=300)
    plt.close(fig)

    (OUT / "step15_16_summary.json").write_text(json.dumps(
        {"gate15_reversal_evidence": gate15, "gate16": gate16,
         "best_auc": best_auc, "n_runs": len(R),
         "n_harmful": int(R["harmful"].sum())}, indent=2, ensure_ascii=False))
    print(f"\noutputs -> {OUT}")


if __name__ == "__main__":
    main()
