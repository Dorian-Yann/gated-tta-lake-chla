"""验证门步骤 1 + H1（水色反演持续学习方案 v1.2）

步骤 1：复现 Zenodo 23273335 的跨传感器/跨区域失效（RF，作者协议）。
H1    ：无标签信号对部署期反演误差的可预测性（Spearman rho）。
        判据（预先写死，方案第七节）：
          rho >= 0.3   -> 继续（H1 成立）
          0.15-0.3     -> 修订（P2 物理信号顶上）
          rho < 0.15   -> 停止，降级为协议论文

场景 A（跨传感器部署）：Landsat 训练 -> Sentinel-2 部署（同站点同日期配对样本）
场景 B（跨区域部署）  ：MN+WI 训练 -> FL 部署（Landsat 全量数据）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "data"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

EPS = 1e-4


def common_features(blue, green, red, nir):
    """与原作者一致的 14 维公共特征（两传感器可对齐的最小特征集）。"""
    b = np.clip(np.asarray(blue, float), EPS, None)
    g = np.clip(np.asarray(green, float), EPS, None)
    r = np.clip(np.asarray(red, float), EPS, None)
    n = np.clip(np.asarray(nir, float), EPS, None)
    cols = [b, g, r, n, (n - r) / (n + r), (g - n) / (g + n), g / r, r / b, n / r, n - r,
            np.log10(b), np.log10(g), np.log10(r), np.log10(n)]
    names = ["blue", "green", "red", "nir", "ndci", "ndwi", "ratio_gr", "ratio_rb",
             "ratio_nr", "two_bda", "log_blue", "log_green", "log_red", "log_nir"]
    return np.column_stack(cols), names


def rf():
    return RandomForestRegressor(n_estimators=400, min_samples_leaf=2, n_jobs=-1, random_state=0)


def score(y, p):
    p = np.clip(p, -2, 4)
    yt, yp = 10 ** y, 10 ** p
    ape = np.abs(yp - yt) / np.maximum(yt, 1e-9) * 100
    return {"n": int(len(y)), "r2": float(r2_score(y, p)),
            "rmse_log": float(np.sqrt(mean_squared_error(y, p))),
            "mae_log": float(mean_absolute_error(y, p)),
            "median_ape": float(np.nanmedian(ape))}


def tree_std(model, X):
    """RF 逐树预测标准差：无标签不确定性代理。"""
    preds = np.stack([t.predict(X) for t in model.estimators_])
    return preds.std(axis=0)


def deployment_signals(model, X_train, X_test, extra=None):
    """部署端可计算的无标签信号（不许用标签）。"""
    sig = {}
    # 1) 树间不确定性
    sig["tree_std"] = tree_std(model, X_test)
    # 2) 特征空间 kNN 距离（分布外程度）
    mu, sd = X_train.mean(0), X_train.std(0) + 1e-12
    Ztr, Zte = (X_train - mu) / sd, (X_test - mu) / sd
    nn = NearestNeighbors(n_neighbors=10).fit(Ztr)
    sig["knn_dist"] = nn.kneighbors(Zte)[0].mean(1)
    # 3) Mahalanobis 距离（Ledoit-Wolf 收缩）
    lw = LedoitWolf().fit(Ztr)
    sig["mahalanobis"] = lw.mahalanobis(Zte)
    # 4) 波段比值不变量偏移（训练分布中位数为锚）
    for i, name in [(4, "ndci"), (6, "ratio_gr"), (8, "ratio_nr")]:
        sig[f"shift_{name}"] = np.abs(X_test[:, i] - np.median(X_train[:, i]))
    if extra:
        sig.update(extra)
    return sig


def spearman_table(abs_err, signals, scenario):
    rows = []
    for name, s in signals.items():
        s = np.asarray(s, float)
        mask = np.isfinite(s) & np.isfinite(abs_err)
        if mask.sum() < 30 or np.std(s[mask]) < 1e-12:
            continue
        rho, p = stats.spearmanr(s[mask], abs_err[mask])
        rows.append({"scenario": scenario, "signal": name,
                     "spearman_rho": float(rho), "p_value": float(p), "n": int(mask.sum())})
    return rows


def combined_signal_oof(abs_err, signals, groups):
    """多信号组合的诚实上限：GroupKFold(湖) 内训练 |err| 预测器，OOF 后算 Spearman。"""
    S = np.column_stack([np.asarray(v, float) for v in signals.values()])
    ok = np.isfinite(S).all(1) & np.isfinite(abs_err)
    S, e, g = S[ok], abs_err[ok], np.asarray(groups)[ok]
    oof = np.full(len(e), np.nan)
    for tr, te in GroupKFold(n_splits=5).split(S, e, g):
        m = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1,
                                  random_state=0).fit(S[tr], e[tr])
        oof[te] = m.predict(S[te])
    rho, p = stats.spearmanr(oof, e)
    return float(rho), float(p), int(len(e))


def main():
    sys.stdout.reconfigure(line_buffering=True)
    l1 = pd.read_csv(DATA / "matchups_all.csv", parse_dates=["date"])
    s2 = pd.read_csv(DATA / "s2_matchups.csv", parse_dates=["date"])
    paired = l1.merge(s2, on=["site_id", "date"], how="inner", suffixes=("_l1", "_s2"))
    print(f"paired site-dates: {len(paired)} ({paired['site_id'].nunique()} sites)")
    y_pair = np.log10(paired["chla_l1"].clip(lower=0.1).to_numpy())
    lake_pair = paired["site_id"].astype(str).to_numpy()
    X_l1, fnames = common_features(paired["refl_blue"], paired["refl_green"],
                                   paired["refl_red"], paired["refl_nir08"])
    X_s2, _ = common_features(paired["s2_B02"], paired["s2_B03"],
                              paired["s2_B04"], paired["s2_B08"])

    # ---------------- 步骤 1：复现失效 ----------------
    rows = []
    cv = GroupKFold(n_splits=5)
    for name, X in (("Landsat", X_l1), ("Sentinel-2", X_s2)):
        p = cross_val_predict(rf(), X, y_pair, cv=cv, groups=lake_pair)
        rows.append({"experiment": "within_sensor", "setting": name, **score(y_pair, p)})
        print(f"within {name:<12}: R2={rows[-1]['r2']:+.3f}")
    for tr_name, te_name, Xtr, Xte in (("Landsat", "Sentinel-2", X_l1, X_s2),
                                       ("Sentinel-2", "Landsat", X_s2, X_l1)):
        m = rf().fit(Xtr, y_pair)
        r = score(y_pair, m.predict(Xte))
        rows.append({"experiment": "cross_sensor", "setting": f"{tr_name} -> {te_name}", **r})
        print(f"cross {tr_name} -> {te_name:<12}: R2={r['r2']:+.3f}")
        if tr_name == "Landsat":
            pred_l1_on_s2 = m.predict(Xte)
            pred_l1_on_l1 = m.predict(X_l1)
            model_l1 = m
    # 跨区域（Landsat 全量）
    df = l1.dropna(subset=["chla", "refl_blue", "refl_green", "refl_red", "refl_nir08"])
    X_all, _ = common_features(df["refl_blue"], df["refl_green"], df["refl_red"], df["refl_nir08"])
    y_all = np.log10(df["chla"].clip(lower=0.1).to_numpy())
    state = df["state"].astype(str).to_numpy()
    site_all = df["site_id"].astype(str).to_numpy()
    for direction, src, tgt in (("MN+WI -> FL", np.isin(state, ["MN", "WI"]), state == "FL"),
                                ("FL -> MN+WI", state == "FL", np.isin(state, ["MN", "WI"]))):
        m = rf().fit(X_all[src], y_all[src])
        r = score(y_all[tgt], m.predict(X_all[tgt]))
        rows.append({"experiment": "spatial_transfer", "setting": f"Landsat: {direction}", **r})
        print(f"spatial {direction:<12}: R2={r['r2']:+.3f}")
        if direction == "MN+WI -> FL":
            spatial = dict(model=m, Xtr=X_all[src], ytr=y_all[src],
                           Xte=X_all[tgt], yte=y_all[tgt], site_te=site_all[tgt])
    pd.DataFrame(rows).to_csv(OUT / "step1_metrics.csv", index=False)

    # ---------------- H1：无标签信号 vs 部署误差 ----------------
    h1_rows = []
    # 场景 A：跨传感器部署
    errA = np.abs(pred_l1_on_s2 - y_pair)
    extraA = {"dual_consistency": np.abs(pred_l1_on_s2 - pred_l1_on_l1),
              "day_gap": paired["day_gap_s2"].to_numpy(float),
              "cloud_cover": paired["s2_cloud"].to_numpy(float)}
    sigA = deployment_signals(model_l1, X_l1, X_s2, extraA)
    h1_rows += spearman_table(errA, sigA, "A_cross_sensor_L8toS2")
    rho_c, p_c, n_c = combined_signal_oof(errA, sigA, lake_pair)
    h1_rows.append({"scenario": "A_cross_sensor_L8toS2", "signal": "COMBINED_oof",
                    "spearman_rho": rho_c, "p_value": p_c, "n": n_c})
    # 场景 B：跨区域部署
    errB = np.abs(spatial["model"].predict(spatial["Xte"]) - spatial["yte"])
    sigB = deployment_signals(spatial["model"], spatial["Xtr"], spatial["Xte"])
    h1_rows += spearman_table(errB, sigB, "B_spatial_MNWItoFL")
    rho_cb, p_cb, n_cb = combined_signal_oof(errB, sigB, spatial["site_te"])
    h1_rows.append({"scenario": "B_spatial_MNWItoFL", "signal": "COMBINED_oof",
                    "spearman_rho": rho_cb, "p_value": p_cb, "n": n_cb})
    h1 = pd.DataFrame(h1_rows)
    h1.to_csv(OUT / "h1_signals.csv", index=False)
    print("\n" + h1.to_string(index=False))

    # ---------------- 图 ----------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    r2w = [r for r in rows if r["experiment"] == "within_sensor"]
    r2c = [r for r in rows if r["experiment"] == "cross_sensor"]
    axes[0].bar([r["setting"] for r in r2w], [r["r2"] for r in r2w], color="#4C72B0")
    axes[0].set_title("(a) Within-sensor (GroupKFold by lake)")
    axes[0].set_ylabel("R2 (log10 Chl-a)")
    axes[1].bar([r["setting"] for r in r2c], [r["r2"] for r in r2c], color="#C44E52")
    axes[1].set_title("(b) Cross-sensor transfer")
    for ax in axes:
        ax.tick_params(axis="x", labelsize=8)
        ax.axhline(0, color="k", lw=0.8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_step1_transfer.png", dpi=300)

    fig, ax = plt.subplots(figsize=(9, 4.6))
    hh = h1[h1["signal"] != "COMBINED_oof"]
    labels = [f"{r['signal']}\n({r['scenario'].split('_')[0]})" for _, r in hh.iterrows()]
    colors = ["#4C72B0" if r["scenario"].startswith("A") else "#55A868" for _, r in hh.iterrows()]
    ax.bar(range(len(hh)), hh["spearman_rho"], color=colors)
    comb = h1[h1["signal"] == "COMBINED_oof"]
    ax.bar(range(len(hh), len(hh) + len(comb)), comb["spearman_rho"], color="#DD8452")
    labels += [f"COMBINED\n({r['scenario'].split('_')[0]})" for _, r in comb.iterrows()]
    ax.axhline(0.3, color="red", ls="--", lw=1, label="gate: rho=0.3 (continue)")
    ax.axhline(0.15, color="orange", ls="--", lw=1, label="gate: rho=0.15 (stop)")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7, rotation=45, ha="right")
    ax.set_ylabel("Spearman rho (signal vs |error|)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "fig_h1_signals.png", dpi=300)

    # ---------------- 判定 ----------------
    best_single = hh["spearman_rho"].max()
    best_comb = comb["spearman_rho"].max()
    verdict_metric = max(best_single, best_comb)
    if verdict_metric >= 0.3:
        verdict = "CONTINUE"
    elif verdict_metric >= 0.15:
        verdict = "REVISE"
    else:
        verdict = "STOP"
    summary = {"step1_rows": rows, "h1_best_single": float(best_single),
               "h1_best_combined": float(best_comb), "verdict": verdict}
    (OUT / "step1_h1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nH1 best single rho={best_single:.3f}, combined rho={best_comb:.3f} -> {verdict}")
    print(f"outputs -> {OUT}")


if __name__ == "__main__":
    main()
