# -*- coding: utf-8 -*-
"""
步骤 6b（第二轮审稿 R3-m6，2026-12-20）：红边实验逐样本误差落盘 + 站点阻断变体
================================================================================
step6 的 A1 逐样本 Wilcoxon（p=1.5e-71 / 7.8e-62）把同一站点的 matchup 当独立
样本。本脚本复现臂 A（同种子同划分），落盘逐样本绝对误差，然后给出站点阻断
变体：每站点对 5 种子取平均 |err4|-|err7| 差，跨站点单侧 Wilcoxon。
输出：results/step6b_errors.csv（逐样本）
      results/step6b_blocked.csv（汇总： pooled vs 站点阻断）
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step2_nn_tta as s2  # noqa: E402
from step4_protocol import buffered_val_split  # noqa: E402
from step6_rededge import BAND_COLS, bands7, feats7, train_source7  # noqa: E402

DEVICE = s2.DEVICE
T0 = pd.Timestamp("2023-01-01")
SEEDS = [0, 1, 2, 3, 4]


def main():
    sys.stdout.reconfigure(line_buffering=True)
    t0 = time.time()
    print(f"device={DEVICE}", flush=True)

    df = pd.read_csv(s2.DATA / "s2_matchups.csv", parse_dates=["date"])
    df = df.dropna(subset=BAND_COLS + ["chla"]).copy()
    y = np.log10(df["chla"].clip(lower=0.1).to_numpy())
    B7 = bands7(df)
    B4 = B7[:, [0, 1, 2, 6]]
    X4 = s2.feats(B4[:, 0], B4[:, 1], B4[:, 2], B4[:, 3])
    X7 = feats7(B7[:, 0], B7[:, 1], B7[:, 2], B7[:, 3], B7[:, 4], B7[:, 5], B7[:, 6])
    sites = df["site_id"].astype(str).to_numpy()
    dates = df["date"]
    pre = (dates <= T0).to_numpy()
    post = (dates > T0).to_numpy()
    post_idx = np.where(post)[0]
    post_idx = post_idx[np.argsort(dates.iloc[post_idx].to_numpy())]
    coord = df.drop_duplicates("site_id").set_index("site_id")
    slat, slon = coord["lat"], coord["lon"]

    rows = []
    for seed in SEEDS:
        ts = time.time()
        val_sites, drop_sites = buffered_val_split(sites[pre], slat, slon, seed)
        keep = ~np.isin(sites[pre], list(drop_sites))
        idx_tr = np.where(pre)[0][keep]
        sites_k = sites[idx_tr]
        ys_k = y[idx_tr]
        rf4 = s2.rf(seed).fit(X4[idx_tr], ys_k)
        rf7 = s2.rf(seed).fit(X7[idx_tr], ys_k)
        m4, sc4, _ = s2.train_source(X4[idx_tr], ys_k, sites_k, seed, B4[idx_tr],
                                     forced_val_sites=val_sites)
        m7, sc7, _ = train_source7(X7[idx_tr], ys_k, sites_k, seed, B7[idx_tr],
                                   forced_val_sites=val_sites)
        yt = y[post_idx]
        st = sites[post_idx]
        for fam, p4, p7 in [("MDN", s2.predict_log10(m4, X4[post_idx], sc4),
                             s2.predict_log10(m7, X7[post_idx], sc7)),
                            ("RF", rf4.predict(X4[post_idx]), rf7.predict(X7[post_idx]))]:
            rows.append(pd.DataFrame({"seed": seed, "family": fam, "site": st,
                                      "abs_err_4band": np.abs(p4 - yt),
                                      "abs_err_7band": np.abs(p7 - yt)}))
        print(f"[seed{seed}] {time.time()-ts:.0f}s", flush=True)

    e = pd.concat(rows, ignore_index=True)
    e.to_csv(s2.ROOT / "results" / "step6b_errors.csv", index=False)

    summ = []
    for fam in ("MDN", "RF"):
        d = e[e["family"] == fam]
        # pooled（复现 A1 口径，应接近 1.5e-71 / 7.8e-62）
        p_pool = stats.wilcoxon(d["abs_err_4band"], d["abs_err_7band"],
                                alternative="greater").pvalue
        # 站点阻断：每站点跨种子平均的 4b-7b 误差差 → 跨站点 Wilcoxon
        g = d.groupby("site").agg(d=("abs_err_4band", "mean"),
                                  d7=("abs_err_7band", "mean"))
        diff = g["d"] - g["d7"]
        p_block = stats.wilcoxon(diff, alternative="greater").pvalue
        # 逐种子站点阻断的 p 范围
        ps = []
        for seed in SEEDS:
            dd = d[d["seed"] == seed].groupby("site")[["abs_err_4band", "abs_err_7band"]].mean()
            ps.append(stats.wilcoxon(dd["abs_err_4band"] - dd["abs_err_7band"],
                                     alternative="greater").pvalue)
        summ.append({"family": fam, "n_samples": len(d), "n_sites": g.shape[0],
                     "p_pooled": p_pool, "p_site_blocked": p_block,
                     "p_blocked_seed_min": min(ps), "p_blocked_seed_max": max(ps),
                     "median_site_diff": float(diff.median())})
        print(f"{fam}: pooled p={p_pool:.3g} | 站点阻断 n={g.shape[0]} p={p_block:.3g} | "
              f"逐种子阻断 p∈[{min(ps):.3g},{max(ps):.3g}] | 站点中位差={diff.median():+.4f}")
    out = pd.DataFrame(summ)
    out.to_csv(s2.ROOT / "results" / "step6b_blocked.csv", index=False)
    print(f"\nruntime={(time.time()-t0)/60:.2f} min")


if __name__ == "__main__":
    sys.exit(main())
