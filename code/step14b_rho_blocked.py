# -*- coding: utf-8 -*-
"""
步骤 14b（第二轮审稿 R3-m6，2026-12-20）：ρ=0.803 的站点阻断变体
==================================================================
step1 的「双星同场景预测分歧 ~ 部署误差」Spearman ρ=0.803 (n=2219) 把同站点
多对 matchup 当独立样本。本脚本按 step1 构造重建 pair 级数据（RF 与随机种子
完全一致），复现 pooled ρ，然后给出：
  (i) 站点阻断变体：站点均值 → 跨站点 Spearman（n=唯一站点数）；
  (ii) 站点块 bootstrap 95% CI（10000 次重抽样站点）。
输出：results/step14b_rho_blocked.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step2_nn_tta as s2  # noqa: E402

DATA = s2.DATA
RES = s2.ROOT / "results"


def main():
    t0 = time.time()
    l1 = pd.read_csv(DATA / "matchups_all.csv", parse_dates=["date"])
    s2df = pd.read_csv(DATA / "s2_matchups.csv", parse_dates=["date"])
    paired = l1.merge(s2df, on=["site_id", "date"], how="inner", suffixes=("_l1", "_s2"))
    y_pair = np.log10(paired["chla_l1"].clip(lower=0.1).to_numpy())
    lake = paired["site_id"].astype(str).to_numpy()
    X_l1 = s2.feats(paired["refl_blue"], paired["refl_green"],
                    paired["refl_red"], paired["refl_nir08"])
    X_s2 = s2.feats(paired["s2_B02"], paired["s2_B03"],
                    paired["s2_B04"], paired["s2_B08"])
    m = s2.rf(0).fit(X_l1, y_pair)          # step1: rf() 默认 random_state=seed
    pred_l1_on_s2 = m.predict(X_s2)
    pred_l1_on_l1 = m.predict(X_l1)
    dis = np.abs(pred_l1_on_s2 - pred_l1_on_l1)
    err = np.abs(pred_l1_on_s2 - y_pair)

    rho_pool, p_pool = stats.spearmanr(dis, err)
    print(f"复现 pooled: rho={rho_pool:.3f} (n={len(dis)})  [原文 0.803]")

    d = pd.DataFrame({"site": lake, "dis": dis, "err": err})
    g = d.groupby("site").mean(numeric_only=True)
    rho_blk, p_blk = stats.spearmanr(g["dis"], g["err"])
    print(f"站点阻断: rho={rho_blk:.3f} (n={len(g)} sites, p={p_blk:.3g})")

    rng = np.random.default_rng(0)
    sites = g.index.to_numpy()
    boot = []
    gv = g[["dis", "err"]].to_numpy()
    for _ in range(10000):
        pick = rng.choice(len(sites), len(sites), replace=True)
        boot.append(stats.spearmanr(gv[pick, 0], gv[pick, 1]).statistic)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    print(f"站点块 bootstrap 95% CI: [{lo:.3f},{hi:.3f}]")

    pd.DataFrame([{"rho_pooled": rho_pool, "n_pooled": len(dis),
                   "rho_site_blocked": rho_blk, "n_sites": len(g),
                   "p_blocked": p_blk, "boot_ci_lo": lo, "boot_ci_hi": hi,
                   "runtime_s": time.time() - t0}]).to_csv(
        RES / "step14b_rho_blocked.csv", index=False)
    print("saved results/step14b_rho_blocked.csv")


if __name__ == "__main__":
    sys.exit(main())
