# -*- coding: utf-8 -*-
"""机构标签调和后重算「门控臂」的批级害率（不是只有无条件臂）。
复用 step18_analyze.py E 节的调和口径：目标流内按机构（agency，site_id 的 '-' 前缀）
减去「机构中位数 - 全局中位数」的偏移，机构目标样本 <30 的偏移记 0。
门控臂逐样本预测 = 决策为 adapt 的批用 p_adapt，其余（accept / accept_untrusted /
adapt_rollback）用 p_frozen；reject 批不产生预测（运维回退 = 冻结），不计入 covered。
只统计未污染批（与主协议口径一致）。
"""
import numpy as np
import pandas as pd
from scipy import stats

RES = "results"
HARM_DELTA = 0.02

sm = pd.read_csv(f"{RES}/step18_var_core_samples.csv")
bat = pd.read_csv(f"{RES}/step18_var_core_batches.csv")
dec = bat[bat.config == "adabn"][["scenario", "seed", "batch", "decision", "n"]]
g = sm.merge(dec, on=["scenario", "seed", "batch"], how="left")
g = g[~g.corrupt].reset_index(drop=True)

rows = []
for (sc, sd), gg in g.groupby(["scenario", "seed"]):
    gg = gg.copy()
    med_all = float(np.median(gg["y"]))
    off = np.zeros(len(gg))
    for ag, sub in gg.groupby("agency"):
        if len(sub) >= 30:
            off[gg["agency"].to_numpy() == ag] = float(np.median(sub["y"])) - med_all
    y_h = gg["y"].to_numpy() - off
    gate = np.where(gg["decision"].to_numpy() == "adapt",
                    gg["p_adapt"].to_numpy(), gg["p_frozen"].to_numpy())
    for tag, yy in [("raw", gg["y"].to_numpy()), ("harmonized", y_h)]:
        rec = {"scenario": sc, "seed": sd, "labels": tag}
        fl, gt, un, cov = [], [], [], []
        for b, sub in gg.assign(yy=yy, gate=gate).groupby("batch"):
            if sub["decision"].iloc[0] == "reject":
                continue
            yb = sub["yy"].to_numpy()
            f = float(np.sqrt(np.mean((yb - sub["p_frozen"].to_numpy()) ** 2)))
            a = float(np.sqrt(np.mean((yb - sub["p_adapt"].to_numpy()) ** 2)))
            t = float(np.sqrt(np.mean((yb - sub["gate"].to_numpy()) ** 2)))
            fl.append(f); un.append(a); gt.append(t); cov.append(len(sub))
        fl, un, gt = np.array(fl), np.array(un), np.array(gt)
        rec.update({
            "n_covered": len(fl),
            "n_harm_uncond": int(((un - fl) > HARM_DELTA).sum()),
            "n_harm_gated": int(((gt - fl) > HARM_DELTA).sum()),
            "harm_rate_uncond": float(((un - fl) > HARM_DELTA).mean()),
            "harm_rate_gated": float(((gt - fl) > HARM_DELTA).mean()),
            "max_excess_gated": float((gt - fl).max()),
        })
        rows.append(rec)

R = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(R.round(4).to_string(index=False))

print("\n=== 汇总（covered 批口径）===")
for tag, sub in R.groupby("labels"):
    n = int(sub.n_covered.sum()); hu = int(sub.n_harm_uncond.sum()); hg = int(sub.n_harm_gated.sum())
    cp = float(stats.beta.ppf(0.95, hg + 1, n - hg)) if hg < n else 1.0
    print(f"{tag:11s} covered={n:4d}  uncond harmful={hu:3d} ({hu/n:.2%})  "
          f"gated harmful={hg:3d} ({hg/n:.2%})  CP95 upper={cp:.4f}  "
          f"segments with gated harm={int((sub.harm_rate_gated>0).sum())}/20")
R.to_csv(f"{RES}/step18_harmonized_gate_harm.csv", index=False)
print("\nsaved results/step18_harmonized_gate_harm.csv")
