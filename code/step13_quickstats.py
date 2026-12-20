# -*- coding: utf-8 -*-
"""
步骤 13（第二轮审稿统计包，2026-12-20）：多项小计算合一（无需训练）
=====================================================================
  A. R3-m5：压力测试隔离率的 Clopper-Pearson 95% 区间（协议层 step4 +
     非时间层 step3）。
  B. R3-m3：逐场景逐种子批数账目（total/corrupt/clean/rejected/covered）。
  C. R3-M4：机制级逐种子检验的双侧复核——step2/step15 存根本为双侧 p；
     重新计数（p_2side<0.05 且 |ΔR²|>0.02 方向一致），并对每个
     场景×方法的 5 种子族做 Holm 校正后再计数。
  D. R2-M2 残余：批级组成与有害适应的关联——按 step4 构造重建目标批的
     chl-a 组成（无需训练，确定性），Spearman(批平均 chl-a, 批产害频率)。
  E. R3-m6 之一：2219 对的站点聚集规模（唯一站点数、每站点对数分布）。
输出：results/step13_quickstats.csv（多项长表）+ 终端汇总
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DATA = ROOT / "data" / "data"
T0 = pd.Timestamp("2023-01-01")
BATCH = 64

out = []


def cp_interval(x, n, alpha=0.05):
    lo = 0.0 if x == 0 else float(stats.beta.ppf(alpha / 2, x, n - x + 1))
    hi = 1.0 if x == n else float(stats.beta.ppf(1 - alpha / 2, x + 1, n - x))
    return lo, hi


# ---------- A. R3-m5 二项区间 ----------
print("=== A. 隔离率 Clopper-Pearson 95% 区间 ===")
s4 = pd.read_csv(RES / "step4_gate_stress.csv")
for _, r in s4.iterrows():
    x, n = int(r["n_corrupt_isolated"]), int(r["n_corrupt"])
    lo, hi = cp_interval(x, n)
    out.append({"item": "A_cp_protocol", "scenario": r["scenario"],
                "x": x, "n": n, "rate": x / n, "ci_lo": lo, "ci_hi": hi})
    print(f"协议层 {r['scenario']:<12} {x}/{n} = {x/n:.0%}  CI95 [{lo:.2f},{hi:.2f}]")
s3 = pd.read_csv(RES / "step3_gate_stress.csv")
for _, r in s3.iterrows():
    n = int(r["n_corrupt"])
    x = int(round(float(r["reject_rate_corrupt_gated"]) * n))
    lo, hi = cp_interval(x, n)
    out.append({"item": "A_cp_nontemporal", "scenario": r["scenario"],
                "x": x, "n": n, "rate": x / n, "ci_lo": lo, "ci_hi": hi})
    print(f"非时间 {r['scenario']:<12} {x}/{n} = {x/n:.0%}  CI95 [{lo:.2f},{hi:.2f}]")

# ---------- B. R3-m3 逐种子批数账目 ----------
print("\n=== B. 逐场景逐种子批数账目（total/corrupt/clean/rejected/covered）===")
b = pd.read_csv(RES / "step4_gate_batches.csv")
acc = []
for (sc, sd), d in b.groupby(["scenario", "seed"]):
    tot = len(d); cor = int(d["corrupt"].sum()); clean = tot - cor
    rej = int(((~d["corrupt"]) & (d["decision"] == "reject")).sum())
    cov = int(d["rmse_gated"].notna().sum())
    acc.append({"scenario": sc, "seed": sd, "total": tot, "corrupt": cor,
                "clean": clean, "rejected": rej, "covered": cov})
    out.append({"item": "B_batch_accounting", "scenario": sc, "seed": sd,
                "x": rej, "n": tot, "rate": cov, "ci_lo": cor, "ci_hi": clean})
acc = pd.DataFrame(acc)
print(acc.to_string(index=False))
print(acc.groupby("scenario")[["total", "corrupt", "clean", "rejected", "covered"]]
        .agg(["min", "max"]).to_string())

# ---------- C. R3-M4 双侧复核 + Holm ----------
print("\n=== C. 机制级逐种子检验：双侧 + Holm 复核 ===")
for fname, fam_note in [("step2_nn_tta_runs.csv", "MDN carrier"),
                        ("step15_tta_runs.csv", "RF carrier")]:
    r = pd.read_csv(RES / fname)
    r = r[r["method"] != "frozen"].copy()
    rows_c = []
    for (sc, m), g in r.groupby(["scenario", "method"]):
        g = g.sort_values("seed")
        p2 = g["wilcoxon_p"].to_numpy()          # 存根本为双侧
        dr = g["delta_r2"].to_numpy()
        sig2 = (p2 < 0.05) & (np.abs(dr) > 0.02)
        # Holm（5 种子族内）
        order = np.argsort(p2)
        holm = np.maximum.accumulate(np.minimum((len(p2) - np.arange(len(p2)))
                                                * p2[order], 1.0))
        p_holm = np.empty_like(p2); p_holm[order] = holm
        sigh = (p_holm < 0.05) & (np.abs(dr) > 0.02)
        rows_c.append({"carrier": fam_note, "scenario": sc, "method": m,
                       "n_sig_twosided": int(sig2.sum()),
                       "n_sig_holm": int(sigh.sum()),
                       "max_p_holm": float(p_holm.max()),
                       "mean_dr2": float(dr.mean())})
    cc = pd.DataFrame(rows_c)
    print(f"--- {fam_note} ---")
    print(cc.to_string(index=False))
    for _, rr in cc.iterrows():
        out.append({"item": "C_twosided_holm", "scenario": f"{rr['carrier']}|{rr['scenario']}",
                    "seed": rr["method"], "x": rr["n_sig_twosided"],
                    "n": 5, "rate": rr["n_sig_holm"], "ci_lo": np.nan,
                    "ci_hi": rr["max_p_holm"]})

# ---------- D. R2-M2 批级组成关联 ----------
print("\n=== D. 批平均 chl-a 与产害频率的关联 ===")
l1 = pd.read_csv(DATA / "matchups_all.csv", parse_dates=["date"])
s2df = pd.read_csv(DATA / "s2_matchups.csv", parse_dates=["date"])
paired = l1.merge(s2df, on=["site_id", "date"], how="inner", suffixes=("_l1", "_s2"))
chla_pair = paired["chla_l1"].clip(lower=0.1).to_numpy()
df_ = l1.dropna(subset=["chla", "refl_blue", "refl_green", "refl_red", "refl_nir08"])
chla_all = df_["chla"].clip(lower=0.1).to_numpy()
state = df_["state"].astype(str).to_numpy()
pre_p = (paired["date"] <= T0).to_numpy(); post_p = (paired["date"] > T0).to_numpy()
pre_a = (df_["date"] <= T0).to_numpy(); post_a = (df_["date"] > T0).to_numpy()
m_mnwi = np.isin(state, ["MN", "WI"])
targets = {
    "L8->S2": chla_pair[post_p], "S2->L8": chla_pair[post_p],
    "MN+WI->FL": chla_all[(state == "FL") & post_a],
    "FL->MN+WI": chla_all[m_mnwi & post_a],
}
comp_rows = []
for sc, yt in targets.items():
    n_t = len(yt)
    bidx = [np.arange(n_t)[i:i + BATCH] for i in range(0, n_t, BATCH)]
    bd = b[(b["scenario"] == sc)]
    assert bd["batch"].nunique() == len(bidx), f"{sc}: 批数不符 {bd['batch'].nunique()} vs {len(bidx)}"
    comp = pd.DataFrame({
        "batch": range(len(bidx)),
        "mean_chla": [float(yt[ix].mean()) for ix in bidx],
        "p90_chla": [float(np.quantile(yt[ix], 0.9)) for ix in bidx]})
    hf = bd[~bd["corrupt"]].groupby("batch")["harm_uncond"].mean().rename("harm_freq")
    comp = comp.merge(hf, on="batch", how="inner").dropna()
    rho_m = stats.spearmanr(comp["mean_chla"], comp["harm_freq"])
    rho_p = stats.spearmanr(comp["p90_chla"], comp["harm_freq"])
    harm_batches = comp[comp["harm_freq"] > 0]["mean_chla"]
    ok_batches = comp[comp["harm_freq"] == 0]["mean_chla"]
    print(f"{sc:<12} n批={len(comp)}  Spearman(mean_chl,harm_freq)={rho_m.statistic:+.3f} "
          f"(p={rho_m.pvalue:.3g})  Spearman(p90_chl,harm_freq)={rho_p.statistic:+.3f} "
          f"(p={rho_p.pvalue:.3g})  产害批中位chl={harm_batches.median():.2f} vs "
          f"无产害批={ok_batches.median():.2f} µg/L")
    out.append({"item": "D_composition_linkage", "scenario": sc, "x": len(comp),
                "n": int((comp['harm_freq'] > 0).sum()),
                "rate": float(rho_m.statistic), "ci_lo": float(rho_m.pvalue),
                "ci_hi": float(rho_p.statistic)})

# ---------- E. R3-m6 之一：配对站点聚集 ----------
print("\n=== E. 2219 对的站点聚集 ===")
sites = paired["site_id"].astype(str)
cnt = sites.value_counts()
print(f"pairs={len(paired)}  唯一站点={sites.nunique()}  "
      f"每站点对数 中位={cnt.median():.0f} 均值={cnt.mean():.2f} 最大={cnt.max()}")
out.append({"item": "E_pair_sites", "scenario": "paired", "x": int(sites.nunique()),
            "n": len(paired), "rate": float(cnt.mean()), "ci_lo": float(cnt.median()),
            "ci_hi": float(cnt.max())})

pd.DataFrame(out).to_csv(RES / "step13_quickstats.csv", index=False)
print("\nsaved results/step13_quickstats.csv")
