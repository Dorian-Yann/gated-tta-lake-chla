# -*- coding: utf-8 -*-
"""
步骤 18a（第三轮审稿补充分析，2026-12-21）：变体结果汇总
========================================================
  A R3-M5  BN 统计量混合系数（momentum）权衡曲线：害 vs L8->S2 精度
  B R3-M1  因果/在线审计的 burn-in 代价与判决轨迹
  C R3-M4  Tent 两种预测口径对照
  D R2-M3  逐样本分解：批级相干性 vs 池化逐样本相干性 vs 批内离散度
  E R2-M5  机构中位调和标签下的害率重算
  F R1-M6/R3-M6  门控臂在 step10 口径（全 >t0 样本）下的 RMSE
输出：results/step18_an_*.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TAU_C, KAPPA, HARM_DELTA = 0.65, 0.4, 0.02
pd.set_option("display.width", 220)

runs = pd.read_csv(RES / "step18_var_core_runs.csv")
bat = pd.read_csv(RES / "step18_var_core_batches.csv")


def wrmse(d, col):
    d2 = d.dropna(subset=[col])
    if not len(d2):
        return np.nan
    return float(np.sqrt(np.repeat(d2[col].to_numpy() ** 2, d2["n"].to_numpy()).mean()))


# ============================== A momentum 权衡 ==============================
print("=" * 78)
print("A  BN 统计量混合系数（momentum）权衡曲线")
print("=" * 78)
rows = []
for cfg, g in runs.groupby("config"):
    if not (cfg == "adabn" or cfg.startswith("mom") or cfg.startswith("tent")):
        continue
    gb = bat[bat["config"] == cfg]
    clean = gb[~gb["corrupt"]]
    cov = clean[clean["rmse_gated"].notna()]
    l8 = clean[clean["scenario"] == "L8->S2"]
    l8cov = cov[cov["scenario"] == "L8->S2"]
    rows.append({
        "config": cfg,
        "n_harmful_segments": int((g["harm_rate_uncond"] > 0).sum()),
        "harm_uncond_mean": float(g["harm_rate_uncond"].mean()),
        "harm_uncond_worst": float(g["harm_rate_uncond"].max()),
        "n_trusted": int(g["trusted"].sum()),
        "n_covered": len(cov),
        "harm_gated": float(cov["harm_gated"].mean()) if len(cov) else np.nan,
        "L8S2_frozen_clean": wrmse(l8, "rmse_frozen"),
        "L8S2_uncond_clean": wrmse(l8, "rmse_uncond"),
        "L8S2_gain_clean": wrmse(l8, "rmse_uncond") - wrmse(l8, "rmse_frozen"),
        "L8S2_frozen_cov": wrmse(l8cov, "rmse_frozen"),
        "L8S2_uncond_cov": wrmse(l8cov, "rmse_uncond"),
        "L8S2_gated_cov": wrmse(l8cov, "rmse_gated"),
    })
A = pd.DataFrame(rows)
order = ["mom0.1", "mom0.3", "mom0.5", "mom0.7", "mom1.0", "adabn", "tent_bs", "tent_eval"]
A["ord"] = A["config"].map({k: i for i, k in enumerate(order)})
A = A.sort_values("ord").drop(columns="ord")
print(A.round(4).to_string(index=False))
A.to_csv(RES / "step18_an_momentum_tradeoff.csv", index=False)

# ============================== B 因果审计 ==============================
print("\n" + "=" * 78)
print("B  因果（在线）审计：burn-in 与判决轨迹")
print("=" * 78)
cb = bat[bat["config"] == "causal"]
rows = []
for (sc, sd), g in cb.groupby(["scenario", "seed"]):
    g = g.sort_values("batch")
    clean = g[~g["corrupt"]]
    first_adapt = g.loc[g["decision"] == "adapt", "batch"]
    n_win_lt5 = int((g["n_window_at_decision"].fillna(0) < 5).sum())
    harm_seg = bool(g["harm_uncond"].any())
    rows.append({"scenario": sc, "seed": sd,
                 "n_batches": len(g),
                 "first_adapt_batch": (int(first_adapt.min()) if len(first_adapt) else -1),
                 "n_adapt": int((g["decision"] == "adapt").sum()),
                 "n_batches_window_lt5": n_win_lt5,
                 "n_trusted_at_end": int(g["coh_at_decision"].lt(TAU_C).iloc[-1]
                                         and g["seg_gr_at_decision"].ge(KAPPA).iloc[-1]),
                 "harm_uncond_any": harm_seg,
                 "harm_gated_any": bool(g["harm_gated"].any()),
                 "rmse_frozen": wrmse(clean, "rmse_frozen"),
                 "rmse_gated": wrmse(clean, "rmse_gated")})
B = pd.DataFrame(rows)
print(B.round(4).to_string(index=False))
print(f"\n因果审计下 adapt 批总数 = {int(B['n_adapt'].sum())}；"
      f"其中窗口批 <5 的批数 = {int(B['n_batches_window_lt5'].sum())}")
print(f"因果审计下门控害批 = {int(cb['harm_gated'].sum())}；"
      f"有 adapt 的段数 = {int((B['n_adapt']>0).sum())}；"
      f"其中无条件有害的段数 = {int(((B['n_adapt']>0)&B['harm_uncond_any']).sum())}")
B.to_csv(RES / "step18_an_causal.csv", index=False)

# L8->S2 精度对比
for cfg in ["adabn", "causal"]:
    g = bat[(bat["config"] == cfg) & (bat["scenario"] == "L8->S2")]
    clean = g[~g["corrupt"]]
    cov = clean[clean["rmse_gated"].notna()]
    print(f"  {cfg:<8} L8->S2 覆盖批={len(cov)} 冻结={wrmse(cov,'rmse_frozen'):.4f} "
          f"门控={wrmse(cov,'rmse_gated'):.4f} Δ={wrmse(cov,'rmse_gated')-wrmse(cov,'rmse_frozen'):+.4f}")

# ============================== C Tent 口径 ==============================
print("\n" + "=" * 78)
print("C  Tent 两种预测口径")
print("=" * 78)
for cfg in ["tent_eval", "tent_bs", "adabn"]:
    g = runs[runs["config"] == cfg]
    gb = bat[(bat["config"] == cfg) & (~bat["corrupt"])]
    cov = gb[gb["rmse_gated"].notna()]
    print(f"  {cfg:<10} 有害段={int((g['harm_rate_uncond']>0).sum())}/20  "
          f"均值害率={g['harm_rate_uncond'].mean():.4f}  最坏={g['harm_rate_uncond'].max():.4f}  "
          f"受信段={int(g['trusted'].sum())}  覆盖批={len(cov)}  门控害={int(cov['harm_gated'].sum())}")
print("\n分场景（tent_bs vs tent_eval）害率：")
piv = runs[runs["config"].isin(["tent_bs", "tent_eval", "adabn"])].pivot_table(
    index="scenario", columns="config", values="harm_rate_uncond", aggfunc="mean")
print(piv.round(4).to_string())

# ============================== D 逐样本分解 ==============================
print("\n" + "=" * 78)
print("D  逐样本分解（相干性到底度量什么）")
print("=" * 78)
sm = pd.read_csv(RES / "step18_var_core_samples.csv")
ref = pd.read_csv(RES / "step4_gate_runs.csv")
cal = pd.read_csv(RES / "step14_calibrated_thresholds.csv")
rows = []
for (sc, sd), g in sm.groupby(["scenario", "seed"]):
    c = cal[(cal["scenario"] == sc) & (cal["seed"] == sd)].iloc[0]
    # 批级 fd 从批表取；窗口掩码与 step4 一致（污染批若 fd 落在窗口内也计入）
    bb = bat[(bat["config"] == "adabn") & (bat["scenario"] == sc) &
             (bat["seed"] == sd)].set_index("batch")
    win = [b for b in bb.index
           if c["t_drift"] < bb.loc[b, "fd"] <= c["t_reject"]]
    # step4 口径：批内先取均值位移，再跨批聚合
    d_batch, disp_batch = [], []
    for b in win:
        gg = g[g["batch"] == b]
        dl = (gg["p_adapt"] - gg["p_frozen"]).to_numpy()
        d_batch.append(dl.mean())
        disp_batch.append(float(dl.std(ddof=1)) if len(dl) > 1 else np.nan)
    d_batch = np.array(d_batch)
    coh_batch = (abs(d_batch.mean()) / (np.abs(d_batch).mean() + 1e-12)
                 if len(d_batch) else np.nan)
    # 池化逐样本口径
    allg = g[g["batch"].isin(win)]
    dl_all = (allg["p_adapt"] - allg["p_frozen"]).to_numpy()
    coh_sample = (abs(dl_all.mean()) / (np.abs(dl_all).mean() + 1e-12)
                  if len(dl_all) else np.nan)
    # 批内离散度 / |批均位移|
    ratio = np.array([d / max(abs(m), 1e-9) for d, m in zip(disp_batch, d_batch)
                      if not np.isnan(d)])
    rows.append({"scenario": sc, "seed": sd, "n_window_batches": len(win),
                 "coh_batch_step4": coh_batch,
                 "coh_sample_pooled": coh_sample,
                 "median_within_batch_sd_over_absmean": float(np.median(ratio))
                 if len(ratio) else np.nan,
                 "mean_within_batch_sd": float(np.nanmean(disp_batch))
                 if len(disp_batch) else np.nan})
D = pd.DataFrame(rows).merge(ref[["scenario", "seed", "coherence", "seg_gain_ratio",
                                  "trusted", "harm_rate_uncond"]],
                             on=["scenario", "seed"])
print(D.round(4).to_string(index=False))
D.to_csv(RES / "step18_an_sample_decomposition.csv", index=False)
print(f"\n批级(step4) 与池化逐样本相干性的相关 = "
      f"{D[['coh_batch_step4','coh_sample_pooled']].corr().iloc[0,1]:.4f}；"
      f"两者均值的差 = {(D['coh_batch_step4']-D['coh_sample_pooled']).mean():+.4f}")
print(f"批内逐样本位移标准差 / |批均位移| 的中位 = "
      f"{D['median_within_batch_sd_over_absmean'].median():.2f}（>1 表示批内异质性大于批均位移）")
print(f"受信段该比值中位 = "
      f"{D[D['trusted']]['median_within_batch_sd_over_absmean'].median():.2f}；"
      f"未受信段 = {D[~D['trusted']]['median_within_batch_sd_over_absmean'].median():.2f}")

# ============================== E 机构调和害率 ==============================
print("\n" + "=" * 78)
print("E  机构中位调和标签下的害率重算")
print("=" * 78)
rows = []
for (sc, sd), g in sm.groupby(["scenario", "seed"]):
    g = g[~g["corrupt"]].copy()
    med_all = float(np.median(g["y"]))
    off = np.zeros(len(g))
    for ag, gg in g.groupby("agency"):
        if len(gg) >= 30:
            off[g["agency"].to_numpy() == ag] = float(np.median(gg["y"])) - med_all
    y_h = g["y"].to_numpy() - off
    for tag, yy in [("raw", g["y"].to_numpy()), ("harmonized", y_h)]:
        fl, hm = [], []
        for b, gg in g.assign(yy=yy).groupby("batch"):
            p_fr = gg["p_frozen"].to_numpy(); p_ad = gg["p_adapt"].to_numpy()
            yb = gg["yy"].to_numpy()
            fl.append(float(np.sqrt(np.mean((yb - p_fr) ** 2))))
            hm.append(float(np.sqrt(np.mean((yb - p_ad) ** 2))))
        fl, hm = np.array(fl), np.array(hm)
        rows.append({"scenario": sc, "seed": sd, "labels": tag,
                     "n_batches": len(fl),
                     "harm_rate": float(((hm - fl) > HARM_DELTA).mean()),
                     "n_harm_batches": int(((hm - fl) > HARM_DELTA).sum())})
E = pd.DataFrame(rows)
piv = E.pivot_table(index=["scenario", "seed"], columns="labels",
                    values="harm_rate")
print(piv.round(4).to_string())
print(f"\n原始标签有害段数 = {int((piv['raw']>0).sum())}/20；"
      f"调和后 = {int((piv['harmonized']>0).sum())}/20")
E.to_csv(RES / "step18_an_agency_harmonized_harm.csv", index=False)

# ============================== F 标签预算等价 ==============================
print("\n" + "=" * 78)
print("F  门控臂在 step10 口径（全 >t0 目标样本）下的 RMSE")
print("=" * 78)
if "p_frozen_clean" in sm.columns and sm["p_frozen_clean"].notna().any():
    dec = bat[bat["config"] == "adabn"][["scenario", "seed", "batch", "decision"]]
    s2 = sm.merge(dec, on=["scenario", "seed", "batch"], how="left")
    rows = []
    for (sc, sd), g in s2.groupby(["scenario", "seed"]):
        # 污染批：运维回退 = 未污染输入下的冻结预测
        pf = np.where(g["corrupt"], g["p_frozen_clean"], g["p_frozen"])
        pa = np.where(g["corrupt"], g["p_adapt_clean"], g["p_adapt"])
        gate = np.where(g["decision"].to_numpy() == "adapt", pa, pf)
        y = g["y"].to_numpy()
        rows.append({"scenario": sc, "seed": sd, "n_samples": len(g),
                     "rmse_frozen_all": float(np.sqrt(np.mean((y - pf) ** 2))),
                     "rmse_uncond_all": float(np.sqrt(np.mean((y - pa) ** 2))),
                     "rmse_gate_all": float(np.sqrt(np.mean((y - gate) ** 2))),
                     "n_adapt_samples": int((g["decision"] == "adapt").sum())})
    F = pd.DataFrame(rows)
    print(F.round(4).to_string(index=False))
    print("\n种子均值（与 step10 表同口径：全 >t0 样本、样本级 RMSE）：")
    print(F.groupby("scenario")[["rmse_frozen_all", "rmse_uncond_all",
                                 "rmse_gate_all"]].mean().round(4).to_string())
    F.to_csv(RES / "step18_an_gate_step10_convention.csv", index=False)
else:
    print("（当前 samples 表缺少未污染输入预测，需重跑 core --dump 后再算）")
