# -*- coding: utf-8 -*-
"""
步骤 18（第三轮审稿复算包，2026-12-21）：不重训模型，只从已发布表复算口径
======================================================================
对应第三轮模拟审稿（v1.7）的统计口径问题：
  S1  R1-M1/R1-M2/R2-m1  安全上界的三个事件单位（0/16 段、0/49 适应批、0/4 受信段）
                         与 271 覆盖批的结构性零；accept 态在受信段上的触发次数
  S2  R1-M3/R3-m5        逐种子 ΔRMSE 的配对覆盖口径 vs 混合口径
  S3  R1-M4/R3-m10       真实无条件适应臂（在 271 覆盖批上重放）与消融臂的差异
  S4  R1-m1/R2-m10       覆盖批两种口径（271 洁净未拒 vs 281 含污染）
  S5  R3-m3              末批（n<64）敏感性
  S6  R1-m3              段级配对 Wilcoxon（方法节承诺但结果缺失）
  S7  R1-M5/R1-m2/R2-m2  组成关联的权威口径、restricted75 的 p 值与 Holm、置换 p
  S8  R1-M7              红边场景拒绝的精度代价 + δ_harm 扫描
  S9  R2-M3/R2-m11       相干性饱和段数、默认值（窗口批 <5）触发次数
  S10 R1-M8              相干性/增益比的批级自助区间与跨阈值翻转概率
  S11 R2-M4/R1-m6/R3-m4  注入实验：独立噪声条件数、step4 口径相干性重算、
                         剂量响应、点二列探针（v2 表上重算并发布）
输出：results/step18_*.csv（不覆盖任何既有表）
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
TAU_C, KAPPA, HARM_DELTA = 0.65, 0.4, 0.02
np.set_printoptions(suppress=True)
pd.set_option("display.width", 200)


def cp_upper_one_sided(x, n, alpha=0.05):
    """Clopper-Pearson 单侧 (1-alpha) 上界。"""
    if n == 0:
        return np.nan
    if x >= n:
        return 1.0
    return float(stats.beta.ppf(1 - alpha, x + 1, n - x))


def rule_of_three(x, n):
    return 3.0 / n if x == 0 else np.nan


def wrmse(d, col):
    """批加权（按批样本量 n 重复）RMSE。"""
    d2 = d.dropna(subset=[col])
    if not len(d2):
        return np.nan
    w = np.repeat(d2[col].to_numpy() ** 2, d2["n"].to_numpy())
    return float(np.sqrt(w.mean()))


runs = pd.read_csv(RES / "step4_gate_runs.csv")
bat = pd.read_csv(RES / "step4_gate_batches.csv")
clean = bat[~bat["corrupt"]].copy()
covered = clean[clean["rmse_gated"].notna()].copy()

out_rows = []


def rec(section, key, value, note=""):
    out_rows.append({"section": section, "key": key, "value": value, "note": note})


# ============================== S1 安全上界 ==============================
print("=" * 78)
print("S1  安全上界：三个事件单位")
print("=" * 78)
harmful = runs[runs["harm_rate_uncond"] > 0]
trusted = runs[runs["trusted"]]
n_harm = len(harmful)
n_trust = len(trusted)
n_trust_harm = int((runs["trusted"] & (runs["harm_rate_uncond"] > 0)).sum())
print(f"有害段（harm_rate_uncond>0）= {n_harm}/20；受信段 = {n_trust}/20；"
      f"受信且有害 = {n_trust_harm}")
print("受信段清单：")
print(trusted[["scenario", "seed", "coherence", "seg_gain_ratio",
               "harm_rate_uncond", "harm_rate_gated", "n_adapt", "n_reject"]]
      .to_string(index=False))

cov_dec = covered["decision"].value_counts().to_dict()
print(f"\n覆盖批（洁净且未被拒）= {len(covered)}；决策分布 = {cov_dec}")
n_adapt_cov = int((covered["decision"] == "adapt").sum())
n_accept_cov = int((covered["decision"] == "accept").sum())
n_accuntrust_cov = int((covered["decision"] == "accept_untrusted").sum())
# 受信段内的决策分布（accept 态是否在受信段触发）
tr_keys = set(zip(trusted["scenario"], trusted["seed"]))
cov_tr = covered[[(s, sd) in tr_keys for s, sd in zip(covered["scenario"], covered["seed"])]]
print(f"受信段内的覆盖批 = {len(cov_tr)}；决策分布 = "
      f"{cov_tr['decision'].value_counts().to_dict()}")
# 受信段内漂移批（fd 落在窗口内）的 accept 触发：accept 需要 fd<=t_drift，
# 而受信段的漂移批按构造走 adapt；这里直接统计受信段全部洁净批的决策
tr_all = clean[[(s, sd) in tr_keys for s, sd in zip(clean["scenario"], clean["seed"])]]
print(f"受信段全部洁净批 = {len(tr_all)}；决策分布 = "
      f"{tr_all['decision'].value_counts().to_dict()}")

bounds = {
    "0/16 有害段未被信任": (0, n_harm),
    "0/49 实际适应批": (0, n_adapt_cov),
    "0/4 受信段": (0, n_trust),
    "0/271 覆盖批（含结构性零）": (0, len(covered)),
}
print("\n单侧 95% Clopper-Pearson 上界 / 三分法则：")
b_rows = []
for k, (x, n) in bounds.items():
    u = cp_upper_one_sided(x, n)
    r3 = rule_of_three(x, n)
    print(f"  {k:<28} n={n:<4} CP上界={u:.4f}  三分法则={r3:.4f}")
    b_rows.append({"unit": k, "x": x, "n": n, "cp_upper95": u, "rule_of_three": r3})
pd.DataFrame(b_rows).to_csv(RES / "step18_bounds.csv", index=False)
rec("S1", "n_harmful_segments", n_harm)
rec("S1", "n_trusted_segments", n_trust)
rec("S1", "n_trusted_harmful", n_trust_harm)
rec("S1", "n_covered_batches", len(covered))
rec("S1", "n_adapt_batches_covered", n_adapt_cov)
rec("S1", "n_accept_batches_covered", n_accept_cov)
rec("S1", "n_accept_untrusted_batches_covered", n_accuntrust_cov)
rec("S1", "accept_in_trusted_segments", int((tr_all["decision"] == "accept").sum()))

# ============================== S2 逐种子 ΔRMSE ==============================
print("\n" + "=" * 78)
print("S2  L8->S2 逐种子 ΔRMSE：配对覆盖口径 vs 混合口径")
print("=" * 78)
s2_rows = []
for seed, d in clean[clean["scenario"] == "L8->S2"].groupby("seed"):
    cov = d[d["rmse_gated"].notna()]
    fr_pair, gt_pair = wrmse(cov, "rmse_frozen"), wrmse(cov, "rmse_gated")
    fr_mix = wrmse(d, "rmse_frozen")
    s2_rows.append({"seed": seed, "n_clean": len(d), "n_covered": len(cov),
                    "n_reject_clean": int((d["decision"] == "reject").sum()),
                    "frozen_paired": fr_pair, "gated_paired": gt_pair,
                    "delta_paired": gt_pair - fr_pair,
                    "frozen_mixed": fr_mix, "delta_mixed": gt_pair - fr_mix})
s2df = pd.DataFrame(s2_rows)
print(s2df.round(4).to_string(index=False))
s2df.to_csv(RES / "step18_per_seed_delta.csv", index=False)
rec("S2", "delta_paired_seed0", float(s2df.loc[s2df.seed == 0, "delta_paired"].iloc[0]))
rec("S2", "delta_paired_seed4", float(s2df.loc[s2df.seed == 4, "delta_paired"].iloc[0]))

# ============================== S3 真实无条件臂 ==============================
print("\n" + "=" * 78)
print("S3  真实无条件适应臂（271 覆盖批重放）")
print("=" * 78)
ung = covered.copy()
ung_harm = float(ung["harm_uncond"].mean())
ung_rmse = wrmse(ung, "rmse_uncond")
ung_fr = wrmse(ung, "rmse_frozen")
print(f"无条件臂：害批 {int(ung['harm_uncond'].sum())}/{len(ung)} = {ung_harm:.4f}；"
      f"池化 RMSE={ung_rmse:.5f}（frozen={ung_fr:.5f}）")
abl = pd.read_csv(RES / "step5_ablation.csv")
print("\n已发布消融表：")
print(abl.to_string(index=False))
s3 = pd.DataFrame([{"arm": "true_unconditional_on_covered", "n_batches": len(ung),
                    "harm_rate": ung_harm, "rmse": ung_rmse},
                   {"arm": "frozen_on_covered", "n_batches": len(ung),
                    "harm_rate": 0.0, "rmse": ung_fr}])
s3.to_csv(RES / "step18_true_ungated.csv", index=False)
rec("S3", "true_ungated_harm_rate", ung_harm)
rec("S3", "true_ungated_rmse", ung_rmse)

# ============================== S4 覆盖批口径 ==============================
print("\n" + "=" * 78)
print("S4  覆盖批两种口径")
print("=" * 78)
s4_rows = []
for (sc, sd), d in bat.groupby(["scenario", "seed"]):
    cov271 = int(((~d["corrupt"]) & d["rmse_gated"].notna()).sum())
    cov281 = int(d["rmse_gated"].notna().sum())
    s4_rows.append({"scenario": sc, "seed": sd, "total": len(d),
                    "corrupt": int(d["corrupt"].sum()),
                    "clean": int((~d["corrupt"]).sum()),
                    "covered_clean": cov271, "covered_incl_corrupt": cov281})
s4df = pd.DataFrame(s4_rows)
print(s4df.groupby("scenario")[["clean", "covered_clean", "covered_incl_corrupt"]]
      .sum().to_string())
print(f"合计：covered_clean={s4df['covered_clean'].sum()}  "
      f"covered_incl_corrupt={s4df['covered_incl_corrupt'].sum()}")
s4df.to_csv(RES / "step18_covered_accounting.csv", index=False)

# ============================== S5 末批敏感性 ==============================
print("\n" + "=" * 78)
print("S5  末批（n<64）敏感性")
print("=" * 78)
last = bat.groupby(["scenario", "seed"])["batch"].transform("max")
is_last = bat["batch"] == last
small = bat["n"] < BATCH
print(f"n<64 的批数 = {int(small.sum())}（其中末批 {int((small & is_last).sum())}）；"
      f"末批样本量 = {sorted(bat.loc[is_last, 'n'].unique().tolist())}")
c_all = clean
c_nolast = clean[~is_last.loc[clean.index]]
print(f"洁净批 {len(c_all)} → 剔除末批 {len(c_nolast)}")
print(f"无条件害批率：全 {c_all['harm_uncond'].mean():.4f} → "
      f"剔末批 {c_nolast['harm_uncond'].mean():.4f}")
cov_nl = c_nolast[c_nolast["rmse_gated"].notna()]
print(f"覆盖批 {len(covered)} → 剔末批 {len(cov_nl)}；门控害批 "
      f"{int(covered['harm_gated'].sum())} → {int(cov_nl['harm_gated'].sum())}")
# 有害段判定是否因剔末批改变（段级，害率>0）
seg_all = c_all.groupby(["scenario", "seed"])["harm_uncond"].mean()
seg_nl = c_nolast.groupby(["scenario", "seed"])["harm_uncond"].mean()
flip = [(k, float(seg_all[k]), float(seg_nl[k])) for k in seg_all.index
        if (seg_all[k] > 0) != (seg_nl[k] > 0)]
print(f"剔除末批后段级有害判定翻转数 = {len(flip)}  {flip}")
s5 = pd.DataFrame({"scope": ["all_clean", "no_last_batch"],
                   "n_batches": [len(c_all), len(c_nolast)],
                   "harm_rate_uncond": [c_all["harm_uncond"].mean(),
                                        c_nolast["harm_uncond"].mean()],
                   "n_covered": [len(covered), len(cov_nl)],
                   "harm_gated": [int(covered["harm_gated"].sum()),
                                  int(cov_nl["harm_gated"].sum())]})
s5.to_csv(RES / "step18_last_batch.csv", index=False)
rec("S5", "n_small_batches", int(small.sum()))

# ============================== S6 段级配对 Wilcoxon ==============================
print("\n" + "=" * 78)
print("S6  段级配对 Wilcoxon（harm_rate_gated < harm_rate_uncond，单侧）")
print("=" * 78)
w = stats.wilcoxon(runs["harm_rate_gated"], runs["harm_rate_uncond"], alternative="less")
nz = int((runs["harm_rate_gated"] != runs["harm_rate_uncond"]).sum())
zero_pairs = int((runs["harm_rate_gated"] == runs["harm_rate_uncond"]).sum())
print(f"n=20 段，非零差 {nz} 对，零差 {zero_pairs} 对；"
      f"单侧 p={w.pvalue:.4g}（Wilcoxon 丢弃零差后 n={nz}）")
print(f"其中 harm_rate_gated>0 的段数 = {int((runs['harm_rate_gated']>0).sum())}；"
      f"未受信段 {int((~runs['trusted']).sum())} 个的门控害率按构造为 0")
rec("S6", "wilcoxon_p_segment_harm", float(w.pvalue))

# ============================== S7 组成关联 ==============================
print("\n" + "=" * 78)
print("S7  组成关联（权威口径 = step4 批表）与机构敏感性")
print("=" * 78)
l1 = pd.read_csv(DATA / "matchups_all.csv", parse_dates=["date"])
s2df = pd.read_csv(DATA / "s2_matchups.csv", parse_dates=["date"])
paired = l1.merge(s2df, on=["site_id", "date"], how="inner", suffixes=("_l1", "_s2"))
chla_pair = paired["chla_l1"].clip(lower=0.1).to_numpy()
dfl = l1.dropna(subset=["chla", "refl_blue", "refl_green", "refl_red", "refl_nir08"]).copy()
chla_all = dfl["chla"].clip(lower=0.1).to_numpy()
state = dfl["state"].astype(str).to_numpy()
site_pair = paired["site_id"].astype(str).to_numpy()
site_all = dfl["site_id"].astype(str).to_numpy()
pre_p = (paired["date"] <= T0).to_numpy(); post_p = (paired["date"] > T0).to_numpy()
pre_a = (dfl["date"] <= T0).to_numpy(); post_a = (dfl["date"] > T0).to_numpy()
m_mnwi = np.isin(state, ["MN", "WI"])
targets = {
    "L8->S2": (chla_pair[post_p], site_pair[post_p]),
    "S2->L8": (chla_pair[post_p], site_pair[post_p]),
    "MN+WI->FL": (chla_all[(state == "FL") & post_a], site_all[(state == "FL") & post_a]),
    "FL->MN+WI": (chla_all[m_mnwi & post_a], site_all[m_mnwi & post_a]),
}


def agency_of(sites):
    """机构口径与 step17a/step17c 一致：取 site_id 第一个 '-' 之前的部分。
    注意不能按 '_WQX' 切分——仅 58.9% 的 site_id 含 '_WQX'（MNPCA 系列不含），
    按 '_WQX' 切会把 MNPCA 的每个站点当成独立机构（684 组 vs 正确 44 组）。"""
    s = pd.Series(sites).astype(str)
    return s.str.split("-").str[0].to_numpy()


s7_rows = []
for sc, (yt, st) in targets.items():
    n_t = len(yt)
    bidx = [np.arange(n_t)[i:i + BATCH] for i in range(0, n_t, BATCH)]
    bd = bat[bat["scenario"] == sc]
    assert bd["batch"].nunique() == len(bidx), f"{sc} 批数不符"
    mean_chla = np.array([float(yt[ix].mean()) for ix in bidx])
    ag = agency_of(st)
    share = np.array([pd.Series(ag[ix]).value_counts(normalize=True).iloc[0] for ix in bidx])
    hf = bd[~bd["corrupt"]].groupby("batch")["harm_uncond"].mean().reindex(range(len(bidx)))
    ok = hf.notna().to_numpy()
    for name, mask in [("raw", ok), ("restricted75", ok & (share >= 0.75))]:
        x, y = mean_chla[mask], hf.to_numpy()[mask]
        if len(x) < 5 or len(np.unique(y)) < 2:
            s7_rows.append({"scenario": sc, "analysis": name, "n_batches": int(mask.sum()),
                            "rho": np.nan, "p_asym": np.nan, "p_perm": np.nan,
                            "n_unique_harm": int(len(np.unique(y)))})
            continue
        r = stats.spearmanr(x, y)
        # 置换检验（打乱 harm_freq，保留结集结构；20000 次）
        rng = np.random.default_rng(20261221)
        rx = stats.rankdata(x); ry = stats.rankdata(y)
        rx_c = rx - rx.mean(); ry_c = ry - ry.mean()
        obs = float((rx_c * ry_c).sum() / np.sqrt((rx_c ** 2).sum() * (ry_c ** 2).sum()))
        cnt = 0
        N = 20000
        for _ in range(N):
            perm = rng.permutation(ry_c)
            v = float((rx_c * perm).sum() / np.sqrt((rx_c ** 2).sum() * (ry_c ** 2).sum()))
            if abs(v) >= abs(obs) - 1e-12:
                cnt += 1
        p_perm = (cnt + 1) / (N + 1)
        s7_rows.append({"scenario": sc, "analysis": name, "n_batches": int(mask.sum()),
                        "rho": float(r.statistic), "p_asym": float(r.pvalue),
                        "p_perm": p_perm, "n_unique_harm": int(len(np.unique(y))),
                        "median_chla_harm": float(np.median(x[y > 0])) if (y > 0).any() else np.nan,
                        "median_chla_ok": float(np.median(x[y == 0])) if (y == 0).any() else np.nan})
        print(f"{sc:<12} {name:<12} n={int(mask.sum()):>3} rho={r.statistic:+.4f} "
              f"p_asym={r.pvalue:.4g} p_perm={p_perm:.4g} "
              f"harm取值数={len(np.unique(y))}")
s7 = pd.DataFrame(s7_rows)
# Holm：原始四项族
for ana in ["raw", "restricted75"]:
    sub = s7[(s7["analysis"] == ana) & s7["p_asym"].notna()].copy()
    if not len(sub):
        continue
    p = sub["p_asym"].to_numpy()
    order = np.argsort(p)
    holm = np.empty_like(p)
    run_max = 0.0
    for i, oi in enumerate(order):
        run_max = max(run_max, min((len(p) - i) * p[oi], 1.0))
        holm[oi] = run_max
    s7.loc[sub.index, "p_holm4"] = holm
print("\n（含 Holm 四项族校正）：")
print(s7.round(4).to_string(index=False))
s7.to_csv(RES / "step18_composition_linkage.csv", index=False)

# ============================== S8 红边 ==============================
print("\n" + "=" * 78)
print("S8  红边场景：拒绝的精度代价 + δ_harm 扫描")
print("=" * 78)
r6 = pd.read_csv(RES / "step6_gate_runs.csv")
b6 = pd.read_csv(RES / "step6_gate_batches.csv")
print(r6[["seed", "coherence", "seg_gain_ratio", "trusted", "rmse_frozen",
          "rmse_uncond", "rmse_gated", "harm_rate_uncond", "harm_rate_gated",
          "n_adapt", "n_reject"]].round(4).to_string(index=False))
print(f"\n五种子均值：frozen={r6['rmse_frozen'].mean():.4f}  "
      f"uncond={r6['rmse_uncond'].mean():.4f}  gated={r6['rmse_gated'].mean():.4f}")
print(f"uncond<frozen 的种子数 = {int((r6['rmse_uncond'] < r6['rmse_frozen']).sum())}/5")
c6 = b6[~b6["corrupt"]]
d_rows = []
for dlt in [0.0, 0.01, 0.02, 0.03, 0.05, 0.10, 0.15, 0.20]:
    hu = float(((c6["rmse_uncond"] - c6["rmse_frozen"]) > dlt).mean())
    hg = float(((c6["rmse_gated"] - c6["rmse_frozen"]) > dlt).mean())
    d_rows.append({"delta_harm": dlt, "harm_rate_uncond": hu, "harm_rate_gated": hg,
                   "n_clean_batches": len(c6)})
    print(f"  δ={dlt:.2f}  uncond 害批率={hu:.4f}  gated={hg:.4f}")
pd.DataFrame(d_rows).to_csv(RES / "step18_rededge_delta_sweep.csv", index=False)
rec("S8", "rededge_frozen_mean", float(r6["rmse_frozen"].mean()))
rec("S8", "rededge_uncond_mean", float(r6["rmse_uncond"].mean()))
rec("S8", "rededge_gated_mean", float(r6["rmse_gated"].mean()))

# ============================== S9 相干性饱和 ==============================
print("\n" + "=" * 78)
print("S9  相干性饱和与默认值触发")
print("=" * 78)
sat = runs[runs["coherence"] >= 0.95]
exact = runs[np.abs(runs["coherence"] - 1.0) < 1e-11]
print(f"coherence>=0.95 的段 = {len(sat)}；精确等于 1（|1-c|<1e-11）的段 = {len(exact)}")
print(exact[["scenario", "seed", "coherence", "seg_gain_ratio", "trusted"]].to_string(index=False))
print("\n全部 20 段相干性（降序，12 位小数）：")
for _, r in runs.sort_values("coherence", ascending=False).iterrows():
    print(f"  {r['scenario']:<12} seed{int(r['seed'])}  c={r['coherence']:.12f}  "
          f"1-c={1 - r['coherence']:.3e}  gr={r['seg_gain_ratio']:.4f}  "
          f"trusted={bool(r['trusted'])}")
win = pd.read_csv(RES / "step14_coherence_windows.csv")
base = win[(win["wd"] == 1.0) & (win["wr"] == 1.0)]
print(f"\n基准窗口 n_in_window：min={base['n_in_window'].min()} max={base['n_in_window'].max()}")
print(f"基准窗口 n_in_window<5（默认值 1.0 触发）的段 = "
      f"{int((base['n_in_window'] < 5).sum())}")
print(f"180 个扰动组合中 n_in_window<5 的 = {int((win['n_in_window'] < 5).sum())}")
print(win[win["n_in_window"] < 5][["scenario", "seed", "wd", "wr", "n_in_window",
                                   "coherence"]].to_string(index=False))
s9 = pd.DataFrame({"scenario": runs["scenario"], "seed": runs["seed"],
                   "coherence": runs["coherence"],
                   "saturated_095": runs["coherence"] >= 0.95,
                   "exact_one": np.abs(runs["coherence"] - 1.0) < 1e-11})
s9.to_csv(RES / "step18_coherence_saturation.csv", index=False)
rec("S9", "n_saturated_095", len(sat))
rec("S9", "n_exact_one", len(exact))

# ============================== S10 自助区间 ==============================
print("\n" + "=" * 78)
print("S10 相干性/增益比的批级自助区间（B=2000）与跨阈值翻转概率")
print("=" * 78)
cal = pd.read_csv(RES / "step14_calibrated_thresholds.csv")
dl = pd.read_csv(RES / "step14_batch_deltas.csv")
B = 2000
rng = np.random.default_rng(20261221)
s10_rows = []
for _, cr in cal.iterrows():
    sc, sd = cr["scenario"], int(cr["seed"])
    d = dl[(dl["scenario"] == sc) & (dl["seed"] == sd)].sort_values("batch")
    m = (d["fd"].to_numpy() > cr["t_drift"]) & (d["fd"].to_numpy() <= cr["t_reject"])
    deltas = d["delta_b"].to_numpy()[m]
    grs = d["gr"].to_numpy()[m]
    n_in = int(m.sum())
    ref = runs[(runs["scenario"] == sc) & (runs["seed"] == sd)].iloc[0]
    if n_in < 5:
        s10_rows.append({"scenario": sc, "seed": sd, "n_in_window": n_in,
                         "coherence": float(ref["coherence"]),
                         "default_value": True})
        continue
    idx = rng.integers(0, n_in, size=(B, n_in))
    db = deltas[idx]
    coh_b = np.abs(db.mean(axis=1)) / (np.abs(db).mean(axis=1) + 1e-12)
    gr_b = np.median(grs[idx], axis=1)
    tr_boot = (coh_b < TAU_C) & (gr_b >= KAPPA)
    flip_c = float((coh_b >= TAU_C).mean())
    flip_k = float((gr_b < KAPPA).mean())
    flip_t = float((tr_boot != bool(ref["trusted"])).mean())
    # 移动块自助（块长 3，尊重批间序贯依赖）
    L = 3
    n_blk = int(np.ceil(n_in / L))
    starts = rng.integers(0, max(1, n_in - L + 1), size=(B, n_blk))
    coh_blk, gr_blk = [], []
    for b_ in range(B):
        ii = np.concatenate([np.arange(s_, s_ + L) for s_ in starts[b_]])[:n_in]
        dd = deltas[ii]
        coh_blk.append(abs(dd.mean()) / (np.abs(dd).mean() + 1e-12))
        gr_blk.append(float(np.median(grs[ii])))
    coh_blk = np.array(coh_blk); gr_blk = np.array(gr_blk)
    tr_blk = (coh_blk < TAU_C) & (gr_blk >= KAPPA)
    s10_rows.append({
        "scenario": sc, "seed": sd, "n_in_window": n_in,
        "coherence": float(ref["coherence"]),
        "coh_lo": float(np.quantile(coh_b, 0.025)),
        "coh_hi": float(np.quantile(coh_b, 0.975)),
        "coh_width": float(np.quantile(coh_b, 0.975) - np.quantile(coh_b, 0.025)),
        "seg_gr": float(ref["seg_gain_ratio"]),
        "gr_lo": float(np.quantile(gr_b, 0.025)),
        "gr_hi": float(np.quantile(gr_b, 0.975)),
        "dist_to_tau_c": float(abs(ref["coherence"] - TAU_C)),
        "p_coh_ge_tau": flip_c, "p_gr_lt_kappa": flip_k, "p_verdict_flip": flip_t,
        "blk_coh_lo": float(np.quantile(coh_blk, 0.025)),
        "blk_coh_hi": float(np.quantile(coh_blk, 0.975)),
        "blk_p_verdict_flip": float((tr_blk != bool(ref["trusted"])).mean()),
        "trusted": bool(ref["trusted"]), "default_value": False})
s10 = pd.DataFrame(s10_rows)
print(s10.round(4).to_string(index=False))
s10.to_csv(RES / "step18_coherence_bootstrap.csv", index=False)
near = s10[(~s10["default_value"]) & (s10["dist_to_tau_c"] <= 0.15)]
print(f"\n距 τ_c ≤0.15 的段：{len(near)} 个；其 P(相干性≥τ_c) = "
      f"{near['p_coh_ge_tau'].round(3).tolist() if len(near) else 'NA'}")
print(f"判决翻转概率 >0.05 的段数（iid 自助）= "
      f"{int((s10['p_verdict_flip'] > 0.05).sum())}/20；"
      f"（块自助）= {int((s10['blk_p_verdict_flip'] > 0.05).sum())}/20")
print(f"受信 4 段的翻转概率（iid / 块）：")
print(s10[s10["trusted"]][["scenario", "seed", "coherence", "dist_to_tau_c",
                           "p_verdict_flip", "blk_p_verdict_flip"]].round(4)
      .to_string(index=False))
rec("S10", "n_segments_bootstrap", int((~s10["default_value"]).sum()))
rec("S10", "median_coh_ci_width", float(s10["coh_width"].median()))
rec("S10", "n_flip_gt_005_iid", int((s10["p_verdict_flip"] > 0.05).sum()))
rec("S10", "n_flip_gt_005_block", int((s10["blk_p_verdict_flip"] > 0.05).sum()))

# ============================== S11 注入实验 ==============================
print("\n" + "=" * 78)
print("S11 注入实验（v2 表）：独立噪声条件、step4 口径相干性、剂量响应、点二列探针")
print("=" * 78)
pairs = pd.read_csv(RES / "step9_matched_pairs_v2.csv")
inj = pd.read_csv(RES / "step9_synth_drift_v2.csv")
print(f"配对数 = {len(pairs)}；唯一 (seed, noise_level) 条件数 = "
      f"{pairs.groupby(['seed', 'noise_level']).ngroups}；"
      f"唯一 coh_noise 取值数 = {pairs['coh_noise'].nunique()}")
print(pairs[["seed", "gain_level", "noise_level", "coh_gain", "coh_noise",
             "coh_ratio"]].round(4).to_string(index=False))

# step4 口径相干性：批级 Δ_b（shift_mean），窗口掩码用 step14 的 L8->S2 阈值
cal_l8 = cal[cal["scenario"] == "L8->S2"].set_index("seed")
rows_inj = []
for (sd, ctype, lvl), g in inj.groupby(["seed", "cond_type", "level"]):
    g = g.sort_values("batch")
    tdr = float(cal_l8.loc[int(sd), "t_drift"]); trj = float(cal_l8.loc[int(sd), "t_reject"])
    deltas = g["shift_mean"].to_numpy()
    absm = g["shift_absmean"].to_numpy()
    fd = g["fd"].to_numpy()
    m = (fd > tdr) & (fd <= trj)
    coh_all_step4 = (abs(deltas.mean()) / (np.abs(deltas).mean() + 1e-12)
                     if len(deltas) else np.nan)
    coh_win = (abs(deltas[m].mean()) / (np.abs(deltas[m]).mean() + 1e-12)
               if m.sum() >= 5 else np.nan)
    coh_v2 = (abs(deltas.mean()) / (absm.mean() + 1e-12) if len(deltas) else np.nan)
    rows_inj.append({"seed": int(sd), "cond_type": ctype, "level": lvl,
                     "n_batches": len(g), "n_in_window": int(m.sum()),
                     "coh_step4_allbatches": coh_all_step4,
                     "coh_step4_window": coh_win,
                     "coh_v2_published": coh_v2,
                     "harm_batches": int(g["harm"].sum()),
                     "harm_rate": float(g["harm"].mean()),
                     "mean_fd": float(fd.mean()),
                     "median_gr": float(g["gain_ratio"].median())})
inj_sum = pd.DataFrame(rows_inj)
print("\n条件级汇总（coh_step4_* 为 step4 口径；coh_v2_published 为原表口径）：")
print(inj_sum.round(4).to_string(index=False))
inj_sum.to_csv(RES / "step18_injection_conditions.csv", index=False)

# 剂量响应：相干性 vs 注入水平（分类型）
print("\n剂量响应（step4 口径全批相干性 vs 水平，Spearman）：")
for ctype in ["gain", "noise"]:
    sub = inj_sum[inj_sum["cond_type"] == ctype]
    r = stats.spearmanr(sub["level"], sub["coh_step4_allbatches"])
    print(f"  {ctype:<6} n={len(sub)} rho={r.statistic:+.3f} p={r.pvalue:.3g}")
    print(f"    逐水平均值: {sub.groupby('level')['coh_step4_allbatches'].mean().round(3).to_dict()}")

# 点二列探针（v2 表上重算并发布）
print("\n点二列相关（harm vs 探针，v2 全表）：")
pb = []
for col in ["fd", "gain_ratio", "shift_absmean", "shift_mean"]:
    r = stats.pointbiserialr(inj["harm"].astype(int), inj[col])
    pb.append({"probe": col, "n": len(inj), "r": float(r.statistic),
               "p": float(r.pvalue)})
    print(f"  {col:<16} r={r.statistic:+.4f} p={r.pvalue:.3g}")
pbdf = pd.DataFrame(pb)
pbdf.to_csv(RES / "step18_injection_pointbiserial.csv", index=False)
# 仅注入条件（排除 none 基线）
inj_only = inj[inj["cond_type"] != "none"]
print("仅注入行：")
for col in ["fd", "gain_ratio", "shift_absmean"]:
    r = stats.pointbiserialr(inj_only["harm"].astype(int), inj_only[col])
    print(f"  {col:<16} r={r.statistic:+.4f} p={r.pvalue:.3g} n={len(inj_only)}")

# 配对计数（按批计数而非比率）
print(f"\n每条件批数 = {inj.groupby(['seed', 'cond_type', 'level']).size().unique().tolist()}")
print(f"害批计数分布（每条件）：{inj_sum['harm_batches'].value_counts().sort_index().to_dict()}")

# ---- 用 step4 口径重做等幅度配对（替换已发布 v2 口径） ----
print("\n等幅度配对（step4 口径：批级 Δ_b；coh_all=全批，coh_win=窗口掩码）：")
p2 = []
for sd, g in inj_sum.groupby("seed"):
    gg = g[g["cond_type"] == "gain"].reset_index(drop=True)
    nn = g[g["cond_type"] == "noise"].reset_index(drop=True)
    for _, gr_ in gg.iterrows():
        j = (nn["mean_fd"] - gr_["mean_fd"]).abs().idxmin()
        nr = nn.loc[j]
        p2.append({"seed": int(sd), "gain_level": gr_["level"], "noise_level": nr["level"],
                   "fd_gain": gr_["mean_fd"], "fd_noise": nr["mean_fd"],
                   "coh_gain_all": gr_["coh_step4_allbatches"],
                   "coh_noise_all": nr["coh_step4_allbatches"],
                   "coh_gain_win": gr_["coh_step4_window"],
                   "coh_noise_win": nr["coh_step4_window"],
                   "ratio_all": nr["coh_step4_allbatches"] /
                   max(gr_["coh_step4_allbatches"], 1e-12),
                   "ratio_win": (nr["coh_step4_window"] /
                                 max(gr_["coh_step4_window"], 1e-12))
                   if not np.isnan(gr_["coh_step4_window"]) else np.nan})
p2df = pd.DataFrame(p2)
print(p2df.round(4).to_string(index=False))
print(f"\nstep4 口径全批：noise>gain 的配对 = "
      f"{int((p2df['coh_noise_all'] > p2df['coh_gain_all']).sum())}/{len(p2df)}；"
      f"中位比 = {p2df['ratio_all'].median():.3f}；"
      f"范围 = [{p2df['ratio_all'].min():.3f}, {p2df['ratio_all'].max():.3f}]")
okw = p2df.dropna(subset=["ratio_win"])
print(f"step4 口径窗口：noise>gain 的配对 = "
      f"{int((okw['coh_noise_win'] > okw['coh_gain_win']).sum())}/{len(okw)}；"
      f"中位比 = {okw['ratio_win'].median():.3f}；"
      f"范围 = [{okw['ratio_win'].min():.3f}, {okw['ratio_win'].max():.3f}]")
print(f"唯一 (seed, noise_level) 条件数 = {p2df.groupby(['seed', 'noise_level']).ngroups}")
print("\n各 seed 的未注入基线相干性（none 条件，step4 口径）：")
print(inj_sum[inj_sum["cond_type"] == "none"]
      [["seed", "coh_step4_allbatches", "coh_step4_window", "coh_v2_published"]]
      .round(4).to_string(index=False))
p2df.to_csv(RES / "step18_injection_pairs_step4def.csv", index=False)

# ============================== S12 部署流顺序 ==============================
print("\n" + "=" * 78)
print("S12 部署流批顺序诊断（批是否按时间排序）")
print("=" * 78)
stream_rows = []
for sc, (yt, st) in targets.items():
    n_t = len(yt)
    bidx = [np.arange(n_t)[i:i + BATCH] for i in range(0, n_t, BATCH)]
    if sc in ("L8->S2", "S2->L8"):
        dts = paired["date"][post_p].to_numpy()
        sids = paired["scene_id"][post_p].to_numpy()
    else:
        if sc == "MN+WI->FL":
            msk = (state == "FL") & post_a
        else:
            msk = m_mnwi & post_a
        dts = dfl["date"][msk].to_numpy()
        sids = dfl["scene_id"][msk].to_numpy()
    mono = bool((np.diff(dts.astype("int64")) >= 0).all())
    spans, ndates, nscenes = [], [], []
    for ix in bidx:
        dd = pd.to_datetime(dts[ix])
        spans.append((dd.max() - dd.min()).days)
        ndates.append(len(set(dd)))
        nscenes.append(len(set(sids[ix])))
    stream_rows.append({"scenario": sc, "n_target": n_t, "n_batches": len(bidx),
                        "date_monotonic": mono,
                        "median_date_span_days": float(np.median(spans)),
                        "max_date_span_days": float(np.max(spans)),
                        "median_unique_dates_per_batch": float(np.median(ndates)),
                        "median_unique_scenes_per_batch": float(np.median(nscenes))})
    print(f"{sc:<12} n={n_t} 批={len(bidx)} 时间单调={mono} "
          f"批内日期跨度中位={np.median(spans):.0f}天 最大={np.max(spans)}天 "
          f"批内唯一日期中位={np.median(ndates):.0f} 唯一景中位={np.median(nscenes):.0f}")
pd.DataFrame(stream_rows).to_csv(RES / "step18_stream_order.csv", index=False)
rec("S12", "any_stream_time_ordered", bool(any(r["date_monotonic"] for r in stream_rows)))

pd.DataFrame(out_rows).to_csv(RES / "step18_recompute_summary.csv", index=False)
print("\nsaved: step18_bounds.csv / step18_per_seed_delta.csv / step18_true_ungated.csv / "
      "step18_covered_accounting.csv / step18_last_batch.csv / "
      "step18_composition_linkage.csv / step18_rededge_delta_sweep.csv / "
      "step18_coherence_saturation.csv / step18_coherence_bootstrap.csv / "
      "step18_injection_conditions.csv / step18_injection_pointbiserial.csv / "
      "step18_recompute_summary.csv")
