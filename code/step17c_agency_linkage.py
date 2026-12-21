# -*- coding: utf-8 -*-
"""
步骤 17c（审稿 R2-M2 补充实验）：标签机构异质性 vs 组成关联
==========================================================
对两个组成关联显著的场景（S2->L8、FL->MN+WI），镜像 step4 协议训练并复算
Discussion 的「批均 chl-a ~ 批害频」Spearman 关联（step13 D_composition_linkage
口径：批指数为单元，害频=5 种子害标记均值），然后做两种机构敏感性分析：
  raw        : 原始标签（应复现 step13 的 rho≈+0.681 / -0.627）；
  harmonized : 机构中位配平标签（每样本 log10 chl-a 减去所属机构在目标流中的
               中位偏移，机构样本数 <30 则偏移取 0；仅作诊断，非部署流程）；
  restricted : 仅保留主导机构占比 ≥75% 的批。
输出 results/step17c_agency_linkage.csv。
环境钩子：SMOKE=1 只跑 S2->L8。
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step2_nn_tta as s2  # noqa: E402
import step17_stabilized as s17  # noqa: E402
from step3_gate import adabn_batch, BATCH, HARM_DELTA, rmse  # noqa: E402

SMOKE = os.environ.get("SMOKE", "") == "1"
SEEDS = [0] if SMOKE else [0, 1, 2, 3, 4]


def linkage(mean_chla, harm_freq):
    if len(mean_chla) < 5 or len(np.unique(harm_freq)) < 2:
        return np.nan, np.nan
    r = stats.spearmanr(mean_chla, harm_freq)
    return float(r.statistic), float(r.pvalue)


def main():
    sys.stdout.reconfigure(line_buffering=True)
    t0 = time.time()
    l1 = pd.read_csv(s2.DATA / "matchups_all.csv", parse_dates=["date"])
    s2df = pd.read_csv(s2.DATA / "s2_matchups.csv", parse_dates=["date"])
    paired = l1.merge(s2df, on=["site_id", "date"], how="inner", suffixes=("_l1", "_s2"))
    y_pair = np.log10(paired["chla_l1"].clip(lower=0.1).to_numpy())
    X_l1 = s2.feats(paired["refl_blue"], paired["refl_green"], paired["refl_red"], paired["refl_nir08"])
    X_s2f = s2.feats(paired["s2_B02"], paired["s2_B03"], paired["s2_B04"], paired["s2_B08"])
    site_pair = paired["site_id"].astype(str).to_numpy()
    date_pair = paired["date"]

    df = l1.dropna(subset=["chla", "refl_blue", "refl_green", "refl_red", "refl_nir08"]).copy()
    X_all = s2.feats(df["refl_blue"], df["refl_green"], df["refl_red"], df["refl_nir08"])
    y_all = np.log10(df["chla"].clip(lower=0.1).to_numpy())
    state = df["state"].astype(str).to_numpy()
    site_all = df["site_id"].astype(str).to_numpy()
    date_all = df["date"]

    def bands(df_, pre):
        return np.column_stack([df_[f"{pre}_blue"], df_[f"{pre}_green"],
                                df_[f"{pre}_red"], df_[f"{pre}_nir08"]]).astype(float)

    bps = np.column_stack(
        [paired["s2_B02"], paired["s2_B03"], paired["s2_B04"], paired["s2_B08"]]).astype(float)
    bpl = bands(paired, "refl")
    ba = bands(df, "refl")
    m_mnwi = np.isin(state, ["MN", "WI"])
    coord = l1.drop_duplicates("site_id").set_index("site_id")

    T0 = s17.T0
    pre_p = (date_pair <= T0).to_numpy(); post_p = (date_pair > T0).to_numpy()
    pre_a = (date_all <= T0).to_numpy(); post_a = (date_all > T0).to_numpy()
    scenarios = {
        "S2->L8": (X_s2f[pre_p], y_pair[pre_p], X_l1[post_p], y_pair[post_p],
                   site_pair[pre_p], site_pair[post_p], bps[pre_p]),
        "FL->MN+WI": (X_all[(state == "FL") & pre_a], y_all[(state == "FL") & pre_a],
                      X_all[m_mnwi & post_a], y_all[m_mnwi & post_a],
                      site_all[(state == "FL") & pre_a], site_all[m_mnwi & post_a],
                      ba[(state == "FL") & pre_a]),
    }
    if SMOKE:
        scenarios = {"S2->L8": scenarios["S2->L8"]}

    rows = []
    for sc, (Xs, ys, Xt, yt, sites_s, sites_t, bands_s) in scenarios.items():
        slat, slon = coord["lat"], coord["lon"]
        n_t = len(Xt)
        bidx = [np.arange(n_t)[i:i + BATCH] for i in range(0, n_t, BATCH)]
        agency_t = pd.Series(sites_t).str.split("-").str[0].to_numpy()
        yt_raw = 10 ** yt  # log10 µg/L -> µg/L（批均 chl-a 口径与 step13 一致）
        mean_chla = np.array([yt_raw[ix].mean() for ix in bidx])

        # 机构中位配平偏移（目标流内估计，纯诊断）
        med_all = float(np.median(yt))
        offset = np.zeros(n_t)
        for ag in pd.unique(agency_t):
            m = agency_t == ag
            if m.sum() >= 30:
                offset[m] = float(np.median(yt[m])) - med_all
        yt_h = yt - offset

        harm_flags = []  # seeds × batches
        for seed in SEEDS:
            ts = time.time()
            val_sites, drop_sites = s17.buffered_val_split(sites_s, slat, slon, seed)
            keep = ~np.isin(sites_s, list(drop_sites))
            model, scaler, _ = s2.train_source(Xs[keep], ys[keep], sites_s[keep], seed,
                                               bands_s[keep], forced_val_sites=val_sites)
            flags_raw, flags_harm = [], []
            for idx in bidx:
                p_fr = s2.predict_log10(model, Xt[idx], scaler)
                p_ad = adabn_batch(model, Xt[idx], scaler)
                flags_raw.append(rmse(yt[idx], p_ad) - rmse(yt[idx], p_fr) > HARM_DELTA)
                flags_harm.append(rmse(yt_h[idx], p_ad) - rmse(yt_h[idx], p_fr) > HARM_DELTA)
            harm_flags.append((flags_raw, flags_harm))
            print(f"[{sc} seed{seed}] {time.time()-ts:.0f}s", flush=True)

        hf_raw = np.mean([f[0] for f in harm_flags], axis=0)
        hf_harm = np.mean([f[1] for f in harm_flags], axis=0)
        share = np.array([pd.Series(agency_t[ix]).value_counts(normalize=True).iloc[0]
                          for ix in bidx])
        for name, hf, mask in [
            ("raw", hf_raw, np.ones(len(bidx), bool)),
            ("harmonized", hf_harm, np.ones(len(bidx), bool)),
            ("restricted75", hf_raw, share >= 0.75),
        ]:
            rho, p = linkage(mean_chla[mask], hf[mask])
            hb = mean_chla[mask & (hf > 0)]; ok = mean_chla[mask & (hf == 0)]
            rows.append({"scenario": sc, "analysis": name, "n_batches": int(mask.sum()),
                         "spearman_rho": rho, "p_value": p,
                         "median_chla_harm": float(np.median(hb)) if len(hb) else np.nan,
                         "median_chla_ok": float(np.median(ok)) if len(ok) else np.nan})
            print(f"{sc:<10} {name:<11} n={mask.sum():>2} rho={rho:+.3f} p={p:.3g}",
                  flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(s2.ROOT / "results" / "step17c_agency_linkage.csv", index=False)
    print(f"\nsaved results/step17c_agency_linkage.csv  runtime={(time.time()-t0)/60:.2f} min",
          flush=True)


if __name__ == "__main__":
    main()
