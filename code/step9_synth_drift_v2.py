# -*- coding: utf-8 -*-
"""
步骤 9v2（第二轮审稿 R1-m5，2026-12-20）：合成漂移注入扩展到 4 个受信种子
==========================================================================
原 step9 用 2 个种子（0,2）；本版扩展到 4 个受信种子（0,1,2,3），幅度网格不变
（gain a∈{0.10,0.20,0.35,0.50}；noise σ∈{0.05,0.10,0.20,0.40}），报告等幅度
配对连贯度比值在 种子×幅度 上的离散度（原 2.8 倍为合并种子单值）。
输出：results/step9_synth_drift_v2.csv（批级）
      results/step9_matched_pairs_v2.csv（逐种子等幅度配对）
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step2_nn_tta as s2  # noqa: E402
from step3_gate import (adabn_batch, batch_fd, conformal_calibrate,  # noqa: E402
                        gain_correct, rmse, BATCH, HARM_DELTA)
from step4_protocol import buffered_val_split  # noqa: E402

DEVICE = s2.DEVICE
T0 = pd.Timestamp("2023-01-01")
SEEDS = [0, 1, 2, 3]                  # 全部 4 个受信种子
GAIN_A = [0.10, 0.20, 0.35, 0.50]
NOISE_S = [0.05, 0.10, 0.20, 0.40]


def main():
    sys.stdout.reconfigure(line_buffering=True)
    t0 = time.time()
    print(f"device={DEVICE} seeds={SEEDS}", flush=True)

    l1 = pd.read_csv(s2.DATA / "matchups_all.csv", parse_dates=["date"])
    s2df = pd.read_csv(s2.DATA / "s2_matchups.csv", parse_dates=["date"])
    paired = l1.merge(s2df, on=["site_id", "date"], how="inner", suffixes=("_l1", "_s2"))
    y_pair = np.log10(paired["chla_l1"].clip(lower=0.1).to_numpy())
    X_l1 = s2.feats(paired["refl_blue"], paired["refl_green"], paired["refl_red"], paired["refl_nir08"])
    X_s2 = s2.feats(paired["s2_B02"], paired["s2_B03"], paired["s2_B04"], paired["s2_B08"])
    site_pair = paired["site_id"].astype(str).to_numpy()
    bpl = np.column_stack([paired["refl_blue"], paired["refl_green"],
                           paired["refl_red"], paired["refl_nir08"]]).astype(float)
    bps = np.column_stack([paired["s2_B02"], paired["s2_B03"],
                           paired["s2_B04"], paired["s2_B08"]]).astype(float)
    coord = l1.drop_duplicates("site_id").set_index("site_id")
    pre_p = (paired["date"] <= T0).to_numpy()
    post_p = (paired["date"] > T0).to_numpy()

    Xs, ys = X_l1[pre_p], y_pair[pre_p]
    Xt, yt = X_s2[post_p], y_pair[post_p]
    sites_s, bands_s, bands_t = site_pair[pre_p], bpl[pre_p], bps[post_p]
    med_s = np.median(bands_s, axis=0)

    rows = []
    for seed in SEEDS:
        ts = time.time()
        val_sites, drop_sites = buffered_val_split(sites_s, coord["lat"], coord["lon"], seed)
        keep = ~np.isin(sites_s, list(drop_sites))
        Xs_k, ys_k, sites_k, bands_k = Xs[keep], ys[keep], sites_s[keep], bands_s[keep]
        model, scaler, _ = s2.train_source(Xs_k, ys_k, sites_k, seed, bands_k,
                                           forced_val_sites=val_sites)
        is_val = np.isin(sites_k, list(val_sites))
        z_src = s2.latent(model, Xs_k, scaler)
        if len(z_src) > 2000:
            z_src = z_src[np.random.default_rng(seed).choice(len(z_src), 2000, replace=False)]
        rng = np.random.default_rng(seed + 42)
        _ = conformal_calibrate(model, scaler, Xs_k[is_val], bands_k[is_val], z_src, rng)

        n_t = len(Xt)
        bidx = [np.arange(n_t)[i:i + BATCH] for i in range(0, n_t, BATCH)]
        rng_inj = np.random.default_rng(seed + 1000)

        conds = [("none", 0.0)] + [("gain", a) for a in GAIN_A] + [("noise", s) for s in NOISE_S]
        for bi, idx in enumerate(bidx):
            Bb = bands_t[idx]
            yb = yt[idx]
            for ctype, lvl in conds:
                if ctype == "gain":
                    g = rng_inj.uniform(1 - lvl, 1 + lvl, Bb.shape[1])
                    Bx = Bb * g
                elif ctype == "noise":
                    Bx = Bb * np.exp(rng_inj.normal(0, lvl, Bb.shape))
                else:
                    Bx = Bb
                Xb = s2.feats(Bx[:, 0], Bx[:, 1], Bx[:, 2], Bx[:, 3])
                fd0 = batch_fd(model, scaler, Xb, z_src)
                gr_b = (fd0 - batch_fd(model, scaler,
                                       gain_correct(Bx, med_s), z_src)) / max(fd0, 1e-6)
                p_fr = s2.predict_log10(model, Xb, scaler)
                p_ad = adabn_batch(model, Xb, scaler)
                rows.append({
                    "seed": seed, "batch": bi, "cond_type": ctype, "level": lvl,
                    "fd": fd0, "gain_ratio": gr_b,
                    "shift_mean": float(np.mean(p_ad - p_fr)),
                    "shift_absmean": float(np.mean(np.abs(p_ad - p_fr))),
                    "rmse_frozen": rmse(yb, p_fr), "rmse_adabn": rmse(yb, p_ad),
                    "drmse": rmse(yb, p_ad) - rmse(yb, p_fr),
                })
        print(f"[L8->S2 seed{seed}] {time.time()-ts:.0f}s {len(bidx)} 批 × {len(conds)} 条件",
              flush=True)

    df = pd.DataFrame(rows)
    df["harm"] = df["drmse"] > HARM_DELTA
    df.to_csv(s2.ROOT / "results" / "step9_synth_drift_v2.csv", index=False)

    # ---- 逐种子条件级汇总 + 等幅度配对 ----
    def agg(d):
        return pd.Series({
            "n_batches": len(d), "mean_fd": d["fd"].mean(),
            "median_gr": d["gain_ratio"].median(),
            "coherence": abs(d["shift_mean"].mean()) / (d["shift_absmean"].mean() + 1e-12),
            "harm_rate": d["harm"].mean(), "mean_drmse": d["drmse"].mean()})

    summ = df.groupby(["seed", "cond_type", "level"], group_keys=False).apply(
        agg, include_groups=False)
    pairs = []
    for seed in SEEDS:
        g = summ.loc[(seed, "gain")].reset_index()
        n = summ.loc[(seed, "noise")].reset_index()
        for _, gr_ in g.iterrows():
            j = (n["mean_fd"] - gr_["mean_fd"]).abs().idxmin()
            nr = n.loc[j]
            pairs.append({"seed": seed, "gain_level": gr_["level"],
                          "noise_level": nr["level"],
                          "fd_gain": gr_["mean_fd"], "fd_noise": nr["mean_fd"],
                          "coh_gain": gr_["coherence"], "coh_noise": nr["coherence"],
                          "coh_ratio": nr["coherence"] / max(gr_["coherence"], 1e-12),
                          "harm_gain": gr_["harm_rate"], "harm_noise": nr["harm_rate"]})
    pp = pd.DataFrame(pairs)
    pp.to_csv(s2.ROOT / "results" / "step9_matched_pairs_v2.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n=== 逐种子等幅度配对（coh_ratio = coh_noise/coh_gain）===")
    print(pp.round(3).to_string(index=False))
    print(f"\ncoh_ratio 离散度: 中位={pp['coh_ratio'].median():.2f}  "
          f"范围=[{pp['coh_ratio'].min():.2f},{pp['coh_ratio'].max():.2f}]  "
          f"均值±sd={pp['coh_ratio'].mean():.2f}±{pp['coh_ratio'].std():.2f}  "
          f"(n={len(pp)} = 4 种子 × 4 幅度)")
    print(f"逐种子中位: {pp.groupby('seed')['coh_ratio'].median().round(2).to_dict()}")
    print(f"逐幅度中位: {pp.groupby('gain_level')['coh_ratio'].median().round(2).to_dict()}")
    print(f"\nruntime={(time.time()-t0)/60:.2f} min")


if __name__ == "__main__":
    sys.exit(main())
