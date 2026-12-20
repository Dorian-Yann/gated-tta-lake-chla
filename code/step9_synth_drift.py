# -*- coding: utf-8 -*-
"""
步骤 9（补实验 C，2026-12-20）：合成漂移注入下的机制判别
=========================================================
动机（模拟审稿 C-M1 / R2-M4）：「有害适应=偏置追逐（高连贯度）、有益适应=
逐样本修正（低连贯度）」可能是兼容观察；混淆假说：连贯度只是随漂移幅度
上升，与运动方向性无关。
设计：在 L8→S2（获益族）协议部署批上注入两类已知真值的受控漂移：
  A 定标型增益漂移：批级逐波段增益 g~U[1-a,1+a]，a∈{0.10,0.20,0.35,0.50}
    ——增益可解释（gr 高），载体经定标抖动训练，真值倾向无害；
  B 样本特异噪声漂移：逐样本逐波段乘性 LogNormal(0,σ)，σ∈{0.05,0.10,0.20,0.40}
    ——中位增益≈1，增益不可解释（gr 低），BN 统计追逐噪声实现，真值倾向有害。
判别点：(i) 连贯度是否随幅度（fd0）单调上升（混淆假说），还是在等幅度下
  按类型分离（方向性假说）；(ii) 信号（c, gr）跟踪的是真值（实测害批）还是幅度。
真值来自标签（仅评估用）：害批 = rmse(AdaBN) − rmse(frozen) > 0.02。
输出：results/step9_synth_drift.csv（批级）+ 终端条件级汇总
"""
import os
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
SEEDS = [0, 2]                      # L8→S2 的两个 trusted 种子
GAIN_A = [0.10, 0.20, 0.35, 0.50]
NOISE_S = [0.05, 0.10, 0.20, 0.40]


def main():
    sys.stdout.reconfigure(line_buffering=True)
    t0 = time.time()
    print(f"device={DEVICE}", flush=True)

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
    df.to_csv(s2.ROOT / "results" / "step9_synth_drift.csv", index=False)

    # ---- 条件级汇总（连贯度按条件跨批聚合，与段级定义一致）----
    def agg(d):
        return pd.Series({
            "n_batches": len(d),
            "mean_fd": d["fd"].mean(),
            "median_gr": d["gain_ratio"].median(),
            "coherence": abs(d["shift_mean"].mean()) / (d["shift_absmean"].mean() + 1e-12),
            "harm_rate": d["harm"].mean(),
            "mean_drmse": d["drmse"].mean(),
        })
    summ = df.groupby(["cond_type", "level"], group_keys=False).apply(agg,
                                                                      include_groups=False)
    print("\n=== 条件级汇总（种子合并）===")
    print(summ.round(4).to_string())

    # ---- 判别分析 1：类型内 连贯度~幅度 单调性 ----
    for ct in ("gain", "noise"):
        d = summ.loc[ct]
        print(f"\n{ct}: fd {d['mean_fd'].round(3).tolist()} -> coh {d['coherence'].round(3).tolist()} "
              f"| harm {d['harm_rate'].round(2).tolist()}")

    # ---- 判别分析 2：等幅度最近邻条件对 ----
    g = summ.loc["gain"].reset_index(); n = summ.loc["noise"].reset_index()
    pairs = []
    for _, gr_ in g.iterrows():
        j = (n["mean_fd"] - gr_["mean_fd"]).abs().idxmin()
        nr = n.loc[j]
        pairs.append({"gain_level": gr_["level"], "noise_level": nr["level"],
                      "fd_gain": gr_["mean_fd"], "fd_noise": nr["mean_fd"],
                      "coh_gain": gr_["coherence"], "coh_noise": nr["coherence"],
                      "harm_gain": gr_["harm_rate"], "harm_noise": nr["harm_rate"],
                      "grmed_gain": gr_["median_gr"], "grmed_noise": nr["median_gr"]})
    pp = pd.DataFrame(pairs)
    pp.to_csv(s2.ROOT / "results" / "step9_matched_pairs.csv", index=False)
    print("\n=== 等 fd0 幅度配对（gain vs noise）===")
    print(pp.round(4).to_string(index=False))

    # ---- 判别分析 3：信号跟踪真值还是幅度（批级点二列相关）----
    from scipy import stats as st
    r_fd = st.pointbiserialr(df["harm"], df["fd"])[0]
    r_gr = st.pointbiserialr(df["harm"], df["gain_ratio"])[0]
    r_sh = st.pointbiserialr(df["harm"], df["shift_absmean"])[0]
    print(f"\n批级 point-biserial corr with HARM: fd={r_fd:.3f} gain_ratio={r_gr:.3f} "
          f"|shift|={r_sh:.3f}")
    print(f"\nruntime={(time.time()-t0)/60:.2f} min")


if __name__ == "__main__":
    main()
