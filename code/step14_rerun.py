# -*- coding: utf-8 -*-
"""
步骤 14（第二轮审稿 R1-m1 + R3-m4，2026-12-20）：协议层重跑取证
=================================================================
与 step4 完全相同的训练/校准/审计流程（同种子同 RNG），额外落盘两样：
  1) 每段的校准阈值 t_drift/t_reject（step4 未保存；R3-m4 要求报告）；
  2) 每批的有符号移动 Δ_b、fd0、gr_b → 在 3×3 扰动窗口
     (t_drift×wd, t_reject×wr]，wd,wr∈{0.8,1.0,1.2} 下重算 coherence 与
     seg_gr，报告信号与信任判决对批选择窗口的敏感性（R1-m1）。
复现校验：基准窗口 (wd=wr=1.0) 的 coherence/seg_gr/trusted 必须与
step4_gate_runs.csv 完全一致（最大偏差打印）。
输出：results/step14_calibrated_thresholds.csv
      results/step14_coherence_windows.csv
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
                        corrupt_bands, gain_correct, BATCH, TAU_C, KAPPA)
from step4_protocol import buffered_val_split  # noqa: E402

DEVICE = s2.DEVICE
SEEDS = [0, 1, 2, 3, 4]
T0 = pd.Timestamp("2023-01-01")
WD = [0.8, 1.0, 1.2]
WR = [0.8, 1.0, 1.2]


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

    bpl, bps = bands(paired, "refl"), np.column_stack(
        [paired["s2_B02"], paired["s2_B03"], paired["s2_B04"], paired["s2_B08"]]).astype(float)
    ba = bands(df, "refl")
    m_mnwi = np.isin(state, ["MN", "WI"])
    coord = l1.drop_duplicates("site_id").set_index("site_id")
    pre_p = (date_pair <= T0).to_numpy(); post_p = (date_pair > T0).to_numpy()
    pre_a = (date_all <= T0).to_numpy(); post_a = (date_all > T0).to_numpy()
    scenarios = {
        "L8->S2": (X_l1[pre_p], y_pair[pre_p], X_s2[post_p], y_pair[post_p],
                   site_pair[pre_p], bpl[pre_p], bps[post_p]),
        "S2->L8": (X_s2[pre_p], y_pair[pre_p], X_l1[post_p], y_pair[post_p],
                   site_pair[pre_p], bps[pre_p], bpl[post_p]),
        "MN+WI->FL": (X_all[m_mnwi & pre_a], y_all[m_mnwi & pre_a],
                      X_all[(state == "FL") & post_a], y_all[(state == "FL") & post_a],
                      site_all[m_mnwi & pre_a], ba[m_mnwi & pre_a],
                      ba[(state == "FL") & post_a]),
        "FL->MN+WI": (X_all[(state == "FL") & pre_a], y_all[(state == "FL") & pre_a],
                      X_all[m_mnwi & post_a], y_all[m_mnwi & post_a],
                      site_all[(state == "FL") & pre_a], ba[(state == "FL") & pre_a],
                      ba[m_mnwi & post_a]),
    }

    cal_rows, win_rows, delta_rows = [], [], []
    for sc, (Xs, ys, Xt, yt, sites_s, bands_s, bands_t) in scenarios.items():
        slat, slon = coord["lat"], coord["lon"]
        med_s = np.median(bands_s, axis=0)
        for seed in SEEDS:
            ts = time.time()
            val_sites, drop_sites = buffered_val_split(sites_s, slat, slon, seed)
            keep = ~np.isin(sites_s, list(drop_sites))
            Xs_k, ys_k, sites_k, bands_k = Xs[keep], ys[keep], sites_s[keep], bands_s[keep]
            model, scaler, n_ep = s2.train_source(Xs_k, ys_k, sites_k, seed, bands_k,
                                                  forced_val_sites=val_sites)
            is_val = np.isin(sites_k, list(val_sites))
            z_src = s2.latent(model, Xs_k, scaler)
            if len(z_src) > 2000:
                z_src = z_src[np.random.default_rng(seed).choice(len(z_src), 2000, replace=False)]
            rng = np.random.default_rng(seed + 42)
            cal = conformal_calibrate(model, scaler, Xs_k[is_val], bands_k[is_val], z_src, rng)
            cal_rows.append({"scenario": sc, "seed": seed,
                             "t_drift": cal["t_drift"], "t_reject": cal["t_reject"],
                             "fd_calib_q90": cal["fd_calib_q90"],
                             "fd_corrupt_med": cal["fd_corrupt_med"],
                             "n_val_samples": int(is_val.sum()), "epochs": n_ep})

            n_t = len(Xt)
            order = np.arange(n_t)
            bidx = [order[i:i + BATCH] for i in range(0, n_t, BATCH)]
            corrupt_flag = np.zeros(len(bidx), dtype=bool)
            n_cor = max(1, int(round(0.1 * len(bidx))))
            corrupt_flag[rng.choice(np.arange(1, len(bidx)), n_cor, replace=False)] = True

            deltas_all, fds_all, grs_all = [], [], []
            for bi, idx in enumerate(bidx):
                Xb = Xt[idx]
                if corrupt_flag[bi]:
                    Xb = corrupt_bands(bands_t[idx], rng)
                p_fr = s2.predict_log10(model, Xb, scaler)
                p_ad = adabn_batch(model, Xb, scaler)
                fd0 = batch_fd(model, scaler, Xb, z_src)
                gr_b = (fd0 - batch_fd(model, scaler,
                                       gain_correct(bands_t[idx], med_s), z_src)) / max(fd0, 1e-6)
                deltas_all.append(float(np.mean(p_ad - p_fr)))
                fds_all.append(fd0)
                grs_all.append(gr_b)
                delta_rows.append({"scenario": sc, "seed": seed, "batch": bi,
                                   "corrupt": bool(corrupt_flag[bi]),
                                   "delta_b": deltas_all[-1], "fd": fd0, "gr": gr_b})
            deltas_all = np.array(deltas_all); fds_all = np.array(fds_all)
            grs_all = np.array(grs_all)
            use = ~corrupt_flag                       # 与 step4 一致：污染批也参与阶段1？
            # step4 阶段 1 未排除污染批（cache 全批，窗口选择只看 fd/gr）——保持一致
            for wd in WD:
                for wr in WR:
                    td, trq = cal["t_drift"] * wd, cal["t_reject"] * wr
                    m = (fds_all > td) & (fds_all <= trq)
                    dsel = deltas_all[m]
                    gsel = grs_all[m]
                    if len(dsel) >= 5:
                        coh = float(abs(dsel.mean()) / (np.mean(np.abs(dsel)) + 1e-12))
                    else:
                        coh = 1.0
                    sgr = float(np.median(gsel)) if len(gsel) else 0.0
                    win_rows.append({"scenario": sc, "seed": seed,
                                     "wd": wd, "wr": wr,
                                     "n_in_window": int(m.sum()),
                                     "coherence": coh, "seg_gain_ratio": sgr,
                                     "trusted": bool(coh < TAU_C and sgr >= KAPPA)})
            print(f"[{sc} seed{seed}] {time.time()-ts:.0f}s done", flush=True)

    cal_df = pd.DataFrame(cal_rows)
    win_df = pd.DataFrame(win_rows)
    cal_df.to_csv(s2.ROOT / "results" / "step14_calibrated_thresholds.csv", index=False)
    win_df.to_csv(s2.ROOT / "results" / "step14_coherence_windows.csv", index=False)
    pd.DataFrame(delta_rows).to_csv(s2.ROOT / "results" / "step14_batch_deltas.csv", index=False)

    # ---- 复现校验：基准窗口 vs step4 ----
    ref = pd.read_csv(s2.ROOT / "results" / "step4_gate_runs.csv")
    base = win_df[(win_df["wd"] == 1.0) & (win_df["wr"] == 1.0)].merge(
        ref, on=["scenario", "seed"], suffixes=("_v2", "_ref"))
    dc = (base["coherence_v2"] - base["coherence_ref"]).abs().max()
    dg = (base["seg_gain_ratio_v2"] - base["seg_gain_ratio_ref"]).abs().max()
    dt = (base["trusted_v2"] != base["trusted_ref"]).sum()
    print(f"\n复现校验: max|Δcoherence|={dc:.2e}  max|Δseg_gr|={dg:.2e}  trusted 不一致={dt}/20")

    # ---- 敏感性汇总 ----
    summ = win_df.groupby(["scenario", "seed"]).agg(
        coh_base=("coherence", lambda x: x.iloc[4]),   # 中心(1.0,1.0)在每9个一组的第5位
        coh_min=("coherence", "min"), coh_max=("coherence", "max"),
        gr_min=("seg_gain_ratio", "min"), gr_max=("seg_gain_ratio", "max"),
        n_trusted_variants=("trusted", "sum"),
        win_min=("n_in_window", "min"), win_max=("n_in_window", "max")).reset_index()
    print("\n=== 窗口敏感性（9 个扰动窗口）===")
    print(summ.round(3).to_string(index=False))
    print(f"\nruntime={(time.time()-t0)/60:.2f} min")


if __name__ == "__main__":
    sys.exit(main())
