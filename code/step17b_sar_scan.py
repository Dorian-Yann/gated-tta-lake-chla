# -*- coding: utf-8 -*-
"""
步骤 17b（审稿 R3-M2 / R1-m8 补充实验）
=====================================
EXP-D: SAR 稳定化更新器超参数敏感性扫描
  对 4 场景 × 5 种子，在 step17_stabilized 同协议下扫描
  lam_anchor ∈ {0.01, 0.1, 1.0} × rho ∈ {0.01, 0.05, 0.1}，另加 E0 低分位变体
  （E0 = 源域验证集逐样本熵的 25% 分位，默认中位数）。
  输出 results/step17b_sar_scan.csv：每行 scenario×seed×lam×rho×e0_q 的段级害批率。
EXP-E: δ_harm 扫描释放表（纯表计算，随本脚本一并生成）
  由 step4_gate_batches.csv 逐批 rmse 差重算各 δ 下场景害批率，
  输出 results/step17b_harm_delta_sweep.csv。
环境钩子：SMOKE=1 只跑 L8->S2 × seed0 验证流程。
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step2_nn_tta as s2  # noqa: E402
import step17_stabilized as s17  # noqa: E402
from step3_gate import BATCH, HARM_DELTA, rmse  # noqa: E402

SMOKE = os.environ.get("SMOKE", "") == "1"
SEEDS = [0] if SMOKE else [0, 1, 2, 3, 4]
LAM_GRID = [0.01, 0.1, 1.0]
RHO_GRID = [0.01, 0.05, 0.1]
E0_GRID = [0.5, 0.25]  # 源域熵分位：中位数 / 25% 分位


def harm_sweep():
    """EXP-E：δ_harm 扫描释放表。"""
    b = pd.read_csv(s2.ROOT / "results" / "step4_gate_batches.csv")
    clean = b[~b["corrupt"]]
    rows = []
    for delta in [0.0, 0.01, 0.02, 0.03, 0.05]:
        for sc, g in clean.groupby("scenario"):
            d_un = g["rmse_uncond"] - g["rmse_frozen"]
            cov = g.dropna(subset=["rmse_gated"])
            d_ga = cov["rmse_gated"] - cov["rmse_frozen"]
            rows.append({
                "delta": delta, "scenario": sc,
                "harm_uncond": float((d_un > delta).mean()),
                "harm_gated_covered": float((d_ga > delta).mean()) if len(cov) else np.nan,
                "n_batches": len(g), "n_covered": len(cov),
                "max_gated_excess": float(d_ga.max()) if len(cov) else np.nan,
            })
    out = pd.DataFrame(rows)
    out.to_csv(s2.ROOT / "results" / "step17b_harm_delta_sweep.csv", index=False)
    print("=== delta_harm 扫描（ungated 场景害批率）===", flush=True)
    print(out.pivot_table(index="delta", columns="scenario",
                          values="harm_uncond").round(4).to_string(), flush=True)
    print(out[out.delta == 0.0][["scenario", "harm_gated_covered",
                                 "max_gated_excess"]].to_string(), flush=True)


def sar_scan():
    """EXP-D：SAR 超参扫描（镜像 step17 协议）。"""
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

    bpl, bps = bands(paired, "refl"), np.column_stack(
        [paired["s2_B02"], paired["s2_B03"], paired["s2_B04"], paired["s2_B08"]]).astype(float)
    ba = bands(df, "refl")
    m_mnwi = np.isin(state, ["MN", "WI"])
    coord = l1.drop_duplicates("site_id").set_index("site_id")

    T0 = s17.T0
    pre_p = (date_pair <= T0).to_numpy(); post_p = (date_pair > T0).to_numpy()
    pre_a = (date_all <= T0).to_numpy(); post_a = (date_all > T0).to_numpy()
    scenarios = {
        "L8->S2": (X_l1[pre_p], y_pair[pre_p], X_s2f[post_p], y_pair[post_p],
                   site_pair[pre_p], bpl[pre_p]),
        "S2->L8": (X_s2f[pre_p], y_pair[pre_p], X_l1[post_p], y_pair[post_p],
                   site_pair[pre_p], bps[pre_p]),
        "MN+WI->FL": (X_all[m_mnwi & pre_a], y_all[m_mnwi & pre_a],
                      X_all[(state == "FL") & post_a], y_all[(state == "FL") & post_a],
                      site_all[m_mnwi & pre_a], ba[m_mnwi & pre_a]),
        "FL->MN+WI": (X_all[(state == "FL") & pre_a], y_all[(state == "FL") & pre_a],
                      X_all[m_mnwi & post_a], y_all[m_mnwi & post_a],
                      site_all[(state == "FL") & pre_a], ba[(state == "FL") & pre_a]),
    }
    if SMOKE:
        scenarios = {"L8->S2": scenarios["L8->S2"]}

    rows = []
    for sc, (Xs, ys, Xt, yt, sites_s, bands_s) in scenarios.items():
        slat, slon = coord["lat"], coord["lon"]
        for seed in SEEDS:
            ts = time.time()
            val_sites, drop_sites = s17.buffered_val_split(sites_s, slat, slon, seed)
            keep = ~np.isin(sites_s, list(drop_sites))
            Xs_k, ys_k, sites_k, bands_k = Xs[keep], ys[keep], sites_s[keep], bands_s[keep]
            model, scaler, _ = s2.train_source(Xs_k, ys_k, sites_k, seed, bands_k,
                                               forced_val_sites=val_sites)
            is_val = np.isin(sites_k, list(val_sites))
            model.eval()
            with torch.no_grad():
                Xv = torch.tensor(s2.apply_scaler(Xs_k[is_val], scaler),
                                  dtype=torch.float32, device=s17.DEVICE)
                _, (pi_v, _, ls_v), _ = model(Xv)
                ent_val = s17.entropy_per_sample(pi_v, ls_v).cpu().numpy()

            n_t = len(Xt)
            bidx = [np.arange(n_t)[i:i + BATCH] for i in range(0, n_t, BATCH)]
            p_fr_all = [s2.predict_log10(model, Xt[idx], scaler) for idx in bidx]
            for e0_q in E0_GRID:
                e0 = float(np.quantile(ent_val, e0_q))
                for lam in LAM_GRID:
                    for rho in RHO_GRID:
                        flags = []
                        for bi, idx in enumerate(bidx):
                            p_ad = s17.sar_trial(model, Xt[idx], scaler, e0,
                                                 rho=rho, lam=lam)
                            flags.append(rmse(yt[idx], p_ad) - rmse(yt[idx], p_fr_all[bi])
                                         > HARM_DELTA)
                        rows.append({"scenario": sc, "seed": seed, "lam": lam,
                                     "rho": rho, "e0_q": e0_q,
                                     "harm_rate": float(np.mean(flags))})
            print(f"[{sc} seed{seed}] {time.time()-ts:.0f}s done", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(s2.ROOT / "results" / "step17b_sar_scan.csv", index=False)
    print("\n=== SAR 扫描：各配置害段数（harm_rate>0）与最坏段 ===", flush=True)
    agg = out.groupby(["lam", "rho", "e0_q"]).agg(
        harmed_segs=("harm_rate", lambda s: int((s > 0).sum())),
        max_harm=("harm_rate", "max"),
        mean_harm=("harm_rate", "mean")).reset_index()
    print(agg.to_string(), flush=True)
    print(f"\nruntime={(time.time()-t0)/60:.2f} min", flush=True)


if __name__ == "__main__":
    harm_sweep()
    sar_scan()
