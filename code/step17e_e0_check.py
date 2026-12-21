# -*- coding: utf-8 -*-
"""
步骤 17e（step17d 的补充，2026-12-21）：忠实口径下 E0 分位是否影响害模式
==============================================================================
step17d 发现：在预测也用批统计量的忠实口径下，参数步（熵梯度 + SAM + L2 锚定）
不改变任何一段的害批标记（sar_bs 与 bs_null 逐段 max|Δharm| = 0）。step17b 在
旧口径（更新后 eval 预测）下报告「E0 取 25% 分位使害变重」，该效应可能同样来自
预测路径而非更新本身。本脚本在同一协议下直接检验：

  bs_null        : 批统计预测、跳过参数步（无更新基线）
  sar_bs(0.50)   : 忠实口径，E0 = 源域验证集逐样本熵中位数
  sar_bs(0.25)   : 忠实口径，E0 = 25% 分位（更严的可靠样本筛选）

输出 results/step17e_e0_check.csv（逐段害批率）与逐段一致性汇总。
环境钩子：SMOKE=1（1 场景 × 1 种子）
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step2_nn_tta as s2  # noqa: E402
import step17_stabilized as s17  # noqa: E402
import step17d_sar_batchstats as s17d  # noqa: E402
from step3_gate import (batch_fd, conformal_calibrate, corrupt_bands,  # noqa: E402
                        rmse, BATCH, HARM_DELTA)
from step4_protocol import buffered_val_split  # noqa: E402

SMOKE = os.environ.get("SMOKE", "") == "1"
SEEDS = [0] if SMOKE else [0, 1, 2, 3, 4]
T0 = s17.T0


def main():
    sys.stdout.reconfigure(line_buffering=True)
    t0 = time.time()
    print(f"device={s2.DEVICE} SMOKE={SMOKE}", flush=True)

    l1 = pd.read_csv(s2.DATA / "matchups_all.csv", parse_dates=["date"])
    s2df = pd.read_csv(s2.DATA / "s2_matchups.csv", parse_dates=["date"])
    paired = l1.merge(s2df, on=["site_id", "date"], how="inner",
                      suffixes=("_l1", "_s2"))
    y_pair = np.log10(paired["chla_l1"].clip(lower=0.1).to_numpy())
    X_l1 = s2.feats(paired["refl_blue"], paired["refl_green"],
                    paired["refl_red"], paired["refl_nir08"])
    X_s2 = s2.feats(paired["s2_B02"], paired["s2_B03"],
                    paired["s2_B04"], paired["s2_B08"])
    site_pair = paired["site_id"].astype(str).to_numpy()
    date_pair = paired["date"]

    df = l1.dropna(subset=["chla", "refl_blue", "refl_green", "refl_red",
                           "refl_nir08"]).copy()
    X_all = s2.feats(df["refl_blue"], df["refl_green"],
                     df["refl_red"], df["refl_nir08"])
    y_all = np.log10(df["chla"].clip(lower=0.1).to_numpy())
    state = df["state"].astype(str).to_numpy()
    site_all = df["site_id"].astype(str).to_numpy()
    date_all = df["date"]

    def bands(df_, pre):
        return np.column_stack([df_[f"{pre}_blue"], df_[f"{pre}_green"],
                                df_[f"{pre}_red"], df_[f"{pre}_nir08"]]).astype(float)

    bpl, bps = bands(paired, "refl"), np.column_stack(
        [paired["s2_B02"], paired["s2_B03"], paired["s2_B04"],
         paired["s2_B08"]]).astype(float)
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
    if SMOKE:
        scenarios = {"L8->S2": scenarios["L8->S2"]}

    rows = []
    for sc, (Xs, ys, Xt, yt, sites_s, bands_s, bands_t) in scenarios.items():
        slat, slon = coord["lat"], coord["lon"]
        for seed in SEEDS:
            ts = time.time()
            val_sites, drop_sites = buffered_val_split(sites_s, slat, slon, seed)
            keep = ~np.isin(sites_s, list(drop_sites))
            Xs_k, ys_k, sites_k, bands_k = (Xs[keep], ys[keep], sites_s[keep],
                                            bands_s[keep])
            model, scaler, _ = s2.train_source(Xs_k, ys_k, sites_k, seed, bands_k,
                                               forced_val_sites=val_sites)
            is_val = np.isin(sites_k, list(val_sites))
            z_src = s2.latent(model, Xs_k, scaler)
            if len(z_src) > 2000:
                z_src = z_src[np.random.default_rng(seed).choice(
                    len(z_src), 2000, replace=False)]
            rng = np.random.default_rng(seed + 42)
            cal = conformal_calibrate(model, scaler, Xs_k[is_val], bands_k[is_val],
                                      z_src, rng)
            # 源域验证集逐样本熵（E0 的两个分位）
            import torch
            model.eval()
            with torch.no_grad():
                Xv = torch.tensor(s2.apply_scaler(Xs_k[is_val], scaler),
                                  dtype=torch.float32, device=s17d.DEVICE)
                _, (pi_v, _, ls_v), _ = model(Xv)
                ent_val = s17.entropy_per_sample(pi_v, ls_v).cpu().numpy()
            e0_med = float(np.quantile(ent_val, 0.50))
            e0_q25 = float(np.quantile(ent_val, 0.25))

            n_t = len(Xt)
            bidx = [np.arange(n_t)[i:i + BATCH] for i in range(0, n_t, BATCH)]
            corrupt_flag = np.zeros(len(bidx), dtype=bool)
            n_cor = max(1, int(round(0.1 * len(bidx))))
            corrupt_flag[rng.choice(np.arange(1, len(bidx)), n_cor,
                                    replace=False)] = True

            arms = {"bs_null": [], "sar_bs_e050": [], "sar_bs_e025": []}
            for bi, idx in enumerate(bidx):
                Xb = Xt[idx]
                if corrupt_flag[bi]:
                    Xb = corrupt_bands(bands_t[idx], rng)   # rng 顺序同 step4
                    continue                                # 污染批不进害统计
                yb = yt[idx]
                p_fr = s2.predict_log10(model, Xb, scaler)
                r_fr = rmse(yb, p_fr)
                preds = {
                    "bs_null": s17d.sar_trial_generic(model, Xb, scaler, e0_med,
                                                      do_step=False,
                                                      batch_pred=True),
                    "sar_bs_e050": s17d.sar_trial_generic(model, Xb, scaler, e0_med,
                                                          batch_pred=True),
                    "sar_bs_e025": s17d.sar_trial_generic(model, Xb, scaler, e0_q25,
                                                          batch_pred=True),
                }
                for k, p in preds.items():
                    arms[k].append(bool(rmse(yb, p) - r_fr > HARM_DELTA))
            rows.append({"scenario": sc, "seed": seed, "e0_median": e0_med,
                         "e0_q25": e0_q25, "n_clean": len(arms["bs_null"]),
                         **{f"harm_{k}": float(np.mean(v)) for k, v in arms.items()}})
            r = rows[-1]
            print(f"[{sc} seed{seed}] {time.time()-ts:.0f}s "
                  f"e0(med/q25)={e0_med:.3f}/{e0_q25:.3f} "
                  f"harm null={r['harm_bs_null']:.1%} "
                  f"e050={r['harm_sar_bs_e050']:.1%} e025={r['harm_sar_bs_e025']:.1%}",
                  flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(s2.ROOT / "results" / "step17e_e0_check.csv", index=False)
    print("\n=== 忠实口径下 E0 分位检验 ===", flush=True)
    print(out.groupby("scenario")[["harm_bs_null", "harm_sar_bs_e050",
                                   "harm_sar_bs_e025"]].mean().round(4).to_string(),
          flush=True)
    print(f"\n逐段 |Δharm|：null vs e050 = "
          f"{(out.harm_bs_null-out.harm_sar_bs_e050).abs().max():.3e}；"
          f"e050 vs e025 = "
          f"{(out.harm_sar_bs_e050-out.harm_sar_bs_e025).abs().max():.3e}", flush=True)
    print(f"害段数：null={int((out.harm_bs_null>0).sum())} "
          f"e050={int((out.harm_sar_bs_e050>0).sum())} "
          f"e025={int((out.harm_sar_bs_e025>0).sum())} / {len(out)}", flush=True)
    print(f"\nruntime={(time.time()-t0)/60:.2f} min", flush=True)


if __name__ == "__main__":
    main()
