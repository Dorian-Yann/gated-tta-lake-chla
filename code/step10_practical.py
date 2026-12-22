# -*- coding: utf-8 -*-
"""
步骤 10（补实验 D，2026-12-20）：实践替代方案基线（R2-M3 / C-M2）
=================================================================
动机：审稿要求把门控系统与「有标签/有重训预算时的实践决策集」对照。
在同一协议划分（t0=2023-01-01 时间单向流 + 10 km 空间缓冲）下评估：
  frozen_mdn        : 本文载体的冻结模型（参照，同一次运行内重训）
  rf_global_source  : 全局源域 RF（步骤 1 的 RF 载体口径，400 树）
  oracle_target_past: 目标传感器/目标区域「过去标签」oracle——用目标域 ≤t0
                      的标签训练 RF，评测 >t0（维护分传感器/分区域模型的上界）
  owt_proxy         : OWT 分层检索近似——源域 log10 四波段 KMeans(4) 聚类，
                      每簇训练 RF，目标样本指派最近簇（真正的 OWT 框架
                      需要 Spyrakos et al. 2018 的完整分类体系，此处为近似，
                      如实标注 proxy）
  recalib_k{k}      : 用 k 个目标域部署期标签做冻结预测的线性再校正
                      （最小二乘 y≈a·ŷ+b），k∈{10,50,200}，在其余样本上评测
  rf_target_k{k}    : 直接用 k 个部署期标签训练 RF，k∈{50,200}，其余样本评测
口径：oracle/owt/global 在全部 >t0 目标样本上评测；k 标签法在留出其余样本上
评测（n_eval 列披露支撑数）；RMSE 为 log10(μg/L)。与门控的比较为指示性
（门控零标签，且在其自身的 covered-clean 支撑上计 0.4736，见 step4）。
输出：results/step10_practical_alternatives.csv
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step2_nn_tta as s2  # noqa: E402
from step3_gate import rmse  # noqa: E402
from step4_protocol import buffered_val_split  # noqa: E402

DEVICE = s2.DEVICE
SMOKE = os.environ.get("SMOKE", "") == "1"
SEEDS = [0, 1, 2, 3, 4]
T0 = pd.Timestamp("2023-01-01")
K_LABELS = [10, 50, 200]


def main():
    sys.stdout.reconfigure(line_buffering=True)
    t0 = time.time()
    print(f"device={DEVICE} SMOKE={SMOKE}", flush=True)

    l1 = pd.read_csv(s2.DATA / "matchups_all.csv", parse_dates=["date"])
    s2df = pd.read_csv(s2.DATA / "s2_matchups.csv", parse_dates=["date"])
    paired = l1.merge(s2df, on=["site_id", "date"], how="inner", suffixes=("_l1", "_s2"))
    y_pair = np.log10(paired["chla_l1"].clip(lower=0.1).to_numpy())
    X_l1 = s2.feats(paired["refl_blue"], paired["refl_green"], paired["refl_red"], paired["refl_nir08"])
    X_s2 = s2.feats(paired["s2_B02"], paired["s2_B03"], paired["s2_B04"], paired["s2_B08"])
    site_pair = paired["site_id"].astype(str).to_numpy()
    date_pair = paired["date"]
    bpl = np.column_stack([paired["refl_blue"], paired["refl_green"],
                           paired["refl_red"], paired["refl_nir08"]]).astype(float)
    # S2 侧原始波段：S2->L8 的源域是 Sentinel-2，校准抖动增强必须用源域自己的波段，
    # 与 step4_protocol.py / step18_variants.py 一致（此前误用 bpl，导致本表的
    # frozen 载具与正文 Table 3 的 S2->L8 冻结载体不是同一个模型）。
    bps = np.column_stack([paired["s2_B02"], paired["s2_B03"],
                           paired["s2_B04"], paired["s2_B08"]]).astype(float)

    df = l1.dropna(subset=["chla", "refl_blue", "refl_green", "refl_red", "refl_nir08"]).copy()
    X_all = s2.feats(df["refl_blue"], df["refl_green"], df["refl_red"], df["refl_nir08"])
    y_all = np.log10(df["chla"].clip(lower=0.1).to_numpy())
    state = df["state"].astype(str).to_numpy()
    site_all = df["site_id"].astype(str).to_numpy()
    date_all = df["date"]
    ba = np.column_stack([df["refl_blue"], df["refl_green"],
                          df["refl_red"], df["refl_nir08"]]).astype(float)
    m_mnwi = np.isin(state, ["MN", "WI"])
    coord = l1.drop_duplicates("site_id").set_index("site_id")

    pre_p = (date_pair <= T0).to_numpy(); post_p = (date_pair > T0).to_numpy()
    pre_a = (date_all <= T0).to_numpy(); post_a = (date_all > T0).to_numpy()

    # (Xs,ys,Xt,yt,sites_s,bands_s, Xtgt_pre,ytgt_pre) —— 末两项为目标域过去标签 oracle 用
    scenarios = {
        "L8->S2": (X_l1[pre_p], y_pair[pre_p], X_s2[post_p], y_pair[post_p],
                   site_pair[pre_p], bpl[pre_p], X_s2[pre_p], y_pair[pre_p]),
        "S2->L8": (X_s2[pre_p], y_pair[pre_p], X_l1[post_p], y_pair[post_p],
                   site_pair[pre_p], bps[pre_p], X_l1[pre_p], y_pair[pre_p]),
        "MN+WI->FL": (X_all[m_mnwi & pre_a], y_all[m_mnwi & pre_a],
                      X_all[(state == "FL") & post_a], y_all[(state == "FL") & post_a],
                      site_all[m_mnwi & pre_a], ba[m_mnwi & pre_a],
                      X_all[(state == "FL") & pre_a], y_all[(state == "FL") & pre_a]),
        "FL->MN+WI": (X_all[(state == "FL") & pre_a], y_all[(state == "FL") & pre_a],
                      X_all[m_mnwi & post_a], y_all[m_mnwi & post_a],
                      site_all[(state == "FL") & pre_a], ba[(state == "FL") & pre_a],
                      X_all[m_mnwi & pre_a], y_all[m_mnwi & pre_a]),
    }
    seeds = [0] if SMOKE else SEEDS
    rows = []

    def rec(n_scen, seed, method, rm, n_ev, note=""):
        rows.append({"scenario": n_scen, "seed": seed, "method": method,
                     "rmse": rm, "n_eval": int(n_ev), "note": note})

    for sc, (Xs, ys, Xt, yt, sites_s, bands_s, Xt_pre, yt_pre) in scenarios.items():
        slat, slon = coord["lat"], coord["lon"]
        for seed in seeds:
            ts = time.time()
            val_sites, drop_sites = buffered_val_split(sites_s, slat, slon, seed)
            keep = ~np.isin(sites_s, list(drop_sites))
            Xs_k, ys_k, sites_k, bands_k = Xs[keep], ys[keep], sites_s[keep], bands_s[keep]

            # 1) 冻结 MDN（参照）——与 step4 同序训练
            model, scaler, _ = s2.train_source(Xs_k, ys_k, sites_k, seed, bands_k,
                                               forced_val_sites=val_sites)
            p_fr = s2.predict_log10(model, Xt, scaler)
            rec(sc, seed, "frozen_mdn", rmse(yt, p_fr), len(yt))

            # 2) 全局源域 RF
            rfg = s2.rf(seed).fit(Xs_k, ys_k)
            rec(sc, seed, "rf_global_source", rmse(yt, rfg.predict(Xt)), len(yt))

            # 3) 目标域过去标签 oracle
            rfo = s2.rf(seed).fit(Xt_pre, yt_pre)
            rec(sc, seed, "oracle_target_past", rmse(yt, rfo.predict(Xt)), len(yt),
                note="trained on target-domain labels <= t0")

            # 4) OWT-proxy 分层（源域 log10 四波段 KMeans(4)，每簇 RF）
            km = KMeans(n_clusters=4, n_init=10, random_state=seed)
            lab_s = km.fit_predict(np.log10(np.maximum(bands_k, 1e-4)))
            # 目标样本的原始波段：跨传感器场景用与源同传感器的一侧不可得——
            # 部署目标是异传感器时无同源波段，故 OWT-proxy 只对同传感器场景定义
            if sc in ("MN+WI->FL", "FL->MN+WI"):
                # 同传感器（L8→L8）：用目标批原始波段指派簇
                mask_t = (state == "FL") & post_a if sc == "MN+WI->FL" else m_mnwi & post_a
                bands_t = ba[mask_t]
                lab_t = km.predict(np.log10(np.maximum(bands_t, 1e-4)))
                p_owt = np.full(len(yt), np.nan)
                ok = True
                for c in range(4):
                    m_tr = lab_s == c
                    if m_tr.sum() < 30:
                        ok = False
                        break
                    rfc = s2.rf(seed).fit(Xs_k[m_tr], ys_k[m_tr])
                    m_te = lab_t == c
                    if m_te.any():
                        p_owt[m_te] = rfc.predict(Xt[m_te])
                if ok and not np.isnan(p_owt).any():
                    rec(sc, seed, "owt_proxy", rmse(yt, p_owt), len(yt),
                        note="KMeans(4) on source log10 bands; proxy, not full OWT")

            # 5) k 个部署期标签：再校正 / 直接训练 RF
            rngk = np.random.default_rng(seed + 7)
            n_t = len(yt)
            for k in K_LABELS:
                if n_t <= k + 50:
                    continue
                idx = rngk.permutation(n_t)
                tr_i, te_i = idx[:k], idx[k:]
                # 线性再校正冻结预测
                A = np.column_stack([p_fr[tr_i], np.ones(k)])
                a, b = np.linalg.lstsq(A, yt[tr_i], rcond=None)[0]
                rec(sc, seed, f"recalib_k{k}", rmse(yt[te_i], a * p_fr[te_i] + b), len(te_i))
                # 直接用 k 标签训练 RF
                if k >= 50:
                    rfk = s2.rf(seed).fit(Xt[tr_i], yt[tr_i])
                    rec(sc, seed, f"rf_target_k{k}", rmse(yt[te_i], rfk.predict(Xt[te_i])),
                        len(te_i))
            print(f"[{sc} seed{seed}] {time.time()-ts:.0f}s", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(s2.ROOT / "results" / "step10_practical_alternatives.csv", index=False)
    summ = out.groupby(["scenario", "method"])["rmse"].agg(["mean", "std", "count"])
    print("\n=== 实践替代方案（RMSE log10，种子均值±std）===")
    print(summ.round(4).to_string())
    # 与门控（step4）参照并列
    ref = pd.read_csv(s2.ROOT / "results" / "step4_gate_runs.csv")
    g = ref.groupby("scenario")[["rmse_frozen", "rmse_gated"]].mean().round(4)
    print("\n=== 参照：step4 门控（covered-clean 批加权口径）===")
    print(g.to_string())
    print(f"\nruntime={(time.time()-t0)/60:.2f} min")


if __name__ == "__main__":
    main()
