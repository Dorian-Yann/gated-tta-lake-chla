# -*- coding: utf-8 -*-
"""
步骤 18v（第三轮审稿补充实验，2026-12-21）：协议变体重跑
========================================================
在 step4 泄漏受控协议上打开若干开关，逐变体独立落盘（绝不覆盖 step4 结果）。
每个变体都带「与 step4 逐值对账」的基线校验（variant=baseline）。

数据侧变体（各自重训源模型）：
  baseline        复现 step4（对账用）
  date_sorted     目标样本按采样日期排序后再切批（现协议批为文件序，非时间序）
  site_blocked    源池剔除与任一目标站点同站点或 <10 km 的湖（源-目标空间分离）
  sensor_lc0809   Landsat 侧仅保留 LC08/LC09（剔除 LE07/ETM+）
  nvalid13/20     Landsat 侧要求有效像元数 n_valid ≥ 13 / 20
  tier2_drop      剔除任一波段反射率 > 0.2 的亮目标逃逸窗口
  b8a             Sentinel-2 近红外改用 B8A（原为 B08）

执行器/审计侧变体（基线数据，源模型只训一次）：
  causal          在线因果审计：第 b 批的信任判决只用 ≤ b 的批
  calib_bs64      阈值标定批大小改为部署批大小 64（原为 min(64,max(8,n//4))）
  mom<m>          BN 统计量混合系数扫描 m∈{0.1,0.3,0.5,0.7,1.0}
                  （running=(1-m)·源 + m·批，预测走 eval 口径；m=1.0 等价 AdaBN）
  tent_bs         Tent 试适应后用批统计量预测（train 口径，忠实变体）
  tent_eval       Tent 试适应后用 running stats 预测（step8 现行口径，对照）
  dump            基线 + 逐样本落盘（供机构中位调和害率、逐样本相干性分解）

用法：python code/step18_variants.py --variant baseline [--scen L8->S2] [--seeds 0,1]
"""
import argparse
import copy
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step2_nn_tta as s2  # noqa: E402
from step3_gate import (adabn_batch, batch_fd, conformal_calibrate,  # noqa: E402
                        corrupt_bands, corrupt_bands_raw, gain_correct, rmse, viol_score,
                        BATCH, TAU_C, KAPPA, HARM_DELTA)
from step4_protocol import buffered_val_split, haversine_km  # noqa: E402

DEVICE = s2.DEVICE
T0 = pd.Timestamp("2023-01-01")
SEEDS = [0, 1, 2, 3, 4]
BUFFER_KM = 10.0


# ------------------------- 执行器 -------------------------
def bn_mix_predict(model, X_raw, scaler, m):
    """BN 统计量混合：running=(1-m)·源 + m·批（一次 train 前向），预测走 eval。"""
    mm = copy.deepcopy(model)
    for mod in mm.modules():
        if isinstance(mod, torch.nn.BatchNorm1d):
            mod.momentum = float(m)
    mm.train()
    Xn = torch.tensor(s2.apply_scaler(X_raw, scaler), dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        mm.enc(Xn)
    mm.eval()
    return s2.predict_log10(mm, X_raw, scaler)


@torch.no_grad()
def predict_log10_train(model, X_raw, scaler):
    """train 模式预测（BN 用当前批统计量）。"""
    _, _, y_mu, y_sd, _, _ = scaler
    Xn = torch.tensor(s2.apply_scaler(X_raw, scaler), dtype=torch.float32, device=DEVICE)
    model.train()
    _, (pi, mu, _), _ = model(Xn)
    return mdn_mean_np(pi, mu) * y_sd + y_mu


def mdn_mean_np(pi, mu):
    return s2.mdn_mean(pi, mu).cpu().numpy()


def tent_trial(model, X_raw, scaler, steps=1, batch_stats_pred=False):
    """批级 episodic Tent（仅 BN 仿射参数，混合熵最小化）。
    batch_stats_pred=True → 预测用批统计量（忠实口径）；False → running stats（step8 口径）。"""
    m = copy.deepcopy(model)
    m.train()
    params = [p for mod in m.modules() if isinstance(mod, torch.nn.BatchNorm1d)
              for p in (mod.weight, mod.bias)]
    for p in m.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=s2.TENT_LR)
    Xn = torch.tensor(s2.apply_scaler(X_raw, scaler), dtype=torch.float32, device=DEVICE)
    for _ in range(steps):
        _, (pi, mu, ls), _ = m(Xn)
        loss = s2.mdn_entropy(pi, ls)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    if batch_stats_pred:
        return predict_log10_train(m, X_raw, scaler)
    m.eval()
    return s2.predict_log10(m, X_raw, scaler)


def make_executor(name):
    if name == "adabn":
        return lambda model, X, sc: adabn_batch(model, X, sc)
    if name.startswith("mom"):
        m = float(name[3:])
        return lambda model, X, sc: bn_mix_predict(model, X, sc, m)
    if name == "tent_bs":
        return lambda model, X, sc: tent_trial(model, X, sc, 1, True)
    if name == "tent_eval":
        return lambda model, X, sc: tent_trial(model, X, sc, 1, False)
    raise ValueError(name)


# ------------------------- 数据装载 -------------------------
def load_data(variant):
    l1 = pd.read_csv(s2.DATA / "matchups_all.csv", parse_dates=["date"])
    s2df = pd.read_csv(s2.DATA / "s2_matchups.csv", parse_dates=["date"])
    paired = l1.merge(s2df, on=["site_id", "date"], how="inner", suffixes=("_l1", "_s2"))
    paired["sat"] = paired["scene_id"].str[:4]

    if variant == "sensor_lc0809":
        paired = paired[paired["sat"].isin(["LC08", "LC09"])].reset_index(drop=True)
        l1 = l1[l1["scene_id"].str[:4].isin(["LC08", "LC09"])].reset_index(drop=True)
    if variant in ("nvalid13", "nvalid20"):
        thr = 13 if variant == "nvalid13" else 20
        paired = paired[paired["n_valid"] >= thr].reset_index(drop=True)
        l1 = l1[l1["n_valid"] >= thr].reset_index(drop=True)
    if variant == "tier2_drop":
        br = l1[["refl_blue", "refl_green", "refl_red", "refl_nir08"]].max(axis=1) > 0.2
        l1 = l1[~br].reset_index(drop=True)
        paired = paired[paired[["refl_blue", "refl_green", "refl_red",
                               "refl_nir08"]].max(axis=1) <= 0.2].reset_index(drop=True)

    nir_col = "s2_B8A" if variant == "b8a" else "s2_B08"
    y_pair = np.log10(paired["chla_l1"].clip(lower=0.1).to_numpy())
    X_l1 = s2.feats(paired["refl_blue"], paired["refl_green"],
                    paired["refl_red"], paired["refl_nir08"])
    X_s2 = s2.feats(paired["s2_B02"], paired["s2_B03"], paired["s2_B04"], paired[nir_col])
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

    bpl = bands(paired, "refl")
    bps = np.column_stack([paired["s2_B02"], paired["s2_B03"],
                           paired["s2_B04"], paired[nir_col]]).astype(float)
    ba = bands(df, "refl")
    m_mnwi = np.isin(state, ["MN", "WI"])
    coord = l1.drop_duplicates("site_id").set_index("site_id")

    pre_p = (date_pair <= T0).to_numpy(); post_p = (date_pair > T0).to_numpy()
    pre_a = (date_all <= T0).to_numpy(); post_a = (date_all > T0).to_numpy()

    scenarios = {
        "L8->S2": (X_l1[pre_p], y_pair[pre_p], X_s2[post_p], y_pair[post_p],
                   site_pair[pre_p], bpl[pre_p], bps[post_p],
                   site_pair[post_p], date_pair[post_p].to_numpy()),
        "S2->L8": (X_s2[pre_p], y_pair[pre_p], X_l1[post_p], y_pair[post_p],
                   site_pair[pre_p], bps[pre_p], bpl[post_p],
                   site_pair[post_p], date_pair[post_p].to_numpy()),
        "MN+WI->FL": (X_all[m_mnwi & pre_a], y_all[m_mnwi & pre_a],
                      X_all[(state == "FL") & post_a], y_all[(state == "FL") & post_a],
                      site_all[m_mnwi & pre_a], ba[m_mnwi & pre_a],
                      ba[(state == "FL") & post_a],
                      site_all[(state == "FL") & post_a],
                      date_all[(state == "FL") & post_a].to_numpy()),
        "FL->MN+WI": (X_all[(state == "FL") & pre_a], y_all[(state == "FL") & pre_a],
                      X_all[m_mnwi & post_a], y_all[m_mnwi & post_a],
                      site_all[(state == "FL") & pre_a], ba[(state == "FL") & pre_a],
                      ba[m_mnwi & post_a],
                      site_all[m_mnwi & post_a],
                      date_all[m_mnwi & post_a].to_numpy()),
    }
    return scenarios, coord


def site_block_mask(sites_s, sites_t, coord):
    """源池中需剔除的样本：站点出现在目标池，或与任一目标站点距离 < 10 km。"""
    tset = set(np.unique(sites_t).tolist())
    tlist = sorted(tset)
    tlat = coord["lat"].reindex(tlist).to_numpy()
    tlon = coord["lon"].reindex(tlist).to_numpy()
    drop_sites = set()
    for s_ in np.unique(sites_s):
        if s_ in tset:
            drop_sites.add(s_)
            continue
        try:
            la, lo = coord.loc[s_, "lat"], coord.loc[s_, "lon"]
        except KeyError:
            continue
        if np.isnan(la) or np.isnan(lo):
            continue
        if np.min(haversine_km(la, lo, tlat, tlon)) < BUFFER_KM:
            drop_sites.add(s_)
    return np.isin(sites_s, list(drop_sites)), len(drop_sites)


def calibrate_bs64(model, scaler, Xv, Bv, z_src_sub, rng, n_boot=200):
    """与 conformal_calibrate 相同，但批大小固定为部署批 64。"""
    n = len(Xv)
    fd_c, fd_x = [], []
    for _ in range(n_boot):
        idx = rng.choice(n, BATCH, replace=n < BATCH)
        Xb, Bb = Xv[idx], Bv[idx]
        fd_c.append(batch_fd(model, scaler, Xb, z_src_sub))
        fd_x.append(batch_fd(model, scaler, corrupt_bands(Bb, rng), z_src_sub))
    fd_c, fd_x = np.array(fd_c), np.array(fd_x)
    return {"t_drift": float(np.quantile(fd_c, 0.90)),
            "t_reject": float(np.quantile(fd_x, 0.25)),
            "fd_calib_q90": float(np.quantile(fd_c, 0.90)),
            "fd_corrupt_med": float(np.median(fd_x)),
            "n_val_samples": int(n), "calib_bs": BATCH}


# ------------------------- 主流程 -------------------------
def run_variant(variant, configs, scen_filter=None, seeds=None, dump=False, out_tag=None,
                augment_mode="sample_independent"):
    seeds = seeds or SEEDS
    scenarios, coord = load_data(variant if variant not in
                                 ("causal", "calib_bs64", "dump") else "baseline")
    if scen_filter:
        scenarios = {k: v for k, v in scenarios.items() if k in scen_filter}
    executor_default = "adabn"
    if variant.startswith("mom"):
        executor_default = variant
    if variant in ("tent_bs", "tent_eval"):
        executor_default = variant

    batch_rows, run_rows, sample_rows = [], [], []
    for sc, (Xs, ys, Xt, yt, sites_s, bands_s, bands_t, sites_t, dates_t) in scenarios.items():
        slat, slon = coord["lat"], coord["lon"]
        for seed in seeds:
            ts = time.time()
            Xs_use, ys_use, sites_use, bands_use = Xs, ys, sites_s, bands_s
            n_siteblock = 0
            if variant == "site_blocked":
                drop_mask, n_siteblock = site_block_mask(sites_s, sites_t, coord)
                keep0 = ~drop_mask
                Xs_use, ys_use = Xs[keep0], ys[keep0]
                sites_use, bands_use = sites_s[keep0], bands_s[keep0]
            elif variant.startswith("src_subsample"):
                # 源样本量匹配对照：随机丢弃与 site_blocked 相同比例的源样本（按站点抽样），
                # 用于区分「去除源-目标站点重叠」与「源训练集变小」两种解释
                frac = float(variant.split(":")[1]) if ":" in variant else 0.592
                rng_sub = np.random.default_rng(1000 + seed)
                uniq_s = np.unique(sites_s)
                drop_s = set(rng_sub.choice(uniq_s, int(round(frac * len(uniq_s))),
                                            replace=False).tolist())
                keep0 = ~np.isin(sites_s, list(drop_s))
                n_siteblock = int((~keep0).sum())
                Xs_use, ys_use = Xs[keep0], ys[keep0]
                sites_use, bands_use = sites_s[keep0], bands_s[keep0]
            elif variant == "src_sizematched":
                # 站点数匹配对照：丢弃与 site_blocked 完全相同数量的源站点，但随机选取。
                # 这样源训练集规模与 site_blocked 一致，而被丢弃的站点与目标池无关，
                # 用来把「去重叠」与「源变小」两种解释分开。
                sb_mask, n_sb_sites = site_block_mask(sites_s, sites_t, coord)
                sb_sites = set(np.unique(sites_s[sb_mask]).tolist())
                rng_sub = np.random.default_rng(1000 + seed)
                uniq_s = np.unique(sites_s)
                n_drop = min(n_sb_sites, len(uniq_s) - 1)
                drop_s = set(rng_sub.choice(uniq_s, n_drop, replace=False).tolist())
                # 记录随机对照里「本应被 site_blocked 剔除」的站点还剩多少，用于说明对照强度
                n_overlap_left = len(sb_sites - drop_s)
                keep0 = ~np.isin(sites_s, list(drop_s))
                n_siteblock = int((~keep0).sum())
                Xs_use, ys_use = Xs[keep0], ys[keep0]
                sites_use, bands_use = sites_s[keep0], bands_s[keep0]
                print(f"  [src_sizematched] seed{seed}: dropped {n_drop} random source sites "
                      f"(site_blocked drops {n_sb_sites}); overlap sites still in source "
                      f"pool = {n_overlap_left}", flush=True)
            val_sites, drop_sites = buffered_val_split(sites_use, slat, slon, seed)
            keep = ~np.isin(sites_use, list(drop_sites))
            Xs_k, ys_k, sites_k, bands_k = (Xs_use[keep], ys_use[keep],
                                            sites_use[keep], bands_use[keep])
            # 增益解释的源参照必须与最终空间过滤及缓冲后的校准样本一致。
            # 不得在 site_blocked / src_sizematched / 10-km 过滤前预计算。
            med_s = np.median(bands_k, axis=0)
            model, scaler, n_ep = s2.train_source(Xs_k, ys_k, sites_k, seed, bands_k,
                                                  forced_val_sites=val_sites,
                                                  augment_mode=augment_mode)
            is_val = np.isin(sites_k, list(val_sites))
            z_src = s2.latent(model, Xs_k, scaler)
            if len(z_src) > 2000:
                z_src = z_src[np.random.default_rng(seed).choice(len(z_src), 2000, replace=False)]
            rng = np.random.default_rng(seed + 42)
            if variant == "calib_bs64":
                cal = calibrate_bs64(model, scaler, Xs_k[is_val], bands_k[is_val], z_src, rng)
            else:
                cal = conformal_calibrate(model, scaler, Xs_k[is_val], bands_k[is_val], z_src, rng)
                cal["n_val_samples"] = int(is_val.sum())
                cal["calib_bs"] = int(min(BATCH, max(8, int(is_val.sum()) // 4)))

            n_t = len(Xt)
            order = np.arange(n_t)
            if variant == "date_sorted":
                order = np.argsort(dates_t, kind="stable")
            bidx = [order[i:i + BATCH] for i in range(0, n_t, BATCH)]
            corrupt_flag = np.zeros(len(bidx), dtype=bool)
            n_cor = max(1, int(round(0.1 * len(bidx))))
            corrupt_flag[rng.choice(np.arange(1, len(bidx)), n_cor, replace=False)] = True
            if variant == "noinject":
                # 无注入对照：保留同样的 RNG 消耗顺序，但不施加任何合成污染。
                # 用于在 step10 的「全部 post-t0 目标样本」口径下给出可比的门控臂。
                corrupt_flag[:] = False

            # 预生成污染批特征及其对应的原始波段（与 step4 相同的 RNG 消耗顺序）
            Xb_list, Bcorr_list = [], []
            for bi, idx in enumerate(bidx):
                Xb = Xt[idx]
                Bcorr = bands_t[idx]
                if corrupt_flag[bi]:
                    Bcorr, _ = corrupt_bands_raw(Bcorr, rng)
                    Xb = s2.feats(Bcorr[:, 0], Bcorr[:, 1], Bcorr[:, 2], Bcorr[:, 3])
                Xb_list.append(Xb)
                Bcorr_list.append(Bcorr)

            for cfg in configs:
                ex_name = cfg.get("executor", executor_default)
                ex = make_executor(ex_name)
                causal = cfg.get("causal", False)
                cache = {}
                for bi, idx in enumerate(bidx):
                    Xb = Xb_list[bi]
                    p_fr = s2.predict_log10(model, Xb, scaler)
                    p_ad = ex(model, Xb, scaler)
                    fd0 = batch_fd(model, scaler, Xb, z_src)
                    gr_b = (fd0 - batch_fd(model, scaler,
                                           gain_correct(Bcorr_list[bi], med_s), z_src)) / max(fd0, 1e-6)
                    cache[bi] = (p_fr, p_ad, fd0, gr_b)
                    if dump and cfg.get("name", ex_name) == "adabn":
                        # 污染批另存「未污染输入」下的预测：用于与 step10 实践替代方案
                        # 在同一 >t0 样本集上对账（污染批的运维回退 = 冻结）
                        p_fr_clean = p_ad_clean = None
                        if corrupt_flag[bi]:
                            p_fr_clean = s2.predict_log10(model, Xt[idx], scaler)
                            p_ad_clean = ex(model, Xt[idx], scaler)
                        for k, i_row in enumerate(idx):
                            sample_rows.append({
                                "scenario": sc, "seed": seed, "batch": bi,
                                "corrupt": bool(corrupt_flag[bi]),
                                "site_id": str(sites_t[i_row]),
                                "agency": str(sites_t[i_row]).split("-")[0],
                                "y": float(yt[i_row]),
                                "p_frozen": float(p_fr[k]), "p_adapt": float(p_ad[k]),
                                "p_frozen_clean": (float(p_fr_clean[k])
                                                   if p_fr_clean is not None else np.nan),
                                "p_adapt_clean": (float(p_ad_clean[k])
                                                  if p_ad_clean is not None else np.nan)})

                if not causal:
                    deltas, grs = [], []
                    for bi in range(len(bidx)):
                        p_fr, p_ad, fd0, gr_b = cache[bi]
                        if cal["t_drift"] < fd0 <= cal["t_reject"]:
                            deltas.append(float(np.mean(p_ad - p_fr)))
                            grs.append(gr_b)
                    if len(deltas) >= 5:
                        d_ = np.array(deltas)
                        coherence = float(abs(d_.mean()) / (np.mean(np.abs(d_)) + 1e-12))
                    else:
                        coherence = 1.0
                    seg_gr = float(np.median(grs)) if grs else 0.0
                    trusted_seg = (coherence < TAU_C) and (seg_gr >= KAPPA)

                for bi, idx in enumerate(bidx):
                    Xb, yb = Xt[idx], yt[idx]
                    p_fr, p_ad, fd0, gr_b = cache[bi]
                    viol_ad = viol_score(p_ad)
                    if causal:
                        # 只用 ≤ b 的批重算段级信号
                        dl, gg = [], []
                        for bj in range(bi + 1):
                            pf2, pa2, fd2, gr2 = cache[bj]
                            if cal["t_drift"] < fd2 <= cal["t_reject"]:
                                dl.append(float(np.mean(pa2 - pf2)))
                                gg.append(gr2)
                        if len(dl) >= 5:
                            d_ = np.array(dl)
                            coh_b = float(abs(d_.mean()) / (np.mean(np.abs(d_)) + 1e-12))
                        else:
                            coh_b = 1.0
                        gr_b_seg = float(np.median(gg)) if gg else 0.0
                        trusted = (coh_b < TAU_C) and (gr_b_seg >= KAPPA)
                        n_win_b = len(dl)
                    else:
                        trusted = trusted_seg
                        coh_b, gr_b_seg, n_win_b = coherence, seg_gr, np.nan

                    if fd0 > cal["t_reject"]:
                        dec, p_g = "reject", None
                    elif fd0 <= cal["t_drift"]:
                        dec, p_g = "accept", p_fr
                    elif trusted:
                        dec, p_g = ("adapt", p_ad) if viol_ad == 0 else ("adapt_rollback", p_fr)
                    else:
                        dec, p_g = "accept_untrusted", p_fr
                    row = {"variant": variant, "config": cfg.get("name", ex_name),
                           "scenario": sc, "seed": seed, "batch": bi, "n": len(idx),
                           "corrupt": bool(corrupt_flag[bi]), "fd": fd0,
                           "gain_ratio": gr_b, "decision": dec,
                           "coh_at_decision": coh_b, "seg_gr_at_decision": gr_b_seg,
                           "n_window_at_decision": n_win_b,
                           "rmse_frozen": rmse(yb, p_fr), "rmse_uncond": rmse(yb, p_ad)}
                    row["harm_uncond"] = bool(row["rmse_uncond"] - row["rmse_frozen"] > HARM_DELTA)
                    if p_g is not None:
                        row["rmse_gated"] = rmse(yb, p_g)
                        row["harm_gated"] = bool(row["rmse_gated"] - row["rmse_frozen"] > HARM_DELTA)
                    else:
                        row["rmse_gated"] = np.nan
                        row["harm_gated"] = False
                    batch_rows.append(row)

                bdf = pd.DataFrame([x for x in batch_rows
                                    if x["scenario"] == sc and x["seed"] == seed
                                    and x["config"] == cfg.get("name", ex_name)])
                clean = bdf[~bdf["corrupt"]]

                def covered_rmse(d, col):
                    d2 = d.dropna(subset=[col])
                    w = np.repeat(d2[col].to_numpy() ** 2, d2["n"].to_numpy())
                    return float(np.sqrt(w.mean())) if len(w) else np.nan

                run_rows.append({
                    "variant": variant, "config": cfg.get("name", ex_name),
                    "scenario": sc, "seed": seed, "n_src": len(Xs_k), "n_tgt": n_t,
                    "n_buffer_drop": int((~keep).sum()), "n_siteblock_drop": n_siteblock,
                    "epochs": n_ep, "t_drift": cal["t_drift"], "t_reject": cal["t_reject"],
                    "calib_bs": cal.get("calib_bs"), "n_val_samples": cal.get("n_val_samples"),
                    "coherence": (coherence if not causal else np.nan),
                    "seg_gain_ratio": (seg_gr if not causal else np.nan),
                    "trusted": (bool(trusted_seg) if not causal else
                                bool(bdf[bdf["decision"] == "adapt"].shape[0] > 0)),
                    "rmse_frozen": covered_rmse(clean, "rmse_frozen"),
                    "rmse_uncond": covered_rmse(clean, "rmse_uncond"),
                    "rmse_gated": covered_rmse(clean, "rmse_gated"),
                    "reject_rate_gated_clean": float((clean["decision"] == "reject").mean()),
                    "harm_rate_uncond": float(clean["harm_uncond"].mean()),
                    "harm_rate_gated": float(clean["harm_gated"].mean()),
                    "n_adapt": int((clean["decision"] == "adapt").sum()),
                    "n_reject": int((clean["decision"] == "reject").sum()),
                    "n_accept": int((clean["decision"] == "accept").sum()),
                    "n_accept_untrusted": int((clean["decision"] == "accept_untrusted").sum()),
                })
                r = run_rows[-1]
                print(f"[{variant}/{r['config']} {sc} seed{seed}] {time.time()-ts:.0f}s "
                      f"n_src={len(Xs_k)} n_tgt={n_t} coh={r['coherence']:.3f} "
                      f"gr={r['seg_gain_ratio']:.2f} trusted={r['trusted']} "
                      f"RMSE fr/un/gt={r['rmse_frozen']:.3f}/{r['rmse_uncond']:.3f}/"
                      f"{r['rmse_gated']:.3f} harm un/gt={r['harm_rate_uncond']:.1%}/"
                      f"{r['harm_rate_gated']:.1%} adp={r['n_adapt']} rej={r['n_reject']}",
                      flush=True)

    tag = out_tag or (variant if not scen_filter else f"{variant}_" + "_".join(scen_filter).replace("->", ""))
    tag = tag.replace(":", "_")
    bdf_all = pd.DataFrame(batch_rows)
    rdf = pd.DataFrame(run_rows)
    bdf_all.to_csv(s2.ROOT / "results" / f"step18_var_{tag}_batches.csv", index=False)
    rdf.to_csv(s2.ROOT / "results" / f"step18_var_{tag}_runs.csv", index=False)
    if dump and sample_rows:
        pd.DataFrame(sample_rows).to_csv(
            s2.ROOT / "results" / f"step18_var_{tag}_samples.csv", index=False)
    print(f"\nsaved step18_var_{tag}_runs.csv / _batches.csv"
          f"{' / _samples.csv' if dump else ''}", flush=True)
    return rdf, bdf_all


def verify_vs_step4(rdf):
    ref = pd.read_csv(s2.ROOT / "results" / "step4_gate_runs.csv")
    m = rdf.merge(ref, on=["scenario", "seed"], suffixes=("_v", "_ref"))
    out = {}
    for col in ["coherence", "seg_gain_ratio", "rmse_frozen", "rmse_uncond", "rmse_gated",
                "harm_rate_uncond", "harm_rate_gated"]:
        out[col] = float(np.nanmax(np.abs(m[f"{col}_v"] - m[f"{col}_ref"])))
    out["trusted_mismatch"] = int((m["trusted_v"] != m["trusted_ref"]).sum())
    print("\n=== 与 step4 对账 ===")
    for k, v in out.items():
        print(f"  {k:<22} {v}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--scen", default="")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--dump", action="store_true")
    ap.add_argument("--out-tag", default="")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    t0 = time.time()
    scen = [x for x in a.scen.split(",") if x]
    seeds = [int(x) for x in a.seeds.split(",") if x]

    if a.variant == "core":
        # 一次训练，多执行器/审计配置（基线 + 因果 + momentum 扫描 + Tent 两种预测口径）
        configs = [{"name": "adabn", "executor": "adabn"},
                   {"name": "causal", "executor": "adabn", "causal": True}]
        configs += [{"name": f"mom{m}", "executor": f"mom{m}"}
                    for m in ["0.1", "0.3", "0.5", "0.7", "1.0"]]
        configs += [{"name": "tent_bs", "executor": "tent_bs"},
                    {"name": "tent_eval", "executor": "tent_eval"}]
    elif a.variant == "baseline":
        configs = [{"name": "adabn", "executor": "adabn"}]
    elif a.variant == "causal":
        configs = [{"name": "causal", "executor": "adabn", "causal": True}]
    elif a.variant == "calib_bs64":
        configs = [{"name": "adabn", "executor": "adabn"}]
    elif a.variant.startswith("mom"):
        configs = [{"name": a.variant, "executor": a.variant}]
    elif a.variant in ("tent_bs", "tent_eval"):
        configs = [{"name": a.variant, "executor": a.variant}]
    elif a.variant == "dump":
        configs = [{"name": "adabn", "executor": "adabn"}]
    else:
        configs = [{"name": "adabn", "executor": "adabn"}]

    rdf, bdf = run_variant(a.variant, configs, scen or None, seeds or None, a.dump,
                           out_tag=a.out_tag or None)
    if a.variant in ("baseline", "dump", "core") and not scen and not seeds:
        base = rdf[rdf["config"] == "adabn"]
        verify_vs_step4(base)
    print(f"\nruntime={(time.time()-t0)/60:.2f} min", flush=True)


if __name__ == "__main__":
    main()
