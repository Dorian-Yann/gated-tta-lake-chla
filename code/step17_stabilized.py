# -*- coding: utf-8 -*-
"""
步骤 17（模拟审稿 R3-M2，2026-12-21）：稳定化更新器（SAR 风格）基线
==============================================================================
动机：审稿人指出「更新可能有害，因此需要门控」的论证缺少直接的替代方案
对照——让更新本身更稳。本实验在 step4 泄漏受控协议的同一划分、同一源模型、
同一校准下，把段级审计的 trial adaptation 换成 SAR 风格的稳定化更新器
（niu2023sar 的回归版），并与 Tent（不稳定基线）和 AdaBN（确定性对账）
在同一协议下并列评估。

SAR 风格更新器（source-free、无标签、episodic）：
  - 可靠样本筛选：逐样本 MDN 混合熵 <= E0，E0 = 源域验证集逐样本熵的中位数
    （EATA niu2022eata 固定 E0 的源域标定版；通过样本不足 8 个时退化为熵
    最低的 8 个，保证单步更新可计算）；
  - 锐度感知最小化（SAM, rho=0.05，SAR 默认值）作用于 BN 仿射参数；
  - 抗遗忘 L2 锚定（EATA 的 Fisher 正则的 L2-SP 简化版）：
    lam_anchor=0.1 * sum||theta - theta_source||^2；
  - 其余与 Tent 完全一致：仅 BN 仿射参数、Adam lr=1e-3、1 步/批、
    prediction-before-update、每批 episodic reset。

判决规则不变（tau_c=0.65, kappa=0.4），移动连贯度在同一「漂移且未拒」批
掩码上对每个执行器重算；增益解释比与执行器无关（沿用同一 gr）。

输出：results/step17_stabilized_runs.csv
SMOKE=1：1 场景 x 1 种子快速验证流程。
"""
import copy
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step2_nn_tta as s2  # noqa: E402
from step3_gate import (adabn_batch, batch_fd, conformal_calibrate,  # noqa: E402
                        corrupt_bands, gain_correct, rmse,
                        BATCH, TAU_C, KAPPA, HARM_DELTA)
from step4_protocol import buffered_val_split  # noqa: E402

DEVICE = s2.DEVICE
SMOKE = os.environ.get("SMOKE", "") == "1"
SEEDS = [0, 1, 2, 3, 4]
T0 = pd.Timestamp("2023-01-01")
RHO = 0.05          # SAM 扰动半径（SAR 默认）
LAM_ANCHOR = 0.1    # 抗遗忘 L2 锚定权重（文档化选择，与 LAMBDA_PHYS 同量级）
MIN_RELIABLE = 8    # 可靠样本下限（不足时取熵最低的 8 个）


def entropy_per_sample(pi_logits, log_sigma):
    """逐样本 MDN 混合熵（s2.mdn_entropy 去掉批均值的版本）。"""
    log_pi = F.log_softmax(pi_logits, dim=1)
    pi = log_pi.exp()
    h_pi = -(pi * log_pi).sum(1)
    h_comp = 0.5 * (1 + math.log(2 * math.pi)) + log_sigma
    return h_pi + (pi * h_comp).sum(1)


def source_e0(model, X_raw, scaler):
    """E0 = 冻结源模型在源域验证集上的逐样本熵中位数。"""
    model.eval()
    with torch.no_grad():
        Xn = torch.tensor(s2.apply_scaler(X_raw, scaler), dtype=torch.float32,
                          device=DEVICE)
        _, (pi, _, ls), _ = model(Xn)
        ent = entropy_per_sample(pi, ls)
    return float(ent.median())


def tent_trial(model, X_raw, scaler, steps=1):
    """与 step8 完全一致的 Tent trial（同协议对照）。"""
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
    m.eval()
    return s2.predict_log10(m, X_raw, scaler)


def sar_trial(model, X_raw, scaler, e0, rho=RHO, lam=LAM_ANCHOR, steps=1):
    """SAR 风格稳定化更新（episodic）：可靠筛选 + SAM + L2 锚定。"""
    m = copy.deepcopy(model)
    m.train()
    params = [p for mod in m.modules() if isinstance(mod, torch.nn.BatchNorm1d)
              for p in (mod.weight, mod.bias)]
    src = [p.detach().clone() for p in params]
    for p in m.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=s2.TENT_LR)
    Xn = torch.tensor(s2.apply_scaler(X_raw, scaler), dtype=torch.float32, device=DEVICE)

    def loss_fn(idx):
        _, (pi, _, ls), _ = m(Xn[idx])
        ent = entropy_per_sample(pi, ls).mean()
        anchor = sum(((p - p0) ** 2).sum() for p, p0 in zip(params, src))
        return ent + lam * anchor

    for _ in range(steps):
        with torch.no_grad():
            _, (pi, _, ls), _ = m(Xn)
            ent_all = entropy_per_sample(pi, ls)
        idx = torch.nonzero(ent_all <= e0).squeeze(1)
        if idx.numel() < MIN_RELIABLE:
            idx = ent_all.argsort()[:MIN_RELIABLE]
        # SAM 第一步：theta 处梯度，沿梯度方向扰动
        loss = loss_fn(idx)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        grads = [p.grad.detach().clone() for p in params]
        norm = torch.norm(torch.stack([g.norm() for g in grads])) + 1e-12
        with torch.no_grad():
            for p, g in zip(params, grads):
                p.add_(rho * g / norm)
        # SAM 第二步：扰动点梯度，复原后更新
        loss2 = loss_fn(idx)
        opt.zero_grad(); loss2.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        with torch.no_grad():
            for p, g in zip(params, grads):
                p.sub_(rho * g / norm)
        opt.step()
    m.eval()
    return s2.predict_log10(m, X_raw, scaler)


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
                      site_all[m_mnwi & pre_a], ba[m_mnwi & pre_a], ba[(state == "FL") & post_a]),
        "FL->MN+WI": (X_all[(state == "FL") & pre_a], y_all[(state == "FL") & pre_a],
                      X_all[m_mnwi & post_a], y_all[m_mnwi & post_a],
                      site_all[(state == "FL") & pre_a], ba[(state == "FL") & pre_a],
                      ba[m_mnwi & post_a]),
    }
    seeds = [0] if SMOKE else SEEDS

    rows = []
    for sc, (Xs, ys, Xt, yt, sites_s, bands_s, bands_t) in scenarios.items():
        slat, slon = coord["lat"], coord["lon"]
        med_s = np.median(bands_s, axis=0)
        for seed in seeds:
            ts = time.time()
            # 与 step4/step8 完全同序的划分/训练/校准（保证可比性）
            val_sites, drop_sites = buffered_val_split(sites_s, slat, slon, seed)
            keep = ~np.isin(sites_s, list(drop_sites))
            Xs_k, ys_k, sites_k, bands_k = Xs[keep], ys[keep], sites_s[keep], bands_s[keep]
            model, scaler, _ = s2.train_source(Xs_k, ys_k, sites_k, seed, bands_k,
                                               forced_val_sites=val_sites)
            is_val = np.isin(sites_k, list(val_sites))
            z_src = s2.latent(model, Xs_k, scaler)
            if len(z_src) > 2000:
                z_src = z_src[np.random.default_rng(seed).choice(len(z_src), 2000, replace=False)]
            rng = np.random.default_rng(seed + 42)
            cal = conformal_calibrate(model, scaler, Xs_k[is_val], bands_k[is_val], z_src, rng)
            e0 = source_e0(model, Xs_k[is_val], scaler)

            n_t = len(Xt)
            bidx = [np.arange(n_t)[i:i + BATCH] for i in range(0, n_t, BATCH)]
            corrupt_flag = np.zeros(len(bidx), dtype=bool)
            n_cor = max(1, int(round(0.1 * len(bidx))))
            corrupt_flag[rng.choice(np.arange(1, len(bidx)), n_cor, replace=False)] = True

            deltas = {op: [] for op in ("adabn", "tent", "sar")}
            grs, batch_rec = [], []
            n_rel = []
            for bi, idx in enumerate(bidx):
                Xb = Xt[idx]
                if corrupt_flag[bi]:
                    Xb = corrupt_bands(bands_t[idx], rng)
                yb = yt[idx]
                p_fr = s2.predict_log10(model, Xb, scaler)
                fd0 = batch_fd(model, scaler, Xb, z_src)
                gr_b = (fd0 - batch_fd(model, scaler,
                                       gain_correct(bands_t[idx], med_s), z_src)) / max(fd0, 1e-6)
                p_op = {"adabn": adabn_batch(model, Xb, scaler),
                        "tent": tent_trial(model, Xb, scaler),
                        "sar": sar_trial(model, Xb, scaler, e0)}
                if cal["t_drift"] < fd0 <= cal["t_reject"]:
                    for op, p_ad in p_op.items():
                        deltas[op].append(float(np.mean(p_ad - p_fr)))
                    grs.append(gr_b)
                batch_rec.append((bi, bool(corrupt_flag[bi]), yb, p_fr, p_op))

            seg_gr = float(np.median(grs)) if grs else 0.0
            for op in ("adabn", "tent", "sar"):
                d_ = np.array(deltas[op])
                coh = float(abs(d_.mean()) / (np.mean(np.abs(d_)) + 1e-12)) if len(d_) >= 5 else 1.0
                trusted = (coh < TAU_C) and (seg_gr >= KAPPA)
                diffs, fr_s, ad_s = [], [], []
                for bi, cor, yb, p_fr, p_op in batch_rec:
                    if cor:
                        continue
                    r_fr, r_ad = rmse(yb, p_fr), rmse(yb, p_op[op])
                    diffs.append(r_ad - r_fr); fr_s.append(r_fr); ad_s.append(r_ad)
                diffs = np.array(diffs)
                rows.append({
                    "scenario": sc, "seed": seed, "executor": op, "e0": e0,
                    "coherence": coh, "seg_gain_ratio": seg_gr, "trusted": trusted,
                    "n_drift_batches": len(d_),
                    "harm_rate_uncond": float((diffs > HARM_DELTA).mean()),
                    "rmse_frozen": float(np.sqrt(np.mean(np.array(fr_s) ** 2))),
                    "rmse_uncond": float(np.sqrt(np.mean(np.array(ad_s) ** 2))),
                    "mean_drmse": float(diffs.mean()),
                })
            line = " | ".join(
                f"{r['executor']}:coh={r['coherence']:.3f},tr={r['trusted']},harm={r['harm_rate_uncond']:.1%}"
                for r in rows[-3:])
            print(f"[{sc} seed{seed}] {time.time()-ts:.0f}s e0={e0:.3f} gr={seg_gr:.2f} {line}",
                  flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(s2.ROOT / "results" / "step17_stabilized_runs.csv", index=False)

    # 与 step4 AdaBN 参考对账（确定性验证）
    ref = pd.read_csv(s2.ROOT / "results" / "step4_gate_runs.csv")
    me = out[out["executor"] == "adabn"].merge(
        ref, on=["scenario", "seed"], suffixes=("_s17", "_s4"))
    d_coh = (me["coherence_s17"] - me["coherence_s4"]).abs().max()
    d_gr = (me["seg_gain_ratio_s17"] - me["seg_gain_ratio_s4"]).abs().max()
    d_tr = (me["trusted_s17"] != me["trusted_s4"]).sum()
    print(f"\n对账 step4：max|Δcoh|={d_coh:.4g} max|Δgr|={d_gr:.4g} trusted 不一致段数={d_tr}",
          flush=True)

    print("\n=== 各执行器段级汇总 ===", flush=True)
    print(out.groupby("executor").agg(
        trusted_segs=("trusted", "sum"),
        mean_coh=("coherence", "mean"),
        harm_any=("harm_rate_uncond", lambda s: int((s > 0).sum())),
        mean_harm=("harm_rate_uncond", "mean")).to_string(), flush=True)
    for op in ("adabn", "tent", "sar"):
        d = out[(out["executor"] == op) & out["trusted"]]
        print(f"{op}: trusted {len(d)} 段，trusted 段害批率 max="
              f"{d['harm_rate_uncond'].max() if len(d) else float('nan'):.3f}", flush=True)
    print(f"\nruntime={(time.time()-t0)/60:.2f} min", flush=True)


if __name__ == "__main__":
    main()
