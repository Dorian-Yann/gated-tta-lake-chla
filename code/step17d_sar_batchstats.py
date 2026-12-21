# -*- coding: utf-8 -*-
"""
步骤 17d（审稿 R3-M2 后续，2026-12-21）：SAR 忠实变体——预测也用批统计量
==============================================================================
动机：step17 / step17b 的 SAR 风格更新器在更新阶段用 train() 模式前向（BN 用
当前批统计量，并按 momentum 改写 running stats），但部署预测走 predict_log10
的 model.eval()，即用「被目标批污染过的 running stats」。step17b 扫描发现
lam_anchor 与 rho 完全不改变害模式，只有 E0 分位起作用——这与「害来自前向的批
统计路径、而非熵梯度那一步」一致，但也意味着该变体的害可能主要是预测口径
产物，而非稳定化更新本身的性质。

原版 SAR（niu2023sar）与 Tent/EATA 同族：测试期 BN 处于 train 模式，预测与
熵计算走同一前向，即预测也用当前批统计量，running stats 不参与预测。本脚本
按该口径实现忠实变体 sar_bs，并在同一协议下并列：
  adabn     : 批统计预测、无梯度步（step4/step17 对账基准）
  sar       : 现行变体（更新后 eval 预测）——直接调用 step17.sar_trial 复现
  sar_bs    : 忠实变体（更新后批统计预测）
  sar_null  : 现行变体但跳过参数步（隔离 running-stats 污染的贡献）
  bs_null   : 批统计预测、跳过参数步（近似 adabn；BatchNorm train 前向用有偏
              方差、running_var 累积用无偏方差，故与 adabn 不逐值相同，差异
              作为实现自检打印）

四者构成 2×2 分解：预测口径（running stats / 批统计）× 参数步（有 / 无），
用以分离「害来自批统计路径」与「害来自熵梯度步」两个来源。

全部执行器在同一划分、同一源模型、同一校准、同一污染批序列下运行，并按 step4
的三态判决（reject / accept / adapt / accept_untrusted + 物理护栏回滚）计算
门控后的害批率，直接回答「忠实稳定化更新器是否仍需门控」。

附带：sar_bs 的 lam × rho 小扫描（e0 取中位数），检验在忠实口径下调参是否
开始起作用。

输出：
  results/step17d_sar_batchstats_runs.csv   段级（含门控前后）
  results/step17d_sar_bs_scan.csv           sar_bs 的 lam×rho 扫描
环境钩子：SMOKE=1（1 场景 × 1 种子）、SCAN=0（跳过扫描）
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
import step17_stabilized as s17  # noqa: E402
from step3_gate import (adabn_batch, batch_fd, conformal_calibrate,  # noqa: E402
                        corrupt_bands, gain_correct, rmse, viol_score,
                        BATCH, TAU_C, KAPPA, HARM_DELTA)
from step4_protocol import buffered_val_split  # noqa: E402

DEVICE = s2.DEVICE
SMOKE = os.environ.get("SMOKE", "") == "1"
DO_SCAN = os.environ.get("SCAN", "1") == "1"
SEEDS = [0] if SMOKE else [0, 1, 2, 3, 4]
T0 = s17.T0
RHO = s17.RHO
LAM_ANCHOR = s17.LAM_ANCHOR
MIN_RELIABLE = s17.MIN_RELIABLE
LAM_GRID = [0.01, 0.1, 1.0]
RHO_GRID = [0.01, 0.05, 0.1]


def predict_batchstats(m, X_raw, scaler):
    """预测也用当前批统计量（BN train 模式前向，no_grad，整批一次前向）。"""
    _, _, y_mu, y_sd, _, _ = scaler
    Xn = torch.tensor(s2.apply_scaler(X_raw, scaler), dtype=torch.float32,
                      device=DEVICE)
    m.train()
    with torch.no_grad():
        _, (pi, mu, _), _ = m(Xn)
        pred = s2.mdn_mean(pi, mu).cpu().numpy()
    return pred * y_sd + y_mu


def sar_trial_generic(model, X_raw, scaler, e0, rho=RHO, lam=LAM_ANCHOR,
                      steps=1, do_step=True, batch_pred=False):
    """SAR 风格 trial；batch_pred=True 为忠实口径（预测用批统计量），
    do_step=False 为跳过参数步的 null 对照。更新逻辑与 step17.sar_trial 逐行一致。"""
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
    Xn = torch.tensor(s2.apply_scaler(X_raw, scaler), dtype=torch.float32,
                      device=DEVICE)

    def loss_fn(idx):
        _, (pi, _, ls), _ = m(Xn[idx])
        ent = s17.entropy_per_sample(pi, ls).mean()
        anchor = sum(((p - p0) ** 2).sum() for p, p0 in zip(params, src))
        return ent + lam * anchor

    for _ in range(steps):
        with torch.no_grad():
            _, (pi, _, ls), _ = m(Xn)
            ent_all = s17.entropy_per_sample(pi, ls)
        idx = torch.nonzero(ent_all <= e0).squeeze(1)
        if idx.numel() < MIN_RELIABLE:
            idx = ent_all.argsort()[:MIN_RELIABLE]
        loss = loss_fn(idx)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        grads = [p.grad.detach().clone() for p in params]
        norm = torch.norm(torch.stack([g.norm() for g in grads])) + 1e-12
        with torch.no_grad():
            for p, g in zip(params, grads):
                p.add_(rho * g / norm)
        loss2 = loss_fn(idx)
        opt.zero_grad(); loss2.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        with torch.no_grad():
            for p, g in zip(params, grads):
                p.sub_(rho * g / norm)
        if do_step:
            opt.step()
    if batch_pred:
        return predict_batchstats(m, X_raw, scaler)
    m.eval()
    return s2.predict_log10(m, X_raw, scaler)


def covered_rmse(pairs):
    """按批大小加权的汇合 RMSE（与 step4 covered_rmse 同口径）。"""
    if not pairs:
        return float("nan")
    w = np.concatenate([np.repeat(r ** 2, n) for r, n in pairs])
    return float(np.sqrt(w.mean()))


def main():
    sys.stdout.reconfigure(line_buffering=True)
    t0 = time.time()
    print(f"device={DEVICE} SMOKE={SMOKE} SCAN={DO_SCAN}", flush=True)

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

    rows, scan_rows = [], []
    for sc, (Xs, ys, Xt, yt, sites_s, bands_s, bands_t) in scenarios.items():
        slat, slon = coord["lat"], coord["lon"]
        med_s = np.median(bands_s, axis=0)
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
            rng = np.random.default_rng(seed + 42)          # 与 step4/step17 同序
            cal = conformal_calibrate(model, scaler, Xs_k[is_val], bands_k[is_val],
                                      z_src, rng)
            e0 = s17.source_e0(model, Xs_k[is_val], scaler)

            n_t = len(Xt)
            bidx = [np.arange(n_t)[i:i + BATCH] for i in range(0, n_t, BATCH)]
            corrupt_flag = np.zeros(len(bidx), dtype=bool)
            n_cor = max(1, int(round(0.1 * len(bidx))))
            corrupt_flag[rng.choice(np.arange(1, len(bidx)), n_cor,
                                    replace=False)] = True

            ops = ("adabn", "sar", "sar_bs", "sar_null", "bs_null")
            deltas = {op: [] for op in ops}
            grs = []
            recs = []
            for bi, idx in enumerate(bidx):
                Xb = Xt[idx]
                if corrupt_flag[bi]:
                    Xb = corrupt_bands(bands_t[idx], rng)   # rng 消耗顺序同 step4
                yb = yt[idx]
                p_fr = s2.predict_log10(model, Xb, scaler)
                fd0 = batch_fd(model, scaler, Xb, z_src)
                gr_b = (fd0 - batch_fd(model, scaler,
                                       gain_correct(bands_t[idx], med_s), z_src)) / max(fd0, 1e-6)
                p_op = {
                    "adabn": adabn_batch(model, Xb, scaler),
                    "sar": s17.sar_trial(model, Xb, scaler, e0),
                    "sar_bs": sar_trial_generic(model, Xb, scaler, e0,
                                                batch_pred=True),
                    "sar_null": sar_trial_generic(model, Xb, scaler, e0,
                                                  do_step=False),
                    "bs_null": sar_trial_generic(model, Xb, scaler, e0,
                                                 do_step=False, batch_pred=True),
                }
                if cal["t_drift"] < fd0 <= cal["t_reject"]:
                    for op, p_ad in p_op.items():
                        deltas[op].append(float(np.mean(p_ad - p_fr)))
                    grs.append(gr_b)
                recs.append((bi, bool(corrupt_flag[bi]), len(idx), yb, p_fr, p_op,
                             fd0))

            seg_gr = float(np.median(grs)) if grs else 0.0
            for op in ops:
                d_ = np.array(deltas[op])
                coh = (float(abs(d_.mean()) / (np.mean(np.abs(d_)) + 1e-12))
                       if len(d_) >= 5 else 1.0)
                trusted = (coh < TAU_C) and (seg_gr >= KAPPA)
                n_harm_un = n_clean = 0
                harm_gated_all, harm_gated_cov = [], []
                pairs_fr, pairs_un, pairs_gt = [], [], []
                n_adapt = n_reject = n_cov = 0
                diffs = []
                for (bi, cor, nb, yb, p_fr, p_op, fd0) in recs:
                    if cor:
                        continue
                    n_clean += 1
                    p_ad = p_op[op]
                    r_fr, r_un = rmse(yb, p_fr), rmse(yb, p_ad)
                    h_un = bool(r_un - r_fr > HARM_DELTA)
                    n_harm_un += int(h_un)
                    diffs.append(r_un - r_fr)
                    pairs_fr.append((r_fr, nb)); pairs_un.append((r_un, nb))
                    if fd0 > cal["t_reject"]:
                        n_reject += 1
                        harm_gated_all.append(False)
                        continue
                    if fd0 <= cal["t_drift"]:
                        p_g = p_fr
                    elif trusted:
                        if viol_score(p_ad) == 0:
                            p_g, dec = p_ad, "adapt"
                            n_adapt += 1
                        else:
                            p_g, dec = p_fr, "rollback"
                    else:
                        p_g, dec = p_fr, "accept_untrusted"
                    n_cov += 1
                    r_gt = rmse(yb, p_g)
                    h_gt = bool(r_gt - r_fr > HARM_DELTA)
                    harm_gated_all.append(h_gt)
                    harm_gated_cov.append(h_gt)
                    pairs_gt.append((r_gt, nb))
                rows.append({
                    "scenario": sc, "seed": seed, "executor": op, "e0": e0,
                    "coherence": coh, "seg_gain_ratio": seg_gr, "trusted": trusted,
                    "n_drift_batches": len(d_), "n_clean": n_clean,
                    "n_covered": n_cov, "n_adapt": n_adapt, "n_reject": n_reject,
                    "harm_rate_uncond": n_harm_un / max(n_clean, 1),
                    "harm_rate_gated_all": float(np.mean(harm_gated_all))
                    if harm_gated_all else float("nan"),
                    "harm_rate_gated_covered": float(np.mean(harm_gated_cov))
                    if harm_gated_cov else float("nan"),
                    "rmse_frozen": covered_rmse(pairs_fr),
                    "rmse_uncond": covered_rmse(pairs_un),
                    "rmse_gated": covered_rmse(pairs_gt),
                    "mean_drmse": float(np.mean(diffs)) if diffs else float("nan"),
                })

            if DO_SCAN:
                fr_rmse = [rmse(yt[idx], s2.predict_log10(model, Xt[idx], scaler))
                           for idx in bidx]
                for lam in LAM_GRID:
                    for rho in RHO_GRID:
                        flags = []
                        for bi, idx in enumerate(bidx):
                            if corrupt_flag[bi]:
                                continue
                            p_ad = sar_trial_generic(model, Xt[idx], scaler, e0,
                                                     rho=rho, lam=lam,
                                                     batch_pred=True)
                            flags.append(rmse(yt[idx], p_ad) - fr_rmse[bi]
                                         > HARM_DELTA)
                        scan_rows.append({
                            "scenario": sc, "seed": seed, "lam": lam, "rho": rho,
                            "e0_q": 0.5, "harm_rate": float(np.mean(flags)),
                            "n_clean": len(flags)})

            line = " | ".join(
                f"{r['executor']}:coh={r['coherence']:.3f},tr={int(r['trusted'])},"
                f"harm={r['harm_rate_uncond']:.1%},gt={r['harm_rate_gated_covered']:.1%}"
                for r in rows[-len(ops):])
            print(f"[{sc} seed{seed}] {time.time()-ts:.0f}s e0={e0:.3f} "
                  f"gr={seg_gr:.2f} {line}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(s2.ROOT / "results" / "step17d_sar_batchstats_runs.csv", index=False)

    # ---------- 对账 ----------
    ref4 = pd.read_csv(s2.ROOT / "results" / "step4_gate_runs.csv")
    me = out[out["executor"] == "adabn"].merge(ref4, on=["scenario", "seed"],
                                              suffixes=("_d", "_s4"))
    print("\n=== 对账 step4（adabn）===", flush=True)
    print(f"max|Δcoh|={(me['coherence_d']-me['coherence_s4']).abs().max():.4g} "
          f"max|Δgr|={(me['seg_gain_ratio_d']-me['seg_gain_ratio_s4']).abs().max():.4g} "
          f"trusted 不一致段数={int((me['trusted_d']!=me['trusted_s4']).sum())} "
          f"max|Δharm_uncond|={(me['harm_rate_uncond_d']-me['harm_rate_uncond_s4']).abs().max():.4g}",
          flush=True)
    if not SMOKE:
        ref17 = pd.read_csv(s2.ROOT / "results" / "step17_stabilized_runs.csv")
        m17 = out[out["executor"] == "sar"].merge(
            ref17[ref17["executor"] == "sar"], on=["scenario", "seed"],
            suffixes=("_d", "_s17"))
        print("=== 对账 step17（sar 现行变体）===", flush=True)
        print(f"max|Δcoh|={(m17['coherence_d']-m17['coherence_s17']).abs().max():.4g} "
              f"max|Δharm|={(m17['harm_rate_uncond_d']-m17['harm_rate_uncond_s17']).abs().max():.4g}",
              flush=True)

    # ---------- 汇总 ----------
    print("\n=== 各执行器段级汇总（无门控）===", flush=True)
    print(out.groupby("executor").agg(
        harmed_segs=("harm_rate_uncond", lambda s: int((s > 0).sum())),
        mean_harm=("harm_rate_uncond", "mean"),
        max_harm=("harm_rate_uncond", "max"),
        trusted_segs=("trusted", "sum")).to_string(), flush=True)
    print("\n=== 门控后（覆盖批）===", flush=True)
    print(out.groupby("executor").agg(
        gated_harm_segs=("harm_rate_gated_covered", lambda s: int((s > 0).sum())),
        gated_max=("harm_rate_gated_covered", "max"),
        trusted_segs=("trusted", "sum"),
        n_covered=("n_covered", "sum")).to_string(), flush=True)
    print("\n=== 2×2 分解：预测口径 × 参数步 ===", flush=True)
    piv = out.pivot_table(index="executor",
                          values=["harm_rate_uncond", "coherence"],
                          aggfunc=["mean", "max"]).round(4)
    print(piv.to_string(), flush=True)
    a = out[out["executor"] == "adabn"].set_index(["scenario", "seed"])
    b = out[out["executor"] == "bs_null"].set_index(["scenario", "seed"])
    common = a.index.intersection(b.index)
    if len(common):
        print(f"\n实现自检 bs_null vs adabn：max|Δcoh|="
              f"{(a.loc[common,'coherence']-b.loc[common,'coherence']).abs().max():.4g} "
              f"max|Δharm|={(a.loc[common,'harm_rate_uncond']-b.loc[common,'harm_rate_uncond']).abs().max():.4g} "
              f"max|Δrmse_uncond|={(a.loc[common,'rmse_uncond']-b.loc[common,'rmse_uncond']).abs().max():.4g}",
              flush=True)

    print("\n=== sar_bs 逐段明细 ===", flush=True)
    print(out[out["executor"] == "sar_bs"][
        ["scenario", "seed", "coherence", "seg_gain_ratio", "trusted",
         "harm_rate_uncond", "harm_rate_gated_covered", "n_adapt",
         "n_reject"]].to_string(index=False), flush=True)

    if DO_SCAN:
        sc_df = pd.DataFrame(scan_rows)
        sc_df.to_csv(s2.ROOT / "results" / "step17d_sar_bs_scan.csv", index=False)
        print("\n=== sar_bs lam×rho 扫描 ===", flush=True)
        print(sc_df.groupby(["lam", "rho"]).agg(
            harmed_segs=("harm_rate", lambda s: int((s > 0).sum())),
            mean_harm=("harm_rate", "mean"),
            max_harm=("harm_rate", "max")).to_string(), flush=True)

    print(f"\nruntime={(time.time()-t0)/60:.2f} min", flush=True)


if __name__ == "__main__":
    main()
