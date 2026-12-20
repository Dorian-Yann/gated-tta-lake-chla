# -*- coding: utf-8 -*-
"""
步骤 8（补实验 B，2026-12-20）：非 AdaBN 执行器下的信任审计（算子无关性检验）
==============================================================================
动机（模拟审稿 C-M1 / R1-M5）：审计迄今只经 AdaBN 执行，AdaBN 的有害模式
结构性注入共享偏置方向，信号可能是执行器特异的。
本实验：在 step4 泄漏受控协议的同一划分、同一源模型、同一校准下，把段级
审计的 trial adaptation 换成两个结构不同的执行器：
  - CORAL：批级 whiten-recolor 特征对齐（不更新模型权重；源统计预计算）；
  - Tent  ：MDN 混合熵最小化，仅 BN 仿射参数，1 步（canonical；episodic/批）。
对每个执行器重算段级移动连贯度（同一「漂移且未拒」批掩码），增益解释比
与执行器无关（沿用同一 gr）；判决规则不变（τ_c=0.65, κ=0.4）。
评估：(i) 合取在各执行器下是否仍不信任任何产害段；
      (ii) 各执行器自己的 uncond 害批率（结果标签，仅评估）；
      (iii) 与 step4 的 AdaBN 参考对账（确定性验证）。
输出：results/step8_executor_runs.csv
"""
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
                        corrupt_bands, gain_correct, rmse,
                        BATCH, TAU_C, KAPPA, HARM_DELTA)
from step4_protocol import buffered_val_split  # noqa: E402

DEVICE = s2.DEVICE
SMOKE = os.environ.get("SMOKE", "") == "1"
SEEDS = [0, 1, 2, 3, 4]
T0 = pd.Timestamp("2023-01-01")


def coral_trial(model, X_raw, scaler, src_mean, src_cov_half):
    """批级 trial CORAL：把批特征 whiten-recolor 到源域一阶/二阶统计后过冻结模型。"""
    lam = 1e-3
    Ct = np.cov(X_raw.T) + lam * np.eye(X_raw.shape[1])
    w, V = np.linalg.eigh(Ct)
    Ct_inv_half = V @ np.diag(np.clip(w, 1e-12, None) ** -0.5) @ V.T
    A = Ct_inv_half @ src_cov_half
    Xt_al = (X_raw - X_raw.mean(0)) @ A + src_mean
    return s2.predict_log10(model, Xt_al, scaler)


def tent_trial(model, X_raw, scaler, steps=1):
    """批级 trial Tent（episodic）：deepcopy，仅 BN 仿射，混合熵最小化 steps 步后预测。"""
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
            # 与 step4 完全同序的划分/训练/校准（保证可比性）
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

            # CORAL 源统计（14 维原始特征空间，与 run_coral 同 lam）
            lam = 1e-3
            Cs = np.cov(Xs_k.T) + lam * np.eye(Xs_k.shape[1])
            w, V = np.linalg.eigh(Cs)
            Cs_half = V @ np.diag(np.clip(w, 1e-12, None) ** 0.5) @ V.T
            src_mean = Xs_k.mean(0)

            n_t = len(Xt)
            bidx = [np.arange(n_t)[i:i + BATCH] for i in range(0, n_t, BATCH)]
            corrupt_flag = np.zeros(len(bidx), dtype=bool)
            n_cor = max(1, int(round(0.1 * len(bidx))))
            corrupt_flag[rng.choice(np.arange(1, len(bidx)), n_cor, replace=False)] = True

            deltas = {op: [] for op in ("adabn", "coral", "tent")}
            grs, batch_rec = [], []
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
                        "coral": coral_trial(model, Xb, scaler, src_mean, Cs_half),
                        "tent": tent_trial(model, Xb, scaler)}
                if cal["t_drift"] < fd0 <= cal["t_reject"]:
                    for op, p_ad in p_op.items():
                        deltas[op].append(float(np.mean(p_ad - p_fr)))
                    grs.append(gr_b)
                batch_rec.append((bi, bool(corrupt_flag[bi]), yb, p_fr, p_op))

            seg_gr = float(np.median(grs)) if grs else 0.0
            for op in ("adabn", "coral", "tent"):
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
                    "scenario": sc, "seed": seed, "executor": op,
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
            print(f"[{sc} seed{seed}] {time.time()-ts:.0f}s gr={seg_gr:.2f} {line}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(s2.ROOT / "results" / "step8_executor_runs.csv", index=False)

    # 与 step4 AdaBN 参考对账（确定性验证）
    ref = pd.read_csv(s2.ROOT / "results" / "step4_gate_runs.csv")
    me = out[out["executor"] == "adabn"].merge(
        ref, on=["scenario", "seed"], suffixes=("_s8", "_s4"))
    d_coh = (me["coherence_s8"] - me["coherence_s4"]).abs().max()
    d_gr = (me["seg_gain_ratio_s8"] - me["seg_gain_ratio_s4"]).abs().max()
    d_tr = (me["trusted_s8"] != me["trusted_s4"]).sum()
    print(f"\n对账 step4：max|Δcoh|={d_coh:.4g} max|Δgr|={d_gr:.4g} trusted 不一致段数={d_tr}",
          flush=True)

    print("\n=== 各执行器段级汇总 ===", flush=True)
    print(out.groupby("executor").agg(
        trusted_segs=("trusted", "sum"),
        mean_coh=("coherence", "mean"),
        harm_any=("harm_rate_uncond", lambda s: int((s > 0).sum())),
        mean_harm=("harm_rate_uncond", "mean")).to_string(), flush=True)
    piv = out.pivot_table(index=["scenario", "seed"], columns="executor",
                          values=["coherence", "trusted", "harm_rate_uncond"])
    print(piv.to_string(), flush=True)
    # 关键安全性检查：每个执行器下 trusted 段的害批率
    for op in ("adabn", "coral", "tent"):
        d = out[(out["executor"] == op) & out["trusted"]]
        print(f"{op}: trusted {len(d)} 段，trusted 段害批率 max="
              f"{d['harm_rate_uncond'].max() if len(d) else float('nan'):.3f}", flush=True)
    print(f"\nruntime={(time.time()-t0)/60:.2f} min", flush=True)


if __name__ == "__main__":
    main()
