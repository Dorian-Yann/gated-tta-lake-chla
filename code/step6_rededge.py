# -*- coding: utf-8 -*-
"""
步骤 6（任务 9）：S2 红边波段实验（7 波段 vs 4 波段）
=====================================================
动机：总方案数据集局限①——主实验只用 4 波段（B02/B03/B04/B08），而
s2_matchups.csv 实际含红边波段 B05(705nm)/B06(740nm)/B8A(865nm)。
配套文献（Li et al. 2026, 数据集 Zenodo 23273335 配套论文）显示红边特征
可将 S2 叶绿素 a 反演 R2 从 0.342 提升至 0.489。本实验在本仓库口径下独立验证：
  ① 载体对比：同一 S2 原生时间部署场景下，RF/MDN × 4波段/7波段 的冻结性能；
  ② 门控复核：v3.2 相干性信任门控在 7 波段载体上是否仍然成立（C1/C2/C3）。

场景（S2-native 时间部署，泄漏受控协议与步骤 4 一致）：
  源域：S2 全部 2219 条匹配中 date <= 2023-01-01 的 1371 条（1094 湖）
  部署：date > 2023-01-01 的 848 条（731 湖），按日期排序构成时间流
  空间缓冲：源域早停验证湖 10%，剔除其 10 km 缓冲带内训练湖（step4 同函数）

7 波段特征（23 维，bands 顺序 [B02,B03,B04,B05,B06,B8A,B08] = b,g,r,re1,re2,re3,n）：
  raw 7 | 指数 5：ndvn=(n-r)/(n+r), ndwi=(g-n)/(g+n), ndci_re=(re1-r)/(re1+r)
  （Mishra & Mishra 2012 的 705nm NDCI）, ndci_re2=(re2-r)/(re2+r), two_bda=n-r
  | 比值 4：g/r, r/b, re1/r, n/r | log10 7

4 波段臂与步骤 2/4 完全同口径（s2.feats，14 维；s2.train_source 原函数）。
7 波段臂用本文件 train_source7（结构逐行对应 s2.train_source，仅换特征/维度）。

判据：
  A1 红边提升：部署集 R2(MDN7) > R2(MDN4) 且配对 Wilcoxon |err| p<0.05；
     RF 同测作载体族稳健性对照。
  A2 门控成立：7 波段载体上 C1（门控批 MSE < frozen，合并池 Wilcoxon）、
     C2（干净批拒绝率 < 30%）、C3（有害适应率 gated < uncond）。
环境钩子：SMOKE=1、SEEDS=
"""
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step2_nn_tta as s2  # noqa: E402
from step3_gate import (adabn_batch, batch_fd, rmse, viol_score,  # noqa: E402
                        BATCH, TAU_C, KAPPA, HARM_DELTA, N_CALIB_BOOT)
from step4_protocol import buffered_val_split, T0  # noqa: E402

DEVICE = s2.DEVICE
SMOKE = os.environ.get("SMOKE", "") == "1"
ONLY_SEEDS = os.environ.get("SEEDS", "")
SEEDS = [0, 1, 2, 3, 4]

BAND_COLS = ["s2_B02", "s2_B03", "s2_B04", "s2_B05", "s2_B06", "s2_B8A", "s2_B08"]
D_IN7 = 23
EPS = s2.EPS


# ---------------- 7 波段特征（23 维） ----------------

def feats7(b, g, r, re1, re2, re3, n):
    cols = [np.clip(np.asarray(v, float), EPS, None) for v in (b, g, r, re1, re2, re3, n)]
    b, g, r, re1, re2, re3, n = cols
    return np.column_stack([
        b, g, r, re1, re2, re3, n,
        (n - r) / (n + r), (g - n) / (g + n),
        (re1 - r) / (re1 + r), (re2 - r) / (re2 + r), n - r,
        g / r, r / b, re1 / r, n / r,
        np.log10(b), np.log10(g), np.log10(r), np.log10(re1),
        np.log10(re2), np.log10(re3), np.log10(n)])


def feats7_torch(b, g, r, re1, re2, re3, n):
    eps = EPS
    b, g, r = torch.clamp(b, min=eps), torch.clamp(g, min=eps), torch.clamp(r, min=eps)
    re1, re2, re3 = torch.clamp(re1, min=eps), torch.clamp(re2, min=eps), torch.clamp(re3, min=eps)
    n = torch.clamp(n, min=eps)
    return torch.stack([
        b, g, r, re1, re2, re3, n,
        (n - r) / (n + r), (g - n) / (g + n),
        (re1 - r) / (re1 + r), (re2 - r) / (re2 + r), n - r,
        g / r, r / b, re1 / r, n / r,
        torch.log10(b), torch.log10(g), torch.log10(r), torch.log10(re1),
        torch.log10(re2), torch.log10(re3), torch.log10(n)], dim=1)


def bands7(df_):
    return df_[BAND_COLS].to_numpy().astype(float)


# ---------------- 7 波段源域训练（结构对应 s2.train_source） ----------------

def train_source7(Xs, ys, sites, seed, bands_s, forced_val_sites=None):
    """与 s2.train_source 逐行对应，差异仅：特征 feats7_torch（23 维）、
    波段抖动增广覆盖 7 列、网络 d_in=D_IN7。文档化假设全部继承。"""
    s2.set_seed(seed)
    if forced_val_sites is not None:
        val_sites = set(forced_val_sites)
    else:
        uniq = np.unique(sites)
        rng = np.random.default_rng(seed)
        rng.shuffle(uniq)
        n_val = max(1, int(round(0.1 * len(uniq))))
        val_sites = set(uniq[:n_val].tolist())
    is_val = np.isin(sites, list(val_sites))
    lo = np.quantile(Xs[~is_val], 0.001, axis=0)
    hi = np.quantile(Xs[~is_val], 0.999, axis=0)
    Xc = np.clip(Xs, lo, hi)
    x_mu, x_sd = Xc[~is_val].mean(0), Xc[~is_val].std(0) + 1e-12
    y_mu, y_sd = float(ys[~is_val].mean()), float(ys[~is_val].std() + 1e-12)
    ytr = torch.tensor((ys[~is_val] - y_mu) / y_sd, dtype=torch.float32)
    Xva = torch.tensor((Xc[is_val] - x_mu) / x_sd, dtype=torch.float32)
    yva = torch.tensor((ys[is_val] - y_mu) / y_sd, dtype=torch.float32)
    Btr = torch.tensor(bands_s[~is_val].astype(np.float32))
    lo_t = torch.tensor(lo, dtype=torch.float32, device=DEVICE)
    hi_t = torch.tensor(hi, dtype=torch.float32, device=DEVICE)
    mu_t = torch.tensor(x_mu, dtype=torch.float32, device=DEVICE)
    sd_t = torch.tensor(x_sd, dtype=torch.float32, device=DEVICE)

    model = s2.MDNNet(d_in=D_IN7).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-5)
    Btr_d, ytr_d = Btr.to(DEVICE), ytr.to(DEVICE)
    Xva_d, yva_d = Xva.to(DEVICE), yva.to(DEVICE)
    best, bad, best_state = float("inf"), 0, None
    n = len(Btr_d)
    for ep in range(s2.EPOCHS):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, 128):
            idx = perm[i:i + 128]
            bb, yb = Btr_d[idx], ytr_d[idx]
            if torch.rand(()) < 0.9:
                gains = torch.exp(torch.randn(bb.shape, device=DEVICE) * 0.25)
                bb = bb * gains + torch.randn(bb.shape, device=DEVICE) * 0.001
            xb = (torch.clamp(feats7_torch(bb[:, 0], bb[:, 1], bb[:, 2], bb[:, 3],
                                           bb[:, 4], bb[:, 5], bb[:, 6]),
                              lo_t, hi_t) - mu_t) / sd_t
            z, (pi, mu, ls), xr = model(xb)
            loss = (s2.mdn_nll(pi, mu, ls, yb) + F.mse_loss(xr, xb)
                    + 0.1 * F.mse_loss(s2.mdn_mean(pi, mu), yb))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            z, (pi, mu, ls), xr = model(Xva_d)
            vl = (s2.mdn_nll(pi, mu, ls, yva_d) + F.mse_loss(xr, Xva_d)).item()
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= s2.PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, (x_mu, x_sd, y_mu, y_sd, lo, hi), ep + 1


# ---------------- 7 波段门控组件（对应 step3_gate 的 4 波段版本） ----------------

def gain_correct7(Bb, med_s):
    """按批-源波段中位增益校正 7 个原始波段后重算 23 维特征（漂移分型用）。"""
    gains = np.median(Bb, axis=0) / np.maximum(med_s, 1e-6)
    Bc = Bb / np.maximum(gains, 1e-6)
    return feats7(Bc[:, 0], Bc[:, 1], Bc[:, 2], Bc[:, 3], Bc[:, 4], Bc[:, 5], Bc[:, 6])


def corrupt_bands7(B, rng):
    """严重污染（7 波段版）：75% 极端定标增益+噪声；25% 波段置换+增益。"""
    if rng.random() < 0.25:
        perm = rng.permutation(B.shape[1])
        B = B[:, perm] * rng.uniform(1.5, 3.0, B.shape)
    else:
        B = B * rng.uniform(3.0, 5.0, B.shape) + rng.normal(0, 0.02, B.shape)
    return feats7(B[:, 0], B[:, 1], B[:, 2], B[:, 3], B[:, 4], B[:, 5], B[:, 6])


def conformal_calibrate7(model, scaler, Xv, Bv, z_src_sub, rng):
    n = len(Xv)
    bs = min(BATCH, max(8, n // 4))
    fd_c, fd_x = [], []
    for _ in range(N_CALIB_BOOT):
        idx = rng.choice(n, bs, replace=n < bs)
        Xb, Bb = Xv[idx], Bv[idx]
        fd_c.append(batch_fd(model, scaler, Xb, z_src_sub))
        fd_x.append(batch_fd(model, scaler, corrupt_bands7(Bb, rng), z_src_sub))
    fd_c, fd_x = np.array(fd_c), np.array(fd_x)
    return {"t_drift": float(np.quantile(fd_c, 0.90)),
            "t_reject": float(np.quantile(fd_x, 0.25))}


# ---------------- 主流程 ----------------

def main():
    sys.stdout.reconfigure(line_buffering=True)
    t_start = time.time()
    print(f"device={DEVICE} SMOKE={SMOKE} T0={T0.date()}", flush=True)

    df = pd.read_csv(s2.DATA / "s2_matchups.csv", parse_dates=["date"])
    df = df.dropna(subset=BAND_COLS + ["chla"]).copy()
    y = np.log10(df["chla"].clip(lower=0.1).to_numpy())
    B7 = bands7(df)
    B4 = B7[:, [0, 1, 2, 6]]                       # B02,B03,B04,B08（与步骤 2/4 同序）
    X4 = s2.feats(B4[:, 0], B4[:, 1], B4[:, 2], B4[:, 3])
    X7 = feats7(B7[:, 0], B7[:, 1], B7[:, 2], B7[:, 3], B7[:, 4], B7[:, 5], B7[:, 6])
    sites = df["site_id"].astype(str).to_numpy()
    dates = df["date"]

    pre = (dates <= T0).to_numpy()
    post = (dates > T0).to_numpy()
    # 部署流按日期排序（时间单向流）
    post_idx = np.where(post)[0]
    post_idx = post_idx[np.argsort(dates.iloc[post_idx].to_numpy())]
    print(f"src n={pre.sum()} ({len(np.unique(sites[pre]))} lakes) | "
          f"tgt n={post.sum()} ({len(np.unique(sites[post]))} lakes)", flush=True)

    coord = df.drop_duplicates("site_id").set_index("site_id")
    slat, slon = coord["lat"], coord["lon"]
    med_s7 = np.median(B7[pre], axis=0)

    seeds = [0] if SMOKE else SEEDS
    if ONLY_SEEDS:
        seeds = [int(x) for x in ONLY_SEEDS.split(",")]

    carrier_rows, err_pairs, batch_rows, run_rows = [], {}, [], []
    for seed in seeds:
        ts = time.time()
        # ① 空间缓冲源域划分（源=pre-T0 段内）
        val_sites, drop_sites = buffered_val_split(sites[pre], slat, slon, seed)
        keep = ~np.isin(sites[pre], list(drop_sites))
        idx_tr = np.where(pre)[0][keep]
        sites_k = sites[idx_tr]
        n_drop = int((~keep).sum())

        # ---- 臂 A：载体对比（同一划分，4 波段 vs 7 波段，RF + MDN）----
        ys_k = y[idx_tr]
        rf4 = s2.rf(seed).fit(X4[idx_tr], ys_k)
        rf7 = s2.rf(seed).fit(X7[idx_tr], ys_k)
        pred_rf4 = rf4.predict(X4[post_idx])
        pred_rf7 = rf7.predict(X7[post_idx])

        m4, sc4, ep4 = s2.train_source(X4[idx_tr], ys_k, sites_k, seed, B4[idx_tr],
                                       forced_val_sites=val_sites)
        m7, sc7, ep7 = train_source7(X7[idx_tr], ys_k, sites_k, seed, B7[idx_tr],
                                     forced_val_sites=val_sites)
        pred_m4 = s2.predict_log10(m4, X4[post_idx], sc4)
        pred_m7 = s2.predict_log10(m7, X7[post_idx], sc7)

        yt = y[post_idx]
        for name, p in [("RF4", pred_rf4), ("RF7", pred_rf7),
                        ("MDN4", pred_m4), ("MDN7", pred_m7)]:
            met = s2.metrics_log(yt, p)
            carrier_rows.append({"seed": seed, "carrier": name, **met})
        err_pairs[seed] = {"MDN4": np.abs(pred_m4 - yt), "MDN7": np.abs(pred_m7 - yt),
                           "RF4": np.abs(pred_rf4 - yt), "RF7": np.abs(pred_rf7 - yt)}
        r = {c["carrier"]: c for c in carrier_rows if c["seed"] == seed}
        print(f"[seed{seed}] {time.time()-ts:.0f}s buffer_drop={n_drop} "
              f"R2: RF4={r['RF4']['r2']:.3f} RF7={r['RF7']['r2']:.3f} "
              f"MDN4={r['MDN4']['r2']:.3f} MDN7={r['MDN7']['r2']:.3f} "
              f"(dRF={r['RF7']['r2']-r['RF4']['r2']:+.3f} "
              f"dMDN={r['MDN7']['r2']-r['MDN4']['r2']:+.3f})", flush=True)

        # ---- 臂 B：7 波段载体上的 v3.2 门控 ----
        is_val = np.isin(sites_k, list(val_sites))
        iv_idx = idx_tr[is_val]
        z_src = s2.latent(m7, X7[idx_tr], sc7)
        if len(z_src) > 2000:
            z_src = z_src[np.random.default_rng(seed).choice(len(z_src), 2000, replace=False)]
        rng = np.random.default_rng(seed + 42)
        cal = conformal_calibrate7(m7, sc7, X7[iv_idx], B7[iv_idx], z_src, rng)

        n_t = len(post_idx)
        bidx = [np.arange(n_t)[i:i + BATCH] for i in range(0, n_t, BATCH)]
        corrupt_flag = np.zeros(len(bidx), dtype=bool)
        n_cor = max(1, int(round(0.1 * len(bidx))))
        corrupt_flag[rng.choice(np.arange(1, len(bidx)), n_cor, replace=False)] = True

        cache, deltas, grs = {}, [], []
        for bi, ii in enumerate(bidx):
            gi = post_idx[ii]
            Xb = X7[gi]
            if corrupt_flag[bi]:
                Xb = corrupt_bands7(B7[gi], rng)
            p_fr = s2.predict_log10(m7, Xb, sc7)
            p_ad = adabn_batch(m7, Xb, sc7)
            fd0 = batch_fd(m7, sc7, Xb, z_src)
            gr_b = (fd0 - batch_fd(m7, sc7, gain_correct7(B7[gi], med_s7), z_src)) / max(fd0, 1e-6)
            cache[bi] = (p_fr, p_ad, fd0, gr_b)
            if cal["t_drift"] < fd0 <= cal["t_reject"]:
                deltas.append(float(np.mean(p_ad - p_fr)))
                grs.append(gr_b)
        if len(deltas) >= 5:
            d_ = np.array(deltas)
            coherence = float(abs(d_.mean()) / (np.mean(np.abs(d_)) + 1e-12))
        else:
            coherence = 1.0
        seg_gr = float(np.median(grs)) if grs else 0.0
        trusted = (coherence < TAU_C) and (seg_gr >= KAPPA)

        for bi, ii in enumerate(bidx):
            gi = post_idx[ii]
            yb = y[gi]
            p_fr, p_ad, fd0, gr_b = cache[bi]
            viol_ad = viol_score(p_ad)
            if fd0 > cal["t_reject"]:
                dec, p_g = "reject", None
            elif fd0 <= cal["t_drift"]:
                dec, p_g = "accept", p_fr
            elif trusted:
                dec, p_g = ("adapt", p_ad) if viol_ad == 0 else ("adapt_rollback", p_fr)
            else:
                dec, p_g = "accept_untrusted", p_fr
            row = {"seed": seed, "batch": bi, "n": len(ii),
                   "corrupt": bool(corrupt_flag[bi]), "fd": fd0, "gain_ratio": gr_b,
                   "decision": dec,
                   "rmse_frozen": rmse(yb, p_fr), "rmse_uncond": rmse(yb, p_ad)}
            row["harm_uncond"] = bool(row["rmse_uncond"] - row["rmse_frozen"] > HARM_DELTA)
            if p_g is not None:
                row["rmse_gated"] = rmse(yb, p_g)
                row["harm_gated"] = bool(row["rmse_gated"] - row["rmse_frozen"] > HARM_DELTA)
            else:
                row["rmse_gated"], row["harm_gated"] = np.nan, False
            batch_rows.append(row)

        bdf = pd.DataFrame([x for x in batch_rows if x["seed"] == seed])
        clean = bdf[~bdf["corrupt"]]

        def covered_rmse(d, col):
            d2 = d.dropna(subset=[col])
            w = np.repeat(d2[col].to_numpy() ** 2, d2["n"].to_numpy())
            return float(np.sqrt(w.mean())) if len(w) else np.nan

        run_rows.append({
            "seed": seed, "n_src": len(idx_tr), "n_tgt": n_t, "n_buffer_drop": n_drop,
            "epochs_m4": ep4, "epochs_m7": ep7,
            "coherence": coherence, "seg_gain_ratio": seg_gr, "trusted": trusted,
            "rmse_frozen": covered_rmse(clean, "rmse_frozen"),
            "rmse_uncond": covered_rmse(clean, "rmse_uncond"),
            "rmse_gated": covered_rmse(clean, "rmse_gated"),
            "reject_rate_clean": float((clean["decision"] == "reject").mean()),
            "harm_rate_uncond": float(clean["harm_uncond"].mean()),
            "harm_rate_gated": float(clean["harm_gated"].mean()),
            "n_adapt": int((clean["decision"] == "adapt").sum()),
            "n_reject": int((clean["decision"] == "reject").sum()),
        })
        rr = run_rows[-1]
        print(f"    gate7: coh={coherence:.3f} gr={seg_gr:.2f} trusted={trusted} "
              f"RMSE fr/un/gt={rr['rmse_frozen']:.3f}/{rr['rmse_uncond']:.3f}/"
              f"{rr['rmse_gated']:.3f} rej={rr['reject_rate_clean']:.1%} "
              f"harm un/gt={rr['harm_rate_uncond']:.1%}/{rr['harm_rate_gated']:.1%}",
              flush=True)
        del m4, m7
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    # ---------------- 汇总与判据 ----------------
    cdf = pd.DataFrame(carrier_rows)
    cdf.to_csv(s2.ROOT / "results" / "step6_rededge_carrier.csv", index=False)
    bdf_all = pd.DataFrame(batch_rows)
    rdf = pd.DataFrame(run_rows)
    bdf_all.to_csv(s2.ROOT / "results" / "step6_gate_batches.csv", index=False)
    rdf.to_csv(s2.ROOT / "results" / "step6_gate_runs.csv", index=False)

    # A1：红边提升（配对 Wilcoxon，跨种子合并逐样本绝对误差）
    a1_rows = []
    for pair in [("MDN", "MDN4", "MDN7"), ("RF", "RF4", "RF7")]:
        fam, a, b = pair
        e_a = np.concatenate([err_pairs[s][a] for s in seeds])
        e_b = np.concatenate([err_pairs[s][b] for s in seeds])
        try:
            p_less = float(stats.wilcoxon(e_b, e_a, alternative="less").pvalue)
        except ValueError:
            p_less = float("nan")
        g = cdf.groupby("carrier")
        a1_rows.append({"family": fam,
                        "r2_4band": float(g.get_group(a)["r2"].mean()),
                        "r2_7band": float(g.get_group(b)["r2"].mean()),
                        "delta_r2": float(g.get_group(b)["r2"].mean() - g.get_group(a)["r2"].mean()),
                        "rmse_4band": float(g.get_group(a)["rmse_log"].mean()),
                        "rmse_7band": float(g.get_group(b)["rmse_log"].mean()),
                        "wilcoxon_p_less": p_less})
    a1 = pd.DataFrame(a1_rows)
    a1.to_csv(s2.ROOT / "results" / "step6_rededge_a1.csv", index=False)
    print("\n=== A1：红边提升（部署集，5 种子均值）===", flush=True)
    print(a1.to_string(index=False), flush=True)

    # A2：门控判据（7 波段载体）
    clean_all = bdf_all[~bdf_all["corrupt"]]
    gg = clean_all.dropna(subset=["rmse_gated"])
    try:
        p_c1 = float(stats.wilcoxon(gg["rmse_gated"] ** 2, gg["rmse_frozen"] ** 2,
                                    alternative="less").pvalue)
    except ValueError:
        p_c1 = float("nan")
    c1_better = bool(p_c1 < 0.05 and
                     (gg["rmse_gated"] ** 2 - gg["rmse_frozen"] ** 2).mean() < 0)
    c2_ok = bool((rdf["reject_rate_clean"] < 0.30).all())
    try:
        p_c3 = float(stats.wilcoxon(rdf["harm_rate_gated"], rdf["harm_rate_uncond"],
                                    alternative="less").pvalue)
    except ValueError:
        p_c3 = 1.0
    cor = bdf_all[bdf_all["corrupt"]]
    cor_rej = float((cor["decision"] == "reject").mean()) if len(cor) else float("nan")
    print(f"\n=== A2：7 波段门控 ===\nC1 p={p_c1:.4g} better={c1_better} | "
          f"C2 max_rej={rdf['reject_rate_clean'].max():.2%} ok={c2_ok} | "
          f"C3 p={p_c3:.4g} harm un/gt={rdf['harm_rate_uncond'].mean():.1%}/"
          f"{rdf['harm_rate_gated'].mean():.1%} | 污染批拒绝率={cor_rej:.1%}", flush=True)

    summary = {"a1": a1.to_dict("records"),
               "carrier_table": cdf.groupby("carrier")[["r2", "rmse_log", "mae_log",
                                                        "median_ape"]].mean().to_dict("index"),
               "a2": {"c1_p": p_c1, "c1_better": c1_better, "c2_ok": c2_ok,
                      "c2_max_reject": float(rdf["reject_rate_clean"].max()),
                      "c3_p": p_c3,
                      "harm_uncond": float(rdf["harm_rate_uncond"].mean()),
                      "harm_gated": float(rdf["harm_rate_gated"].mean()),
                      "corrupt_reject": cor_rej,
                      "trusted_rate": float(rdf["trusted"].mean())},
               "protocol": {"t0": str(T0.date()), "buffer_km": 10.0,
                            "n_src": int(pre.sum()), "n_tgt": int(post.sum())},
               "runtime_min": round((time.time() - t_start) / 60, 2)}
    with open(s2.ROOT / "results" / "step6_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nruntime={summary['runtime_min']} min -> results/step6_*", flush=True)


if __name__ == "__main__":
    main()
