# -*- coding: utf-8 -*-
"""
步骤 4（任务 7）：泄漏受控持续评估协议下复跑门控系统
=====================================================
协议（总方案 §3.5，N3 贡献）：
  ① 空间缓冲：源域早停验证湖选定后，剔除其 10 km 缓冲带内的训练湖（haversine）；
  ② 时间单向流：训练 ≤ t0=2023-01-01，部署 > t0（跨传感器场景：源=L8 段 ≤t0、
    目标=S2 段 >t0；空间场景：源州 ≤t0、目标州 >t0）；
  ③ 传感器更替流：跨传感器场景天然满足（L8 时段在前，S2 时段在后）；
  ④ prediction-before-update：门控/适应均只用模型输出（步骤 3 架构已保证）；
  ⑤ 配对 Wilcoxon + Holm 校正（跨场景 C1 p 值族）。
对照：与步骤 3 未加 ①② 的运行对比，量化泄漏乐观量。
判据：协议下 C1/C2/C3 仍全过（阈值同步骤 3），且泄漏乐观量被如实报告。
环境钩子：SMOKE=1、SCEN=、SEEDS=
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
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step2_nn_tta as s2  # noqa: E402
from step3_gate import (adabn_batch, batch_fd, calib_split_sites,  # noqa: E402
                        conformal_calibrate, corrupt_bands, gain_correct,
                        rmse, viol_score, BATCH, TAU_C, KAPPA, HARM_DELTA)

DEVICE = s2.DEVICE
SMOKE = os.environ.get("SMOKE", "") == "1"
ONLY_SCEN = os.environ.get("SCEN", "")
ONLY_SEEDS = os.environ.get("SEEDS", "")
SEEDS = [0, 1, 2, 3, 4]
T0 = pd.Timestamp("2023-01-01")
BUFFER_KM = 10.0


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def buffered_val_split(sites, site_lat, site_lon, seed):
    """10% 验证湖 + 返回需剔除的缓冲带训练湖集合。"""
    uniq = np.unique(sites)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n_val = max(1, int(round(0.1 * len(uniq))))
    val = uniq[:n_val]
    tr = uniq[n_val:]
    vlat, vlon = site_lat.loc[val].to_numpy(), site_lon.loc[val].to_numpy()
    drop = []
    for s_ in tr:
        if np.min(haversine_km(site_lat[s_], site_lon[s_], vlat, vlon)) < BUFFER_KM:
            drop.append(s_)
    return set(val.tolist()), set(drop)


def main():
    sys.stdout.reconfigure(line_buffering=True)
    t0 = time.time()
    print(f"device={DEVICE} SMOKE={SMOKE} t0={T0.date()} buffer={BUFFER_KM}km", flush=True)

    l1 = pd.read_csv(s2.DATA / "matchups_all.csv", parse_dates=["date"])
    s2df = pd.read_csv(s2.DATA / "s2_matchups.csv", parse_dates=["date"])
    paired = l1.merge(s2df, on=["site_id", "date"], how="inner", suffixes=("_l1", "_s2"))
    paired["sat"] = paired["scene_id"].str[:4]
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

    # 站点坐标表（湖级唯一；paired 经合并后坐标列带后缀，统一用原始表）
    coord_pair = l1.drop_duplicates("site_id").set_index("site_id")
    coord_all = coord_pair

    # 时间单向流掩码
    pre_p = (date_pair <= T0).to_numpy()
    post_p = (date_pair > T0).to_numpy()
    pre_a = (date_all <= T0).to_numpy()
    post_a = (date_all > T0).to_numpy()

    scenarios = {
        # (Xs, ys, Xt, yt, sites_src, bands_src, bands_tgt, coord_tbl)
        "L8->S2": (X_l1[pre_p], y_pair[pre_p], X_s2[post_p], y_pair[post_p],
                   site_pair[pre_p], bpl[pre_p], bps[post_p], coord_pair),
        "S2->L8": (X_s2[pre_p], y_pair[pre_p], X_l1[post_p], y_pair[post_p],
                   site_pair[pre_p], bps[pre_p], bpl[post_p], coord_pair),
        "MN+WI->FL": (X_all[m_mnwi & pre_a], y_all[m_mnwi & pre_a],
                      X_all[(state == "FL") & post_a], y_all[(state == "FL") & post_a],
                      site_all[m_mnwi & pre_a], ba[m_mnwi & pre_a],
                      ba[(state == "FL") & post_a], coord_all),
        "FL->MN+WI": (X_all[(state == "FL") & pre_a], y_all[(state == "FL") & pre_a],
                      X_all[m_mnwi & post_a], y_all[m_mnwi & post_a],
                      site_all[(state == "FL") & pre_a], ba[(state == "FL") & pre_a],
                      ba[m_mnwi & post_a], coord_all),
    }
    seeds = [0] if SMOKE else SEEDS
    if ONLY_SCEN:
        scenarios = {ONLY_SCEN: scenarios[ONLY_SCEN]}
    if ONLY_SEEDS:
        seeds = [int(x) for x in ONLY_SEEDS.split(",")]

    batch_rows, run_rows = [], []
    for sc, (Xs, ys, Xt, yt, sites_s, bands_s, bands_t, coord) in scenarios.items():
        slat = coord["lat"]
        slon = coord["lon"]
        med_s = np.median(bands_s, axis=0)
        for seed in seeds:
            ts = time.time()
            # ① 空间缓冲划分
            val_sites, drop_sites = buffered_val_split(sites_s, slat, slon, seed)
            keep = ~np.isin(sites_s, list(drop_sites))
            Xs_k, ys_k, sites_k, bands_k = Xs[keep], ys[keep], sites_s[keep], bands_s[keep]
            n_drop = int((~keep).sum())
            model, scaler, n_ep = s2.train_source(Xs_k, ys_k, sites_k, seed, bands_k,
                                                  forced_val_sites=val_sites)
            lo, hi = scaler[4], scaler[5]
            is_val = np.isin(sites_k, list(val_sites))
            z_src = s2.latent(model, Xs_k, scaler)
            if len(z_src) > 2000:
                z_src = z_src[np.random.default_rng(seed).choice(len(z_src), 2000, replace=False)]
            rng = np.random.default_rng(seed + 42)
            cal = conformal_calibrate(model, scaler, Xs_k[is_val], bands_k[is_val], z_src, rng)

            n_t = len(Xt)
            order = np.arange(n_t)
            bidx = [order[i:i + BATCH] for i in range(0, n_t, BATCH)]
            corrupt_flag = np.zeros(len(bidx), dtype=bool)
            n_cor = max(1, int(round(0.1 * len(bidx))))
            corrupt_flag[rng.choice(np.arange(1, len(bidx)), n_cor, replace=False)] = True

            cache, deltas, grs = {}, [], []
            for bi, idx in enumerate(bidx):
                Xb = Xt[idx]
                fam = ""
                if corrupt_flag[bi]:
                    Xb, fam = corrupt_bands(bands_t[idx], rng, return_family=True)
                p_fr = s2.predict_log10(model, Xb, scaler)
                p_ad = adabn_batch(model, Xb, scaler)
                fd0 = batch_fd(model, scaler, Xb, z_src)
                gr_b = (fd0 - batch_fd(model, scaler,
                                       gain_correct(bands_t[idx], med_s), z_src)) / max(fd0, 1e-6)
                cache[bi] = (p_fr, p_ad, fd0, gr_b, fam)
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

            for bi, idx in enumerate(bidx):
                Xb, yb = Xt[idx], yt[idx]
                p_fr, p_ad, fd0, gr_b, fam = cache[bi]
                viol_ad = viol_score(p_ad)
                screen_rej = fd0 > cal["t_reject"]
                if fd0 > cal["t_reject"]:
                    dec, p_g = "reject", None
                elif fd0 <= cal["t_drift"]:
                    dec, p_g = "accept", p_fr
                elif trusted:
                    dec, p_g = ("adapt", p_ad) if viol_ad == 0 else ("adapt_rollback", p_fr)
                else:
                    dec, p_g = "accept_untrusted", p_fr
                row = {"scenario": sc, "seed": seed, "batch": bi, "n": len(idx),
                       "corrupt": bool(corrupt_flag[bi]), "corrupt_family": fam,
                       "fd": fd0, "gain_ratio": gr_b,
                       "decision": dec, "screen_rejected": bool(screen_rej),
                       "rmse_frozen": rmse(yb, p_fr), "rmse_uncond": rmse(yb, p_ad),
                       "rmse_screen": np.nan if screen_rej else rmse(yb, p_fr)}
                row["harm_uncond"] = bool(row["rmse_uncond"] - row["rmse_frozen"] > HARM_DELTA)
                if p_g is not None:
                    row["rmse_gated"] = rmse(yb, p_g)
                    row["harm_gated"] = bool(row["rmse_gated"] - row["rmse_frozen"] > HARM_DELTA)
                else:
                    row["rmse_gated"] = np.nan
                    row["harm_gated"] = False
                batch_rows.append(row)

            bdf = pd.DataFrame([x for x in batch_rows
                                if x["scenario"] == sc and x["seed"] == seed])
            clean = bdf[~bdf["corrupt"]]

            def covered_rmse(d, col):
                d2 = d.dropna(subset=[col])
                w = np.repeat(d2[col].to_numpy() ** 2, d2["n"].to_numpy())
                return float(np.sqrt(w.mean())) if len(w) else np.nan

            run_rows.append({
                "scenario": sc, "seed": seed, "n_src": len(Xs_k), "n_tgt": n_t,
                "n_buffer_drop": n_drop, "epochs": n_ep,
                "coherence": coherence, "seg_gain_ratio": seg_gr, "trusted": trusted,
                "rmse_frozen": covered_rmse(clean, "rmse_frozen"),
                "rmse_uncond": covered_rmse(clean, "rmse_uncond"),
                "rmse_screen": covered_rmse(clean, "rmse_screen"),
                "rmse_gated": covered_rmse(clean, "rmse_gated"),
                "reject_rate_gated_clean": float((clean["decision"] == "reject").mean()),
                "harm_rate_uncond": float(clean["harm_uncond"].mean()),
                "harm_rate_gated": float(clean["harm_gated"].mean()),
                "n_adapt": int((clean["decision"] == "adapt").sum()),
                "n_reject": int((clean["decision"] == "reject").sum()),
            })
            r = run_rows[-1]
            print(f"[{sc} seed{seed}] {time.time()-ts:.0f}s n_src={len(Xs_k)}(-{n_drop}) "
                  f"n_tgt={n_t} coh={coherence:.3f} gr={seg_gr:.2f} trusted={trusted} "
                  f"RMSE fr/un/sc/gt={r['rmse_frozen']:.3f}/{r['rmse_uncond']:.3f}/"
                  f"{r['rmse_screen']:.3f}/{r['rmse_gated']:.3f} "
                  f"harm un/gt={r['harm_rate_uncond']:.1%}/{r['harm_rate_gated']:.1%}",
                  flush=True)

    bdf_all = pd.DataFrame(batch_rows)
    rdf = pd.DataFrame(run_rows)
    bdf_all.to_csv(s2.ROOT / "results" / "step4_gate_batches.csv", index=False)
    rdf.to_csv(s2.ROOT / "results" / "step4_gate_runs.csv", index=False)

    clean_all = bdf_all[~bdf_all["corrupt"]]
    print("\n=== 协议下 C1（Holm 校正）===", flush=True)
    c1_rows = []
    pools = [("POOLED", clean_all)] + [(sc, g) for sc, g in clean_all.groupby("scenario")]
    for name, d in pools:
        gg = d.dropna(subset=["rmse_gated"])
        try:
            p_b = stats.wilcoxon(gg["rmse_gated"] ** 2, gg["rmse_frozen"] ** 2,
                                 alternative="less").pvalue
        except ValueError:
            p_b = float("nan")
        c1_rows.append({"pool": name, "n_batches": len(gg),
                        "rmse_gated": float(np.sqrt(np.repeat(gg["rmse_gated"] ** 2, gg["n"]).mean())),
                        "rmse_frozen": float(np.sqrt(np.repeat(gg["rmse_frozen"] ** 2, gg["n"]).mean())),
                        "p_less": p_b})
    c1 = pd.DataFrame(c1_rows)
    # Holm（仅对有限 p 的场景族）
    scen_p = c1.iloc[1:].dropna(subset=["p_less"])["p_less"].to_numpy()
    if len(scen_p):
        order_p = np.argsort(scen_p)
        holm = np.empty_like(scen_p)
        m_ = len(scen_p)
        running = 0.0
        for i, oi in enumerate(order_p):
            running = max(running, min((m_ - i) * scen_p[oi], 1.0))
            holm[oi] = running
        c1["p_holm"] = np.nan
        c1.loc[c1.iloc[1:].dropna(subset=["p_less"]).index, "p_holm"] = holm
    print(c1.to_string(index=False), flush=True)

    c2_ok = bool((rdf["reject_rate_gated_clean"] < 0.30).all())
    c3 = rdf.groupby("scenario").agg(harm_uncond=("harm_rate_uncond", "mean"),
                                     harm_gated=("harm_rate_gated", "mean")).reset_index()
    try:
        p_c3 = stats.wilcoxon(rdf["harm_rate_gated"], rdf["harm_rate_uncond"],
                              alternative="less").pvalue
    except ValueError:
        p_c3 = 1.0
    print(f"\nC2 max_rej={rdf['reject_rate_gated_clean'].max():.2%} "
          f"({'OK' if c2_ok else 'FAIL'}) | C3 p={p_c3:.4g}", flush=True)
    print(c3.to_string(index=False), flush=True)

    cor = bdf_all[bdf_all["corrupt"]]
    if len(cor):
        print("\n污染批拒绝率：", cor.groupby("scenario").apply(
            lambda d: f"{(d['decision'] == 'reject').mean():.1%}",
            include_groups=False).to_dict(), flush=True)

    # 与步骤 3（无协议）对比泄漏乐观量
    prev = pd.read_csv(s2.ROOT / "results" / "step3_gate_runs.csv")
    cmp_ = rdf.merge(prev, on=["scenario", "seed"], suffixes=("_p4", "_p3"))
    leak = cmp_.groupby("scenario").agg(
        frozen_p3=("rmse_frozen_p3", "mean"), frozen_p4=("rmse_frozen_p4", "mean"),
        gated_p3=("rmse_gated_p3", "mean"), gated_p4=("rmse_gated_p4", "mean")).reset_index()
    print("\n=== 协议前后对比（RMSE 均值；p4-p3>0 = 协议更严格后性能下降=原乐观量）===",
          flush=True)
    print(leak.to_string(index=False), flush=True)

    c1.to_csv(s2.ROOT / "results" / "step4_gate_c1.csv", index=False)
    leak.to_csv(s2.ROOT / "results" / "step4_vs_step3.csv", index=False)
    summary = {"c1": c1.to_dict("records"), "c2_ok": c2_ok, "c3_p_less": float(p_c3),
               "c3_table": c3.to_dict("records"),
               "trusted": rdf.groupby("scenario")["trusted"].mean().to_dict(),
               "runtime_min": (time.time() - t0) / 60,
               "protocol": {"t0": str(T0.date()), "buffer_km": BUFFER_KM}}
    with open(s2.ROOT / "results" / "step4_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nruntime={summary['runtime_min']:.2f} min", flush=True)


if __name__ == "__main__":
    main()
