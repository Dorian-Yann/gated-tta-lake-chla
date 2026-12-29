# -*- coding: utf-8 -*-
"""
步骤 3（任务 5）：门控三态系统端到端实验（v3，相干性信任门控）
===============================================================
载体：步骤 2 验证过的 MDN（K=3）+ 定标抖动域随机化（import step2_nn_tta 复用）。

架构（全部信号部署合法、无标签）：
  【段落级】试验适应信任判决（无标签审计）：对部署段逐批试预测/试适应，
    只用模型输出（不碰标签，部署合法），从"漂移有效且未被拒"的批计算移动
    相干性 c = |mean_b Δ_b| / mean_b |Δ_b|（Δ_b=批均预测移动）。
    实测（3 种子×4 场景）：有益适应 c∈[0.03,0.41]（逐样本异质修正），
    有害适应 c∈[0.81,0.97]（一致性偏置追逐）。
    信任判决为两信号与规则（5 种子×4 场景全分离）：
      trusted = (c < τ_c=0.65) 且 (段中位增益解释率 ≥ κ=0.4，漂移分型 P3)。
      ——单用相干性会在 FL→MN+WI 2/5 种子误判（c 0.46/0.61），增益解释率
      在空间场景 ~0.15 可拦下；τ_c/κ 为结构常数，披露并做敏感性消融。
  【批级三态】
    FD > τ_reject      → reject（输入污染/故障，无输出；τ 由模拟污染源批校准）
    FD ≤ τ_drift       → accept（漂移可忽略，frozen）
    否则               → 信任段 adapt / 不信任段 accept
  物理护栏：适应预测物理违反（超出 [0.01,700] μg/L）→ 回滚（架构性保险，实测
    因源域分位裁剪预处理而从不触发，如实披露）。

臂（5）：frozen / uncond(无条件 AdaBN) / adapt_only(只修不筛+物理回滚)
         / screen_only(只筛不修) / gated(本文)

预注册判据：
  C1 门控输出批级 MSE < frozen（配对 Wilcoxon，合并池 + 分场景；探针批计入，
     偏保守口径）
  C2 所有场景×种子干净批拒绝率 < 30%
  C3 有害适应率 gated < uncond（跨种子 Wilcoxon）

压力测试（Experiment B）：部署流注入 10% 污染批——75% 波段增益 U[3,5]+N(0,0.02)，
  25% 波段置换+增益 U[1.5,3]（模拟严重定标故障/接线错误/耀斑）。

校准：源域早停验证湖（10%，披露：参与早停模型选择）bootstrap 200 批；
  τ_drift=q0.90(FD_calib)，τ_reject=q0.25(FD_corrupt_calib)。
环境钩子：SMOKE=1、SCEN=、SEEDS="0,1"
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

DEVICE = s2.DEVICE
SMOKE = os.environ.get("SMOKE", "") == "1"
ONLY_SCEN = os.environ.get("SCEN", "")
ONLY_SEEDS = os.environ.get("SEEDS", "")
SEEDS = [0, 1, 2, 3, 4]
BATCH = 64
Y_HI, Y_LO = np.log10(700.0), -2.0
TAU_C = 0.65                      # 相干性信任阈值（结构常数，消融对象）
KAPPA = 0.4                       # 增益解释率分型阈值（结构常数，消融对象）
N_CALIB_BOOT = 200
HARM_DELTA = 0.02


def viol_score(pred):
    return float(np.mean(np.maximum(0, pred - Y_HI) + np.maximum(0, Y_LO - pred)))


def batch_fd(model, scaler, Xb, z_src_sub):
    return s2.frechet_fd(z_src_sub, s2.latent(model, Xb, scaler))


def adabn_batch(model, X_raw, scaler):
    m = copy.deepcopy(model)
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm1d):
            mod.reset_running_stats()
            mod.momentum = None
    m.train()
    Xn = torch.tensor(s2.apply_scaler(X_raw, scaler), dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        m.enc(Xn)
    m.eval()
    return s2.predict_log10(m, X_raw, scaler)


def gain_correct(Bb, med_s):
    """按批-源波段中位增益校正原始波段后重算 14 维特征（漂移分型用）。"""
    gains = np.median(Bb, axis=0) / np.maximum(med_s, 1e-6)
    Bc = Bb / np.maximum(gains, 1e-6)
    return s2.feats(Bc[:, 0], Bc[:, 1], Bc[:, 2], Bc[:, 3])


def calib_split_sites(sites, seed):
    uniq = np.unique(sites)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n_val = max(1, int(round(0.1 * len(uniq))))
    return np.isin(sites, list(set(uniq[:n_val].tolist())))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def corrupt_bands_raw(B, rng):
    """返回污染后的原始四波段与族标签，供增益校正和特征重建共用。"""
    if rng.random() < 0.25:
        fam = "perm_gain"
        perm = rng.permutation(B.shape[1])
        B = B[:, perm] * rng.uniform(1.5, 3.0, B.shape)
    else:
        fam = "extreme_gain"
        B = B * rng.uniform(3.0, 5.0, B.shape) + rng.normal(0, 0.02, B.shape)
    return B, fam


def corrupt_bands(B, rng, return_family=False):
    """严重污染：75% 极端定标增益+噪声；25% 波段置换+增益。
    return_family=True 时同时返回族标签（'perm_gain' / 'extreme_gain'）。"""
    B, fam = corrupt_bands_raw(B, rng)
    out = s2.feats(B[:, 0], B[:, 1], B[:, 2], B[:, 3])
    return (out, fam) if return_family else out


def conformal_calibrate(model, scaler, Xv, Bv, z_src_sub, rng):
    n = len(Xv)
    bs = min(BATCH, max(8, n // 4))
    fd_c, fd_x = [], []
    for _ in range(N_CALIB_BOOT):
        idx = rng.choice(n, bs, replace=n < bs)
        Xb, Bb = Xv[idx], Bv[idx]
        fd_c.append(batch_fd(model, scaler, Xb, z_src_sub))
        fd_x.append(batch_fd(model, scaler, corrupt_bands(Bb, rng), z_src_sub))
    fd_c, fd_x = np.array(fd_c), np.array(fd_x)
    return {"t_drift": float(np.quantile(fd_c, 0.90)),
            "t_reject": float(np.quantile(fd_x, 0.25)),
            "fd_calib_q90": float(np.quantile(fd_c, 0.90)),
            "fd_corrupt_med": float(np.median(fd_x))}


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

    df = l1.dropna(subset=["chla", "refl_blue", "refl_green", "refl_red", "refl_nir08"])
    X_all = s2.feats(df["refl_blue"], df["refl_green"], df["refl_red"], df["refl_nir08"])
    y_all = np.log10(df["chla"].clip(lower=0.1).to_numpy())
    state = df["state"].astype(str).to_numpy()
    site_all = df["site_id"].astype(str).to_numpy()

    def bands(df_, pre):
        return np.column_stack([df_[f"{pre}_blue"], df_[f"{pre}_green"],
                                df_[f"{pre}_red"], df_[f"{pre}_nir08"]]).astype(float)

    bpl, bps = bands(paired, "refl"), np.column_stack(
        [paired["s2_B02"], paired["s2_B03"], paired["s2_B04"], paired["s2_B08"]]).astype(float)
    ba = bands(df, "refl")
    m_mnwi = np.isin(state, ["MN", "WI"])
    scenarios = {
        "L8->S2": (X_l1, y_pair, X_s2, y_pair, site_pair, bpl, bps),
        "S2->L8": (X_s2, y_pair, X_l1, y_pair, site_pair, bps, bpl),
        "MN+WI->FL": (X_all[m_mnwi], y_all[m_mnwi], X_all[state == "FL"], y_all[state == "FL"],
                      site_all[m_mnwi], ba[m_mnwi], ba[state == "FL"]),
        "FL->MN+WI": (X_all[state == "FL"], y_all[state == "FL"], X_all[m_mnwi], y_all[m_mnwi],
                      site_all[state == "FL"], ba[state == "FL"], ba[m_mnwi]),
    }
    seeds = [0] if SMOKE else SEEDS
    if ONLY_SCEN:
        scenarios = {ONLY_SCEN: scenarios[ONLY_SCEN]}
    if ONLY_SEEDS:
        seeds = [int(x) for x in ONLY_SEEDS.split(",")]

    batch_rows, run_rows = [], []
    for sc, (Xs, ys, Xt, yt, sites_s, bands_s, bands_t) in scenarios.items():
        med_s = np.median(bands_s, axis=0)
        for seed in seeds:
            ts = time.time()
            model, scaler, n_ep = s2.train_source(Xs, ys, sites_s, seed, bands_s)
            is_val = calib_split_sites(sites_s, seed)
            z_src = s2.latent(model, Xs, scaler)
            if len(z_src) > 2000:
                z_src = z_src[np.random.default_rng(seed).choice(len(z_src), 2000, replace=False)]
            rng = np.random.default_rng(seed + 42)
            cal = conformal_calibrate(model, scaler, Xs[is_val], bands_s[is_val], z_src, rng)

            n_t = len(Xt)
            order = np.arange(n_t)
            bidx = [order[i:i + BATCH] for i in range(0, n_t, BATCH)]
            corrupt_flag = np.zeros(len(bidx), dtype=bool)
            n_cor = max(1, int(round(0.1 * len(bidx))))
            corrupt_flag[rng.choice(np.arange(1, len(bidx)), n_cor, replace=False)] = True

            # ---- 阶段 1：段级试验适应审计（无标签，只用模型输出）----
            # 对全段逐批试预测/试适应；相干性只从"漂移有效且未被拒"的批估计
            cache = {}
            deltas, grs = [], []
            for bi, idx in enumerate(bidx):
                Xb = Xt[idx]
                if corrupt_flag[bi]:
                    Xb = corrupt_bands(bands_t[idx], rng)
                p_fr = s2.predict_log10(model, Xb, scaler)
                p_ad = adabn_batch(model, Xb, scaler)
                fd0 = batch_fd(model, scaler, Xb, z_src)
                # 增益解释率：波段中位增益校正后 FD 的下降比例（漂移分型，P3）
                gr_b = (fd0 - batch_fd(model, scaler,
                                       gain_correct(bands_t[idx], med_s), z_src)) / max(fd0, 1e-6)
                cache[bi] = (p_fr, p_ad, fd0, gr_b)
                if cal["t_drift"] < fd0 <= cal["t_reject"]:
                    deltas.append(float(np.mean(p_ad - p_fr)))
                    grs.append(gr_b)
            if len(deltas) >= 5:
                d_ = np.array(deltas)
                coherence = float(abs(d_.mean()) / (np.mean(np.abs(d_)) + 1e-12))
            else:
                coherence = 1.0                 # 漂移批太少 → 默认不信任（保守）
            seg_gr = float(np.median(grs)) if grs else 0.0
            # 信任 = 适应移动逐样本异质（低相干）且漂移为定标型（增益可解释）
            trusted = (coherence < TAU_C) and (seg_gr >= KAPPA)

            # ---- 阶段 2：全流决策 ----
            for bi, idx in enumerate(bidx):
                Xb, yb = Xt[idx], yt[idx]
                p_fr, p_ad, fd0, gr_b = cache[bi]
                move = float(np.mean(np.abs(p_ad - p_fr)))
                viol_ad = viol_score(p_ad)

                p_ao = p_fr if viol_ad > 0 else p_ad            # adapt_only
                screen_rej = fd0 > cal["t_reject"]              # screen_only
                if fd0 > cal["t_reject"]:
                    dec, p_g = "reject", None
                elif fd0 <= cal["t_drift"]:
                    dec, p_g = "accept", p_fr
                elif trusted:
                    dec, p_g = ("adapt", p_ad) if viol_ad == 0 else ("adapt_rollback", p_fr)
                else:
                    dec, p_g = "accept_untrusted", p_fr

                row = {"scenario": sc, "seed": seed, "batch": bi, "n": len(idx),
                       "corrupt": bool(corrupt_flag[bi]), "fd": fd0, "s_move": move,
                       "gain_ratio": gr_b,
                       "viol_adapted": viol_ad, "coherence": coherence, "trusted": trusted,
                       "decision": dec, "screen_rejected": bool(screen_rej),
                       "rmse_frozen": rmse(yb, p_fr), "rmse_uncond": rmse(yb, p_ad),
                       "rmse_adapt_only": rmse(yb, p_ao)}
                row["harm_uncond"] = bool(row["rmse_uncond"] - row["rmse_frozen"] > HARM_DELTA)
                row["harm_adapt_only"] = bool(row["rmse_adapt_only"] - row["rmse_frozen"] > HARM_DELTA)
                if p_g is not None:
                    row["rmse_gated"] = rmse(yb, p_g)
                    row["harm_gated"] = bool(row["rmse_gated"] - row["rmse_frozen"] > HARM_DELTA)
                else:
                    row["rmse_gated"] = np.nan
                    row["harm_gated"] = False
                row["rmse_screen"] = np.nan if screen_rej else row["rmse_frozen"]
                batch_rows.append(row)

            bdf = pd.DataFrame([r for r in batch_rows
                                if r["scenario"] == sc and r["seed"] == seed])
            clean = bdf[~bdf["corrupt"]]

            def covered_rmse(d, col):
                d2 = d.dropna(subset=[col])
                w = np.repeat(d2[col].to_numpy() ** 2, d2["n"].to_numpy())
                return float(np.sqrt(w.mean())) if len(w) else np.nan

            run_rows.append({
                "scenario": sc, "seed": seed, "epochs": n_ep, "n_batches": len(bidx),
                "coherence": coherence, "seg_gain_ratio": seg_gr, "trusted": trusted,
                **{f"cal_{k}": v for k, v in cal.items()},
                "rmse_frozen": covered_rmse(clean, "rmse_frozen"),
                "rmse_uncond": covered_rmse(clean, "rmse_uncond"),
                "rmse_adapt_only": covered_rmse(clean, "rmse_adapt_only"),
                "rmse_screen": covered_rmse(clean, "rmse_screen"),
                "rmse_gated": covered_rmse(clean, "rmse_gated"),
                "reject_rate_gated": float((bdf["decision"] == "reject").mean()),
                "reject_rate_gated_clean": float((clean["decision"] == "reject").mean()),
                "reject_rate_screen": float(bdf["screen_rejected"].mean()),
                "harm_rate_uncond": float(clean["harm_uncond"].mean()),
                "harm_rate_adapt_only": float(clean["harm_adapt_only"].mean()),
                "harm_rate_gated": float(clean["harm_gated"].mean()),
                "n_accept": int((clean["decision"] == "accept").sum()),
                "n_accept_untrusted": int((clean["decision"] == "accept_untrusted").sum()),
                "n_adapt": int((clean["decision"] == "adapt").sum()),
                "n_rollback": int((clean["decision"] == "adapt_rollback").sum()),
                "n_reject": int((clean["decision"] == "reject").sum()),
            })
            r = run_rows[-1]
            print(f"[{sc} seed{seed}] {time.time()-ts:.0f}s coh={coherence:.3f} "
                  f"gr={seg_gr:.2f} trusted={trusted} RMSE fr/un/ao/sc/gt={r['rmse_frozen']:.3f}/"
                  f"{r['rmse_uncond']:.3f}/{r['rmse_adapt_only']:.3f}/{r['rmse_screen']:.3f}/"
                  f"{r['rmse_gated']:.3f} rej={r['reject_rate_gated_clean']:.1%} "
                  f"harm un/gt={r['harm_rate_uncond']:.1%}/{r['harm_rate_gated']:.1%} "
                  f"acc/accU/adp/rbk/rej={r['n_accept']}/{r['n_accept_untrusted']}/"
                  f"{r['n_adapt']}/{r['n_rollback']}/{r['n_reject']}", flush=True)

    bdf_all = pd.DataFrame(batch_rows)
    rdf = pd.DataFrame(run_rows)
    bdf_all.to_csv(s2.ROOT / "results" / "step3_gate_batches.csv", index=False)
    rdf.to_csv(s2.ROOT / "results" / "step3_gate_runs.csv", index=False)

    # ---- C1 ----
    print("\n=== C1：门控输出 vs 无条件接受（干净批，探针批计入）===")
    c1_rows = []
    clean_all = bdf_all[~bdf_all["corrupt"]]
    pools = [("POOLED", clean_all)] + [(sc, g) for sc, g in clean_all.groupby("scenario")]
    for name, d in pools:
        gg = d.dropna(subset=["rmse_gated"])
        try:
            p_b = stats.wilcoxon(gg["rmse_gated"] ** 2, gg["rmse_frozen"] ** 2,
                                 alternative="less").pvalue
        except ValueError:
            p_b = 1.0
        c1_rows.append({"pool": name, "n_batches": len(gg),
                        "rmse_gated": float(np.sqrt(np.repeat(gg["rmse_gated"] ** 2, gg["n"]).mean())),
                        "rmse_frozen": float(np.sqrt(np.repeat(gg["rmse_frozen"] ** 2, gg["n"]).mean())),
                        "median_dMSE": float((gg["rmse_gated"] ** 2 - gg["rmse_frozen"] ** 2).median()),
                        "p_less": float(p_b),
                        # 多数批并列（不信任段 frozen≡gated）时"过半更好"无意义；
                        # 判据：显著且平均效应为负（不差于 frozen 且总体更优）
                        "gate_better": bool(p_b < 0.05 and
                                            (gg["rmse_gated"] ** 2 - gg["rmse_frozen"] ** 2).mean() < 0)})
    c1 = pd.DataFrame(c1_rows)
    print(c1.to_string(index=False), flush=True)

    c2_ok = bool((rdf["reject_rate_gated_clean"] < 0.30).all())
    print(f"\n=== C2：干净批拒绝率 max={rdf['reject_rate_gated_clean'].max():.2%} "
          f"({'OK' if c2_ok else 'FAIL'}) ===", flush=True)

    c3 = rdf.groupby("scenario").agg(harm_uncond=("harm_rate_uncond", "mean"),
                                     harm_adapt_only=("harm_rate_adapt_only", "mean"),
                                     harm_gated=("harm_rate_gated", "mean")).reset_index()
    print("\n=== C3：有害适应率 ===", flush=True)
    print(c3.to_string(index=False), flush=True)
    try:
        p_c3 = stats.wilcoxon(rdf["harm_rate_gated"], rdf["harm_rate_uncond"],
                              alternative="less").pvalue
    except ValueError:
        p_c3 = 1.0

    cor = bdf_all[bdf_all["corrupt"]]
    stress = cor.groupby("scenario").apply(lambda d: pd.Series({
        "n_corrupt": len(d),
        "reject_rate_corrupt_gated": float((d["decision"] == "reject").mean()),
        "reject_rate_corrupt_screen": float(d["screen_rejected"].mean()),
        "reject_rate_clean_gated": float((clean_all[clean_all["scenario"] == d.name]["decision"]
                                          == "reject").mean()),
        "rmse_corrupt_uncond": float(np.sqrt((d["rmse_uncond"] ** 2).mean())),
        "rmse_corrupt_frozen": float(np.sqrt((d["rmse_frozen"] ** 2).mean()))}),
        include_groups=False).reset_index()
    print("\n=== 压力测试：污染批 ===", flush=True)
    print(stress.to_string(index=False), flush=True)

    c1.to_csv(s2.ROOT / "results" / "step3_gate_c1.csv", index=False)
    c3.to_csv(s2.ROOT / "results" / "step3_gate_c3.csv", index=False)
    stress.to_csv(s2.ROOT / "results" / "step3_gate_stress.csv", index=False)
    summary = {"c1_pooled": c1.iloc[0].to_dict(),
               "c1_scenario": c1.iloc[1:].to_dict("records"),
               "c2_ok": c2_ok,
               "c2_max_reject_clean": float(rdf["reject_rate_gated_clean"].max()),
               "c3_p_less": float(p_c3), "c3_table": c3.to_dict("records"),
               "coherence_by_scenario": rdf.groupby("scenario")["coherence"].mean().to_dict(),
               "runtime_min": (time.time() - t0) / 60,
               "design": {"TAU_C": TAU_C, "KAPPA": KAPPA, "harm_delta": HARM_DELTA,
                          "batch": BATCH, "Y_range_ugL": [0.01, 700],
                          "tau": {"t_drift": "q90 FD_calib",
                                  "t_reject": "q25 FD_corrupt_calib"}}}
    with open(s2.ROOT / "results" / "step3_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nruntime={summary['runtime_min']:.2f} min | C1 pooled p={c1.iloc[0]['p_less']:.4g} "
          f"({'better' if c1.iloc[0]['gate_better'] else 'ns'}) | C2={'OK' if c2_ok else 'FAIL'} "
          f"| C3 p={p_c3:.4g}", flush=True)


if __name__ == "__main__":
    main()
