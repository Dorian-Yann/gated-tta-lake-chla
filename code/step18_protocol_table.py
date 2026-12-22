# -*- coding: utf-8 -*-
"""协议变体汇总表（covered-clean 批加权口径，与正文 Table 3/4 一致）。
主协议一行取自 step18_var_core_runs.csv 的 adabn 配置（即 step4 复算）。
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

RES = "results"
TAU = np.round(np.arange(0.30, 0.901, 0.005), 3)
KAP = np.round(np.arange(0.10, 0.701, 0.005), 3)


def cp_upper(x, n, alpha=0.05):
    if n == 0:
        return np.nan
    return 1.0 if x >= n else float(stats.beta.ppf(1 - alpha, x + 1, n - x))


def wrmse(d, col):
    d2 = d.dropna(subset=[col])
    w = np.repeat(d2[col].to_numpy() ** 2, d2["n"].to_numpy())
    return float(np.sqrt(w.mean())) if len(w) else np.nan


def feasible(r):
    coh = r.coherence.to_numpy()
    gr = r.seg_gain_ratio.to_numpy()
    harmful = (r.harm_rate_uncond > 0).to_numpy()
    benef = (~harmful) & (r.rmse_uncond < r.rmse_frozen).to_numpy()
    trusted = (coh[:, None, None] < TAU[None, :, None]) & (gr[:, None, None] >= KAP[None, None, :])
    return (~(trusted & harmful[:, None, None]).any(0)) & (trusted & benef[:, None, None]).any(0)


srcs = {"main": pd.read_csv(f"{RES}/step18_var_core_runs.csv").query("config == 'adabn'")}
ORDER = ["main", "date_sorted", "site_blocked", "src_sizematched", "sensor_lc0809",
         "nvalid13", "nvalid20", "tier2_drop", "b8a", "calib_bs64"]
for v in ORDER[1:]:
    f = f"{RES}/step18_var_{v}_runs.csv"
    if os.path.exists(f):
        srcs[v] = pd.read_csv(f)

rows = []
for v in ORDER:
    if v not in srcs:
        continue
    r = srcs[v]
    if v == "main":
        b = pd.read_csv(f"{RES}/step18_var_core_batches.csv").query("config == 'adabn'")
    else:
        b = pd.read_csv(f"{RES}/step18_var_{v}_batches.csv")
    cl = b[~b.corrupt]
    cov = cl[cl.decision != "reject"]
    tr = r[r.trusted]
    trk = set(zip(tr.scenario, tr.seed))
    covt = cov[[(s, sd) in trk for s, sd in zip(cov.scenario, cov.seed)]]
    F = feasible(r)
    i65 = int(np.argmin(abs(TAU - 0.65))); k40 = int(np.argmin(abs(KAP - 0.40)))
    taus_ok = TAU[F[:, k40]]; kaps_ok = KAP[F[i65, :]]
    rows.append(dict(
        variant=v, seg=len(r), trusted=int(r.trusted.sum()),
        cov=len(cov), harm_un=int(cov.harm_uncond.sum()), harm_gt=int(cov.harm_gated.sum()),
        harm_gt_pct=100.0 * cov.harm_gated.sum() / len(cov),
        cp=cp_upper(int(cov.harm_gated.sum()), len(cov)),
        tr_cov=len(covt), tr_harm=int(covt.harm_gated.sum()),
        tr_seg_harm=int((tr.harm_rate_gated > 0).sum()),
        rmse_fr=wrmse(cov, "rmse_frozen"), rmse_un=wrmse(cov, "rmse_uncond"),
        rmse_gt=wrmse(cov, "rmse_gated"),
        feas_cells=int(F.sum()),
        adopted_feasible=bool(F[i65, k40]),
        tau_at_k40=(f"{taus_ok.min():.3f}-{taus_ok.max():.3f}" if len(taus_ok) else "none"),
        kap_at_t65=(f"{kaps_ok.min():.3f}-{kaps_ok.max():.3f}" if len(kaps_ok) else "none"),
        n_src=r.n_src.mean(), site_drop=r.n_siteblock_drop.mean(),
    ))

S = pd.DataFrame(rows)
pd.set_option("display.width", 300)
print(S.round(4).to_string(index=False))
S.to_csv(f"{RES}/step18_protocol_table.csv", index=False)
print("\nsaved results/step18_protocol_table.csv")
