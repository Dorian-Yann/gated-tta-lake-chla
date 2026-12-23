# step18_calib_mc.py — R3-m7：校准分位数的 Monte Carlo 标准误
# 对 4 场景 × seed 0，重跑 conformal_calibrate 的 FD 计算 R=40 次（同模型、同数据、
# 仅换 rng），报告 t_drift(q90) 与 t_reject(q25) 的 MC 标准差，并与跨段散布对照。
import sys, time, pathlib
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import step2_nn_tta as s2
from step18_variants import load_data
from step4_protocol import buffered_val_split
from step3_gate import conformal_calibrate

RES = pathlib.Path("results")
R = 40
rows = []
t0 = time.time()
scenarios, coord = load_data("baseline")
for sc, (Xs, ys, Xt, yt, sites_s, bands_s, bands_t, sites_t, dates_t) in scenarios.items():
    seed = 0
    val_sites, drop_sites = buffered_val_split(sites_s, coord["lat"], coord["lon"], seed)
    keep = ~np.isin(sites_s, list(drop_sites))
    model, scaler, n_ep = s2.train_source(Xs[keep], ys[keep], sites_s[keep],
                                          seed, bands_s[keep], forced_val_sites=val_sites)
    is_val = np.isin(sites_s[keep], list(val_sites))
    z_src = s2.latent(model, Xs[keep], scaler)
    if len(z_src) > 2000:
        z_src = z_src[np.random.default_rng(seed).choice(len(z_src), 2000, replace=False)]
    td, tr = [], []
    for rep in range(R):
        rng = np.random.default_rng(7000 + rep)
        cal = conformal_calibrate(model, scaler, Xs[keep][is_val], bands_s[keep][is_val],
                                  z_src, rng)
        td.append(cal["t_drift"]); tr.append(cal["t_reject"])
    td, tr = np.array(td), np.array(tr)
    rows.append({"scenario": sc, "seed": seed,
                 "t_drift_mean": td.mean(), "t_drift_mc_sd": td.std(ddof=1),
                 "t_reject_mean": tr.mean(), "t_reject_mc_sd": tr.std(ddof=1)})
    print("%s: t_drift %.3f±%.4f (MC sd), t_reject %.3f±%.4f (%.0fs)" % (
        sc, td.mean(), td.std(ddof=1), tr.mean(), tr.std(ddof=1), time.time() - t0), flush=True)
pd.DataFrame(rows).to_csv(RES / "step18_calib_mc.csv", index=False)
print("对照：t_drift 跨 20 段散布 [0.14, 0.51]（正文）")
