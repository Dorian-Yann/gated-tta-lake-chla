import pandas as pd, numpy as np, os
from scipy import stats
R = "results"
pd.set_option("display.width", 260)

def cp_upper(x, n, alpha=0.05):
    if n == 0: return np.nan
    if x >= n: return 1.0
    return float(stats.beta.ppf(1 - alpha, x + 1, n - x))

def rule3(n):
    return 3.0 / n if n else np.nan

rows = []
for v in ["date_sorted", "site_blocked", "sensor_lc0809", "nvalid13", "nvalid20",
          "tier2_drop", "b8a", "calib_bs64", "src_subsample_0.592"]:
    fb = os.path.join(R, f"step18_var_{v}_batches.csv")
    fr = os.path.join(R, f"step18_var_{v}_runs.csv")
    if not (os.path.exists(fb) and os.path.exists(fr)):
        continue
    b = pd.read_csv(fb); r = pd.read_csv(fr)
    cl = b[~b.corrupt]
    cov = cl[cl.decision != "reject"]          # 门控给出预测的批（step4 的 covered 口径）
    tr = r[r.trusted]; trk = set(zip(tr.scenario, tr.seed))
    covt = cov[[(s, sd) in trk for s, sd in zip(cov.scenario, cov.seed)]]
    clt  = cl[[(s, sd) in trk for s, sd in zip(cl.scenario, cl.seed)]]
    def w(d, c):
        d2 = d.dropna(subset=[c]); ww = np.repeat(d2[c].to_numpy()**2, d2.n.to_numpy())
        return float(np.sqrt(ww.mean())) if len(ww) else np.nan
    rows.append(dict(
        variant=v, n_seg=len(r), n_trusted=int(r.trusted.sum()),
        clean_batches=len(cl), covered=len(cov),
        harm_gt=int(cov.harm_gated.sum()), harm_un=int(cov.harm_uncond.sum()),
        cp_gt=cp_upper(int(cov.harm_gated.sum()), len(cov)),
        r3_gt=rule3(len(cov)),
        tr_cov=len(covt), tr_harm_gt=int(covt.harm_gated.sum()),
        tr_harm_un=int(clt.harm_uncond.sum()),
        cp_tr=cp_upper(int(covt.harm_gated.sum()), len(covt)),
        tr_seg_harm=int((tr.harm_rate_gated > 0).sum()),
        tr_seg_un=int((tr.harm_rate_uncond > 0).sum()),
        rmse_fr=w(cl, "rmse_frozen"), rmse_un=w(cl, "rmse_uncond"), rmse_gt=w(cl, "rmse_gated"),
        adapt=int((cl.decision == "adapt").sum()), rej=int((cl.decision == "reject").sum()),
        acc_untr=int((cl.decision == "accept_untrusted").sum()),
        n_src_mean=r.n_src.mean(), siteblock_drop=r.n_siteblock_drop.mean(),
    ))
S = pd.DataFrame(rows)
print(S.round(4).to_string(index=False))
S.to_csv(os.path.join(R, "step18_protocol_summary.csv"), index=False)
print("\nsaved results/step18_protocol_summary.csv")
