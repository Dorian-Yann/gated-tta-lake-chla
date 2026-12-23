# step18_blocklength_sensitivity.py — R3-m4：移动块 bootstrap 的块长敏感性（L=2/3/5）
# 复用 step18_recompute.py S10 的数据口径（step14 校准阈值 + 逐批 delta/gr），
# 同一随机种子与 B=2000，只扫块长，报告各段翻转概率与区间宽。
import pathlib
import numpy as np
import pandas as pd

RES = pathlib.Path("results")
TAU_C, KAPPA = 0.65, 0.40
B = 2000

runs = pd.read_csv(RES / "step4_gate_runs.csv")
cal = pd.read_csv(RES / "step14_calibrated_thresholds.csv")
dl = pd.read_csv(RES / "step14_batch_deltas.csv")

rows = []
for L in (2, 3, 5):
    rng = np.random.default_rng(20261221)
    for _, cr in cal.iterrows():
        sc, sd = cr["scenario"], int(cr["seed"])
        d = dl[(dl["scenario"] == sc) & (dl["seed"] == sd)].sort_values("batch")
        m = (d["fd"].to_numpy() > cr["t_drift"]) & (d["fd"].to_numpy() <= cr["t_reject"])
        deltas = d["delta_b"].to_numpy()[m]
        grs = d["gr"].to_numpy()[m]
        n_in = int(m.sum())
        if n_in < 5:
            continue
        ref = runs[(runs["scenario"] == sc) & (runs["seed"] == sd)].iloc[0]
        n_blk = int(np.ceil(n_in / L))
        starts = rng.integers(0, max(1, n_in - L + 1), size=(B, n_blk))
        coh_blk, gr_blk = [], []
        for b_ in range(B):
            ii = np.concatenate([np.arange(s_, s_ + L) for s_ in starts[b_]])[:n_in]
            dd = deltas[ii]
            coh_blk.append(abs(dd.mean()) / (np.abs(dd).mean() + 1e-12))
            gr_blk.append(float(np.median(grs[ii])))
        coh_blk = np.array(coh_blk)
        gr_blk = np.array(gr_blk)
        tr_blk = (coh_blk < TAU_C) & (gr_blk >= KAPPA)
        rows.append({
            "L": L, "scenario": sc, "seed": sd,
            "trusted": bool(ref["trusted"]),
            "blk_p_verdict_flip": float((tr_blk != bool(ref["trusted"])).mean()),
            "blk_coh_width": float(np.quantile(coh_blk, 0.975) - np.quantile(coh_blk, 0.025))})

out = pd.DataFrame(rows)
out.to_csv(RES / "step18_blocklength_sensitivity.csv", index=False)
print("=== 受信段翻转概率（按 L） ===")
t = out[out.trusted].pivot_table(index=["scenario", "seed"], columns="L",
                                 values="blk_p_verdict_flip")
print(t.round(4).to_string())
print()
print("=== 汇总：受信段翻转概率范围与中位区间宽 ===")
for L in (2, 3, 5):
    d = out[(out.L == L) & out.trusted]
    print("L=%d: flip %.3f-%.3f | median width %.3f" % (
        L, d.blk_p_verdict_flip.min(), d.blk_p_verdict_flip.max(), d.blk_coh_width.median()))
print()
print("=== 全 20 段：翻转概率>5% 的段数（按 L） ===")
for L in (2, 3, 5):
    d = out[out.L == L]
    print("L=%d: %d/20" % (L, int((d.blk_p_verdict_flip > 0.05).sum())))
