# -*- coding: utf-8 -*-
"""
消融实验（Tab 4）：从步骤 4 批次级 CSV 回放门控逻辑，无需重训。
臂：完整门控 / 仅相干性 / 仅增益解释率 / 无拒绝态 / 无信任层（=无条件适应对照）；
网格：τ_c ∈ {0.50,...,0.80}，κ ∈ {0.30,...,0.50}。
输出：results/step5_ablation.csv、step5_ablation_grid.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
HARM_DELTA = 0.02

b = pd.read_csv(RES / "step4_gate_batches.csv")
r = pd.read_csv(RES / "step4_gate_runs.csv")
seg = r.set_index(["scenario", "seed"])[["coherence", "seg_gain_ratio"]]


def replay(tau_c, kappa, use_coh=True, use_gr=True, use_reject=True, ungated=False):
    """ungated=True → 真正的无条件适应：accept 态也执行适应（2026-12-21 第三轮审稿
    R1-M4 更正；旧实现把 accept 态保留为冻结，使该臂并非无条件适应，害率被低估）。"""
    rows = []
    for (sc, seed), g in b.groupby(["scenario", "seed"]):
        coh, gr = seg.loc[(sc, seed)]
        trusted = ((coh < tau_c) if use_coh else True) and \
                  ((gr >= kappa) if use_gr else True)
        clean = g[~g["corrupt"]]
        for _, row in clean.iterrows():
            if use_reject and row["decision"] == "reject":
                continue
            if ungated:
                pred_rmse, base = row["rmse_uncond"], "adapt"
            elif row["decision"] == "accept":
                pred_rmse, base = row["rmse_frozen"], "accept"
            elif trusted:
                pred_rmse, base = row["rmse_uncond"], "adapt"
            else:
                pred_rmse, base = row["rmse_frozen"], "frozen"
            rows.append({"scenario": sc, "seed": seed, "n": row["n"],
                         "rmse": pred_rmse, "harm": pred_rmse - row["rmse_frozen"] > HARM_DELTA,
                         "trusted": trusted, "base": base,
                         "rejected": bool(use_reject and row["decision"] == "reject")})
    d = pd.DataFrame(rows)
    w = np.repeat(d["rmse"].to_numpy() ** 2, d["n"].to_numpy())
    return {"rmse": float(np.sqrt(w.mean())),
            "harm_rate": float(d["harm"].mean()),
            "n_trusted": int(d.groupby(["scenario", "seed"])["trusted"].first().sum()),
            "n_batches": int(len(d)),
            "reject_rate": float(d.groupby(["scenario", "seed"])["rejected"]
                                 .mean().mean() if use_reject else 0.0)}


arms = {
    "full (τ_c=0.65, κ=0.4)": dict(tau_c=0.65, kappa=0.4),
    "coherence-only": dict(tau_c=0.65, kappa=0.4, use_gr=False),
    "gain-ratio-only": dict(tau_c=0.65, kappa=0.4, use_coh=False),
    "no-reject-state": dict(tau_c=0.65, kappa=0.4, use_reject=False),
    "no-trust-layer (accept kept)": dict(tau_c=2.0, kappa=-1.0, use_coh=False, use_gr=False),
    "true ungated": dict(tau_c=2.0, kappa=-1.0, use_coh=False, use_gr=False, ungated=True),
    "frozen-only": dict(tau_c=-1.0, kappa=2.0),
}
rows = [{"arm": k, **replay(**v)} for k, v in arms.items()]
a = pd.DataFrame(rows)
print(a.to_string(index=False))
a.to_csv(RES / "step5_ablation.csv", index=False)

grid = []
for tc in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
    for kp in [0.30, 0.35, 0.40, 0.45, 0.50]:
        grid.append({"tau_c": tc, "kappa": kp, **replay(tc, kp)})
g = pd.DataFrame(grid)
g.to_csv(RES / "step5_ablation_grid.csv", index=False)
print("\n网格（rmse / harm / n_trusted）：")
for _, x in g.iterrows():
    print(f"τ_c={x['tau_c']:.2f} κ={x['kappa']:.2f}  rmse={x['rmse']:.4f} "
          f"harm={x['harm_rate']:.1%} trusted={x['n_trusted']}")
