# -*- coding: utf-8 -*-
"""
步骤 18t（第三轮审稿 R3-m1 / R1-m10 / R3-m8，2026-12-21）：阈值重推的补算
========================================================================
  T1 R3-m1  采纳点 (0.65, 0.4) 自身的裕度（原文把可行域最大裕度归给了采纳点）
  T2 R1-m10 可行域内最大裕度点的个数（平局）与另一种平局规则下的导出点
  T3 R3-m8  段级「有害」定义的敏感性：any-harm（现行）与 harm≥10% 两种口径下
            重跑留一种子重推，报告留出折是否仍不信任有害段
输出：results/step18_threshold_*.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step7_threshold_loso import feasible, TAU_GRID, KAP_GRID, ADOPTED  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
pd.set_option("display.width", 220)


def margins(dev, taus, kaps):
    """与 step7.max_margin_point 同式的逐格裕度矩阵（seg 聚合后的最小裕度）。"""
    c_all = dev["coherence"].to_numpy()
    g_all = dev["seg_gain_ratio"].to_numpy()
    harm = dev["harmful"].to_numpy()
    T = taus[None, :, None]
    K = kaps[None, None, :]
    dc = np.where(harm[:, None, None], c_all[:, None, None] - T, T - c_all[:, None, None])
    dg = np.where(harm[:, None, None], K - g_all[:, None, None], g_all[:, None, None] - K)
    m = np.where(harm[:, None, None], np.maximum(dc, dg), np.minimum(dc, dg))
    return m.min(axis=0)          # τ × κ


def main():
    df = pd.read_csv(RES / "step4_gate_runs.csv")
    df["harm_any"] = df["harm_rate_uncond"] > 0
    df["harm_10"] = df["harm_rate_uncond"] >= 0.10
    df["beneficial"] = (~df["harm_any"]) & (df["rmse_uncond"] < df["rmse_frozen"])

    # ---------- T1/T2：全数据与各折的裕度归属 ----------
    rows = []
    for tag, dev in [("full(20)", df)] + [(f"fold_seed{s}", df[df["seed"] != s])
                                          for s in sorted(df["seed"].unique())]:
        dev = dev.reset_index(drop=True)
        dev = dev.assign(harmful=dev["harm_any"])
        feas, _ = feasible(dev, TAU_GRID, KAP_GRID)
        M = margins(dev, TAU_GRID, KAP_GRID)
        Mf = np.where(feas, M, -np.inf)
        best_m = float(Mf.max())
        n_tie = int(np.sum(np.isclose(Mf, best_m, rtol=0, atol=1e-12)))
        ia = (int(np.argmin(np.abs(TAU_GRID - ADOPTED[0]))),
              int(np.argmin(np.abs(KAP_GRID - ADOPTED[1]))))
        adopted_feas = bool(feas[ia])
        adopted_margin = float(M[ia]) if adopted_feas else np.nan
        # 另一种平局规则：行主序最后一个最大点（step7 用 argmax 取第一个）
        idx = np.argwhere(np.isclose(Mf, best_m, rtol=0, atol=1e-12))
        first_pt = (float(TAU_GRID[idx[0][0]]), float(KAP_GRID[idx[0][1]]))
        last_pt = (float(TAU_GRID[idx[-1][0]]), float(KAP_GRID[idx[-1][1]]))
        rows.append({"dev": tag, "n_dev": len(dev), "n_feasible_cells": int(feas.sum()),
                     "max_margin": best_m, "n_max_margin_points": n_tie,
                     "derived_first": f"({first_pt[0]:.3f},{first_pt[1]:.3f})",
                     "derived_last": f"({last_pt[0]:.3f},{last_pt[1]:.3f})",
                     "adopted_in_feasible": adopted_feas,
                     "adopted_own_margin": adopted_margin,
                     "margin_gap": (best_m - adopted_margin)
                     if adopted_feas else np.nan})
    T12 = pd.DataFrame(rows)
    print("=== T1/T2 裕度归属与平局 ===")
    print(T12.round(4).to_string(index=False))
    T12.to_csv(RES / "step18_threshold_margin.csv", index=False)

    # ---------- T3：段级有害定义敏感性 ----------
    rows = []
    for defn, col in [("any_harm(>0)", "harm_any"), ("harm>=10%", "harm_10")]:
        d = df.copy()
        d["harmful"] = d[col]
        d["beneficial"] = (~d["harmful"]) & (d["rmse_uncond"] < d["rmse_frozen"])
        for s in sorted(d["seed"].unique()):
            dev = d[d["seed"] != s].reset_index(drop=True)
            ho = d[d["seed"] == s].reset_index(drop=True)
            feas, _ = feasible(dev, TAU_GRID, KAP_GRID)
            M = margins(dev, TAU_GRID, KAP_GRID)
            Mf = np.where(feas, M, -np.inf)
            i = np.unravel_index(int(np.argmax(Mf)), Mf.shape)
            t_star, k_star = float(TAU_GRID[i[0]]), float(KAP_GRID[i[1]])
            for t_use, k_use, tag in [(t_star, k_star, "derived"), ADOPTED + ("adopted",)]:
                tr = (ho["coherence"] < t_use) & (ho["seg_gain_ratio"] >= k_use)
                rows.append({"harm_def": defn, "heldout_seed": s, "point": tag,
                             "tau_c": t_use, "kappa": k_use,
                             "dev_n": len(dev), "dev_harmful": int(dev["harmful"].sum()),
                             "dev_feasible_cells": int(feas.sum()),
                             "ho_trusted_segments": int(tr.sum()),
                             "ho_trusted_harmful": int((tr & ho["harmful"]).sum()),
                             "ho_trusted_beneficial": int((tr & ho["beneficial"]).sum())})
    T3 = pd.DataFrame(rows)
    print("\n=== T3 段级有害定义敏感性（LOSO）===")
    print(T3.to_string(index=False))
    T3.to_csv(RES / "step18_threshold_harmdef.csv", index=False)
    summ = T3.groupby(["harm_def", "point"]).agg(
        folds=("heldout_seed", "size"),
        total_ho_trusted=("ho_trusted_segments", "sum"),
        total_ho_trusted_harmful=("ho_trusted_harmful", "sum"),
        folds_with_harmful_trust=("ho_trusted_harmful", lambda s: int((s > 0).sum())))
    print("\n汇总：")
    print(summ.to_string())
    print(f"\n全数据有害段数：any_harm={int(df['harm_any'].sum())}，"
          f"harm>=10%={int(df['harm_10'].sum())}")


if __name__ == "__main__":
    main()
