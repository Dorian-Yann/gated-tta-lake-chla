# -*- coding: utf-8 -*-
"""
步骤 11（第二轮审稿 R1-M1 / DA 风险条，2026-12-20）：族留出阈值重推
=====================================================================
动机：step7 的 LOSO 每折只留 4 段，与 16 个开发段共享场景族 → 族信息泄漏。
本实验：leave-one-scenario-family-out（4 折，每折留出整个场景族的 5 段）。
开发集 = 其余 3 族 15 段，重推 (τ_c,κ) 可行域 + 最大裕度点（网格/裕度定义与
step7 完全一致，直接 import 复用），评估留出族：
  (i) 留出族是否仍不信任任何产害段（安全侧）；
  (ii) 留出族是否至少信任一个获益段（接受侧；仅当开发集含获益段时可重推）；
  (iii) 采纳点 (0.65,0.4) 是否落在每折可行域内、其在留出族上的判决。
另按 R1-M1 最低要求报告：可行域占网格比例 + 裕度分布（中位/q90/最大），
对 step7 的 5 个种子折同样补报（可行域比例已存于 step7 CSV，裕度分布重算）。
注意：获益段全部位于 L8→S2 族 → 该折开发集无获益样本，可行判据 (ii) 结构性
不可满足，如实报告并退化评估安全侧 + 采纳点行为。
输出：results/step11_family_loso.csv（族折）+ results/step11_margin_dist.csv
      （族折+种子折的可行域比例与裕度分布）
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "code"))
from step7_threshold_loso import (TAU_GRID, KAP_GRID, ADOPTED,  # noqa: E402
                                  feasible, max_margin_point)

N_CELLS = len(TAU_GRID) * len(KAP_GRID)


def margin_field(dev, feas_mask):
    """对可行域每个格子算裕度（与 step7 max_margin_point 同一定义），返回分布向量。"""
    c_all = dev["coherence"].to_numpy()
    g_all = dev["seg_gain_ratio"].to_numpy()
    harm = dev["harmful"].to_numpy()
    vals = []
    for ti, ki in np.argwhere(feas_mask):
        t, k = TAU_GRID[ti], KAP_GRID[ki]
        dc = np.where(harm, c_all - t, t - c_all)
        dg = np.where(harm, k - g_all, g_all - k)
        m = np.where(harm, np.maximum(dc, dg), np.minimum(dc, dg)).min()
        vals.append(m)
    return np.array(vals)


def eval_point(ho, t, k):
    tr = (ho["coherence"] < t) & (ho["seg_gain_ratio"] >= k)
    return {
        "ho_trusted_segments": int(tr.sum()),
        "ho_trusted_harmful": int((tr & ho["harmful"]).sum()),
        "ho_trusted_beneficial": int((tr & ho["beneficial"]).sum()),
        "ho_verdicts_match_fulldata": bool((tr == ho["trusted"]).all()),
    }


def run_fold(tag, dev, ho):
    row = {"fold": tag, "dev_n": len(dev), "dev_harmful": int(dev["harmful"].sum()),
           "dev_beneficial": int(dev["beneficial"].sum()),
           "ho_harmful": int(ho["harmful"].sum()), "ho_beneficial": int(ho["beneficial"].sum())}
    feas, _ = feasible(dev, TAU_GRID, KAP_GRID)
    n_feas = int(feas.sum())
    row["dev_feasible_cells"] = n_feas
    row["dev_feasible_frac"] = n_feas / N_CELLS
    if n_feas:
        (t_star, k_star), margin = max_margin_point(dev, feas, TAU_GRID, KAP_GRID)
        mdist = margin_field(dev, feas)
        row.update({"t_star": t_star, "k_star": k_star, "margin_max": margin,
                    "margin_median": float(np.median(mdist)),
                    "margin_q10": float(np.quantile(mdist, 0.1))})
        row.update({f"derived_{k_}": v for k_, v in eval_point(ho, t_star, k_star).items()})
        ai, ki = (np.argmin(abs(TAU_GRID - ADOPTED[0])),
                  np.argmin(abs(KAP_GRID - ADOPTED[1])))
        row["adopted_in_feasible"] = bool(feas[ai, ki])
        # 安全侧区域（不信任任何产害段），供获益缺失折报告
        c = dev["coherence"].to_numpy()[:, None, None]
        g = dev["seg_gain_ratio"].to_numpy()[:, None, None]
        h = dev["harmful"].to_numpy()[:, None, None]
        tr_all = (c < TAU_GRID[None, :, None]) & (g >= KAP_GRID[None, None, :])
        row["dev_safety_only_cells"] = int((~(tr_all & h).any(axis=0)).sum())
    else:
        row.update({"t_star": np.nan, "k_star": np.nan, "margin_max": np.nan,
                    "margin_median": np.nan, "margin_q10": np.nan,
                    "derived_ho_trusted_segments": -1, "derived_ho_trusted_harmful": -1,
                    "derived_ho_trusted_beneficial": -1,
                    "derived_ho_verdicts_match_fulldata": False,
                    "adopted_in_feasible": False, "dev_safety_only_cells": -1})
    row.update({f"adopted_{k_}": v for k_, v in eval_point(ho, *ADOPTED).items()})
    return row


def main():
    df = pd.read_csv(RES / "step4_gate_runs.csv")
    df["harmful"] = df["harm_rate_uncond"] > 0
    df["beneficial"] = (~df["harmful"]) & (df["rmse_uncond"] < df["rmse_frozen"])
    print(f"20 段：产害 {df['harmful'].sum()}，获益 {df['beneficial'].sum()} "
          f"（获益段分布：{df[df['beneficial']]['scenario'].value_counts().to_dict()}）")

    # ---- 族留出 4 折 ----
    rows = []
    for fam in sorted(df["scenario"].unique()):
        dev = df[df["scenario"] != fam].reset_index(drop=True)
        ho = df[df["scenario"] == fam].reset_index(drop=True)
        rows.append(run_fold(fam, dev, ho))
    fam_df = pd.DataFrame(rows)
    fam_df.to_csv(RES / "step11_family_loso.csv", index=False)
    pd.set_option("display.width", 260)
    print("\n=== 族留出（leave-one-scenario-family-out）===")
    print(fam_df.to_string(index=False))

    # ---- 种子折裕度分布补报（step7 同折）----
    mrows = []
    for s in sorted(df["seed"].unique()):
        dev = df[df["seed"] != s].reset_index(drop=True)
        ho = df[df["seed"] == s].reset_index(drop=True)
        feas, _ = feasible(dev, TAU_GRID, KAP_GRID)
        n_feas = int(feas.sum())
        mdist = margin_field(dev, feas) if n_feas else np.array([np.nan])
        mrows.append({"fold": f"seed{s}", "dev_feasible_cells": n_feas,
                      "dev_feasible_frac": n_feas / N_CELLS,
                      "margin_max": float(np.nanmax(mdist)),
                      "margin_median": float(np.nanmedian(mdist)),
                      "margin_q10": float(np.nanquantile(mdist, 0.1))})
    mdf = pd.DataFrame(mrows)
    fam_m = fam_df[["fold", "dev_feasible_cells", "dev_feasible_frac",
                    "margin_max", "margin_median", "margin_q10"]]
    pd.concat([fam_m, mdf]).to_csv(RES / "step11_margin_dist.csv", index=False)
    print("\n=== 可行域比例 + 裕度分布（族折 + 种子折）===")
    print(pd.concat([fam_m, mdf]).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
