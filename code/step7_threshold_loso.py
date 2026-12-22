# -*- coding: utf-8 -*-
"""
步骤 7（补实验 A，2026-12-20）：阈值样本外重推（LOSO）+ 族内判别
=================================================================
动机（模拟审稿 C-B1 / R2-M1 / R1-M2 / Devil's Advocate 混淆注记）：
  τ_c=0.65、κ=0.4 选自被报告的同一 20 段 → 分离为样本内。
  本实验：留一种子交叉验证（5 折）。每折在 16 个开发段上重推 (τ_c, κ) 可行域
  并取最大裕度工作点，在 4 个留出段上评估：
    (i) 留出段是否仍不信任任何产害段（拒绝侧）；
    (ii) 留出段是否至少信任一个获益段（接受侧；获益=ungated 净改善且零害批）；
    (iii) 留出段判决与全数据判决是否一致；
    (iv) 采纳点 (0.65, 0.4) 是否落在每折可行域内。
  族内判别：L8→S2 族内，审计是否把唯一产害种子与其余零害种子分开
  （族名查找基线对照：信任全族 → 在 seed1 上承受 7.7% 害批率）。
信号定义（标签自由）：coherence、seg_gain_ratio 取自 step4_gate_runs.csv（不重跑）。
结果标签（仅评估用）：harm_rate_uncond > 0 = 产害段。
输出：results/step7_threshold_loso.csv + results/step7_within_family.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

TAU_GRID = np.round(np.arange(0.30, 0.901, 0.005), 3)
KAP_GRID = np.round(np.arange(0.10, 0.701, 0.005), 3)
ADOPTED = (0.65, 0.4)


def feasible(dev, taus, kaps):
    """返回可行 (τ_c,κ) 掩码：trusted(dev) 全部零害 且 至少信任一个获益段。"""
    c = dev["coherence"].to_numpy()[:, None, None]          # seg × 1 × 1
    g = dev["seg_gain_ratio"].to_numpy()[:, None, None]
    harm = dev["harmful"].to_numpy()[:, None, None]
    ben = dev["beneficial"].to_numpy()[:, None, None]
    trusted = (c < taus[None, :, None]) & (g >= kaps[None, None, :])   # seg × τ × κ
    no_harm_trusted = ~(trusted & harm).any(axis=0)                     # τ × κ
    any_ben_trusted = (trusted & ben).any(axis=0)
    return no_harm_trusted & any_ben_trusted, trusted


def cell_margin(dev, t, k):
    """单点的最小符号化裕度（与 max_margin_point 同一公式）。"""
    c_all, g_all = dev["coherence"].to_numpy(), dev["seg_gain_ratio"].to_numpy()
    harm = dev["harmful"].to_numpy()
    dc = np.where(harm, c_all - t, t - c_all)      # 产害段希望 c>=t，获益段希望 c<t
    dg = np.where(harm, k - g_all, g_all - k)      # 产害段希望 gr<k（被 kappa 拦）或 c 拦
    # 合取判决：段被判对 = min(两个信号中至少一个判对)；用 max 表达“或”
    m = np.minimum(np.maximum(dc, dg), 1.0)
    # 进一步：对零害段要求两信号都过（合取信任），故零害段取 min(dc, dg)
    return float(np.where(harm, np.maximum(dc, dg), np.minimum(dc, dg)).min())


def max_margin_point(dev, feas_mask, taus, kaps):
    """可行域内取最大最小裕度点（c、gr 各自归一化到 [0,1] 后取两信号最小值）。"""
    idx = np.argwhere(feas_mask)
    best, best_m = None, -np.inf
    for ti, ki in idx:
        m = cell_margin(dev, taus[ti], kaps[ki])
        if m > best_m:
            best_m, best = m, (taus[ti], kaps[ki])
    return best, best_m


def main():
    df = pd.read_csv(RES / "step4_gate_runs.csv")
    df["harmful"] = df["harm_rate_uncond"] > 0
    df["beneficial"] = (~df["harmful"]) & (df["rmse_uncond"] < df["rmse_frozen"])
    print(f"20 段：产害 {df['harmful'].sum()}，获益 {df['beneficial'].sum()}")
    print(df[["scenario", "seed", "coherence", "seg_gain_ratio", "trusted",
              "harmful", "beneficial"]].to_string(index=False))

    rows = []
    for s in sorted(df["seed"].unique()):
        dev = df[df["seed"] != s].reset_index(drop=True)
        ho = df[df["seed"] == s].reset_index(drop=True)
        feas, _ = feasible(dev, TAU_GRID, KAP_GRID)
        n_feas = int(feas.sum())
        (t_star, k_star), margin = max_margin_point(dev, feas, TAU_GRID, KAP_GRID)
        # 可行域在采纳点邻近的投影范围（供报告）
        if n_feas:
            t_range = (float(TAU_GRID[np.argwhere(feas.any(axis=1)).min()]),
                       float(TAU_GRID[np.argwhere(feas.any(axis=1)).max()]))
            k_range = (float(KAP_GRID[np.argwhere(feas.any(axis=0)).min()]),
                       float(KAP_GRID[np.argwhere(feas.any(axis=0)).max()]))
        else:
            t_range = k_range = (np.nan, np.nan)
        adopted_feas = bool(feas[np.argmin(abs(TAU_GRID - ADOPTED[0])),
                                 np.argmin(abs(KAP_GRID - ADOPTED[1]))]) if n_feas else False

        for t_use, k_use, tag in [(t_star, k_star, "derived"), ADOPTED + ("adopted",)]:
            tr = (ho["coherence"] < t_use) & (ho["seg_gain_ratio"] >= k_use)
            # margin 列为该点自身的最小符号化裕度（derived=最大裕度点，adopted=采用点自身）
            own_margin = cell_margin(dev, t_use, k_use)
            rows.append({
                "heldout_seed": s, "point": tag, "tau_c": t_use, "kappa": k_use,
                "dev_n": len(dev), "dev_feasible_cells": n_feas,
                "dev_tau_range": f"[{t_range[0]:.3f},{t_range[1]:.3f}]",
                "dev_kappa_range": f"[{k_range[0]:.3f},{k_range[1]:.3f}]",
                "adopted_in_feasible": adopted_feas, "margin": own_margin,
                "ho_trusted_segments": int(tr.sum()),
                "ho_trusted_harmful": int((tr & ho["harmful"]).sum()),
                "ho_trusted_beneficial": int((tr & ho["beneficial"]).sum()),
                "ho_verdicts_match_fulldata": bool((tr == ho["trusted"]).all()),
            })

    out = pd.DataFrame(rows)
    out.to_csv(RES / "step7_threshold_loso.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n=== LOSO 阈值重推 ===")
    print(out.to_string(index=False))

    # ---- 族内判别（L8→S2 族）----
    fam = df[df["scenario"] == "L8->S2"].copy()
    lookup_harm = fam["harm_rate_uncond"].mean()          # 族名查找：信任全族
    audit_harm = fam.loc[fam["trusted"], "harm_rate_uncond"].mean()
    wf = pd.DataFrame([
        {"rule": "family-name lookup (trust all L8->S2)",
         "segments_trusted": len(fam), "harm_rate_on_trusted": lookup_harm,
         "worst_seed_harm": fam["harm_rate_uncond"].max()},
        {"rule": "audit conjunction (c, gain-ratio)",
         "segments_trusted": int(fam["trusted"].sum()),
         "harm_rate_on_trusted": audit_harm,
         "worst_seed_harm": fam.loc[fam["trusted"], "harm_rate_uncond"].max()},
    ])
    wf.to_csv(RES / "step7_within_family.csv", index=False)
    print("\n=== 族内判别（L8→S2，n=5 种子）===")
    print(fam[["seed", "coherence", "seg_gain_ratio", "trusted",
               "harm_rate_uncond"]].to_string(index=False))
    print(wf.to_string(index=False))
    exact = bool((fam["trusted"] == ~fam["harmful"]).all())
    print(f"\n族内一致性：trusted ⇔ 零害 完全成立 = {exact}")


if __name__ == "__main__":
    sys.exit(main())
