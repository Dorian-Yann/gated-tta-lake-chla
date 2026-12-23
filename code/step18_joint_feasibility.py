# step18_joint_feasibility.py — R2-M2 联合实验分析：
# 在 date_sorted × causal 批结果上重放判决（保持 burn-in 结构），扫 τ_c×κ 网格，
# 回答 (1) 联合配置下零害操作点是否存在；(2) 在线审计在该点保留多少收益。
# 重放口径：reject/accept 批不变（由 t_drift/t_reject 决定，与 τ_c/κ 无关）；
# 窗口内批仅在 burn-in 完成后（n_window ≥ 该段观测 burn-in 门限）允许改判 adapt。
# 路径依赖说明：adapt 批的害标志沿用 harm_uncond（无条件适应轨迹），在线适应的
# BN 状态累积未被重建，RMSE 只报近似区间并在文中注明该局限。
import pathlib
import numpy as np
import pandas as pd

RES = pathlib.Path("results")
b = pd.read_csv(RES / "step18_date_sorted_causal_batches.csv")
r = pd.read_csv(RES / "step18_date_sorted_causal_runs.csv")

# 每段 burn-in 门限：观测到的首个 adapt 批的 n_window（无 adapt 段用全表最小 5）
burnin = {}
for (sc, seed), g in b.groupby(["scenario", "seed"]):
    ad = g[g.decision == "adapt"]
    burnin[(sc, seed)] = int(ad.n_window_at_decision.min()) if len(ad) else 5
print("burn-in 门限:", burnin)

TAUS = np.round(np.arange(0.30, 0.96, 0.05), 2)
KAPS = np.round(np.arange(0.10, 0.91, 0.05), 2)

win = b[b.decision.isin(["accept_untrusted", "adapt"])].copy()
print("窗口内批:", len(win), "| 全批:", len(b))

rows = []
for tc in TAUS:
    for kp in KAPS:
        n_adapt = 0
        n_harm = 0
        per_scen = {}
        for (sc, seed), g in win.groupby(["scenario", "seed"]):
            bi = burnin[(sc, seed)]
            ok = (g.n_window_at_decision >= bi)
            adapt = ok & (g.coh_at_decision < tc) & (g.seg_gr_at_decision >= kp)
            n_adapt += int(adapt.sum())
            n_harm += int(g.loc[adapt, "harm_uncond"].sum())
            per_scen[sc] = per_scen.get(sc, 0) + int(g.loc[adapt, "harm_uncond"].sum())
        rows.append({"tau_c": tc, "kappa": kp, "n_adapt": n_adapt, "n_harm": n_harm,
                     **{f"harm_{s}": per_scen.get(s, 0) for s in ["L8->S2", "S2->L8", "MN+WI->FL", "FL->MN+WI"]}})
grid = pd.DataFrame(rows)
grid.to_csv(RES / "step18_joint_feasibility_grid.csv", index=False)

adopted = grid[(np.isclose(grid.tau_c, 0.65)) & (np.isclose(grid.kappa, 0.40))]
print("\n=== adopted 点 (0.65, 0.40) 重放 ===")
print(adopted.to_string())

zero = grid[(grid.n_harm == 0) & (grid.n_adapt > 0)]
print("\n=== 零害且非空适应的格子: %d / %d ===" % (len(zero), len(grid)))
if len(zero):
    best = zero.sort_values("n_adapt", ascending=False).head(8)
    print(best.to_string())
    zero.to_csv(RES / "step18_joint_feasibility_zero.csv", index=False)

# 无条件适应基线：窗口内全部 adapt（burn-in 后）的收益规模
print("\n=== 无条件（参考）: 窗口内批 %d，其中有害 %d ===" % (len(win), int(win.harm_uncond.sum())))
