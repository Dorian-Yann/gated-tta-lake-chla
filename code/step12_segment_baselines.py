# -*- coding: utf-8 -*-
"""
步骤 12（第二轮审稿 R1-M4，2026-12-20）：段级基线统计量过同一阈值搜索
=====================================================================
动机：被探查的替代信号都是批级的；运动相干性作为「段级审计」的相对新颖性
尚未与段级平凡统计量对照。本实验把若干段级基线统计量跑过与联合审计完全
相同的可行性判据（不信任任何产害段 且 至少信任一个获益段），报告各自
可行域/最优泄漏：
  B1 段平均漂移幅度 mean_b fd        （R1 点名：simple segment drift magnitude）
  B2 段最大漂移幅度 max_b fd
  B3 段 P90 漂移幅度
  B4 段平均增益解释率 mean_b gr      （单独；联合审计用中位，见 B6）
  B5 相干性单独（联合审计的左支）
  B6 段中位增益解释率单独（联合审计的右支）
单信号规则：trusted ⇔ s < t（fd 类：漂移大→不信任）或 s ≥ t（gr 类）；
阈值 t 扫 201 个分位点。方向与联合审计的信号语义一致。
真值（仅评估用）：harmful = harm_rate_uncond > 0；beneficial 同 step7。
输出：results/step12_segment_baselines.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def search_rule(s, harm, ben, direction):
    """单信号阈值搜索；返回 (可行区间, 最优泄漏, 最优 t)。"""
    ts = np.quantile(s, np.linspace(0, 1, 201))
    ts = np.unique(np.concatenate([ts, [-np.inf, np.inf]]))
    feas_lo, feas_hi = None, None
    best_leak, best_t = np.inf, None
    for t in ts:
        tr = (s < t) if direction == "lt" else (s >= t)
        leak = int((tr & harm).sum())
        nben = int((tr & ben).sum())
        if leak < best_leak or (leak == best_leak and nben > 0):
            if leak < best_leak:
                best_leak, best_t = leak, t
        if leak == 0 and nben >= 1:
            feas_lo = t if feas_lo is None else min(feas_lo, t)
            feas_hi = t if feas_hi is None else max(feas_hi, t)
    return feas_lo, feas_hi, best_leak, best_t


def main():
    r = pd.read_csv(RES / "step4_gate_runs.csv")
    b = pd.read_csv(RES / "step4_gate_batches.csv")
    b = b[~b["corrupt"]]
    r["harmful"] = r["harm_rate_uncond"] > 0
    r["beneficial"] = (~r["harmful"]) & (r["rmse_uncond"] < r["rmse_frozen"])

    agg = b.groupby(["scenario", "seed"]).agg(
        seg_mean_fd=("fd", "mean"), seg_max_fd=("fd", "max"),
        seg_p90_fd=("fd", lambda x: float(np.quantile(x, 0.9))),
        seg_mean_gr=("gain_ratio", "mean")).reset_index()
    d = r.merge(agg, on=["scenario", "seed"])
    harm, ben = d["harmful"].to_numpy(), d["beneficial"].to_numpy()

    specs = [("B1 seg-mean drift fd", "seg_mean_fd", "lt"),
             ("B2 seg-max drift fd", "seg_max_fd", "lt"),
             ("B3 seg-P90 drift fd", "seg_p90_fd", "lt"),
             ("B4 seg-mean gain-ratio", "seg_mean_gr", "ge"),
             ("B5 coherence only", "coherence", "lt"),
             ("B6 seg-median gain-ratio only", "seg_gain_ratio", "ge")]
    rows = []
    for name, col, direc in specs:
        s = d[col].to_numpy(float)
        lo, hi, leak, tbest = search_rule(s, harm, ben, direc)
        # 最优泄漏点处信任的获益段数
        tr_b = (s < tbest) if direc == "lt" else (s >= tbest)
        rows.append({"baseline": name, "direction": "<t" if direc == "lt" else ">=t",
                     "feasible_interval": ("none" if lo is None
                                           else f"[{lo:.4g},{hi:.4g}]"),
                     "feasible": lo is not None,
                     "min_harm_trusted": leak,
                     "at_min_t": float(tbest),
                     "beneficial_trusted_at_min": int((tr_b & ben).sum()),
                     "signal_range": f"[{s.min():.4g},{s.max():.4g}]"})
    out = pd.DataFrame(rows)
    out.to_csv(RES / "step12_segment_baselines.csv", index=False)
    pd.set_option("display.width", 240)
    print(out.to_string(index=False))
    print("\n参考：联合审计 (c<0.65 且 gr_med>=0.4) 可行且 20/20 分离；"
          f"有害段 {harm.sum()}，获益段 {ben.sum()}")


if __name__ == "__main__":
    sys.exit(main())
