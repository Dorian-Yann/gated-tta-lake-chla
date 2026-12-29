"""R9: joint date-sorted causal feasibility replay with explicit burn-in rules.

Two independently generated grids are preserved:
  baseline_observed: each segment inherits the first-adapt window of the adopted baseline
  uniform5: every threshold cell requires at least five preceding batches

All retained-gain columns are computed here from the released batch table.
No legacy result file is overwritten.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TAUS = np.round(np.arange(0.30, 0.96, 0.05), 2)
KAPS = np.round(np.arange(0.10, 0.91, 0.05), 2)
SCENARIOS = ["L8->S2", "S2->L8", "MN+WI->FL", "FL->MN+WI"]


def pooled(g: pd.DataFrame, col: str) -> float:
    return float(np.sqrt(np.sum(g["n"] * g[col] ** 2) / np.sum(g["n"])))


def replay(mode: str) -> tuple[pd.DataFrame, dict]:
    b = pd.read_csv(RES / "step18_date_sorted_causal_batches.csv")
    burnin = {}
    for (sc, seed), g in b.groupby(["scenario", "seed"]):
        if mode == "uniform5":
            burnin[(sc, seed)] = 5
        elif mode == "baseline_observed":
            ad = g[g.decision == "adapt"]
            burnin[(sc, seed)] = int(ad.n_window_at_decision.min()) if len(ad) else 5
        else:
            raise ValueError(mode)
    win = b[b.decision.isin(["accept_untrusted", "adapt"])].copy()
    rows = []
    for tc in TAUS:
        for kp in KAPS:
            n_adapt = 0
            n_harm = 0
            per_scen = {}
            chosen_parts = []
            for (sc, seed), g in win.groupby(["scenario", "seed"]):
                bi = burnin[(sc, seed)]
                ok = g.n_window_at_decision >= bi
                adapt = ok & (g.coh_at_decision < tc) & (g.seg_gr_at_decision >= kp)
                n_adapt += int(adapt.sum())
                n_harm += int(g.loc[adapt, "harm_uncond"].sum())
                per_scen[sc] = per_scen.get(sc, 0) + int(g.loc[adapt, "harm_uncond"].sum())
                h = g.copy()
                h["rmse_replay"] = np.where(adapt, h["rmse_uncond"], h["rmse_frozen"])
                chosen_parts.append(h)
            chosen = pd.concat(chosen_parts, ignore_index=True)
            row = {"tau_c": tc, "kappa": kp, "n_adapt": n_adapt, "n_harm": n_harm,
                   **{f"harm_{s}": per_scen.get(s, 0) for s in SCENARIOS}}
            for sc in SCENARIOS:
                h = chosen[chosen.scenario == sc]
                row[f"rmse_frozen_{sc}"] = pooled(h, "rmse_frozen")
                row[f"rmse_uncond_{sc}"] = pooled(h, "rmse_uncond")
                row[f"rmse_replay_{sc}"] = pooled(h, "rmse_replay")
            fr = row["rmse_frozen_L8->S2"]
            un = row["rmse_uncond_L8->S2"]
            rp = row["rmse_replay_L8->S2"]
            row["l8s2_window_rmse_retained_pct"] = 100 * (fr - rp) / (fr - un) if fr - un > 0 else np.nan
            rows.append(row)
    grid = pd.DataFrame(rows)
    zero = grid[(grid.n_harm == 0) & (grid.n_adapt > 0)].copy()
    best = zero.sort_values(["n_adapt", "tau_c", "kappa"], ascending=[False, True, True]).head(8)
    adopted = grid[np.isclose(grid.tau_c, 0.65) & np.isclose(grid.kappa, 0.40)].iloc[0]
    meta = {
        "burnin_mode": mode,
        "n_grid": len(grid),
        "n_zero_harm_nonempty": len(zero),
        "adopted_n_adapt": int(adopted.n_adapt),
        "adopted_n_harm": int(adopted.n_harm),
        "adopted_l8s2_retained_pct": float(adopted.l8s2_window_rmse_retained_pct),
        "best_cells": best[["tau_c", "kappa", "n_adapt", "n_harm",
                            "l8s2_window_rmse_retained_pct"]].to_dict("records"),
    }
    return grid, zero, meta


def main() -> None:
    all_meta = {}
    grids = {}
    for mode in ("baseline_observed", "uniform5"):
        grid, zero, meta = replay(mode)
        grid.to_csv(RES / f"step22_joint_feasibility_grid_{mode}.csv", index=False)
        zero.to_csv(RES / f"step22_joint_feasibility_zero_{mode}.csv", index=False)
        all_meta[mode] = meta
        grids[mode] = grid
    legacy = pd.read_csv(RES / "step18_joint_feasibility_grid.csv")
    base = grids["baseline_observed"]
    cmp = legacy.merge(base, on=["tau_c", "kappa"], suffixes=("_legacy", "_new"))
    verification = {
        "legacy_zero_count": int(((legacy.n_harm == 0) & (legacy.n_adapt > 0)).sum()),
        "baseline_observed_zero_count": all_meta["baseline_observed"]["n_zero_harm_nonempty"],
        "uniform5_zero_count": all_meta["uniform5"]["n_zero_harm_nonempty"],
        "baseline_vs_legacy_max_n_adapt_diff": int((cmp.n_adapt_legacy - cmp.n_adapt_new).abs().max()),
        "baseline_vs_legacy_max_n_harm_diff": int((cmp.n_harm_legacy - cmp.n_harm_new).abs().max()),
        "baseline_vs_legacy_max_retained_pct_diff": float((cmp.l8s2_window_rmse_retained_pct_legacy -
                                                           cmp.l8s2_window_rmse_retained_pct_new).abs().max()),
        "legacy_files_overwritten": False,
        "modes": all_meta,
    }
    (RES / "step22_joint_feasibility_verification.json").write_text(
        json.dumps(verification, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(verification, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
