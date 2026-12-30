"""R20: source-backed anchors for WEIS lake sensitivity and review corrections."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def pooled(g, col):
    return float(np.sqrt(np.sum(g.n * g[col] ** 2) / np.sum(g.n)))


def summarize(df, analysis, group):
    rows = []
    for seed, g in df.groupby("seed"):
        rows.append({
            "seed": seed,
            "rmse_frozen": pooled(g, "rmse_frozen"),
            "rmse_uncond": pooled(g, "rmse_uncond"),
            "rmse_gated": pooled(g, "rmse_gated"),
        })
    r = pd.DataFrame(rows)
    adapt = df[df.decision.eq("adapt")]
    return {
        "analysis": analysis,
        "group": group,
        "n_lakes": int(df.Hylak_id.nunique()),
        "n_events": len(df),
        "n_adapt": len(adapt),
        "n_harm_uncond": int(df.harm_uncond.sum()),
        "n_harm_gated": int(df.harm_gated.sum()),
        "n_harmful_adapt": int(adapt.harm_gated.sum()),
        "rmse_frozen": float(r.rmse_frozen.mean()),
        "rmse_uncond": float(r.rmse_uncond.mean()),
        "rmse_gated": float(r.rmse_gated.mean()),
    }


def main():
    batches = pd.read_csv(RES / "step37_weis_gate_batches.csv")
    clean = batches[~batches.corrupt].copy()
    lakes = sorted(clean.Hylak_id.unique())
    rows = [summarize(clean, "all_lakes", "all")]
    for lake in lakes:
        rows.append(summarize(clean[clean.Hylak_id.eq(lake)], "per_lake", str(lake)))
    for lake in lakes:
        rows.append(summarize(clean[~clean.Hylak_id.eq(lake)], "leave_one_lake_out", f"exclude_{lake}"))
    lake_out = pd.DataFrame(rows)
    lake_out["delta_gated_minus_frozen"] = lake_out.rmse_gated - lake_out.rmse_frozen
    lake_out.to_csv(RES / "step50_weis_lake_sensitivity.csv", index=False)

    china = pd.read_csv(RES / "step27_real_satellite_seed_reconciliation.csv")
    weis = pd.read_csv(RES / "step38_weis_zero_transfer_seed_reconciliation.csv")
    sd_rows = [
        {"table": "Table 10", "quantity": "pooled delta", "sample_sd_ddof1": china.delta_pooled.std(ddof=1)},
        {"table": "Table 10", "quantity": "macro delta", "sample_sd_ddof1": china.delta_macro.std(ddof=1)},
    ]
    for track, g in weis.groupby("qc_track"):
        sd_rows.append({"table": "Table 11", "quantity": f"{track} delta", "sample_sd_ddof1": g.delta_adabn_minus_frozen.std(ddof=1)})
    sd_out = pd.DataFrame(sd_rows)
    sd_out.to_csv(RES / "step50_sd_reconciliation.csv", index=False)

    samples = pd.read_csv(RES / "step18_var_core_samples.csv")
    p = samples.p_adapt.dropna()
    grid = pd.read_csv(RES / "step22_joint_feasibility_grid_uniform5.csv")
    zero = grid[(grid.n_adapt > 0) & (grid.n_harm == 0)]
    metadata = {
        "status": "passed",
        "weis_clean_events": len(clean),
        "weis_rejected_events": int(clean.decision.eq("reject").sum()),
        "weis_paired_common_covered_events": int((~clean.decision.eq("reject")).sum()),
        "weis_adapt_by_lake": clean.groupby("Hylak_id").decision.apply(lambda x: int(x.eq("adapt").sum())).to_dict(),
        "weis_harmful_adapt_by_lake": clean[clean.decision.eq("adapt")].groupby("Hylak_id").harm_gated.sum().to_dict(),
        "adapted_prediction_log10_min": float(p.min()),
        "adapted_prediction_log10_max": float(p.max()),
        "adapted_prediction_ugL_min": float(10 ** p.min()),
        "adapted_prediction_ugL_max": float(10 ** p.max()),
        "guardrail_log10_bounds": [-2.0, float(np.log10(700))],
        "guardrail_ugL_bounds": [0.01, 700.0],
        "guardrail_violations_below": int((p < -2).sum()),
        "guardrail_violations_above": int((p > np.log10(700)).sum()),
        "joint_zero_harm_nonempty_cells": len(zero),
        "joint_zero_harm_retained_pct_min": float(zero.l8s2_window_rmse_retained_pct.min()),
        "joint_zero_harm_retained_pct_max": float(zero.l8s2_window_rmse_retained_pct.max()),
        "sd_convention": "sample standard deviation across five seeds, ddof=1",
    }
    (RES / "step50_r20_analysis_anchor.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(lake_out.to_string(index=False))
    print(sd_out.to_string(index=False))
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
