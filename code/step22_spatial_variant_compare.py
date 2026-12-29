"""Compare legacy and filtered-median spatial variants without overwriting inputs."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
PAIRS = [
    ("site_blocked", "step18_var_site_blocked_runs.csv", "step18_var_step22_site_blocked_filtered_median_runs.csv"),
    ("src_sizematched", "step18_var_src_sizematched_runs.csv", "step18_var_step22_src_sizematched_filtered_median_runs.csv"),
]
rows = []
for variant, old_name, new_name in PAIRS:
    old = pd.read_csv(RES / old_name)
    new = pd.read_csv(RES / new_name)
    for sc in sorted(old.scenario.unique()):
        o = old[old.scenario == sc]
        n = new[new.scenario == sc]
        for seed in sorted(o.seed.unique()):
            a = o[o.seed == seed].iloc[0]
            b = n[n.seed == seed].iloc[0]
            rows.append({
                "variant": variant, "scenario": sc, "seed": int(seed),
                "trusted_legacy": bool(a.trusted), "trusted_filtered_median": bool(b.trusted),
                "coherence_legacy": a.coherence, "coherence_filtered_median": b.coherence,
                "gain_ratio_legacy": a.seg_gain_ratio, "gain_ratio_filtered_median": b.seg_gain_ratio,
                "rmse_frozen_legacy": a.rmse_frozen, "rmse_frozen_filtered_median": b.rmse_frozen,
                "rmse_uncond_legacy": a.rmse_uncond, "rmse_uncond_filtered_median": b.rmse_uncond,
                "rmse_gated_legacy": a.rmse_gated, "rmse_gated_filtered_median": b.rmse_gated,
                "harm_uncond_legacy": a.harm_rate_uncond, "harm_uncond_filtered_median": b.harm_rate_uncond,
                "harm_gated_legacy": a.harm_rate_gated, "harm_gated_filtered_median": b.harm_rate_gated,
            })
out = pd.DataFrame(rows)
out["trusted_changed"] = out.trusted_legacy != out.trusted_filtered_median
out["rmse_gated_diff"] = out.rmse_gated_filtered_median - out.rmse_gated_legacy
out["gain_ratio_diff"] = out.gain_ratio_filtered_median - out.gain_ratio_legacy
out.to_csv(RES / "step22_spatial_variant_comparison.csv", index=False)
summary = out.groupby(["variant", "scenario"]).agg(
    n_trusted_legacy=("trusted_legacy", "sum"),
    n_trusted_filtered=("trusted_filtered_median", "sum"),
    n_trusted_changed=("trusted_changed", "sum"),
    max_abs_gain_ratio_diff=("gain_ratio_diff", lambda x: float(x.abs().max())),
    mean_rmse_gated_legacy=("rmse_gated_legacy", "mean"),
    mean_rmse_gated_filtered=("rmse_gated_filtered_median", "mean"),
    mean_harm_uncond_legacy=("harm_uncond_legacy", "mean"),
    mean_harm_uncond_filtered=("harm_uncond_filtered_median", "mean"),
    mean_harm_gated_legacy=("harm_gated_legacy", "mean"),
    mean_harm_gated_filtered=("harm_gated_filtered_median", "mean"),
).reset_index()
summary.to_csv(RES / "step22_spatial_variant_comparison_summary.csv", index=False)
print(summary.to_string(index=False))
