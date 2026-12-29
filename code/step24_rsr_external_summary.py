"""Aggregate RSR external-pilot metrics with seed dispersion and decision labels."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
df = pd.read_csv(RES / "step24_rsr_external_metrics.csv")
rows = []
for (dataset, sensor, scenario, protocol, k), g in df.groupby(
        ["dataset", "sensor", "source_scenario", "protocol", "k"]):
    fr = g[g.method == "frozen"]
    ad = g[g.method == "adabn"]
    paired = fr.merge(ad, on=["dataset", "sensor", "source_scenario", "protocol", "k", "seed"],
                      suffixes=("_fr", "_ad"))
    row = {
        "dataset": dataset, "sensor": sensor, "source_scenario": scenario,
        "protocol": protocol, "k": int(k), "n_seeds": len(fr),
        "rmse_frozen_mean": float(fr.rmse_pooled.mean()),
        "rmse_frozen_sd": float(fr.rmse_pooled.std(ddof=0)),
        "rmse_adabn_mean": float(ad.rmse_pooled.mean()),
        "rmse_adabn_sd": float(ad.rmse_pooled.std(ddof=0)),
        "rmse_frozen_macro_mean": float(fr.rmse_macro_waterbody.mean()),
        "rmse_adabn_macro_mean": float(ad.rmse_macro_waterbody.mean()),
        "r2_frozen_mean": float(fr.r2_pooled.mean()),
        "r2_adabn_mean": float(ad.r2_pooled.mean()),
        "delta_rmse_mean": float((paired.rmse_pooled_ad - paired.rmse_pooled_fr).mean()),
        "n_harmful_seeds": int(((paired.rmse_pooled_ad - paired.rmse_pooled_fr) > 0.02).sum()),
        "n_samples_min": int(min(fr.n_samples.min(), ad.n_samples.min())),
        "n_waterbodies": int(fr.n_waterbodies.max()),
    }
    rows.append(row)
out = pd.DataFrame(rows)
out.to_csv(RES / "step24_rsr_external_summary.csv", index=False)
print(out.to_string(index=False))
