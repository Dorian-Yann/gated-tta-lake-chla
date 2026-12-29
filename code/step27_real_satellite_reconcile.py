"""Independently reconcile R10 zero-transfer results from saved predictions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
N_BOOT = 2000
BOOT_SEED = 20261228


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def seed_metrics(g):
    pooled_f = rmse(g.y_log10, g.pred_frozen)
    pooled_a = rmse(g.y_log10, g.pred_adabn)
    lake_f = g.groupby("waterbody").apply(
        lambda x: rmse(x.y_log10, x.pred_frozen), include_groups=False)
    lake_a = g.groupby("waterbody").apply(
        lambda x: rmse(x.y_log10, x.pred_adabn), include_groups=False)
    return pd.Series({"rmse_frozen_pooled": pooled_f, "rmse_adabn_pooled": pooled_a,
                      "delta_pooled": pooled_a - pooled_f,
                      "rmse_frozen_macro": float(lake_f.mean()),
                      "rmse_adabn_macro": float(lake_a.mean()),
                      "delta_macro": float((lake_a - lake_f).mean())})


def main():
    pred = pd.read_csv(RES / "step26_real_satellite_predictions.csv")
    primary = pred[pred.qc_track.eq("primary")].copy()
    sensitivity = pred[pred.qc_track.eq("sensitivity")].copy()
    keys = ["OID", "seed"]
    check = primary.merge(sensitivity, on=keys, suffixes=("_p", "_s"), validate="one_to_one")
    max_track_diff = max(float((check[f"{c}_p"] - check[f"{c}_s"]).abs().max())
                         for c in ["pred_frozen", "pred_adabn"])
    seeds = primary.groupby("seed").apply(seed_metrics, include_groups=False).reset_index()
    seeds.to_csv(RES / "step27_real_satellite_seed_reconciliation.csv", index=False)

    lake_rows = []
    for lake, g in primary.groupby("waterbody"):
        per_seed = g.groupby("seed").apply(seed_metrics, include_groups=False)
        lake_rows.append({"waterbody": lake, "n_samples": len(g) // g.seed.nunique(),
                          "n_seeds": g.seed.nunique(),
                          "rmse_frozen_pooled_mean": per_seed.rmse_frozen_pooled.mean(),
                          "rmse_adabn_pooled_mean": per_seed.rmse_adabn_pooled.mean(),
                          "delta_pooled_mean": per_seed.delta_pooled.mean(),
                          "delta_pooled_sd": per_seed.delta_pooled.std(ddof=0),
                          "n_harmful_seeds": int((per_seed.delta_pooled > 0.02).sum())})
    lakes_df = pd.DataFrame(lake_rows).sort_values("delta_pooled_mean")
    lakes_df.to_csv(RES / "step27_real_satellite_per_lake.csv", index=False)

    lakes = np.array(sorted(primary.waterbody.unique()))
    grouped = {lake: g for lake, g in primary.groupby("waterbody")}
    rng = np.random.default_rng(BOOT_SEED)
    bootstrap = []
    for _ in range(N_BOOT):
        sampled = rng.choice(lakes, size=len(lakes), replace=True)
        per_seed = []
        for seed in sorted(primary.seed.unique()):
            ys, fs, ads = [], [], []
            lake_f, lake_a = [], []
            for lake in sampled:
                g = grouped[lake]
                g = g[g.seed == seed]
                y, pf, pa = g.y_log10.to_numpy(), g.pred_frozen.to_numpy(), g.pred_adabn.to_numpy()
                ys.append(y); fs.append(pf); ads.append(pa)
                lake_f.append(rmse(y, pf)); lake_a.append(rmse(y, pa))
            y, pf, pa = np.concatenate(ys), np.concatenate(fs), np.concatenate(ads)
            per_seed.append((rmse(y, pf), rmse(y, pa), np.mean(lake_f), np.mean(lake_a)))
        bootstrap.append(np.mean(per_seed, axis=0))
    boot = np.asarray(bootstrap)
    intervals = {}
    for name, fidx, aidx in (("pooled", 0, 1), ("macro_waterbody", 2, 3)):
        delta = boot[:, aidx] - boot[:, fidx]
        intervals[name] = {
            "frozen_rmse_ci95": np.quantile(boot[:, fidx], [0.025, 0.975]).tolist(),
            "adabn_rmse_ci95": np.quantile(boot[:, aidx], [0.025, 0.975]).tolist(),
            "delta_adabn_minus_frozen_ci95": np.quantile(delta, [0.025, 0.975]).tolist(),
        }
    intervals.update({"n_bootstrap": N_BOOT, "bootstrap_seed": BOOT_SEED,
                      "independent_unit": "whole_waterbody", "n_waterbodies": len(lakes),
                      "seed_handling": "all five seeds paired within every lake bootstrap replicate"})
    (RES / "step27_real_satellite_cluster_intervals.json").write_text(
        json.dumps(intervals, indent=2), encoding="utf-8")

    old = pd.read_csv(RES / "step26_real_satellite_summary.csv")
    old = old[(old.qc_track == "primary") & (old.protocol == "zero_transfer")].set_index("method")
    comparisons = {
        "frozen_pooled_max_abs_diff": abs(seeds.rmse_frozen_pooled.mean() - old.loc["frozen", "rmse_pooled_mean"]),
        "adabn_pooled_max_abs_diff": abs(seeds.rmse_adabn_pooled.mean() - old.loc["adabn", "rmse_pooled_mean"]),
        "frozen_macro_max_abs_diff": abs(seeds.rmse_frozen_macro.mean() - old.loc["frozen", "rmse_macro_mean"]),
        "adabn_macro_max_abs_diff": abs(seeds.rmse_adabn_macro.mean() - old.loc["adabn", "rmse_macro_mean"]),
    }
    verification = {
        "n_samples_per_seed": int(primary.groupby("seed").size().min()),
        "n_waterbodies": int(primary.waterbody.nunique()),
        "n_seeds": int(primary.seed.nunique()),
        "primary_sensitivity_prediction_max_abs_diff": max_track_diff,
        "summary_reconciliation_abs_differences": comparisons,
        "pooled_delta_mean": float(seeds.delta_pooled.mean()),
        "pooled_delta_sd": float(seeds.delta_pooled.std(ddof=0)),
        "pooled_harmful_seeds": int((seeds.delta_pooled > 0.02).sum()),
        "macro_delta_mean": float(seeds.delta_macro.mean()),
        "macro_delta_sd": float(seeds.delta_macro.std(ddof=0)),
        "macro_harmful_seeds": int((seeds.delta_macro > 0.02).sum()),
        "lakes_with_positive_mean_delta": int((lakes_df.delta_pooled_mean > 0).sum()),
        "lakes_with_negative_mean_delta": int((lakes_df.delta_pooled_mean < 0).sum()),
        "gate_evaluated": False,
        "interpretation_boundary": "descriptive eight-lake real-matchup pilot; cluster intervals cross zero",
    }
    assert max_track_diff == 0
    # CSV serialization limits absolute agreement; require numerical, not bitwise, reconciliation.
    assert max(comparisons.values()) < 1e-8
    (RES / "step27_real_satellite_reconciliation.json").write_text(
        json.dumps(verification, indent=2), encoding="utf-8")
    print(seeds.to_string(index=False))
    print(lakes_df.to_string(index=False))
    print(json.dumps(intervals, indent=2))
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
