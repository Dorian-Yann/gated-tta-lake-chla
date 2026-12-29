"""R12: genuine rebatch/reinject/redecide WEIS sensitivity analyses."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "code"))
import step2_nn_tta as s2  # noqa: E402
from step18_variants import load_data, buffered_val_split  # noqa: E402
from step3_gate import conformal_calibrate  # noqa: E402
from step37_weis_external_evaluation import prepare, causal_gate_lake, SEEDS  # noqa: E402


def aggregate(runs):
    per_seed = []
    for _, g in runs.groupby("seed"):
        w = g.n_scored.to_numpy(float)
        v = g[["rmse_frozen", "rmse_uncond", "rmse_gated"]].to_numpy(float)
        per_seed.append(np.sqrt(np.sum(v ** 2 * w[:, None], axis=0) / np.sum(w)))
    point = np.mean(per_seed, axis=0)
    return {"n_lakes": int(runs.Hylak_id.nunique()), "n_seeds": int(runs.seed.nunique()),
            "n_scored_clean_samples_mean_per_seed": float(runs.groupby("seed").n_scored.sum().mean()),
            "rmse_frozen": float(point[0]), "rmse_uncond": float(point[1]), "rmse_gated": float(point[2]),
            "delta_uncond_minus_frozen": float(point[1] - point[0]),
            "delta_gated_minus_uncond": float(point[2] - point[1]),
            "delta_gated_minus_frozen": float(point[2] - point[0]),
            "n_adapt": int(runs.n_adapt.sum()), "n_harmful_adapt": int(runs.n_harmful_adapt.sum()),
            "n_harm_uncond": int(runs.n_harm_uncond.sum()), "n_harm_gated": int(runs.n_harm_gated.sum()),
            "n_reject": int(runs.n_reject.sum()), "n_batches_scored": int(runs.n_batches_scored.sum())}


def main():
    protocol = json.loads((ROOT / "code" / "r12_reviewer_revision_protocol.json").read_text(encoding="utf-8"))
    variants = protocol["batch_construction_sensitivity"]["variants"]
    df = prepare("step36_weis_satellite_matchups_within_3d.csv")
    within_1d = prepare("step36_weis_satellite_matchups_within_1d.csv")
    exact = df[df.label_diff.abs() < 1e-9].copy()
    source, coord = load_data("baseline")
    all_batches, all_runs = [], []
    for seed in SEEDS:
        Xs, ys, _, _, sites_s, bands_s, _, _, _ = source["L8->S2"]
        val_sites, drop_sites = buffered_val_split(sites_s, coord["lat"], coord["lon"], seed)
        keep = ~np.isin(sites_s, list(drop_sites))
        Xs_k, ys_k, sites_k, bands_k = Xs[keep], ys[keep], sites_s[keep], bands_s[keep]
        model, scaler, epochs = s2.train_source(Xs_k, ys_k, sites_k, seed, bands_k,
                                               forced_val_sites=val_sites)
        z_src = s2.latent(model, Xs_k, scaler)
        if len(z_src) > 2000:
            z_src = z_src[np.random.default_rng(seed).choice(len(z_src), 2000, replace=False)]
        is_val = np.isin(sites_k, list(val_sites))
        cal = conformal_calibrate(model, scaler, Xs_k[is_val], bands_k[is_val], z_src,
                                  np.random.default_rng(seed + 42))
        med_s = np.median(bands_k, axis=0)
        jobs = []
        for variant in variants:
            vid = variant["id"]
            source_df = df
            if vid == "reverse_station_within_date":
                source_df = df.sort_values(["hls_date", "PT_NO", "obs_date", "match_id"],
                                           ascending=[True, False, True, True])
            for lake in [14744, 14788, 14822]:
                jobs.append((vid, lake, source_df[source_df.Hylak_id.eq(lake)].copy(), variant))
        exact_lake = exact[exact.Hylak_id.eq(14744)].copy()
        if len(exact_lake) >= 320:
            jobs.append(("label_consistency_raw_oof_exact", 14744, exact_lake,
                         {"batch_size": 64, "origin_offset": 0, "drop_terminal_partial": False}))
        within_1d_lake = within_1d[within_1d.Hylak_id.eq(14744)].copy()
        if len(within_1d_lake) >= 320:
            jobs.append(("within_1d_single_lake", 14744, within_1d_lake,
                         {"batch_size": 64, "origin_offset": 0, "drop_terminal_partial": False}))
        for vid, lake, lake_df, cfg in jobs:
            bdf, summary = causal_gate_lake(model, scaler, z_src, cal, med_s, lake_df, seed,
                batch_size=cfg["batch_size"], drop_terminal_partial=cfg["drop_terminal_partial"],
                origin_offset=cfg["origin_offset"])
            clean = bdf[~bdf.corrupt]
            summary.update({"Hylak_id": lake, "seed": seed, "variant": vid,
                            "n_batches_scored": len(clean),
                            "n_harm_uncond": int(clean.harm_uncond.sum()),
                            "n_harm_gated": int(clean.harm_gated.sum())})
            bdf.insert(0, "seed", seed); bdf.insert(0, "Hylak_id", lake); bdf.insert(0, "variant", vid)
            all_batches.append(bdf); all_runs.append(summary)
            print(f"seed={seed} variant={vid} lake={lake} n={len(lake_df)} adapt={summary['n_adapt']} harm={summary['n_harmful_adapt']}", flush=True)
    batches = pd.concat(all_batches, ignore_index=True)
    runs = pd.DataFrame(all_runs)
    batches.to_csv(RES / "step43_weis_batch_sensitivity_batches.csv", index=False)
    runs.to_csv(RES / "step43_weis_batch_sensitivity_runs.csv", index=False)
    rows = []
    for variant, g in runs.groupby("variant"):
        rows.append({"variant": variant, **aggregate(g)})
    summary = pd.DataFrame(rows)
    summary.to_csv(RES / "step43_weis_batch_sensitivity_summary.csv", index=False)
    primary = summary[summary.variant.eq("primary_terminal_partial")].iloc[0]
    ref = pd.read_csv(RES / "step38_weis_gate_overall.csv").iloc[0]
    for col in ["rmse_frozen", "rmse_uncond", "rmse_gated"]:
        assert abs(primary[col] - ref[col]) < 1e-12
    for col in ["n_adapt", "n_harmful_adapt", "n_harm_uncond", "n_harm_gated", "n_batches_scored"]:
        assert int(primary[col]) == int(ref[col])
    verification = {"status": "passed", "protocol_id": "r12_reviewer_revision_v1",
                    "primary_regression_matches_r11": True,
                    "full64_rebatch_is_true_rebatch_reinject_redecide": True,
                    "n_variants_including_label_consistency": len(summary),
                    "variants": summary.variant.tolist(),
                    "claim_boundary": "Reviewer-driven descriptive sensitivity on constructed WEIS streams. No threshold tuning, independent-deployment pseudoreplication or new safety guarantee."}
    (RES / "step43_weis_batch_sensitivity_verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    print(summary[["variant", "n_lakes", "rmse_frozen", "rmse_uncond", "rmse_gated", "n_adapt", "n_harmful_adapt", "n_harm_uncond", "n_harm_gated"]].to_string(index=False))


if __name__ == "__main__":
    main()
