"""R11: independent WEIS result reconciliation and full-batch sensitivity."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SEEDS = [0, 1, 2, 3, 4]
TRACKS = ["same_day", "within_1d", "within_3d"]
BANDS = ["B02", "B03", "B04", "B08"]


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def reconcile_zero():
    pred = pd.read_csv(RES / "step37_weis_zero_transfer_predictions.csv")
    filenames = {"same_day": "step36_weis_satellite_matchups_same_day.csv",
                 "within_1d": "step36_weis_satellite_matchups_within_1d.csv",
                 "within_3d": "step36_weis_satellite_matchups_within_3d.csv"}
    band_frames = []
    for track, filename in filenames.items():
        b = pd.read_csv(RES / filename, usecols=["match_id"] + BANDS)
        b.insert(0, "qc_track", track)
        band_frames.append(b)
    bands = pd.concat(band_frames, ignore_index=True)
    pred = pred.drop(columns=[b for b in BANDS if b in pred.columns]).merge(
        bands, on=["qc_track", "match_id"], how="left", validate="many_to_one")
    assert set(BANDS).issubset(pred.columns)
    assert pred[BANDS].notna().all().all()
    assert np.isfinite(pred[BANDS].to_numpy(float)).all()
    old = pd.read_csv(RES / "step37_weis_zero_transfer_metrics.csv")
    old = old[old.protocol.eq("zero_transfer")]
    rows = []
    for (track, seed), g in pred.groupby(["qc_track", "seed"]):
        assert not g.match_id.duplicated().any()
        assert g[BANDS].notna().all().all() and np.isfinite(g[BANDS].to_numpy(float)).all()
        y = g.y_log10.to_numpy()
        rec = {"qc_track": track, "seed": seed, "n": len(g),
               "n_lakes": g.Hylak_id.nunique(),
               "rmse_frozen": rmse(y, g.pred_frozen),
               "rmse_adabn": rmse(y, g.pred_adabn)}
        rec["delta_adabn_minus_frozen"] = rec["rmse_adabn"] - rec["rmse_frozen"]
        rows.append(rec)
    out = pd.DataFrame(rows).sort_values(["qc_track", "seed"])
    for track, g in out.groupby("qc_track"):
        for seed, r in g.set_index("seed").iterrows():
            ref = old[(old.qc_track == track) & (old.seed == seed)].set_index("method")
            assert abs(r.rmse_frozen - ref.loc["frozen", "rmse_pooled"]) < 5e-9
            assert abs(r.rmse_adabn - ref.loc["adabn", "rmse_pooled"]) < 5e-9
    out.to_csv(RES / "step38_weis_zero_transfer_seed_reconciliation.csv", index=False)
    return out


def batch_rmse(g, col):
    return float(np.sqrt(np.sum(g.n * g[col] ** 2) / np.sum(g.n)))


def gate_runs_from_batches(batch, full_only=False):
    clean = batch[~batch.corrupt].copy()
    if full_only:
        clean = clean[clean.n.eq(64)].copy()
    rows = []
    for (lake, seed), g in clean.groupby(["Hylak_id", "seed"]):
        rows.append({"Hylak_id": lake, "seed": seed, "n_scored": int(g.n.sum()),
                     "n_batches_scored": len(g),
                     "rmse_frozen": batch_rmse(g, "rmse_frozen"),
                     "rmse_uncond": batch_rmse(g, "rmse_uncond"),
                     "rmse_gated": batch_rmse(g, "rmse_gated"),
                     "n_adapt": int(g.decision.eq("adapt").sum()),
                     "n_harmful_adapt": int((g.decision.eq("adapt") & g.harm_uncond).sum()),
                     "n_harm_uncond": int(g.harm_uncond.sum()),
                     "n_harm_gated": int(g.harm_gated.sum()),
                     "n_reject": int(g.decision.eq("reject").sum())})
    return pd.DataFrame(rows)


def gate_overall(runs):
    per_seed, harm_point = [], []
    for seed, g in runs.groupby("seed"):
        w = g.n_scored.to_numpy(float)
        values = g[["rmse_frozen", "rmse_uncond", "rmse_gated"]].to_numpy(float)
        r = np.sqrt(np.sum(values ** 2 * w[:, None], axis=0) / np.sum(w))
        per_seed.append(r)
        harm_point.append([g.n_harm_uncond.sum() / g.n_batches_scored.sum(),
                           g.n_harm_gated.sum() / g.n_batches_scored.sum()])
    a = np.asarray(per_seed)
    point = a.mean(axis=0)
    harm_point = np.mean(harm_point, axis=0)
    lakes = np.array(sorted(runs.Hylak_id.unique()))
    rng = np.random.default_rng(20261228)
    stats, harm_stats = [], []
    for _ in range(2000):
        sampled = rng.choice(lakes, size=len(lakes), replace=True)
        seed_values, harm_seed_values = [], []
        for seed in SEEDS:
            selected = []
            for lake in sampled:
                selected.append(runs[(runs.Hylak_id == lake) & (runs.seed == seed)].iloc[0])
            g = pd.DataFrame(selected)
            w = g.n_scored.to_numpy(float)
            values = g[["rmse_frozen", "rmse_uncond", "rmse_gated"]].to_numpy(float)
            seed_values.append(np.sqrt(np.sum(values ** 2 * w[:, None], axis=0) / np.sum(w)))
            harm_seed_values.append([g.n_harm_uncond.sum() / g.n_batches_scored.sum(),
                                     g.n_harm_gated.sum() / g.n_batches_scored.sum()])
        stats.append(np.mean(seed_values, axis=0))
        harm_stats.append(np.mean(harm_seed_values, axis=0))
    stats = np.asarray(stats)
    harm_stats = np.asarray(harm_stats)
    return {"n_lakes": len(lakes), "n_seeds": len(SEEDS),
            "n_scored_clean_samples_mean_per_seed": float(runs.groupby("seed").n_scored.sum().mean()),
            "rmse_frozen": float(point[0]), "rmse_uncond": float(point[1]),
            "rmse_gated": float(point[2]),
            "delta_uncond_minus_frozen": float(point[1] - point[0]),
            "delta_gated_minus_uncond": float(point[2] - point[1]),
            "delta_gated_minus_frozen": float(point[2] - point[0]),
            "delta_uncond_minus_frozen_ci95": np.quantile(stats[:, 1] - stats[:, 0], [0.025, 0.975]).tolist(),
            "delta_gated_minus_uncond_ci95": np.quantile(stats[:, 2] - stats[:, 1], [0.025, 0.975]).tolist(),
            "delta_gated_minus_frozen_ci95": np.quantile(stats[:, 2] - stats[:, 0], [0.025, 0.975]).tolist(),
            "harm_rate_uncond_mean_per_seed": float(harm_point[0]),
            "harm_rate_gated_mean_per_seed": float(harm_point[1]),
            "delta_harm_gated_minus_uncond": float(harm_point[1] - harm_point[0]),
            "delta_harm_gated_minus_uncond_ci95": np.quantile(harm_stats[:, 1] - harm_stats[:, 0], [0.025, 0.975]).tolist(),
            "n_adapt": int(runs.n_adapt.sum()),
            "n_harmful_adapt": int(runs.n_harmful_adapt.sum()),
            "n_harm_uncond": int(runs.n_harm_uncond.sum()),
            "n_harm_gated": int(runs.n_harm_gated.sum()),
            "n_reject": int(runs.n_reject.sum()),
            "n_batches_scored": int(runs.n_batches_scored.sum())}


def main():
    zero = reconcile_zero()
    batch = pd.read_csv(RES / "step37_weis_gate_batches.csv")
    assert len(batch) == 125
    assert batch.rmse_gated.notna().all()
    rejected = batch[batch.decision.eq("reject")]
    assert np.allclose(rejected.rmse_gated, rejected.rmse_frozen, atol=1e-12, rtol=0)
    primary_runs = gate_runs_from_batches(batch, full_only=False)
    ref = pd.read_csv(RES / "step37_weis_gate_runs.csv")
    merged = primary_runs.merge(ref, on=["Hylak_id", "seed"], suffixes=("", "_ref"), validate="one_to_one")
    for col in ["rmse_frozen", "rmse_uncond", "rmse_gated"]:
        assert float((merged[col] - merged[f"{col}_ref"]).abs().max()) < 1e-12
    primary_runs.to_csv(RES / "step38_weis_gate_seed_lake_reconciliation.csv", index=False)
    full_runs = gate_runs_from_batches(batch, full_only=True)
    full_runs.to_csv(RES / "step38_weis_gate_full_batch_seed_lake.csv", index=False)
    primary = gate_overall(primary_runs)
    full = gate_overall(full_runs)
    overall = pd.DataFrame([{"analysis": "preregistered_terminal_partial_retained", **primary},
                            {"analysis": "sensitivity_full_64_sample_batches_only", **full}])
    overall.to_csv(RES / "step38_weis_gate_overall.csv", index=False)
    candidates = RES / "step35_weis_matchup_candidates.csv"
    verification36 = json.loads((RES / "step36_weis_satellite_verification.json").read_text(encoding="utf-8"))
    assert sha256(candidates) == verification36["candidate_sha256"]
    label = pd.read_csv(candidates)
    label_diff = label.label_diff.abs()
    zero_summary = zero.groupby("qc_track").agg(
        n_samples=("n", "max"), n_lakes=("n_lakes", "max"),
        frozen_mean=("rmse_frozen", "mean"), adabn_mean=("rmse_adabn", "mean"),
        delta_mean=("delta_adabn_minus_frozen", "mean"),
        delta_sd=("delta_adabn_minus_frozen", lambda x: float(x.std(ddof=0))),
        n_harmful_seeds=("delta_adabn_minus_frozen", lambda x: int((x > 0.02).sum()))).reset_index()
    zero_summary.to_csv(RES / "step38_weis_zero_transfer_summary.csv", index=False)
    report = {"status": "passed", "protocol_id": "r11_weis_sentinel2_external_v1",
              "candidate_sha256_verified": True,
              "zero_transfer_reconciled_rows": len(zero),
              "gate_reconciled_seed_lake_rows": len(primary_runs),
              "rejected_batches_use_frozen_fallback": True,
              "primary_gate": primary, "full_batch_sensitivity": full,
              "raw_label_provenance": {
                  "primary_label": "raw itemCloa; oof y_true not substituted",
                  "candidate_rows": len(label),
                  "exact_raw_oof_rows": int((label_diff < 1e-9).sum()),
                  "within_0_01_rows": int((label_diff < 0.01).sum()),
                  "max_abs_raw_oof_difference": float(label_diff.max()),
                  "limitation": "Public raw and OOF releases are not label-identical; raw itemCloa remains the preregistered truth."},
              "claim_boundary": "Four-lake zero-transfer evidence and three-lake +/-3-day fixed-threshold pilot; no external recalibration or same-day gate claim."}
    (RES / "step38_weis_reconciliation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(zero_summary.to_string(index=False))
    print(overall[["analysis", "rmse_frozen", "rmse_uncond", "rmse_gated",
                   "delta_gated_minus_frozen", "n_adapt", "n_harmful_adapt",
                   "n_harm_uncond", "n_harm_gated"]].to_string(index=False))
    print(json.dumps({"status": report["status"], "full_batch_sensitivity": full}, indent=2))


if __name__ == "__main__":
    main()
