"""R12: full XML/window input reconstruction and WEIS label diagnostics."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
BASE = ROOT / "data" / "external" / "korea_weis"
BANDS = ["B02", "B03", "B04", "B08"]
TRACKS = {"same_day": "step36_weis_satellite_matchups_same_day.csv",
          "within_1d": "step36_weis_satellite_matchups_within_1d.csv",
          "within_3d": "step36_weis_satellite_matchups_within_3d.csv"}


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def diagnostic(g, track):
    d = g.label_diff.abs()
    return {"qc_track": track, "n": len(g), "n_lakes": g.Hylak_id.nunique(),
            "exact": int((d < 1e-9).sum()), "nonminor": int((d >= 0.01).sum()),
            "max_abs_diff": float(d.max())}


def main():
    rad = pd.read_csv(RES / "step36_weis_scene_radiometry.csv")
    assert len(rad) == 792 and rad.item_id.nunique() == 792
    assert rad.radiometry_verified.all()
    assert (rad.reflectance_denominator_verified == 10000).all()
    primary = pd.read_csv(RES / "step36_weis_satellite_matchups_qc_all.csv")
    assert len(primary) == 1758
    assert primary.radiometry_source.eq("scene_product_xml").all()
    rad_map = rad.set_index("item_id")
    rows = []
    for r in primary.itertuples():
        a = np.load(BASE / "windows" / f"{r.match_id}.npy", allow_pickle=False)
        assert a.shape == (6, 5, 5) and np.isfinite(a).all()
        assert np.all(a[4].astype(int) == 6) and np.all(a[5] == 255)
        rr = rad_map.loc[r.item_id]
        offset = float(rr.boa_offset_verified)
        denominator = float(rr.reflectance_denominator_verified)
        cube = (a[:4].astype(float) + offset) / denominator
        reconstructed = cube.mean(axis=(1, 2))
        spatial_cv = float(np.mean(cube.std(axis=(1, 2)) / np.maximum(np.abs(reconstructed), 1e-6)))
        negative_cell_fraction = float(np.mean(cube < 0))
        stored = np.array([getattr(r, b) for b in BANDS], dtype=float)
        diff = float(np.max(np.abs(reconstructed - stored)))
        assert diff < 1e-12
        assert abs(float(r.boa_add_offset) - offset) < 1e-12
        assert abs(float(r.reflectance_denominator) - denominator) < 1e-12
        rows.append({"match_id": r.match_id, "Hylak_id": r.Hylak_id, "item_id": r.item_id,
                     "processing_baseline": r.processing_baseline, "max_band_abs_diff": diff,
                     "offset": offset, "denominator": denominator, "spatial_cv": spatial_cv,
                     "negative_cell_fraction": negative_cell_fraction})
    reconstruction = pd.DataFrame(rows)
    reconstruction.to_csv(RES / "step42_weis_input_reconstruction.csv", index=False)
    by_lake = reconstruction.groupby("Hylak_id").agg(
        n=("match_id", "size"), scenes=("item_id", "nunique"),
        max_band_abs_diff=("max_band_abs_diff", "max"),
        spatial_cv_median=("spatial_cv", "median"),
        spatial_cv_p90=("spatial_cv", lambda x: float(x.quantile(0.9))),
        records_with_negative_cells=("negative_cell_fraction", lambda x: int((x > 0).sum())),
        negative_cell_fraction_max=("negative_cell_fraction", "max")).reset_index()
    by_lake.to_csv(RES / "step42_weis_input_reconstruction_by_lake.csv", index=False)
    diagnostics = []
    candidates = pd.read_csv(RES / "step35_weis_matchup_candidates.csv")
    diagnostics.append(diagnostic(candidates, "candidates"))
    for track, filename in TRACKS.items():
        d = pd.read_csv(RES / filename)
        diagnostics.append(diagnostic(d, track))
        for lake, g in d.groupby("Hylak_id"):
            rec = diagnostic(g, track)
            rec["Hylak_id"] = int(lake)
            diagnostics.append(rec)
    diag = pd.DataFrame(diagnostics)
    diag.to_csv(RES / "step42_weis_label_diagnostics.csv", index=False)
    pred = pd.read_csv(RES / "step37_weis_zero_transfer_predictions.csv")
    label_frames = []
    for track, filename in TRACKS.items():
        d = pd.read_csv(RES / filename, usecols=["match_id", "label_diff"])
        d.insert(0, "qc_track", track)
        label_frames.append(d)
    pred = pred.merge(pd.concat(label_frames), on=["qc_track", "match_id"], how="left", validate="many_to_one")
    exact = pred[pred.label_diff.abs() < 1e-9].copy()
    per_seed = []
    for (track, seed), g in exact.groupby(["qc_track", "seed"]):
        per_seed.append({"qc_track": track, "seed": seed, "n": len(g), "n_lakes": g.Hylak_id.nunique(),
                         "rmse_frozen": rmse(g.y_log10, g.pred_frozen),
                         "rmse_adabn": rmse(g.y_log10, g.pred_adabn)})
    ps = pd.DataFrame(per_seed)
    ps["delta_adabn_minus_frozen"] = ps.rmse_adabn - ps.rmse_frozen
    ps.to_csv(RES / "step42_weis_label_consistency_zero_transfer_by_seed.csv", index=False)
    summary = ps.groupby("qc_track").agg(n=("n", "max"), n_lakes=("n_lakes", "max"),
        frozen_mean=("rmse_frozen", "mean"), adabn_mean=("rmse_adabn", "mean"),
        delta_mean=("delta_adabn_minus_frozen", "mean"),
        delta_sd=("delta_adabn_minus_frozen", lambda x: float(x.std(ddof=0)))).reset_index()
    summary.to_csv(RES / "step42_weis_label_consistency_zero_transfer_summary.csv", index=False)
    coverage = exact[exact.qc_track.eq("within_3d") & exact.seed.eq(0)].groupby("Hylak_id").size().rename("n").reset_index()
    coverage["full_batches"] = coverage.n // 64
    coverage["gate_evaluable"] = coverage.full_batches.ge(5)
    coverage.to_csv(RES / "step42_weis_label_consistency_gate_coverage.csv", index=False)
    report = {"status": "passed", "protocol_id": "r12_reviewer_revision_v1",
              "radiometry_scenes_verified": len(rad), "radiometry_scenes_total": 792,
              "radiometry_verified_baselines": {str(k): int(v) for k, v in rad.processing_baseline.value_counts().sort_index().items()},
              "primary_records_reconstructed": len(reconstruction),
              "primary_xml_records": int(primary.radiometry_source.eq("scene_product_xml").sum()),
              "primary_fallback_records": int(primary.radiometry_source.eq("processing_baseline_rule").sum()),
              "max_band_abs_diff": float(reconstruction.max_band_abs_diff.max()),
              "spatial_cv_median": float(reconstruction.spatial_cv.median()),
              "spatial_cv_p90": float(reconstruction.spatial_cv.quantile(0.9)),
              "records_with_negative_cells": int((reconstruction.negative_cell_fraction > 0).sum()),
              "label_consistency_zero_transfer_rows": len(exact),
              "label_consistency_gate_lakes": coverage.loc[coverage.gate_evaluable, "Hylak_id"].tolist(),
              "source_version_difference_explained": False,
              "source_version_limitation": "Public fields do not establish why raw and OOF labels differ; raw itemCloa remains primary and OOF is diagnostic only."}
    (RES / "step42_r12_input_label_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
