"""R11: prepare real WEIS/Sentinel-2 candidate matchups from public raw tables.

Coverage is used only to select the three highest-coverage HydroLAKES lakes for
an initial pilot. No retrieval outcome is inspected in this stage.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "external" / "korea_weis"
RES = ROOT / "results"
TOP_N_LAKES = 4


def dms_to_deg(deg, minutes, seconds, sign=1):
    return sign * (deg + minutes / 60.0 + seconds / 3600.0)


def main():
    oof = pd.read_csv(BASE / "oof_predictions.csv")
    oof = oof[oof.parameter.eq("Chl-a")].copy()
    oof["obs_date"] = pd.to_datetime(oof.obs_date)
    oof = oof.sort_values(["ptNo", "obs_date"]).drop_duplicates(["ptNo", "obs_date"], keep="first")
    raw_cols = ["PT_NO", "wmcymd", "wmdep", "itemCloa", "lonDgr", "lonMin", "lonSec",
                "latDgr", "latMin", "latSec"]
    raw = pd.read_parquet(BASE / "paper1_dataset_v1/tier2/raw_water_quality_measurements.parquet",
                          columns=raw_cols)
    raw = raw[raw.itemCloa.notna()].copy()
    raw["wmcymd"] = pd.to_datetime(raw.wmcymd)
    raw = raw.sort_values(["PT_NO", "wmcymd", "wmdep"]).drop_duplicates(["PT_NO", "wmcymd"], keep="first")
    merged = raw.merge(oof[["ptNo", "obs_date", "st_type", "delta_days", "y_true"]],
                       left_on=["PT_NO", "wmcymd"], right_on=["ptNo", "obs_date"],
                       how="inner", validate="one_to_one")
    merged["label_diff"] = merged.itemCloa - merged.y_true
    aerosol = pd.read_csv(BASE / "matchup_aerosol_flags.csv")
    aerosol["obs_date"] = pd.to_datetime(aerosol.obs_date)
    aerosol["hls_date"] = pd.to_datetime(aerosol.hls_date)
    merged = merged.merge(aerosol[["ptNo", "obs_date", "hls_date", "high_aerosol"]],
                          on=["ptNo", "obs_date"], how="left", validate="one_to_one")
    hydro = pd.read_csv(BASE / "hydrolakes_station_match.csv")
    merged = merged.merge(hydro[["ptNo", "Hylak_id", "Lake_area_km2", "match_method"]],
                          on="ptNo", how="left", validate="many_to_one")
    # Prefer the curated station-coordinate table over incomplete per-record DMS fields.
    nodes = pd.read_csv(BASE / "paper1_dataset_v1/nodes.csv")
    nodes = nodes.rename(columns={"station_id": "PT_NO"})[["PT_NO", "lat", "lon"]]
    merged = merged.merge(nodes, on="PT_NO", how="left", validate="many_to_one")
    merged["label"] = merged.itemCloa
    valid = (merged.lon.between(-180, 180) & merged.lat.between(-90, 90)
             & merged.label.between(0.01, 700) & merged.Hylak_id.notna()
             & merged.hls_date.notna() & merged.delta_days.abs().le(3))
    candidates = merged[valid].copy()
    candidates["Hylak_id"] = candidates.Hylak_id.astype(int)
    coverage = candidates.groupby("Hylak_id").agg(
        n_matchups=("PT_NO", "size"), n_dates=("obs_date", "nunique"),
        n_stations=("PT_NO", "nunique"), first=("obs_date", "min"), last=("obs_date", "max"),
        same_day=("delta_days", lambda x: int((x == 0).sum())),
        within_1d=("delta_days", lambda x: int((x.abs() <= 1).sum())),
        within_3d=("delta_days", lambda x: int((x.abs() <= 3).sum())),
        coordinate_match_methods=("match_method", lambda x: ";".join(sorted(set(x.astype(str)))))).reset_index()
    coverage = coverage.sort_values(["n_dates", "Hylak_id"], ascending=[False, True]).reset_index(drop=True)
    coverage["coverage_rank"] = np.arange(1, len(coverage) + 1)
    coverage.to_csv(RES / "step35_weis_lake_coverage.csv", index=False)
    selected = coverage.head(TOP_N_LAKES).Hylak_id.tolist()
    out = candidates[candidates.Hylak_id.isin(selected)].copy()
    out["lake_key"] = out.Hylak_id.map(lambda x: f"Hylak_{x}")
    keep = ["lake_key", "Hylak_id", "PT_NO", "st_type", "obs_date", "hls_date", "delta_days",
            "lat", "lon", "label", "y_true", "label_diff", "high_aerosol", "match_method"]
    out = out[keep].sort_values(["lake_key", "hls_date", "PT_NO", "obs_date"])
    out.to_csv(RES / "step35_weis_matchup_candidates.csv", index=False)
    summary = {
        "scope": "candidate coverage only; no model outcomes",
        "raw_oof_exact_station_date_matches": len(merged),
        "oof_unique_station_dates": 46933,
        "match_fraction": len(merged) / 46933,
        "max_abs_label_diff": float(merged.label_diff.abs().max()),
        "n_nonfinite_coordinate": int((~(merged.lon.between(-180, 180) & merged.lat.between(-90, 90))).sum()),
        "selected_lakes_by_coverage_only": selected,
        "selected_rows": len(out),
        "selected_same_day": int((out.delta_days == 0).sum()),
        "selected_within_1d": int((out.delta_days.abs() <= 1).sum()),
        "selected_within_3d": int((out.delta_days.abs() <= 3).sum()),
        "selected_station_count": int(out.PT_NO.nunique()),
        "target_sensor": "Sentinel-2 B08 (not B8A)",
        "raw_data_source": "paper1_dataset_v1 raw_water_quality_measurements.parquet + public oof/hls metadata",
        "no_api_key_used": True,
    }
    (RES / "step35_weis_prepare_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(coverage.head(15).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
