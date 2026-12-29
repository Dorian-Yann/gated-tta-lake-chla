"""R11: audit AquaCorr schema and build the pre-geographic S2/B8A QC pool.

This stage evaluates coverage and data quality only. No retrieval-model outcome
is computed. The target band is B8A because AquaCorr contains no S2 B08 band.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "external" / "aquacorr" / "aquacorr_matchups.parquet"
OUT = ROOT / "data" / "external" / "aquacorr" / "aquacorr_s2_b8a_pre_geo.parquet"
RES = ROOT / "results"
T0 = pd.Timestamp("2023-01-01")
S2 = {"S2A": {"B02": "rrs_492", "B03": "rrs_560", "B04": "rrs_665", "B8A": "rrs_865", "SWIR1": "rrs_1614"},
      "S2B": {"B02": "rrs_492", "B03": "rrs_559", "B04": "rrs_665", "B8A": "rrs_864", "SWIR1": "rrs_1610"}}
BASE = ["matchup_id", "site_id", "source", "quality_tier", "lat", "lon", "date_insitu",
        "date_satellite", "sensor", "scene_id", "chla_value", "chla_srcflag", "passed_qc",
        "coord_centroid"]


def md5(path):
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    pf = pq.ParquetFile(RAW)
    columns = sorted(set(BASE + [c for m in S2.values() for c in m.values()]))
    total = passed = centroid = chla_nn = recommended = extraction = 0
    sites = set()
    kept = []
    stages = []
    for rg_idx in range(pf.num_row_groups):
        df = pf.read_row_group(rg_idx, columns=columns).to_pandas()
        total += len(df)
        sites.update(df.site_id.dropna().unique().tolist())
        passed += int(df.passed_qc.fillna(False).sum())
        centroid += int(df.coord_centroid.eq(1).sum())
        flags = pd.to_numeric(df.chla_srcflag, errors="coerce").fillna(0).astype(np.int64)
        chla_nn += int(df.chla_value.notna().sum())
        recommended += int(((flags // 512) & 1).eq(1).sum())
        extraction += int((flags & 0b11).eq(1).sum())
        if not set(df.sensor.unique()).intersection(S2):
            continue
        df["date_insitu"] = pd.to_datetime(df.date_insitu, errors="coerce")
        df["date_satellite"] = pd.to_datetime(df.date_satellite, errors="coerce")
        df = df[df.sensor.isin(S2)].copy()
        for band in ("B02", "B03", "B04", "B8A", "SWIR1"):
            df[band] = np.nan
            for sensor, mapping in S2.items():
                mask = df.sensor.eq(sensor)
                values = pd.to_numeric(df.loc[mask, mapping[band]], errors="coerce")
                values = values.mask(values.abs() > 1e30)
                df.loc[mask, band] = values
        masks = []
        masks.append(("S2A/S2B", pd.Series(True, index=df.index)))
        masks.append(("post_2023-01-01", df.date_insitu.gt(T0)))
        masks.append(("passed_qc", df.passed_qc.fillna(False).astype(bool)))
        masks.append(("coord_centroid_zero", df.coord_centroid.eq(0)))
        masks.append(("chla_present_and_0.01_to_700", df.chla_value.between(0.01, 700)))
        masks.append(("extraction_lab_recommended_not_outlier",
                      (flags.loc[df.index] & 0b11).eq(1) & ((flags.loc[df.index] // 512) & 1).eq(1)
                      & ((flags.loc[df.index] // 256) & 1).eq(0)))
        masks.append(("same_calendar_day", df.date_insitu.eq(df.date_satellite)))
        finite = np.isfinite(df[["B02", "B03", "B04", "B8A", "SWIR1"]]).all(axis=1)
        masks.append(("four_bands_and_swir_finite", finite))
        physical = df[["B02", "B03", "B04", "B8A"]].apply(
            lambda x: x.between(-0.05, 1.5)).all(axis=1)
        masks.append(("physical_reflectance_range", physical))
        masks.append(("swir1_water_purity_le_0.01", df.SWIR1.le(0.01)))
        current = df.copy()
        for name, mask in masks:
            current = current[mask.loc[current.index]].copy()
            stages.append({"stage": name, "rows_cumulative": len(current),
                           "sites_cumulative": int(current.site_id.nunique())})
        kept.append(current)
        print(f"row group {rg_idx}: S2/B8A QC pool {len(current)}", flush=True)
    pool = pd.concat(kept, ignore_index=True) if kept else pd.DataFrame(columns=columns)
    pool.to_parquet(OUT, index=False, compression="zstd")
    report = {
        "scope": "pre-geographic coverage/QC only; no model outcomes",
        "source_file": str(RAW), "source_md5": md5(RAW),
        "rows": total, "row_groups": pf.num_row_groups, "columns": len(pf.schema_arrow.names),
        "official_reconciliation": {"passed_qc": passed, "coord_centroid": centroid,
                                    "unique_sites": len(sites), "chla_nonnull": chla_nn,
                                    "chla_recommended": recommended,
                                    "chla_extraction_or_lab": extraction},
        "expected": {"total_matchups": 1984387, "passed_qc": 935740, "unique_sites": 202029,
                     "coord_centroid_matchups": 98165, "chla_matchups": 616327,
                     "chla_recommended": 147929, "chla_extraction_or_lab": 137815},
        "target": "S2A/S2B B8A variant; AquaCorr has no B08 column",
        "sensor_bands": S2, "t0": str(T0.date()), "swir1_max": 0.01,
        "sequential_qc_stages": stages,
        "pre_geo_pool": {"rows": len(pool), "sites": int(pool.site_id.nunique()),
                         "file": str(OUT)},
        "country_and_lake_mapping_completed": False,
    }
    assert passed == 935740 and centroid == 98165 and len(sites) == 202029
    assert chla_nn == 616327 and recommended == 147929 and extraction == 137815
    (RES / "step30_aquacorr_coverage.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    if len(pool):
        print(pool[["matchup_id", "site_id", "source", "sensor", "lat", "lon", "date_insitu",
                    "chla_value", "B02", "B03", "B04", "B8A", "SWIR1"]].head(8).to_string(index=False))


if __name__ == "__main__":
    main()
