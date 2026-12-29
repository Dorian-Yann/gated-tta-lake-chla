"""R11 coverage-only comparison of defensible AquaCorr QC tracks.

Tracks are compared before any model outcome analysis. The preferred primary
track remains strict_all_years (extraction/lab + recommended, all S2 years).
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "external" / "aquacorr" / "aquacorr_matchups.parquet"
BASE_OUT = ROOT / "data" / "external" / "aquacorr"
RES = ROOT / "results"
S2 = {"S2A": {"B02": "rrs_492", "B03": "rrs_560", "B04": "rrs_665", "B8A": "rrs_865", "SWIR1": "rrs_1614"},
      "S2B": {"B02": "rrs_492", "B03": "rrs_559", "B04": "rrs_665", "B8A": "rrs_864", "SWIR1": "rrs_1610"}}
BASE = ["matchup_id", "site_id", "source", "quality_tier", "lat", "lon", "date_insitu",
        "date_satellite", "sensor", "scene_id", "chla_value", "chla_srcflag", "passed_qc",
        "coord_centroid"]
VARIANTS = ["strict_post2023", "strict_all_years", "extraction_all_years", "recommended_all_methods", "all_methods_qc"]


def main():
    pf = pq.ParquetFile(RAW)
    columns = sorted(set(BASE + [c for m in S2.values() for c in m.values()]))
    kept = {v: [] for v in VARIANTS}
    for rg_idx in range(pf.num_row_groups):
        df = pf.read_row_group(rg_idx, columns=columns).to_pandas()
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
                df.loc[mask, band] = values.mask(values.abs() > 1e30)
        flags = pd.to_numeric(df.chla_srcflag, errors="coerce").fillna(0).astype(np.int64)
        recommended = ((flags // 512) & 1).eq(1)
        extraction = (flags & 0b11).eq(1)
        not_outlier = ((flags // 256) & 1).eq(0)
        base = (df.passed_qc.fillna(False).astype(bool) & df.coord_centroid.eq(0)
                & df.chla_value.between(0.01, 700) & not_outlier
                & df.date_insitu.eq(df.date_satellite)
                & np.isfinite(df[["B02", "B03", "B04", "B8A", "SWIR1"]]).all(axis=1)
                & df[["B02", "B03", "B04", "B8A"]].apply(lambda x: x.between(-0.05, 1.5)).all(axis=1)
                & df.SWIR1.le(0.01))
        variant_masks = {
            "strict_post2023": base & recommended & extraction & df.date_insitu.gt(pd.Timestamp("2023-01-01")),
            "strict_all_years": base & recommended & extraction,
            "extraction_all_years": base & extraction,
            "recommended_all_methods": base & recommended,
            "all_methods_qc": base,
        }
        for name, mask in variant_masks.items():
            subset = df[mask].copy()
            if len(subset):
                kept[name].append(subset)
        print(f"row group {rg_idx}: " + ", ".join(f"{k}={sum(len(x) for x in v)}" for k, v in kept.items()), flush=True)
    report = {"scope": "coverage only; no model outcomes", "tracks": {}}
    for name, frames in kept.items():
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        out = BASE_OUT / f"aquacorr_s2_b8a_{name}_pre_geo.parquet"
        df.to_parquet(out, index=False, compression="zstd")
        report["tracks"][name] = {
            "rows": len(df), "sites": int(df.site_id.nunique()) if len(df) else 0,
            "sources": df.source.value_counts().to_dict() if len(df) else {},
            "years": sorted(pd.to_datetime(df.date_insitu).dt.year.unique().tolist()) if len(df) else [],
            "file": str(out),
        }
    (RES / "step31_aquacorr_coverage_variants.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
