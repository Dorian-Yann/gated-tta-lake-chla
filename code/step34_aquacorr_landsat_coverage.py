"""R11: coverage of strict Landsat-8/9 AquaCorr tracks for S2->L8 validation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "external" / "aquacorr" / "aquacorr_matchups.parquet"
BASE = ROOT / "data" / "external" / "aquacorr"
RES = ROOT / "results"
SENSORS = {"L8": {"B02": "rrs_483", "B03": "rrs_561", "B04": "rrs_655", "B08": "rrs_865", "SWIR1": "rrs_1609"},
           "L9": {"B02": "rrs_482", "B03": "rrs_561", "B04": "rrs_654", "B08": "rrs_865", "SWIR1": "rrs_1608"}}
BASE_COLS = ["matchup_id", "site_id", "source", "quality_tier", "lat", "lon", "date_insitu",
             "date_satellite", "sensor", "scene_id", "chla_value", "chla_srcflag", "passed_qc",
             "coord_centroid"]
VARIANTS = ["strict_post2023", "all_methods_post2023", "strict_all_years", "all_methods_qc"]


def main():
    pf = pq.ParquetFile(RAW)
    columns = sorted(set(BASE_COLS + [c for m in SENSORS.values() for c in m.values()]))
    kept = {v: [] for v in VARIANTS}
    for rg_idx in range(pf.num_row_groups):
        df = pf.read_row_group(rg_idx, columns=columns).to_pandas()
        if not set(df.sensor.unique()).intersection(SENSORS):
            continue
        df["date_insitu"] = pd.to_datetime(df.date_insitu, errors="coerce")
        df["date_satellite"] = pd.to_datetime(df.date_satellite, errors="coerce")
        df = df[df.sensor.isin(SENSORS)].copy()
        for band in ("B02", "B03", "B04", "B08", "SWIR1"):
            df[band] = np.nan
            for sensor, mapping in SENSORS.items():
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
                & np.isfinite(df[["B02", "B03", "B04", "B08", "SWIR1"]]).all(axis=1)
                & df[["B02", "B03", "B04", "B08"]].apply(lambda x: x.between(-0.05, 1.5)).all(axis=1)
                & df.SWIR1.le(0.01))
        post = df.date_insitu.gt(pd.Timestamp("2023-01-01"))
        masks = {"strict_post2023": base & recommended & extraction & post,
                 "all_methods_post2023": base & post,
                 "strict_all_years": base & recommended & extraction,
                 "all_methods_qc": base}
        for name, mask in masks.items():
            subset = df[mask].copy()
            if len(subset):
                kept[name].append(subset)
        print(f"row group {rg_idx}: " + ", ".join(f"{k}={sum(len(x) for x in v)}" for k, v in kept.items()), flush=True)
    report = {"scope": "L8/L9 coverage only; no model outcomes", "tracks": {}}
    for name, frames in kept.items():
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        out = BASE / f"aquacorr_landsat_{name}_pre_geo.parquet"
        df.to_parquet(out, index=False, compression="zstd")
        report["tracks"][name] = {"rows": len(df), "sites": int(df.site_id.nunique()) if len(df) else 0,
                                  "sources": df.source.value_counts().to_dict() if len(df) else {},
                                  "file": str(out)}
    (RES / "step34_aquacorr_landsat_coverage.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
