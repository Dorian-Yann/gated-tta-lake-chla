"""R11: assign AquaCorr strict S2/B8A records to countries and named lakes.

Natural Earth 10m polygons provide reproducible spatial provenance. Records
without a containing lake polygon are not called whole-lake evidence.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from shapely.geometry import shape, Point
from shapely.strtree import STRtree

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "external" / "aquacorr"
RES = ROOT / "results"
INPUT = None


def load_geo(name):
    return json.loads((BASE / name).read_text(encoding="utf-8"))["features"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="strict_all_years",
                        choices=["strict_all_years", "recommended_all_methods", "strict_post2023", "all_methods_qc"])
    parser.add_argument("--input", default="", help="Optional explicit pre-geo parquet")
    parser.add_argument("--tag", default="", help="Optional output tag")
    args = parser.parse_args()
    input_path = Path(args.input) if args.input else BASE / f"aquacorr_s2_b8a_{args.variant}_pre_geo.parquet"
    tag = args.tag or args.variant
    df = pd.read_parquet(input_path)
    df["lat_round"] = df.lat.round(6)
    df["lon_round"] = df.lon.round(6)
    # A source site id can occasionally reference more than one coordinate.
    # Use a coordinate-qualified station key instead of silently merging them.
    df["site_uid"] = (df.site_id.astype(str) + "|" + df.lat_round.map(lambda x: f"{x:.6f}")
                      + "|" + df.lon_round.map(lambda x: f"{x:.6f}"))
    coord_n = df.groupby("site_id").agg(nlat=("lat_round", "nunique"), nlon=("lon_round", "nunique"))
    n_ambiguous_site_ids = int(((coord_n.nlat > 1) | (coord_n.nlon > 1)).sum())

    countries = load_geo("ne_10m_admin_0_countries.geojson")
    country_geoms = [shape(f["geometry"]) for f in countries]
    country_tree = STRtree(country_geoms)
    lakes = load_geo("ne_10m_lakes.geojson")
    lake_geoms = [shape(f["geometry"]) for f in lakes]
    lake_tree = STRtree(lake_geoms)

    mapping = []
    for row in df.drop_duplicates("site_uid").itertuples():
        point = Point(float(row.lon), float(row.lat))
        cidx = list(country_tree.query(point))
        # If boundaries overlap, the smaller polygon is the more specific unit.
        cidx = sorted(cidx, key=lambda i: country_geoms[i].area)
        country = countries[cidx[0]]["properties"].get("ADMIN") if cidx else None
        is_us = bool(cidx and any(countries[i]["properties"].get("ADMIN") == "United States of America"
                                  for i in cidx))
        lidx = sorted(list(lake_tree.query(point)), key=lambda i: lake_geoms[i].area)
        if lidx:
            chosen = lidx[0]
            lake_id = f"NE10M_{chosen:04d}"
            lake_name = lakes[chosen]["properties"].get("name") or lakes[chosen]["properties"].get("name_en")
        else:
            lake_id, lake_name = None, None
        mapping.append({"site_uid": row.site_uid, "country": country, "is_us": is_us,
                        "lake_id": lake_id, "lake_name": lake_name})
    assigned = df.merge(pd.DataFrame(mapping), on="site_uid", validate="many_to_one")
    assigned.to_csv(RES / f"step32_aquacorr_lake_assignments_{tag}.csv", index=False)

    # Collapse same-site/day/sensor duplicates first; conflicting labels are excluded.
    group_cols = ["site_uid", "date_insitu", "sensor"]
    records = []
    for key, g in assigned.groupby(group_cols, dropna=False):
        if g.chla_value.nunique() > 1:
            continue
        first = g.iloc[0]
        rec = {c: first[c] for c in ["site_uid", "site_id", "source", "quality_tier", "lat", "lon",
                                    "date_insitu", "date_satellite", "sensor", "country", "is_us",
                                    "lake_id", "lake_name", "chla_value", "chla_srcflag"]}
        rec.update({"scene_id": ";".join(sorted(g.scene_id.astype(str).unique())),
                    "matchup_id": ";".join(sorted(g.matchup_id.astype(str).unique())),
                    "n_collapsed": len(g)})
        for band in ("B02", "B03", "B04", "B8A", "B08", "SWIR1"):
            if band in g.columns:
                rec[band] = float(g[band].median())
        records.append(rec)
    dedup = pd.DataFrame(records)
    srcflags = pd.to_numeric(dedup.chla_srcflag, errors="coerce").fillna(0).astype(np.int64)
    dedup["chla_method_class"] = srcflags & 0b11
    dedup["chla_recommended"] = (srcflags // 512) & 1
    # One sensor per in-situ site/day: S2A is preferred, then S2B, to avoid
    # treating same-day multi-sensor observations as independent samples.
    dedup["sensor_rank"] = dedup.sensor.map({"S2A": 0, "S2B": 1})
    dedup = dedup.sort_values(["site_uid", "date_insitu", "sensor_rank", "matchup_id"])
    dedup["n_sensor_options"] = dedup.groupby(["site_uid", "date_insitu"]).sensor.transform("nunique")
    dedup = dedup.drop_duplicates(["site_uid", "date_insitu"], keep="first").copy()
    non_us = dedup[~dedup.is_us & dedup.lake_id.notna()].copy()
    non_us = non_us.sort_values(["lake_id", "date_insitu", "site_uid", "sensor", "matchup_id"])
    non_us.to_csv(RES / f"step32_aquacorr_non_us_dedup_{tag}.csv", index=False)

    lake_counts = non_us.groupby(["lake_id", "lake_name", "country"], dropna=False).agg(
        n=("matchup_id", "size"), sites=("site_uid", "nunique"),
        first=("date_insitu", "min"), last=("date_insitu", "max")).reset_index()
    lake_counts["n_full_batches"] = lake_counts.n // 64
    lake_counts = lake_counts.sort_values("n", ascending=False)
    lake_counts.to_csv(RES / f"step32_aquacorr_lake_coverage_{tag}.csv", index=False)
    summary = {
        "scope": "country/lake assignment and deduplication only; no model outcomes",
        "variant": tag,
        "input_rows": len(df), "input_site_ids": int(df.site_id.nunique()),
        "input_coordinate_qualified_sites": int(df.site_uid.nunique()),
        "site_ids_with_multiple_coordinates": n_ambiguous_site_ids,
        "country_unassigned": int(assigned.country.isna().sum()),
        "lake_unassigned": int(assigned.lake_id.isna().sum()),
        "us_rows": int(assigned.is_us.sum()),
        "dedup_rows_all_countries_and_lakes": len(dedup),
        "non_us_named_lake_rows": len(non_us),
        "non_us_named_lakes": int(non_us.lake_id.nunique()),
        "non_us_sites": int(non_us.site_uid.nunique()),
        "duplicate_rows_collapsed_or_dropped": len(df) - len(dedup),
        "lakes_with_at_least_64_samples": int((lake_counts.n >= 64).sum()),
        "lakes_with_at_least_320_samples": int((lake_counts.n >= 320).sum()),
        "sources": non_us.source.value_counts().to_dict(),
        "sensor_counts": non_us.sensor.value_counts().to_dict(),
        "country_counts": non_us.country.value_counts().to_dict(),
        "note": "Only points inside Natural Earth 10m lake polygons count as named whole-lake evidence",
    }
    (RES / f"step32_aquacorr_spatial_summary_{tag}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(lake_counts.head(30).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
