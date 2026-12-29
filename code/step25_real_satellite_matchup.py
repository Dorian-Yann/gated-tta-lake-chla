"""R10: build real China-18 in-situ/Sentinel-2 L2A matchups.

The script has three explicit stages:
  stac      search and cache same-day scenes, then deterministically assign items
  extract   cache 5x5, 10 m target-grid windows for every assigned sample
  summarize apply the pre-fixed primary/sensitivity QC and write analysis tables

No chlorophyll-a model is run here. Requests and raw responses remain traceable.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pandas as pd
from rasterio.warp import transform, transform_bounds

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CACHE = ROOT / "data" / "external" / "sentinel2_matchups"
STAC_DIR = CACHE / "stac"
WINDOW_DIR = CACHE / "windows"
META_DIR = CACHE / "metadata"
sys.path.insert(0, str(ROOT / "code"))
from step24_rsr_external_pilot import china_data  # noqa: E402

STAC_API = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
DATA_API = "https://planetarycomputer.microsoft.com/api/data/v1/item/bbox"
COLLECTION = "sentinel-2-l2a"
ASSETS = ["B02", "B03", "B04", "B08", "SCL"]
CURL = ["curl", "-4", "--tlsv1.2", "--tls-max", "1.2", "--ssl-no-revoke",
        "--http1.1", "--retry", "6", "--retry-all-errors", "--retry-delay", "1",
        "--connect-timeout", "25", "--max-time", "180", "-fsSL"]
BAD_SCL = {0, 1, 3, 8, 9, 10, 11}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def curl_get(url: str, dest: Path, validator) -> None:
    """Download to a temporary file and atomically cache only validated content."""
    part = dest.with_suffix(dest.suffix + ".part")
    try:
        run = subprocess.run(CURL + [url, "-o", str(part)], capture_output=True,
                             text=True, timeout=900)
        if run.returncode:
            raise RuntimeError(f"curl exit {run.returncode}: {run.stderr.strip()[-1200:]}")
        validator(part)
        part.replace(dest)
    finally:
        if part.exists():
            part.unlink()


def valid_json(path: Path) -> None:
    with path.open(encoding="utf-8") as f:
        obj = json.load(f)
    if obj.get("type") != "FeatureCollection" or "features" not in obj:
        raise ValueError("not a STAC FeatureCollection")


def valid_npy(path: Path) -> None:
    a = np.load(path, allow_pickle=False)
    if a.shape != (6, 5, 5):
        raise ValueError(f"unexpected array shape {a.shape}")


def valid_token(path: Path) -> None:
    with path.open(encoding="utf-8") as f:
        obj = json.load(f)
    if not obj.get("token") or not obj.get("msft:expiry"):
        raise ValueError("invalid SAS response")


def valid_xml(path: Path) -> None:
    ET.parse(path)


def load_samples() -> pd.DataFrame:
    df = china_data()
    keep = ["OID", "waterbody", "Date", "Longitude", "Latitude", "label", "source_row"]
    df = df[keep].copy()
    raw_date = df["Date"].astype(str).str.strip()
    parts = raw_date.str.extract(r"^(?P<day>\d{4}_\d{1,2}_\d{1,2})(?:\s+(?P<h>\d+):(?P<m>\d+):(?P<s>\d+))?$")
    base = pd.to_datetime(parts["day"].str.replace("_", "-", regex=False),
                          errors="coerce", format="%Y-%m-%d")
    hms = parts[["h", "m", "s"]].apply(pd.to_numeric, errors="coerce").fillna(0)
    parsed = base + pd.to_timedelta(hms.h * 3600 + hms.m * 60 + hms.s, unit="s")
    if parsed.isna().any() or parts.day.isna().any():
        raise ValueError(f"unparsed in-situ dates: {df.loc[parsed.isna(), 'Date'].tolist()[:5]}")
    df["timestamp_second_overflow"] = hms.s.ge(60)
    df["datetime_local"] = parsed
    df["date"] = parsed.dt.strftime("%Y-%m-%d")
    return df.sort_values(["waterbody", "date", "datetime_local", "OID"]).reset_index(drop=True)


def point_in_ring(lon: float, lat: float, ring: list[list[float]]) -> bool:
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i][:2]
        xj, yj = ring[j][:2]
        crosses = (yi > lat) != (yj > lat)
        if crosses and lon < (xj - xi) * (lat - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def point_in_polygon(lon: float, lat: float, polygon: list) -> bool:
    return bool(polygon and point_in_ring(lon, lat, polygon[0]) and
                not any(point_in_ring(lon, lat, hole) for hole in polygon[1:]))


def item_contains(item: dict, lon: float, lat: float) -> bool:
    bbox = item.get("bbox")
    if bbox and not (bbox[0] <= lon <= bbox[2] and bbox[1] <= lat <= bbox[3]):
        return False
    geom = item.get("geometry") or {}
    if geom.get("type") == "Polygon":
        return point_in_polygon(lon, lat, geom.get("coordinates", []))
    if geom.get("type") == "MultiPolygon":
        return any(point_in_polygon(lon, lat, p) for p in geom.get("coordinates", []))
    return bool(bbox)


def search_url(group: pd.DataFrame) -> str:
    # A small pad avoids losing a geometry because of floating-point boundary effects.
    bbox = [group.Longitude.min() - 0.001, group.Latitude.min() - 0.001,
            group.Longitude.max() + 0.001, group.Latitude.max() + 0.001]
    day = group.date.iloc[0]
    params = {"collections": COLLECTION, "bbox": ",".join(f"{x:.8f}" for x in bbox),
              "datetime": f"{day}T00:00:00Z/{day}T23:59:59Z", "limit": "100"}
    return STAC_API + "?" + urlencode(params)


def stage_stac(df: pd.DataFrame, workers: int) -> None:
    groups = [(f"D{i:03d}", g.copy()) for i, (_, g) in enumerate(
        df.groupby(["waterbody", "date"], sort=True), start=1)]

    def fetch_one(entry):
        gid, group = entry
        dest = STAC_DIR / f"{gid}.json"
        url = search_url(group)
        if not dest.exists():
            curl_get(url, dest, valid_json)
        meta = {"group_id": gid, "waterbody": group.waterbody.iloc[0],
                "date": group.date.iloc[0], "n_samples": len(group),
                "query_url": url, "retrieved_utc": utc_now()}
        (STAC_DIR / f"{gid}.meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        with dest.open(encoding="utf-8") as f:
            return gid, group, json.load(f)["features"]

    assignments = []
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch_one, entry) for entry in groups]
        for n, future in enumerate(cf.as_completed(futures), start=1):
            gid, group, items = future.result()
            for row in group.itertuples():
                candidates = [x for x in items if item_contains(x, row.Longitude, row.Latitude)
                              and str(x.get("properties", {}).get("datetime", ""))[:10] == row.date]
                candidates.sort(key=lambda x: (float(x["properties"].get("eo:cloud_cover", math.inf)),
                                               x["id"]))
                item = candidates[0] if candidates else None
                rec = {"OID": row.OID, "group_id": gid, "waterbody": row.waterbody,
                       "date": row.date, "status": "assigned" if item else "no_same_day_scene"}
                if item:
                    p = item["properties"]
                    rec.update({"item_id": item["id"], "item_datetime": p.get("datetime"),
                                "item_crs": f"EPSG:{p['proj:epsg']}",
                                "processing_baseline": p.get("s2:processing_baseline"),
                                "scene_cloud_cover": p.get("eo:cloud_cover"),
                                "n_candidates": len(candidates),
                                "product_metadata_href": item.get("assets", {}).get(
                                    "product-metadata", {}).get("href")})
                assignments.append(rec)
            print(f"STAC {n}/{len(groups)} {gid} {group.waterbody.iloc[0]} "
                  f"{group.date.iloc[0]}: {len(items)} items", flush=True)
    out = pd.DataFrame(assignments)
    key = df[["OID", "waterbody", "date", "datetime_local", "timestamp_second_overflow",
              "Longitude", "Latitude", "label", "source_row"]]
    out = key.merge(out.drop(columns=["waterbody", "date"]), on="OID", validate="one_to_one")
    out.to_csv(META_DIR / "assignments.csv", index=False)
    print(out.status.value_counts().to_string(), flush=True)


def stage_radiometry() -> None:
    """Verify BOA offsets from every assigned scene's actual product XML."""
    assigned = pd.read_csv(META_DIR / "assignments.csv")
    scenes = assigned[assigned.status.eq("assigned")].drop_duplicates("item_id")
    token_path = META_DIR / "sas_token_temporary.json"
    curl_get("https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel2l2a01/sentinel2-l2",
             token_path, valid_token)
    token = json.loads(token_path.read_text(encoding="utf-8"))["token"]
    rows = []
    try:
        for row in scenes.itertuples():
            dest = META_DIR / f"radiometry_{row.item_id}.xml"
            if not dest.exists():
                curl_get(row.product_metadata_href + "?" + token, dest, valid_xml)
            root = ET.parse(dest).getroot()
            offsets, quantification = [], []
            for element in root.iter():
                tag = element.tag.split("}")[-1]
                if tag == "BOA_ADD_OFFSET" and element.text:
                    offsets.append(float(element.text))
                if tag == "BOA_QUANTIFICATION_VALUE" and element.text:
                    quantification.append(float(element.text))
            baseline = float(row.processing_baseline)
            expected = -1000.0 if baseline >= 4.0 else 0.0
            unique_offsets = sorted(set(offsets))
            actual = unique_offsets[0] if len(unique_offsets) == 1 else (0.0 if not unique_offsets else math.nan)
            q_values = sorted(set(quantification))
            q_actual = q_values[0] if len(q_values) == 1 else math.nan
            verified = bool(np.isfinite(actual) and np.isfinite(q_actual) and
                            actual == expected and q_actual == 10000.0)
            rows.append({"item_id": row.item_id, "processing_baseline": baseline,
                         "boa_offset_verified": actual, "reflectance_denominator_verified": q_actual,
                         "xml_offset_values": ";".join(str(x) for x in unique_offsets),
                         "radiometry_verified": verified,
                         "metadata_file": str(dest.relative_to(ROOT))})
            print(f"RADIOMETRY {row.item_id}: baseline={baseline} offset={actual} "
                  f"quantification={q_actual} verified={verified}", flush=True)
    finally:
        if token_path.exists():
            token_path.unlink()
    out = pd.DataFrame(rows)
    out.to_csv(RES / "step25_scene_radiometry.csv", index=False)
    if not out.radiometry_verified.all():
        raise RuntimeError("one or more scenes failed radiometric metadata verification")


def target_bbox(lon: float, lat: float, crs: str, half_size: float = 25.0):
    x, y = transform("EPSG:4326", crs, [lon], [lat])
    cx, cy = x[0], y[0]
    target = (cx - half_size, cy - half_size, cx + half_size, cy + half_size)
    bounds = list(transform_bounds(crs, "EPSG:4326", *target, densify_pts=21))
    m_lon = 111320.0 * math.cos(math.radians(lat))
    m_lat = 110574.0
    for _ in range(20):
        actual = transform_bounds("EPSG:4326", crs, *bounds, densify_pts=21)
        bounds[0] += (target[0] - actual[0]) / m_lon
        bounds[1] += (target[1] - actual[1]) / m_lat
        bounds[2] += (target[2] - actual[2]) / m_lon
        bounds[3] += (target[3] - actual[3]) / m_lat
    actual = transform_bounds("EPSG:4326", crs, *bounds, densify_pts=21)
    if max(abs(a - b) for a, b in zip(target, actual)) > 0.01:
        raise ValueError(f"target-grid inversion failed: target={target}, actual={actual}")
    return target, bounds, actual


def window_url(row, bounds) -> str:
    bbox = ",".join(f"{x:.12f}" for x in bounds)
    params = [("collection", COLLECTION), ("item", row.item_id),
              ("dst_crs", row.item_crs), ("resampling", "nearest")]
    params.extend(("assets", asset) for asset in ASSETS)
    return f"{DATA_API}/{bbox}/5x5.npy?" + urlencode(params)


def stage_extract(workers: int, only_oid: str = "") -> None:
    assigned = pd.read_csv(META_DIR / "assignments.csv")
    assigned = assigned[assigned.status.eq("assigned")]
    if only_oid:
        assigned = assigned[assigned.OID.eq(only_oid)]
    jobs = []
    for row in assigned.itertuples():
        target, bounds, actual = target_bbox(row.Longitude, row.Latitude, row.item_crs)
        meta = {"OID": row.OID, "item_id": row.item_id, "item_crs": row.item_crs,
                "target_bounds_item_crs": target, "request_bbox_wgs84": bounds,
                "verified_output_bounds_item_crs": actual, "width": 5, "height": 5,
                "resolution_m": 10, "assets": ASSETS, "mask_band": 6,
                "request_url": window_url(row, bounds), "created_utc": utc_now()}
        (META_DIR / f"window_{row.OID}.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        jobs.append((row.OID, meta["request_url"], WINDOW_DIR / f"{row.OID}.npy"))

    def fetch(job):
        oid, url, dest = job
        if dest.exists():
            try:
                valid_npy(dest)
                return oid, "cached"
            except Exception:
                dest.unlink()
        curl_get(url, dest, valid_npy)
        return oid, "downloaded"

    counts = {"cached": 0, "downloaded": 0}
    failures = []
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, job) for job in jobs]
        for n, future in enumerate(cf.as_completed(futures), start=1):
            try:
                oid, state = future.result()
                counts[state] += 1
                print(f"WINDOW {n}/{len(jobs)} {oid} {state}", flush=True)
            except Exception as exc:
                failures.append(str(exc))
                print(f"WINDOW {n}/{len(jobs)} ERROR {str(exc)[-500:]}", flush=True)
    report = {"n_jobs": len(jobs), **counts, "n_failures": len(failures),
              "failures": failures, "finished_utc": utc_now()}
    (META_DIR / "extract_last_run.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if failures:
        raise RuntimeError(f"{len(failures)} window downloads failed; rerun to resume")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def qc_row(row) -> dict:
    rec = row._asdict()
    rec.pop("Index", None)
    dest = WINDOW_DIR / f"{row.OID}.npy"
    rec.update({"qc_primary": False, "qc_sensitivity": False, "qc_failure": ""})
    if row.status != "assigned":
        rec["qc_failure"] = row.status
        return rec
    if not dest.exists():
        rec["qc_failure"] = "window_missing"
        return rec
    try:
        a = np.load(dest, allow_pickle=False).astype(float)
    except Exception as exc:
        rec["qc_failure"] = f"invalid_npy:{type(exc).__name__}"
        return rec
    bands, scl, mask = a[:4], a[4].astype(int), a[5]
    valid = mask == 255
    water = scl == 6
    center = scl[2, 2] == 6
    primary = bool(np.all(valid) and np.all(water))
    sensitivity = bool(center and water.mean() >= 0.8 and valid.mean() >= 0.8 and
                       not np.isin(scl, list(BAD_SCL)).any())
    eligible_primary = valid & water
    eligible_sensitivity = valid & water & ~np.isin(scl, list(BAD_SCL))
    baseline = float(row.processing_baseline) if pd.notna(row.processing_baseline) else 0.0
    verified_offset = getattr(row, "boa_offset_verified", math.nan)
    boa_offset = float(verified_offset) if pd.notna(verified_offset) else (-1000.0 if baseline >= 4.0 else 0.0)
    denominator = getattr(row, "reflectance_denominator_verified", math.nan)
    denominator = float(denominator) if pd.notna(denominator) else 10000.0
    rec["radiometry_source"] = "scene_product_xml" if pd.notna(verified_offset) else "processing_baseline_rule"
    for name, eligible, passed in (("primary", eligible_primary, primary),
                                   ("sensitivity", eligible_sensitivity, sensitivity)):
        prefix = "" if name == "primary" else "sensitivity_"
        if passed:
            means = bands[:, eligible].mean(axis=1)
            reflectance = (means + boa_offset) / denominator
            physical = bool(np.all(np.isfinite(reflectance)) and
                            np.all((reflectance >= -0.05) & (reflectance <= 1.5)))
            rec[f"qc_{name}"] = physical
            for band, value in zip(ASSETS[:4], reflectance):
                rec[f"{prefix}{band}"] = float(value)
            rec[f"{prefix}n_eligible"] = int(eligible.sum())
    rec.update({"scl_center": int(scl[2, 2]), "water_fraction": float(water.mean()),
                "valid_fraction": float(valid.mean()),
                "bad_scl_fraction": float(np.isin(scl, list(BAD_SCL)).mean()),
                "boa_add_offset": boa_offset, "reflectance_denominator": denominator})
    failures = []
    if not rec["qc_primary"]:
        if not center:
            failures.append("center_not_water")
        if water.mean() < 1:
            failures.append("window_not_all_water")
        if valid.mean() < 1:
            failures.append("window_not_all_valid")
        if np.isin(scl, list(BAD_SCL)).any():
            failures.append("bad_scl_present")
        if primary and not rec["qc_primary"]:
            failures.append("reflectance_physical_range")
    rec["qc_failure"] = ";".join(failures)
    return rec


def stage_summarize() -> None:
    assigned = pd.read_csv(META_DIR / "assignments.csv")
    radiometry_path = RES / "step25_scene_radiometry.csv"
    if radiometry_path.exists():
        radiometry = pd.read_csv(radiometry_path)
        assigned = assigned.merge(
            radiometry[["item_id", "boa_offset_verified", "reflectance_denominator_verified",
                        "radiometry_verified"]], on="item_id", how="left", validate="many_to_one")
    rows = [qc_row(row) for row in assigned.itertuples()]
    out = pd.DataFrame(rows)
    out.to_csv(RES / "step25_real_satellite_matchups_all.csv", index=False)
    primary = out[out.qc_primary].copy()
    sensitivity = out[out.qc_sensitivity].copy()
    primary.to_csv(RES / "step25_real_satellite_matchups_primary.csv", index=False)
    sensitivity.to_csv(RES / "step25_real_satellite_matchups_sensitivity.csv", index=False)
    inputs = ["Water parameter.csv", "Remote sensing reflectance.csv", "Rrs_qc_flag.csv",
              "Water_parameter_qc_flag.csv"]
    verification = {
        "protocol_id": "r10_china18_real_sentinel2_v1",
        "generated_utc": utc_now(),
        "input_sha256": {name: sha256(ROOT / "data" / "external" / "china18" / name)
                         for name in inputs},
        "n_input_records": len(out), "n_assigned": int(out.status.eq("assigned").sum()),
        "n_timestamp_second_overflow": int(out.timestamp_second_overflow.sum()),
        "timestamp_overflow_rule": "seconds >= 60 normalized as elapsed seconds from midnight and flagged",
        "n_no_same_day_scene": int(out.status.eq("no_same_day_scene").sum()),
        "n_windows_cached": len(list(WINDOW_DIR.glob("OID_*.npy"))),
        "n_scenes_radiometry_verified": int(assigned.drop_duplicates("item_id").radiometry_verified.fillna(False).sum()) if "radiometry_verified" in assigned else 0,
        "n_assigned_scenes": int(assigned.item_id.nunique()),
        "primary": {"n_samples": len(primary), "n_waterbodies": int(primary.waterbody.nunique()),
                    "n_lake_days": int(primary.groupby(["waterbody", "date"]).ngroups)},
        "sensitivity": {"n_samples": len(sensitivity),
                        "n_waterbodies": int(sensitivity.waterbody.nunique()),
                        "n_lake_days": int(sensitivity.groupby(["waterbody", "date"]).ngroups)},
        "primary_by_lake": primary.groupby("waterbody").size().to_dict(),
        "sensitivity_by_lake": sensitivity.groupby("waterbody").size().to_dict(),
        "window_rule": "5x5 cells, 10 m target grid in item CRS, nearest resampling, 50 m square",
        "model_outcomes_analyzed": False,
    }
    (RES / "step25_real_satellite_verification.json").write_text(
        json.dumps(verification, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(verification, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["stac", "radiometry", "extract", "summarize", "all"])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--only-oid", default="")
    args = parser.parse_args()
    for path in (STAC_DIR, WINDOW_DIR, META_DIR, RES):
        path.mkdir(parents=True, exist_ok=True)
    if args.stage in ("stac", "all"):
        stage_stac(load_samples(), args.workers)
    if args.stage in ("radiometry", "all"):
        stage_radiometry()
    if args.stage in ("extract", "all"):
        stage_extract(args.workers, args.only_oid)
    if args.stage in ("summarize", "all"):
        stage_summarize()


if __name__ == "__main__":
    main()
