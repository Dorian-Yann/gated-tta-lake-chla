"""R11: retrieve and QC real Sentinel-2 windows for WEIS candidates."""
from __future__ import annotations
import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CACHE = ROOT / "data" / "external" / "korea_weis"
STAC_DIR = CACHE / "stac"
WINDOW_DIR = CACHE / "windows"
META_DIR = CACHE / "metadata"
sys.path.insert(0, str(ROOT / "code"))
from step25_real_satellite_matchup import (  # noqa: E402
    target_bbox, window_url, curl_get, valid_json, valid_npy, valid_token, valid_xml,
    item_contains, STAC_API, COLLECTION)

DATA_API = "https://planetarycomputer.microsoft.com/api/data/v1/item/bbox"
SAS_API = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel2l2a01/sentinel2-l2"
ASSETS = ["B02", "B03", "B04", "B08", "SCL"]
FULL_LAKES = [14788, 14744, 14822]
BAD_SCL = {0, 1, 3, 8, 9, 10, 11}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def match_id(row):
    return f"{row.lake_key}_{row.PT_NO}_{row.obs_date}_{row.hls_date}".replace("/", "-")


def stage_stac(workers=1):
    df = pd.read_csv(RES / "step35_weis_matchup_candidates.csv")
    groups = []
    for key, lake in df.groupby("lake_key", sort=True):
        for year in sorted(lake.hls_date.str[:4].unique()):
            groups.append((key, int(year), lake[lake.hls_date.str[:4].eq(str(year))].copy()))

    def fetch(entry):
        key, year, group = entry
        bbox = [group.lon.min() - 0.001, group.lat.min() - 0.001,
                group.lon.max() + 0.001, group.lat.max() + 0.001]
        day_min, day_max = group.hls_date.min(), group.hls_date.max()
        params = {"collections": COLLECTION, "bbox": ",".join(f"{x:.8f}" for x in bbox),
                  "datetime": f"{day_min}T00:00:00Z/{day_max}T23:59:59Z", "limit": "1000"}
        url = STAC_API + "?" + urlencode(params)
        dest = STAC_DIR / f"{key}_{year}.json"
        if not dest.exists():
            curl_get(url, dest, valid_json)
        (STAC_DIR / f"{key}_{year}.meta.json").write_text(json.dumps({
            "lake_key": key, "year": year, "query_url": url, "retrieved_utc": utc_now(),
            "n_candidates": len(group)}, indent=2), encoding="utf-8")
        with dest.open(encoding="utf-8") as f:
            return key, year, group, json.load(f)["features"]

    rows = []
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, entry) for entry in groups]
        for future in cf.as_completed(futures):
            key, year, group, items = future.result()
            for row in group.itertuples():
                candidates = [x for x in items if item_contains(x, row.lon, row.lat)
                              and str(x.get("properties", {}).get("datetime", ""))[:10] == row.hls_date]
                candidates.sort(key=lambda x: (float(x["properties"].get("eo:cloud_cover", math.inf)), x["id"]))
                item = candidates[0] if candidates else None
                rec = row._asdict()
                rec["match_id"] = match_id(row)
                rec["status"] = "assigned" if item else "no_same_day_scene"
                rec["n_candidates"] = len(candidates)
                if item:
                    p = item["properties"]
                    rec.update({"item_id": item["id"], "item_datetime": p.get("datetime"),
                                "item_crs": f"EPSG:{p['proj:epsg']}",
                                "processing_baseline": p.get("s2:processing_baseline"),
                                "scene_cloud_cover": p.get("eo:cloud_cover"),
                                "product_metadata_href": item.get("assets", {}).get("product-metadata", {}).get("href")})
                rows.append(rec)
            print(f"STAC {key}/{year}: {len(items)} scenes", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(META_DIR / "assignments.csv", index=False)
    print(out.status.value_counts().to_string(), flush=True)
    print(out[out.status.eq("assigned")].groupby("lake_key").size().to_string(), flush=True)


def stage_radiometry(max_scenes=24, workers=1):
    assigned = pd.read_csv(META_DIR / "assignments.csv")
    scenes = assigned[assigned.status.eq("assigned")].drop_duplicates("item_id").sort_values("item_id")
    if max_scenes > 0:
        scenes = scenes.head(max_scenes)
    token_path = META_DIR / "sas_token_temporary.json"
    curl_get(SAS_API, token_path, valid_token)
    token = json.loads(token_path.read_text(encoding="utf-8"))["token"]

    def fetch(row):
        dest = META_DIR / f"radiometry_{row.item_id}.xml"
        rec = {"item_id": row.item_id, "processing_baseline": float(row.processing_baseline)}
        try:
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
            unique = sorted(set(offsets))
            actual = unique[0] if len(unique) == 1 else (0.0 if not unique else math.nan)
            q = sorted(set(quantification))
            expected = -1000.0 if rec["processing_baseline"] >= 4 else 0.0
            rec.update({"boa_offset_verified": actual,
                        "reflectance_denominator_verified": q[0] if len(q) == 1 else math.nan,
                        "radiometry_verified": bool(actual == expected and len(q) == 1 and q[0] == 10000.0),
                        "metadata_file": str(dest.relative_to(ROOT))})
        except Exception as exc:
            rec.update({"radiometry_verified": False, "radiometry_error": type(exc).__name__})
        return rec

    rows = []
    try:
        with cf.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(fetch, row) for row in scenes.itertuples()]
            for n, future in enumerate(cf.as_completed(futures), start=1):
                rows.append(future.result())
                if n % 25 == 0 or n == len(futures):
                    print(f"RADIOMETRY {n}/{len(futures)}", flush=True)
    finally:
        if token_path.exists():
            token_path.unlink()
    out = pd.DataFrame(rows).sort_values("item_id")
    out.to_csv(RES / "step36_weis_scene_radiometry.csv", index=False)
    print(out.radiometry_verified.value_counts(dropna=False).to_string(), flush=True)
    if not out.radiometry_verified.all():
        raise RuntimeError(f"{int((~out.radiometry_verified).sum())} scenes remain unverified; rerun to resume")


def stage_extract(workers=2, only_id=""):
    assigned = pd.read_csv(META_DIR / "assignments.csv")
    assigned = assigned[assigned.status.eq("assigned")]
    if only_id:
        assigned = assigned[assigned.match_id.eq(only_id)]
    jobs = []
    for row in assigned.itertuples():
        target, bounds, actual = target_bbox(row.lon, row.lat, row.item_crs)
        meta = {"match_id": row.match_id, "item_id": row.item_id, "item_crs": row.item_crs,
                "target_bounds_item_crs": target, "request_bbox_wgs84": bounds,
                "verified_output_bounds_item_crs": actual, "width": 5, "height": 5,
                "resolution_m": 10, "assets": ASSETS, "mask_band": 6,
                "request_url": window_url(row, bounds), "created_utc": utc_now()}
        (META_DIR / f"window_{row.match_id}.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        jobs.append((row.match_id, meta["request_url"], WINDOW_DIR / f"{row.match_id}.npy"))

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

    failures = []
    counts = {"cached": 0, "downloaded": 0}
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, job) for job in jobs]
        for n, future in enumerate(cf.as_completed(futures), start=1):
            try:
                oid, state = future.result()
                counts[state] += 1
                if n % 25 == 0 or n == len(jobs):
                    print(f"WINDOW {n}/{len(jobs)} {oid} {state}", flush=True)
            except Exception as exc:
                failures.append(str(exc))
                print(f"WINDOW {n}/{len(jobs)} ERROR {str(exc)[-400:]}", flush=True)
    report = {"n_jobs": len(jobs), **counts, "n_failures": len(failures),
              "failures": failures, "finished_utc": utc_now()}
    (META_DIR / "extract_last_run.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if failures:
        raise RuntimeError(f"{len(failures)} windows failed; rerun to resume")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def qc_row(row):
    rec = row._asdict()
    rec.pop("Index", None)
    rec.update({"qc_primary": False, "qc_failure": ""})
    if row.status != "assigned":
        rec["qc_failure"] = row.status
        return rec
    dest = WINDOW_DIR / f"{row.match_id}.npy"
    if not dest.exists():
        rec["qc_failure"] = "window_missing"
        return rec
    try:
        a = np.load(dest, allow_pickle=False).astype(float)
    except Exception as exc:
        rec["qc_failure"] = f"invalid_npy:{type(exc).__name__}"
        return rec
    bands, scl, mask = a[:4], a[4].astype(int), a[5]
    valid, water = mask == 255, scl == 6
    primary = bool(np.all(valid) and np.all(water))
    baseline = float(row.processing_baseline)
    verified = getattr(row, "boa_offset_verified", math.nan)
    offset = float(verified) if pd.notna(verified) else (-1000.0 if baseline >= 4 else 0.0)
    denominator = getattr(row, "reflectance_denominator_verified", math.nan)
    denominator = float(denominator) if pd.notna(denominator) else 10000.0
    rec["radiometry_source"] = "scene_product_xml" if pd.notna(verified) else "processing_baseline_rule"
    if primary:
        reflectance = (bands.mean(axis=(1, 2)) + offset) / denominator
        physical = bool(np.all(np.isfinite(reflectance)) and
                        np.all((reflectance >= -0.05) & (reflectance <= 1.5)))
        rec["qc_primary"] = physical
        if physical:
            for band, value in zip(ASSETS[:4], reflectance):
                rec[band] = float(value)
    rec.update({"scl_center": int(scl[2, 2]), "water_fraction": float(water.mean()),
                "valid_fraction": float(valid.mean()),
                "bad_scl_fraction": float(np.isin(scl, list(BAD_SCL)).mean()),
                "boa_add_offset": offset, "reflectance_denominator": denominator})
    failures = []
    if not rec["qc_primary"]:
        if scl[2, 2] != 6:
            failures.append("center_not_water")
        if water.mean() < 1:
            failures.append("window_not_all_water")
        if valid.mean() < 1:
            failures.append("window_not_all_valid")
        if np.isin(scl, list(BAD_SCL)).any():
            failures.append("bad_scl_present")
        if primary:
            failures.append("reflectance_physical_range")
    rec["qc_failure"] = ";".join(failures)
    return rec


def stage_summarize():
    assigned = pd.read_csv(META_DIR / "assignments.csv")
    # Refresh labels from the latest candidate table in case depth de-duplication was corrected.
    latest = pd.read_csv(RES / "step35_weis_matchup_candidates.csv")
    latest["match_id"] = [match_id(row) for row in latest.itertuples()]
    assigned = assigned.drop(columns=["label"]).merge(
        latest[["match_id", "label"]], on="match_id", how="left", validate="one_to_one")
    rad_path = RES / "step36_weis_scene_radiometry.csv"
    if rad_path.exists():
        rad = pd.read_csv(rad_path)
        assigned = assigned.merge(rad[["item_id", "boa_offset_verified",
                                       "reflectance_denominator_verified", "radiometry_verified"]],
                                  on="item_id", how="left", validate="many_to_one")
    out = pd.DataFrame([qc_row(row) for row in assigned.itertuples()])
    out.to_csv(RES / "step36_weis_satellite_matchups_all.csv", index=False)
    primary = out[out.qc_primary].copy()
    primary.to_csv(RES / "step36_weis_satellite_matchups_qc_all.csv", index=False)
    primary[primary.delta_days.eq(0)].to_csv(RES / "step36_weis_satellite_matchups_same_day.csv", index=False)
    primary[primary.delta_days.abs().le(1)].to_csv(RES / "step36_weis_satellite_matchups_within_1d.csv", index=False)
    primary[primary.delta_days.abs().le(3)].to_csv(RES / "step36_weis_satellite_matchups_within_3d.csv", index=False)
    by_lake = primary.groupby("Hylak_id").agg(n=("match_id", "size"), stations=("PT_NO", "nunique"),
                                               same_day=("delta_days", lambda x: int((x == 0).sum()))).reset_index()
    by_lake["full_batches"] = by_lake.n // 64
    by_lake["full_gate_candidate"] = by_lake.Hylak_id.isin(FULL_LAKES) & by_lake.full_batches.ge(5)
    by_lake.to_csv(RES / "step36_weis_qc_lake_coverage.csv", index=False)
    report = {
        "protocol_id": "r11_weis_sentinel2_external_v1",
        "generated_utc": utc_now(),
        "candidate_sha256": sha256(RES / "step35_weis_matchup_candidates.csv"),
        "n_candidates": len(out), "n_assigned": int(out.status.eq("assigned").sum()),
        "n_no_scene": int(out.status.eq("no_same_day_scene").sum()),
        "n_windows": len(list(WINDOW_DIR.glob("*.npy"))),
        "n_primary": len(primary),
        "n_same_day": int(primary.delta_days.eq(0).sum()),
        "n_within_1d": int(primary.delta_days.abs().le(1).sum()),
        "n_within_3d": int(primary.delta_days.abs().le(3).sum()),
        "n_full_gate_candidates": int(by_lake.full_gate_candidate.sum()),
        "full_gate_lake_ids": by_lake.loc[by_lake.full_gate_candidate, "Hylak_id"].tolist(),
        "lake_coverage": by_lake.to_dict("records"),
        "radiometry_scenes_verified": int(assigned.drop_duplicates("item_id").radiometry_verified.fillna(False).sum()) if "radiometry_verified" in assigned else 0,
        "radiometry_scenes_total": int(assigned.item_id.nunique()),
        "radiometry_xml_records": int(out.radiometry_source.eq("scene_product_xml").sum()),
        "radiometry_fallback_records": int(out.radiometry_source.eq("processing_baseline_rule").sum()),
        "radiometry_xml_records_primary": int(primary.radiometry_source.eq("scene_product_xml").sum()),
        "radiometry_fallback_records_primary": int(primary.radiometry_source.eq("processing_baseline_rule").sum()),
        "radiometry_verified_baselines": {str(k): int(v) for k, v in pd.read_csv(rad_path).processing_baseline.value_counts().sort_index().items()} if rad_path.exists() else {},
        "model_outcomes_analyzed": False,
    }
    (RES / "step36_weis_satellite_verification.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["stac", "radiometry", "extract", "summarize", "all"])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--only-id", default="")
    parser.add_argument("--max-scenes", type=int, default=24)
    args = parser.parse_args()
    for path in (STAC_DIR, WINDOW_DIR, META_DIR):
        path.mkdir(parents=True, exist_ok=True)
    if args.stage in ("stac", "all"):
        stage_stac(args.workers)
    if args.stage in ("radiometry", "all"):
        stage_radiometry(args.max_scenes, args.workers)
    if args.stage in ("extract", "all"):
        stage_extract(args.workers, args.only_id)
    if args.stage in ("summarize", "all"):
        stage_summarize()


if __name__ == "__main__":
    main()
