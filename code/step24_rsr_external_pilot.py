"""R9: external RSR-equivalent pilots with local GLORIA and China-18 in-situ data.

Scope is deliberately limited to frozen and unconditional-AdaBN transfer plus
within-waterbody 0--3 label bias recalibration. It does not claim a full
64-sample-batch gate evaluation or a real satellite-image matchup.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "code"))
import step2_nn_tta as s2  # noqa: E402
from step18_variants import load_data, buffered_val_split  # noqa: E402

RSR_DIR = ROOT / "data" / "external" / "rsr" / "pyspectral_rsr_data"
SENSORS = {"S2A": ("rsr_msi_Sentinel-2A.h5", {"B02": "B02", "B03": "B03", "B04": "B04", "B08": "B08"}),
           "L8": ("rsr_oli_Landsat-8.h5", {"B02": "B2", "B03": "B3", "B04": "B4", "B08": "B5"})}
SEEDS = [0, 1, 2, 3, 4]


def rsr_for(sensor: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    filename, bands = SENSORS[sensor]
    out = {}
    with h5py.File(RSR_DIR / filename, "r") as f:
        for canonical, group in bands.items():
            wl = f[f"{group}/wavelength"][...].astype(float) * 1000
            resp = f[f"{group}/response"][...].astype(float)
            grid = np.arange(350, 941)
            out[canonical] = (grid, np.interp(grid, wl, resp, left=0, right=0))
    return out


def convolve(rrs: pd.DataFrame, sensor: str) -> pd.DataFrame:
    wavelength_cols = []
    wavelengths = []
    for c in rrs.columns:
        text = str(c)
        if text.isdigit():
            wavelength_cols.append(c)
            wavelengths.append(float(text))
        elif text.startswith("Rrs_") and text[4:].isdigit():
            wavelength_cols.append(c)
            wavelengths.append(float(text[4:]))
    if not wavelength_cols:
        raise ValueError("no wavelength columns found")
    wavelengths = np.array(wavelengths, dtype=float)
    rrs_values = rrs[wavelength_cols].to_numpy(float)
    out = pd.DataFrame(index=rrs.index)
    for band, (grid, weights) in rsr_for(sensor).items():
        w = np.interp(wavelengths, grid, weights, left=0, right=0)
        denom = float(np.sum(w))
        if denom <= 0:
            raise ValueError(f"RSR weight sum is zero for {sensor}/{band}")
        out[band] = np.nansum(rrs_values * w, axis=1) / denom
    return out


def find_col(df: pd.DataFrame, exact_or_contains: list[str]) -> str:
    for key in exact_or_contains:
        for c in df.columns:
            if c.lower() == key.lower():
                return c
    for key in exact_or_contains:
        for c in df.columns:
            if key.lower() in c.lower():
                return c
    raise KeyError(f"cannot find {exact_or_contains} in {df.columns.tolist()}")


def gloria_data() -> pd.DataFrame:
    base = ROOT / "data" / "GLORIA" / "GLORIA_2022"
    meta = pd.read_csv(base / "GLORIA_meta_and_lab.csv", low_memory=False)
    rrs = pd.read_csv(base / "GLORIA_Rrs.csv", low_memory=False)
    qc = pd.read_csv(base / "GLORIA_qc_flags.csv", low_memory=False)
    chla = find_col(meta, ["Chla"])
    flag = find_col(qc, ["Flagged"])
    df = meta.merge(rrs, on="GLORIA_ID", suffixes=("", "_rrs"), validate="one_to_one")
    df = df.merge(qc[["GLORIA_ID", flag]], on="GLORIA_ID", validate="one_to_one")
    df["label"] = pd.to_numeric(df[chla], errors="coerce")
    df["year"] = pd.to_datetime(df["Date_Time_UTC"], errors="coerce").dt.year
    df["waterbody"] = df["Site_name"].astype(str)
    df["source_row"] = np.arange(len(df))
    keep = (df["label"].between(0.01, 700) & df[flag].eq(0) & df["year"].between(2020, 2023)
            & df["Latitude"].notna() & df["Longitude"].notna())
    return df[keep].reset_index(drop=True)


def china_data() -> pd.DataFrame:
    base = ROOT / "data" / "external" / "china18"
    water = pd.read_csv(base / "Water parameter.csv", low_memory=False)
    rrs = pd.read_csv(base / "Remote sensing reflectance.csv", low_memory=False)
    rqc = pd.read_csv(base / "Rrs_qc_flag.csv", low_memory=False)
    wqc = pd.read_csv(base / "Water_parameter_qc_flag.csv", low_memory=False)
    chla = find_col(water, ["Chl-a", "Chla", "Chlorophyll"])
    cflag = find_col(wqc, ["Chl-a_flag", "Chla_flag"])
    df = water.merge(rrs, on="OID", suffixes=("", "_rrs"), validate="one_to_one")
    df = df.merge(rqc, on="OID", suffixes=("", "_qc"), validate="one_to_one")
    df = df.merge(wqc[["OID", cflag]], on="OID", validate="one_to_one")
    df["label"] = pd.to_numeric(df[chla], errors="coerce")
    df["year"] = df["Date"].astype(str).str.extract(r"^(\d{4})")[0].astype(float)
    df["waterbody"] = df["Lake name"].astype(str)
    df["source_row"] = np.arange(len(df))
    flags = ["Max_value", "Min_value", "Noisy_red", "Noisy_blue", "Baseline_shift",
             "Negative_uv_slope", "QWIP_fail", "Suspect"]
    spectral_cols = [c for c in rrs.columns if str(c).isdigit()]
    complete = df[spectral_cols].notna().all(axis=1)
    keep = (df["label"].between(0.01, 700) & df[cflag].eq(0) & complete
            & df["year"].between(2020, 2023) & df[flags].eq(0).all(axis=1))
    return df[keep].reset_index(drop=True)


def parse_order(df: pd.DataFrame, date_col: str) -> np.ndarray:
    dt = pd.to_datetime(df[date_col], errors="coerce")
    return np.lexsort((df["source_row"].to_numpy(), dt.fillna(pd.Timestamp.max).to_numpy()))


def main() -> None:
    source, coord = load_data("baseline")
    external = {"GLORIA": gloria_data(), "China18": china_data()}
    counts = {k: {"n_samples": len(v), "n_waterbodies": int(v.waterbody.nunique())}
              for k, v in external.items()}
    print(json.dumps(counts, indent=2), flush=True)
    prediction_rows, metric_rows = [], []
    for dataset_name, df in external.items():
        for sensor in ("S2A", "L8"):
            equiv = convolve(df, sensor)
            for sc, seed in [("L8->S2", s) for s in SEEDS] + [("S2->L8", s) for s in SEEDS]:
                Xs, ys, _, _, sites_s, bands_s, _, _, _ = source[sc]
                lat, lon = coord["lat"], coord["lon"]
                val_sites, drop_sites = buffered_val_split(sites_s, lat, lon, seed)
                keep = ~np.isin(sites_s, list(drop_sites))
                model, scaler, _ = s2.train_source(Xs[keep], ys[keep], sites_s[keep], seed,
                                                   bands_s[keep], forced_val_sites=val_sites)
                Xe = s2.feats(equiv["B02"], equiv["B03"], equiv["B04"], equiv.iloc[:, 3])
                pf = s2.predict_log10(model, Xe, scaler)
                pa = s2.run_adabn(model, Xe, scaler)
                y = df["label"].to_numpy(float)
                ylog = np.log10(np.clip(y, 0.1, None))
                for method, pred in (("frozen", pf), ("adabn", pa)):
                    rmse = float(np.sqrt(np.mean((ylog - pred) ** 2)))
                    r2 = s2.r2_log(ylog, pred)
                    macro = df.assign(err2=(ylog - pred) ** 2).groupby("waterbody").err2.mean()
                    metric_rows.append({"dataset": dataset_name, "sensor": sensor,
                                        "source_scenario": sc, "seed": seed, "protocol": "zero_transfer",
                                        "method": method, "k": 0, "rmse_pooled": rmse,
                                        "rmse_macro_waterbody": float(np.sqrt(macro).mean()),
                                        "r2_pooled": r2, "n_samples": len(df),
                                        "n_waterbodies": int(df.waterbody.nunique())})
                date_col = "Date_Time_UTC" if dataset_name == "GLORIA" else "Date"
                order = parse_order(df, date_col)
                for k in (0, 1, 2, 3):
                    off_f = np.zeros(len(df)); off_a = np.zeros(len(df))
                    used = np.zeros(len(df), bool)
                    for _, idx in df.groupby("waterbody").groups.items():
                        idx = np.asarray(list(idx))
                        ranked = idx[np.argsort(order[idx])]
                        if len(ranked) <= k:
                            continue
                        cal = ranked[:k]
                        ev = ranked[k:]
                        used[ev] = True
                        if k:
                            off_f[ev] = np.mean(ylog[cal] - pf[cal])
                            off_a[ev] = np.mean(ylog[cal] - pa[cal])
                    for method, pred, off in (("frozen", pf, off_f), ("adabn", pa, off_a)):
                        corrected = pred + off
                        rmse = float(np.sqrt(np.mean((ylog[used] - corrected[used]) ** 2)))
                        r2 = s2.r2_log(ylog[used], corrected[used])
                        macro = df.loc[used].assign(err2=(ylog[used] - corrected[used]) ** 2)
                        macro = macro.groupby("waterbody").err2.mean()
                        metric_rows.append({"dataset": dataset_name, "sensor": sensor,
                                            "source_scenario": sc, "seed": seed,
                                            "protocol": "within_lake_bias", "method": method, "k": k,
                                            "rmse_pooled": rmse,
                                            "rmse_macro_waterbody": float(np.sqrt(macro).mean()),
                                            "r2_pooled": r2, "n_samples": int(used.sum()),
                                            "n_waterbodies": int(df.loc[used, "waterbody"].nunique())})
                for j in range(len(df)):
                    prediction_rows.append({"dataset": dataset_name, "sensor": sensor,
                                            "source_scenario": sc, "seed": seed,
                                            "OID": df.iloc[j].get("OID", df.iloc[j].get("GLORIA_ID")),
                                            "waterbody": df.iloc[j].waterbody,
                                            "y_log10": ylog[j], "pred_frozen": pf[j], "pred_adabn": pa[j]})
                print(f"{dataset_name}/{sensor}/{sc}/seed{seed} complete", flush=True)
    pd.DataFrame(metric_rows).to_csv(RES / "step24_rsr_external_metrics.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(RES / "step24_rsr_external_predictions.csv", index=False)
    (RES / "step24_rsr_external_verification.json").write_text(json.dumps({
        "sample_counts": counts,
        "scope": "RSR-equivalent in-situ spectra only, not actual satellite matchups",
        "sensor_response_source": "NODA mirror of PySpectral RSR data v1.3.2",
        "zero_transfer_metrics": len([r for r in metric_rows if r["protocol"] == "zero_transfer"]),
        "within_lake_metrics": len([r for r in metric_rows if r["protocol"] == "within_lake_bias"]),
        "legacy_files_overwritten": False,
    }, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
