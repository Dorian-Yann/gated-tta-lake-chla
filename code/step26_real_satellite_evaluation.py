"""R10: evaluate real Sentinel-2/China-18 matchups without gate overclaiming.

Zero-transfer metrics use whole waterbodies as independent units. Chronological
within-lake label correction is a separate operational pilot, not independent
whole-lake validation. The 64-sample/five-batch gate is not evaluated on these
small same-day archives.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "code"))
import step2_nn_tta as s2  # noqa: E402
from step18_variants import load_data, buffered_val_split  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
TRACKS = ["primary", "sensitivity"]
METHODS = ["frozen", "adabn"]
BOOT_SEED = 20261228
N_BOOT = 2000


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def r2(y, p) -> float:
    y, p = np.asarray(y), np.asarray(p)
    if len(y) < 2 or np.sum((y - y.mean()) ** 2) <= 0:
        return float("nan")
    p = np.clip(p, -2, 4)
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def macro_rmse(df, pred) -> float:
    work = df[["waterbody"]].copy()
    work["err2"] = (df.y_log10.to_numpy() - np.asarray(pred)) ** 2
    return float(np.sqrt(work.groupby("waterbody").err2.mean()).mean())


def prepare(track: str) -> pd.DataFrame:
    path = RES / f"step25_real_satellite_matchups_{track}.csv"
    df = pd.read_csv(path)
    if len(df) < 2:
        raise ValueError(f"{track}: fewer than two QC-passing samples")
    df["datetime_local"] = pd.to_datetime(df["datetime_local"], errors="raise")
    df["y_log10"] = np.log10(df.label.clip(lower=0.1))
    return df.sort_values(["datetime_local", "OID"]).reset_index(drop=True)


def features(df: pd.DataFrame) -> np.ndarray:
    return s2.feats(df.B02, df.B03, df.B04, df.B08)


def zero_metrics(df, pf, pa) -> list[dict]:
    y = df.y_log10.to_numpy()
    rows = []
    for method, pred in (("frozen", pf), ("adabn", pa)):
        rows.append({"protocol": "zero_transfer", "method": method, "k": 0,
                     "rmse_pooled": rmse(y, pred), "rmse_macro_waterbody": macro_rmse(df, pred),
                     "r2_pooled": r2(y, pred), "n_samples": len(df),
                     "n_waterbodies": int(df.waterbody.nunique()), "n_labels": 0})
    return rows


def label_pilots(df, X, scaler, pf, pa) -> tuple[list[dict], pd.DataFrame]:
    rows = []
    corrected_frames = []
    y = df.y_log10.to_numpy()
    Xs = s2.apply_scaler(X, scaler)
    for k in (0, 1, 2, 3):
        use = np.zeros(len(df), bool)
        pred_f = np.full(len(df), np.nan)
        pred_a = np.full(len(df), np.nan)
        pred_r = np.full(len(df), np.nan)
        n_lakes = 0
        for _, idx in df.groupby("waterbody").groups.items():
            ranked = np.asarray(list(idx))
            ranked = ranked[np.lexsort((df.OID.to_numpy()[ranked],
                                        df.datetime_local.to_numpy()[ranked]))]
            if len(ranked) <= k:
                continue
            cal, ev = ranked[:k], ranked[k:]
            use[ev] = True
            n_lakes += 1
            if k == 0:
                pred_f[ev], pred_a[ev] = pf[ev], pa[ev]
                continue
            pred_f[ev] = pf[ev] + np.mean(y[cal] - pf[cal])
            pred_a[ev] = pa[ev] + np.mean(y[cal] - pa[cal])
            target = Ridge(alpha=1.0, fit_intercept=True)
            target.fit(Xs[cal], y[cal])
            pred_r[ev] = target.predict(Xs[ev])
        if not use.any():
            continue
        methods = [("frozen_bias", pred_f), ("adabn_bias", pred_a)]
        if k:
            methods.append(("target_ridge_same_budget", pred_r))
        for method, pred in methods:
            rows.append({"protocol": "within_lake_labels", "method": method, "k": k,
                         "rmse_pooled": rmse(y[use], pred[use]),
                         "rmse_macro_waterbody": macro_rmse(df.loc[use].reset_index(drop=True), pred[use]),
                         "r2_pooled": r2(y[use], pred[use]), "n_samples": int(use.sum()),
                         "n_waterbodies": n_lakes, "n_labels": int(k * n_lakes)})
        frame = df[["OID", "waterbody", "datetime_local"]].copy()
        frame["k"] = k
        frame["used"] = use
        frame["pred_frozen_bias"] = pred_f
        frame["pred_adabn_bias"] = pred_a
        frame["pred_target_ridge"] = pred_r
        corrected_frames.append(frame)
    return rows, pd.concat(corrected_frames, ignore_index=True)


def cluster_interval(df, n_boot=N_BOOT) -> dict:
    """Paired whole-lake bootstrap of pooled RMSE; all five seeds stay paired."""
    lakes = np.array(sorted(df.waterbody.unique()))
    if len(lakes) < 2:
        return {"n_lakes": len(lakes), "n_boot": 0}
    rng = np.random.default_rng(BOOT_SEED)
    grouped = {lake: g for lake, g in df.groupby("waterbody")}
    stats = []
    for _ in range(n_boot):
        sampled = rng.choice(lakes, size=len(lakes), replace=True)
        per_seed = []
        for seed in sorted(df.seed.unique()):
            ys, fs, ads = [], [], []
            for lake in sampled:
                g = grouped[lake]
                g = g[g.seed == seed]
                ys.append(g.y_log10.to_numpy())
                fs.append(g.pred_frozen.to_numpy())
                ads.append(g.pred_adabn.to_numpy())
            y, pf, pa = np.concatenate(ys), np.concatenate(fs), np.concatenate(ads)
            per_seed.append((rmse(y, pf), rmse(y, pa)))
        stats.append(np.mean(per_seed, axis=0))
    stats = np.asarray(stats)
    delta = stats[:, 1] - stats[:, 0]
    return {
        "n_lakes": len(lakes), "n_boot": n_boot,
        "frozen_rmse_ci95": np.quantile(stats[:, 0], [0.025, 0.975]).tolist(),
        "adabn_rmse_ci95": np.quantile(stats[:, 1], [0.025, 0.975]).tolist(),
        "delta_adabn_minus_frozen_ci95": np.quantile(delta, [0.025, 0.975]).tolist(),
        "interval_unit": "whole_waterbody_cluster_bootstrap_all_seeds_paired",
    }


def main() -> None:
    available = []
    for track in TRACKS:
        try:
            available.append((track, prepare(track)))
        except (FileNotFoundError, ValueError) as exc:
            print(f"SKIP {track}: {exc}", flush=True)
    if not available:
        raise RuntimeError("no QC track has enough samples for evaluation")
    source, coord = load_data("baseline")
    prediction_rows, metric_rows, correction_frames = [], [], []
    for seed in SEEDS:
        Xs, ys, _, _, sites_s, bands_s, _, _, _ = source["L8->S2"]
        val_sites, drop_sites = buffered_val_split(sites_s, coord["lat"], coord["lon"], seed)
        keep = ~np.isin(sites_s, list(drop_sites))
        model, scaler, epochs = s2.train_source(Xs[keep], ys[keep], sites_s[keep], seed,
                                               bands_s[keep], forced_val_sites=val_sites)
        print(f"source seed={seed} epochs={epochs}", flush=True)
        for track, df in available:
            X = features(df)
            pf = s2.predict_log10(model, X, scaler)
            pa = s2.run_adabn(model, X, scaler)
            base = df[["OID", "waterbody", "date", "datetime_local", "item_id", "label", "y_log10"]].copy()
            base.insert(0, "qc_track", track)
            base.insert(1, "seed", seed)
            base["pred_frozen"] = pf
            base["pred_adabn"] = pa
            prediction_rows.append(base)
            rows = zero_metrics(df, pf, pa)
            label_rows, corrected = label_pilots(df, X, scaler, pf, pa)
            rows.extend(label_rows)
            for row in rows:
                row.update({"qc_track": track, "seed": seed, "source_scenario": "L8->S2"})
            metric_rows.extend(rows)
            corrected.insert(0, "qc_track", track)
            corrected.insert(1, "seed", seed)
            correction_frames.append(corrected)
            print(f"evaluated {track}/seed{seed}: n={len(df)}, lakes={df.waterbody.nunique()}", flush=True)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    metrics = pd.DataFrame(metric_rows)
    predictions.to_csv(RES / "step26_real_satellite_predictions.csv", index=False)
    metrics.to_csv(RES / "step26_real_satellite_metrics.csv", index=False)
    pd.concat(correction_frames, ignore_index=True).to_csv(
        RES / "step26_real_satellite_label_predictions.csv", index=False)
    summary = metrics.groupby(["qc_track", "protocol", "k", "method"], as_index=False).agg(
        n_seeds=("seed", "nunique"), rmse_pooled_mean=("rmse_pooled", "mean"),
        rmse_pooled_sd=("rmse_pooled", lambda x: float(x.std(ddof=0))),
        rmse_macro_mean=("rmse_macro_waterbody", "mean"), r2_mean=("r2_pooled", "mean"),
        n_samples=("n_samples", "max"), n_waterbodies=("n_waterbodies", "max"),
        n_labels=("n_labels", "max"))
    zero = metrics[metrics.protocol.eq("zero_transfer")]
    wide = zero.pivot(index=["qc_track", "seed"], columns="method", values="rmse_pooled").reset_index()
    wide["delta_adabn_minus_frozen"] = wide.adabn - wide.frozen
    deltas = wide.groupby("qc_track").agg(
        delta_mean=("delta_adabn_minus_frozen", "mean"),
        delta_sd=("delta_adabn_minus_frozen", lambda x: float(x.std(ddof=0))),
        n_harmful_seeds=("delta_adabn_minus_frozen", lambda x: int((x > 0.02).sum()))).reset_index()
    deltas["protocol"] = "zero_transfer"
    deltas["k"] = 0
    deltas["method"] = "adabn"
    summary = summary.merge(deltas, on=["qc_track", "protocol", "k", "method"], how="left")
    summary.to_csv(RES / "step26_real_satellite_summary.csv", index=False)
    deltas.to_csv(RES / "step26_real_satellite_zero_transfer_delta.csv", index=False)
    intervals = {track: cluster_interval(predictions[predictions.qc_track.eq(track)])
                 for track, _ in available}
    verification = {
        "protocol_id": "r10_china18_real_sentinel2_v1",
        "source_scenario": "L8->S2", "seeds": SEEDS,
        "tracks": {track: {"n_samples": len(df), "n_waterbodies": int(df.waterbody.nunique()),
                           "n_lake_days": int(df.groupby(["waterbody", "date"]).ngroups),
                           "cluster_interval": intervals[track]} for track, df in available},
        "gate_evaluated": False,
        "gate_exclusion_reason": "No QC-passing whole-lake archive can supply five chronological 64-sample batches.",
        "within_lake_label_results_are_independent_external_validation": False,
        "target_ridge": "Ridge(alpha=1.0), source-fitted feature preprocessing, first k chronological samples per lake",
        "harm_delta_log10": 0.02,
        "legacy_files_overwritten": False,
    }
    (RES / "step26_real_satellite_verification.json").write_text(
        json.dumps(verification, indent=2, ensure_ascii=False), encoding="utf-8")
    print(summary.to_string(index=False), flush=True)
    print(json.dumps(verification, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
