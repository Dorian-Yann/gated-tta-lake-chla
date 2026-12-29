"""R11: WEIS zero-transfer and fixed-threshold external evaluation."""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "code"))
import step2_nn_tta as s2  # noqa: E402
from step18_variants import load_data, buffered_val_split  # noqa: E402
from step3_gate import (adabn_batch, batch_fd, conformal_calibrate, corrupt_bands_raw,  # noqa: E402
                        gain_correct, rmse, viol_score, BATCH, TAU_C, KAPPA, HARM_DELTA)  # noqa: E402
from step26_real_satellite_evaluation import label_pilots, cluster_interval  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
TRACKS = {"same_day": "step36_weis_satellite_matchups_same_day.csv",
          "within_1d": "step36_weis_satellite_matchups_within_1d.csv",
          "within_3d": "step36_weis_satellite_matchups_within_3d.csv"}
FULL_LAKES = [14788, 14744, 14822]


def rmse_values(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def macro_rmse(df, pred):
    work = df[["Hylak_id"]].copy()
    work["err2"] = (df.y_log10.to_numpy() - np.asarray(pred)) ** 2
    lake_rmse = np.sqrt(work.groupby("Hylak_id").err2.mean())
    return float(lake_rmse.mean())


def prepare(path):
    df = pd.read_csv(RES / path)
    if len(df) < 2:
        raise ValueError("fewer than two samples")
    df["hls_date"] = pd.to_datetime(df.hls_date)
    if not df.label.between(0.01, 700).all():
        raise ValueError("labels outside the released 0.01-700 microgram/L QC range")
    df["y_log10"] = np.log10(df.label)
    return df.sort_values(["hls_date", "PT_NO", "obs_date", "match_id"]).reset_index(drop=True)


def features(df):
    return s2.feats(df.B02, df.B03, df.B04, df.B08)


def zero_transfer(df, pf, pa):
    y = df.y_log10.to_numpy()
    rows = []
    for method, pred in (("frozen", pf), ("adabn", pa)):
        rows.append({"protocol": "zero_transfer", "method": method, "k": 0,
                     "rmse_pooled": rmse_values(y, pred), "rmse_macro_waterbody": macro_rmse(df, pred),
                     "r2_pooled": s2.r2_log(y, pred), "n_samples": len(df),
                     "n_waterbodies": int(df.Hylak_id.nunique()), "n_labels": 0})
    return rows


def causal_gate_lake(model, scaler, z_src, cal, med_s, df, seed, batch_size=BATCH,
                     drop_terminal_partial=False, origin_offset=0):
    if origin_offset:
        df = df.iloc[origin_offset:].copy()
    if drop_terminal_partial:
        df = df.iloc[:(len(df) // batch_size) * batch_size].copy()
    if len(df) < batch_size:
        raise ValueError("insufficient records for the requested batch construction")
    X = features(df)
    B = df[["B02", "B03", "B04", "B08"]].to_numpy(float)
    y = df.y_log10.to_numpy()
    rng = np.random.default_rng(seed + 42)
    bidx = [np.arange(i, min(i + batch_size, len(df))) for i in range(0, len(df), batch_size)]
    corrupt_flag = np.zeros(len(bidx), dtype=bool)
    n_cor = max(1, int(round(0.1 * len(bidx))))
    corrupt_flag[rng.choice(np.arange(1, len(bidx)), n_cor, replace=False)] = True
    cache = {}
    for bi, idx in enumerate(bidx):
        Xb = X[idx]
        B_state = B[idx]
        fam = ""
        if corrupt_flag[bi]:
            B_state, fam = corrupt_bands_raw(B[idx], rng)
            Xb = s2.feats(B_state[:, 0], B_state[:, 1], B_state[:, 2], B_state[:, 3])
        p_fr = s2.predict_log10(model, Xb, scaler)
        p_ad = adabn_batch(model, Xb, scaler)
        fd0 = batch_fd(model, scaler, Xb, z_src)
        gr_b = (fd0 - batch_fd(model, scaler, gain_correct(B_state, med_s), z_src)) / max(fd0, 1e-6)
        cache[bi] = (p_fr, p_ad, fd0, gr_b, fam)
    rows = []
    for bi, idx in enumerate(bidx):
        Xb, yb = X[idx], y[idx]
        p_fr, p_ad, fd0, gr_b, fam = cache[bi]
        dl, gg = [], []
        for bj in range(bi + 1):
            pf2, pa2, fd2, gr2, _ = cache[bj]
            if cal["t_drift"] < fd2 <= cal["t_reject"]:
                dl.append(float(np.mean(pa2 - pf2)))
                gg.append(gr2)
        if len(dl) >= 5:
            d_ = np.array(dl)
            coh_b = float(abs(d_.mean()) / (np.mean(np.abs(d_)) + 1e-12))
        else:
            coh_b = 1.0
        gr_seg = float(np.median(gg)) if gg else 0.0
        n_win = len(dl)
        trusted = bool(n_win >= 5 and coh_b < TAU_C and gr_seg >= KAPPA)
        viol_ad = viol_score(p_ad)
        if fd0 > cal["t_reject"]:
            dec, p_g = "reject", p_fr
        elif fd0 <= cal["t_drift"]:
            dec, p_g = "accept", p_fr
        elif bi < 5:
            dec, p_g = "accept_burnin", p_fr
        elif trusted:
            dec, p_g = ("adapt", p_ad) if viol_ad == 0 else ("adapt_rollback", p_fr)
        else:
            dec, p_g = "accept_untrusted", p_fr
        row = {"batch": bi, "n": len(idx), "corrupt": bool(corrupt_flag[bi]),
               "corrupt_family": fam, "fd": fd0, "gain_ratio": gr_b,
               "coh_at_decision": coh_b, "seg_gr_at_decision": gr_seg,
               "n_window_at_decision": n_win, "decision": dec,
               "rmse_frozen": rmse(yb, p_fr), "rmse_uncond": rmse(yb, p_ad)}
        row["harm_uncond"] = bool(row["rmse_uncond"] - row["rmse_frozen"] > HARM_DELTA)
        if p_g is None:
            row["rmse_gated"] = np.nan
            row["harm_gated"] = False
        else:
            row["rmse_gated"] = rmse(yb, p_g)
            row["harm_gated"] = bool(row["rmse_gated"] - row["rmse_frozen"] > HARM_DELTA)
        rows.append(row)
    bdf = pd.DataFrame(rows)
    clean = bdf[~bdf.corrupt]

    def covered(col):
        d = clean.dropna(subset=[col])
        return float(np.sqrt(np.sum(d.n * d[col] ** 2) / np.sum(d.n))) if len(d) else np.nan

    summary = {"n_samples": len(df), "n_scored": int(clean.n.sum()), "n_batches": len(bidx),
               "batch_size": int(batch_size), "drop_terminal_partial": bool(drop_terminal_partial),
               "origin_offset": int(origin_offset), "corrupt_fraction_all": float(bdf.corrupt.mean()),
               "n_eligible_batches": int(((bdf.batch >= 5) & (bdf.n_window_at_decision >= 5)).sum()),
               "rmse_frozen": covered("rmse_frozen"), "rmse_uncond": covered("rmse_uncond"),
               "rmse_gated": covered("rmse_gated"),
               "harm_rate_uncond": float(clean.harm_uncond.mean()),
               "harm_rate_gated": float(clean.harm_gated.mean()),
               "n_adapt": int(clean.decision.eq("adapt").sum()),
               "n_harmful_adapt": int(((clean.decision == "adapt") & clean.harm_uncond).sum()),
               "n_reject": int(clean.decision.eq("reject").sum()),
               "n_burnin": int(clean.decision.eq("accept_burnin").sum()),
               "n_accept_untrusted": int(clean.decision.eq("accept_untrusted").sum()),
               "n_corrupt": int(bdf.corrupt.sum()),
               "n_corrupt_rejected": int((bdf.corrupt & bdf.decision.eq("reject")).sum())}
    return bdf, summary


def gate_cluster_interval(gr, n_boot=2000):
    lakes = np.array(sorted(gr.Hylak_id.unique()))
    if len(lakes) < 2:
        return {"n_lakes": len(lakes), "n_boot": 0}
    rng = np.random.default_rng(20261228)
    stats = []
    for _ in range(n_boot):
        sampled = rng.choice(lakes, size=len(lakes), replace=True)
        per_seed = []
        for seed in sorted(gr.seed.unique()):
            weights, values = [], []
            for lake in sampled:
                row = gr[(gr.Hylak_id == lake) & (gr.seed == seed)].iloc[0]
                weights.append(float(row.n_scored))
                values.append([row.rmse_frozen, row.rmse_uncond, row.rmse_gated])
            weights = np.asarray(weights)
            values = np.asarray(values, dtype=float)
            per_seed.append(np.sum(values ** 2 * weights[:, None], axis=0) / np.sum(weights))
        stats.append(np.mean(np.sqrt(np.asarray(per_seed)), axis=0))
    stats = np.asarray(stats)
    out = {"n_lakes": len(lakes), "n_boot": n_boot,
           "interval_unit": "whole_lake_cluster_bootstrap_all_seeds_paired",
           "rmse_frozen_ci95": np.quantile(stats[:, 0], [0.025, 0.975]).tolist(),
           "rmse_uncond_ci95": np.quantile(stats[:, 1], [0.025, 0.975]).tolist(),
           "rmse_gated_ci95": np.quantile(stats[:, 2], [0.025, 0.975]).tolist(),
           "delta_uncond_minus_frozen_ci95": np.quantile(stats[:, 1] - stats[:, 0], [0.025, 0.975]).tolist(),
           "delta_gated_minus_uncond_ci95": np.quantile(stats[:, 2] - stats[:, 1], [0.025, 0.975]).tolist(),
           "delta_gated_minus_frozen_ci95": np.quantile(stats[:, 2] - stats[:, 0], [0.025, 0.975]).tolist()}
    return out


def main():
    available = {}
    for track, filename in TRACKS.items():
        try:
            available[track] = prepare(filename)
        except (FileNotFoundError, ValueError) as exc:
            print(f"SKIP {track}: {exc}", flush=True)
    if not available:
        raise RuntimeError("no WEIS matchup track available")
    source, coord = load_data("baseline")
    zero_predictions, zero_metrics_rows, label_frames, gate_batches, gate_runs = [], [], [], [], []
    for seed in SEEDS:
        Xs, ys, _, _, sites_s, bands_s, _, _, _ = source["L8->S2"]
        val_sites, drop_sites = buffered_val_split(sites_s, coord["lat"], coord["lon"], seed)
        keep = ~np.isin(sites_s, list(drop_sites))
        Xs_k, ys_k, sites_k, bands_k = Xs[keep], ys[keep], sites_s[keep], bands_s[keep]
        model, scaler, epochs = s2.train_source(Xs_k, ys_k, sites_k, seed, bands_k,
                                               forced_val_sites=val_sites)
        print(f"source seed={seed} epochs={epochs}", flush=True)
        z_src = s2.latent(model, Xs_k, scaler)
        if len(z_src) > 2000:
            z_src = z_src[np.random.default_rng(seed).choice(len(z_src), 2000, replace=False)]
        is_val = np.isin(sites_k, list(val_sites))
        rng = np.random.default_rng(seed + 42)
        cal = conformal_calibrate(model, scaler, Xs_k[is_val], bands_k[is_val], z_src, rng)
        med_s = np.median(bands_k, axis=0)
        for track, df in available.items():
            X = features(df)
            pf = s2.predict_log10(model, X, scaler)
            pa = s2.run_adabn(model, X, scaler)
            base = df[["match_id", "Hylak_id", "PT_NO", "obs_date", "hls_date", "delta_days",
                       "item_id", "label", "y_log10"]].copy()
            base.insert(0, "qc_track", track)
            base.insert(1, "seed", seed)
            base["pred_frozen"] = pf
            base["pred_adabn"] = pa
            zero_predictions.append(base)
            rows = zero_transfer(df, pf, pa)
            label_df = df.rename(columns={"Hylak_id": "waterbody", "hls_date": "datetime_local",
                                          "match_id": "OID"})
            label_rows, corrected = label_pilots(label_df, X, scaler, pf, pa)
            rows.extend(label_rows)
            for row in rows:
                row.update({"qc_track": track, "seed": seed, "source_scenario": "L8->S2"})
            zero_metrics_rows.extend(rows)
            corrected.insert(0, "qc_track", track)
            corrected.insert(1, "seed", seed)
            label_frames.append(corrected)
        # Fixed-threshold gate is evaluated only on the three full lake candidates.
        for lake in FULL_LAKES:
            if "within_3d" not in available:
                continue
            df = available["within_3d"]
            lake_df = df[df.Hylak_id.eq(lake)].copy()
            if len(lake_df) < BATCH * 5:
                continue
            bdf, summary = causal_gate_lake(model, scaler, z_src, cal, med_s, lake_df, seed)
            bdf.insert(0, "seed", seed)
            bdf.insert(0, "Hylak_id", lake)
            gate_batches.append(bdf)
            summary.update({"Hylak_id": lake, "seed": seed, "source_scenario": "L8->S2",
                            "t_drift": cal["t_drift"], "t_reject": cal["t_reject"]})
            gate_runs.append(summary)
            print(f"gate lake={lake} seed={seed}: n={len(lake_df)} batches={summary['n_batches']} "
                  f"adapt={summary['n_adapt']} harm_adapt={summary['n_harmful_adapt']}", flush=True)
    zp = pd.concat(zero_predictions, ignore_index=True)
    zm = pd.DataFrame(zero_metrics_rows)
    zp.to_csv(RES / "step37_weis_zero_transfer_predictions.csv", index=False)
    zm.to_csv(RES / "step37_weis_zero_transfer_metrics.csv", index=False)
    if label_frames:
        pd.concat(label_frames, ignore_index=True).to_csv(RES / "step37_weis_label_predictions.csv", index=False)
    summary = zm.groupby(["qc_track", "protocol", "k", "method"], as_index=False).agg(
        n_seeds=("seed", "nunique"), rmse_pooled_mean=("rmse_pooled", "mean"),
        rmse_pooled_sd=("rmse_pooled", lambda x: float(x.std(ddof=0))),
        rmse_macro_mean=("rmse_macro_waterbody", "mean"), r2_mean=("r2_pooled", "mean"),
        n_samples=("n_samples", "max"), n_waterbodies=("n_waterbodies", "max"),
        n_labels=("n_labels", "max"))
    zero = zm[zm.protocol.eq("zero_transfer")]
    wide = zero.pivot(index=["qc_track", "seed"], columns="method", values="rmse_pooled").reset_index()
    wide["delta_adabn_minus_frozen"] = wide.adabn - wide.frozen
    deltas = wide.groupby("qc_track").agg(delta_mean=("delta_adabn_minus_frozen", "mean"),
        delta_sd=("delta_adabn_minus_frozen", lambda x: float(x.std(ddof=0))),
        n_harmful_seeds=("delta_adabn_minus_frozen", lambda x: int((x > 0.02).sum()))).reset_index()
    deltas["protocol"] = "zero_transfer"; deltas["k"] = 0; deltas["method"] = "adabn"
    summary = summary.merge(deltas, on=["qc_track", "protocol", "k", "method"], how="left")
    summary.to_csv(RES / "step37_weis_zero_transfer_summary.csv", index=False)
    intervals = {track: cluster_interval(zp[zp.qc_track.eq(track)].rename(
        columns={"Hylak_id": "waterbody", "OID": "match_id"})) for track in available}
    if gate_batches:
        gb = pd.concat(gate_batches, ignore_index=True)
        gr = pd.DataFrame(gate_runs)
        gb.to_csv(RES / "step37_weis_gate_batches.csv", index=False)
        gr.to_csv(RES / "step37_weis_gate_runs.csv", index=False)
        gate_summary = gr.groupby("Hylak_id", as_index=False).agg(
            n_seeds=("seed", "nunique"), n_samples=("n_samples", "max"), n_scored_clean=("n_scored", "max"),
            n_batches=("n_batches", "max"),
            n_eligible_batches=("n_eligible_batches", "max"),
            rmse_frozen_mean=("rmse_frozen", "mean"), rmse_uncond_mean=("rmse_uncond", "mean"),
            rmse_gated_mean=("rmse_gated", "mean"), harm_uncond_mean=("harm_rate_uncond", "mean"),
            harm_gated_mean=("harm_rate_gated", "mean"), n_adapt=("n_adapt", "sum"),
            n_harmful_adapt=("n_harmful_adapt", "sum"), n_reject=("n_reject", "sum"),
            n_burnin=("n_burnin", "sum"), n_corrupt=("n_corrupt", "sum"),
            n_corrupt_rejected=("n_corrupt_rejected", "sum"))
        gate_summary.to_csv(RES / "step37_weis_gate_summary.csv", index=False)
        gate_interval = gate_cluster_interval(gr)
        (RES / "step37_weis_gate_cluster_intervals.json").write_text(
            json.dumps(gate_interval, indent=2), encoding="utf-8")
    else:
        gate_summary = pd.DataFrame()
        gate_interval = {"n_lakes": 0, "n_boot": 0}
    verification = {
        "protocol_id": "r11_weis_sentinel2_external_v1",
        "zero_transfer_tracks": {track: {"n_samples": len(df), "n_lakes": int(df.Hylak_id.nunique()),
                                         "cluster_interval": intervals[track]} for track, df in available.items()},
        "fixed_threshold_gate_evaluated": bool(gate_batches),
        "n_full_gate_segments": int(gate_summary.shape[0]) if gate_batches else 0,
        "gate_lake_ids": gate_summary.Hylak_id.tolist() if gate_batches else [],
        "gate_cluster_interval": gate_interval,
        "external_recalibration_evaluated": False,
        "same_day_fixed_gate_evaluated": False,
        "reason_recalibration_not_evaluated": "Only three full lakes; no additional independent calibration lake",
        "within_lake_label_results_are_independent_external_validation": False,
        "reject_behavior": "frozen prediction fallback; rejected clean batches remain in paired scoring",
        "gate_interval_estimand": "mean over seeds of clean-sample-weighted RMSE after whole-lake resampling",
        "claim_boundary": "Three-lake fixed-threshold +/-3-day pilot; not AquaCorr or global validation",
    }
    (RES / "step37_weis_external_verification.json").write_text(
        json.dumps(verification, indent=2, ensure_ascii=False), encoding="utf-8")
    print(summary.to_string(index=False), flush=True)
    if gate_batches:
        print(gate_summary.to_string(index=False), flush=True)
    print(json.dumps(verification, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
