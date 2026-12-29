"""R9: rebuild one-sided harmful-direction significance for MDN and RF carriers.

Outputs preserve legacy files. MDN uses released per-sample predictions. RF is
retrained with the released deterministic pipeline so its per-sample predictions
are also available for exact verification.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CODE = ROOT / "code"
sys.path.insert(0, str(CODE))
import step15_16_tta_physics as rfmod  # noqa: E402

ALPHA = 0.05
EFFECT = 0.02
METHOD = "auto"
ZERO_METHOD = "wilcox"
ALTERNATIVE = "less"  # frozen absolute error < adapted absolute error == harmful


def holm_adjust(pvals: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p values, preserving input order."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    ranked = p[order]
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * ranked)
    adjusted = np.clip(adjusted, 0, 1)
    out = np.empty_like(adjusted)
    out[order] = adjusted
    return out


def wilcoxon_rows(df: pd.DataFrame, carrier: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    sample_out = []
    for (scenario, method, seed), g in df.groupby(["scenario", "method", "seed"], sort=True):
        y = g["y"].to_numpy(float)
        p0 = g["pred_frozen"].to_numpy(float)
        pa = g["pred_adapted"].to_numpy(float)
        e0 = np.abs(p0 - y)
        ea = np.abs(pa - y)
        p1 = float(stats.wilcoxon(e0, ea, alternative=ALTERNATIVE,
                                  method=METHOD, zero_method=ZERO_METHOD).pvalue)
        p2 = float(stats.wilcoxon(e0, ea, alternative="two-sided",
                                  method=METHOD, zero_method=ZERO_METHOD).pvalue)
        rows.append({"carrier": carrier, "scenario": scenario, "method": method,
                     "seed": int(seed), "n_samples": len(g),
                     "p_one_sided": p1, "p_two_sided": p2})
        if carrier == "RF":
            h = g.copy()
            sample_out.append(h)
    return pd.DataFrame(rows), (pd.concat(sample_out, ignore_index=True) if sample_out else pd.DataFrame())


def add_run_metrics(run_df: pd.DataFrame, p_df: pd.DataFrame) -> pd.DataFrame:
    keys = ["carrier", "scenario", "method", "seed"]
    r = run_df.merge(p_df, on=keys, how="left", validate="one_to_one")
    if "p_one_sided_x" in r.columns:
        r["p_one_sided"] = r["p_one_sided_x"].fillna(r["p_one_sided_y"])
        r = r.drop(columns=["p_one_sided_x", "p_one_sided_y"])
    r["significance_evaluable"] = r["significance_evaluable"].fillna(True)
    p_two_for_plot = r["p_two_sided_legacy"].fillna(r["p_two_sided"])
    r["sig_current_plotted"] = ((r["delta_r2"] < 0) & (p_two_for_plot < ALPHA)).astype(int)
    r["sig_one_sided"] = ((r["delta_r2"] < 0) & (r["p_one_sided"] < ALPHA)
                          & r["significance_evaluable"]).astype(int)
    r["effect_pass"] = (r["delta_r2"].abs() > EFFECT).astype(int)
    r["sig_effect_only"] = ((r["delta_r2"] < -EFFECT) & (r["p_one_sided"] < ALPHA)).astype(int)
    r["p_holm"] = np.nan
    for _, idx in r.groupby(["carrier", "scenario", "method"], sort=False).groups.items():
        idx = list(idx)
        r.loc[idx, "p_holm"] = holm_adjust(r.loc[idx, "p_one_sided"].to_numpy())
    r["sig_holm_only"] = ((r["delta_r2"] < 0) & (r["p_holm"] < ALPHA)).astype(int)
    r["sig_effect_holm"] = ((r["delta_r2"] < -EFFECT) & (r["p_holm"] < ALPHA)).astype(int)
    return r


def summarize(r: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (carrier, scenario, method), g in r.groupby(["carrier", "scenario", "method"], sort=True):
        rows.append({
            "carrier": carrier, "scenario": scenario, "method": method,
            "n_runs": len(g), "mean_delta_r2": float(g["delta_r2"].mean()),
            "min_delta_r2": float(g["delta_r2"].min()),
            "n_current_plotted": int(g["sig_current_plotted"].sum()),
            "n_one_sided": int(g["sig_one_sided"].sum()),
            "n_effect_only": int(g["sig_effect_only"].sum()),
            "n_holm_only": int(g["sig_holm_only"].sum()),
            "n_effect_holm": int(g["sig_effect_holm"].sum()),
        })
    return pd.DataFrame(rows)


def load_mdn() -> tuple[pd.DataFrame, pd.DataFrame, float]:
    cols = ["scenario", "method", "seed", "y", "pred_frozen", "pred_adapted"]
    s = pd.read_csv(RES / "step2_nn_tta_samples.csv", usecols=cols)
    s.insert(0, "carrier", "MDN")
    p, _ = wilcoxon_rows(s, "MDN")
    old = pd.read_csv(RES / "step2_nn_tta_runs.csv")
    old.insert(0, "carrier", "MDN")
    old["p_two_sided_legacy"] = old["wilcoxon_p"]
    merged = old.merge(p, on=["carrier", "scenario", "method", "seed"], validate="one_to_one")
    p_diff = float((merged["p_two_sided_legacy"] - merged["p_two_sided"]).abs().max())
    keep = old[["carrier", "scenario", "method", "seed", "delta_r2", "p_two_sided_legacy"]]
    keep = keep.merge(p[["carrier", "scenario", "method", "seed", "p_one_sided"]],
                      on=["carrier", "scenario", "method", "seed"], validate="one_to_one")
    # The frozen-encoder SR-TTA kernel is analytically and empirically inert.
    # Historical per-sample files for this operator do not share one stochastic
    # realization, so no directional significance is imputed from them.
    keep["significance_evaluable"] = True
    keep.loc[keep["method"] == "srtta", "significance_evaluable"] = False
    keep.loc[keep["method"] == "srtta", "p_one_sided"] = 1.0
    return keep, p, p_diff


def load_rf() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, float]:
    l1 = pd.read_csv(rfmod.DATA / "matchups_all.csv", parse_dates=["date"])
    s2 = pd.read_csv(rfmod.DATA / "s2_matchups.csv", parse_dates=["date"])
    paired = l1.merge(s2, on=["site_id", "date"], how="inner", suffixes=("_l1", "_s2"))
    y_pair = np.log10(paired["chla_l1"].clip(lower=0.1).to_numpy())
    X_l1 = rfmod.feats(paired["refl_blue"], paired["refl_green"], paired["refl_red"], paired["refl_nir08"])
    X_s2 = rfmod.feats(paired["s2_B02"], paired["s2_B03"], paired["s2_B04"], paired["s2_B08"])
    df = l1.dropna(subset=["chla", "refl_blue", "refl_green", "refl_red", "refl_nir08"])
    X_all = rfmod.feats(df["refl_blue"], df["refl_green"], df["refl_red"], df["refl_nir08"])
    y_all = np.log10(df["chla"].clip(lower=0.1).to_numpy())
    state = df["state"].astype(str).to_numpy()
    scenarios = {
        "L8->S2": (X_l1, y_pair, X_s2, y_pair),
        "S2->L8": (X_s2, y_pair, X_l1, y_pair),
        "MN+WI->FL": (X_all[np.isin(state, ["MN", "WI"])], y_all[np.isin(state, ["MN", "WI"])],
                      X_all[state == "FL"], y_all[state == "FL"]),
        "FL->MN+WI": (X_all[state == "FL"], y_all[state == "FL"],
                      X_all[np.isin(state, ["MN", "WI"])], y_all[np.isin(state, ["MN", "WI"])]),
    }
    sample_frames, run_rows = [], []
    for sc, (Xs, ys, Xt, yt) in scenarios.items():
        for seed in rfmod.SEEDS:
            m0 = rfmod.rf(seed).fit(Xs, ys)
            pred0 = m0.predict(Xt)
            r20 = rfmod.r2_log(yt, pred0)
            for method, fn in rfmod.TTA.items():
                pred_a, _ = fn(Xs, ys, Xt, seed)
                r2a = rfmod.r2_log(yt, pred_a)
                run_rows.append({"carrier": "RF", "scenario": sc, "method": method,
                                 "seed": seed, "delta_r2": r2a - r20})
                n = len(yt)
                sample_frames.append(pd.DataFrame({
                    "carrier": "RF", "scenario": sc, "method": method, "seed": seed,
                    "idx": np.arange(n), "y": yt, "pred_frozen": pred0, "pred_adapted": pred_a,
                }))
            print(f"RF {sc} seed{seed} complete", flush=True)
    samples = pd.concat(sample_frames, ignore_index=True)
    p, sample_for_save = wilcoxon_rows(samples, "RF")
    runs = pd.DataFrame(run_rows)
    old = pd.read_csv(RES / "step15_tta_runs.csv")
    old.insert(0, "carrier", "RF")
    cmp = runs.merge(old, on=["carrier", "scenario", "method", "seed"], suffixes=("_new", "_old"))
    delta_diff = float((cmp["delta_r2_new"] - cmp["delta_r2_old"]).abs().max())
    return runs, p, sample_for_save, delta_diff


def main() -> None:
    mdn_runs, mdn_p, mdn_p_diff = load_mdn()
    rf_runs, rf_p, rf_samples, rf_delta_diff = load_rf()
    all_runs = pd.concat([mdn_runs, rf_runs], ignore_index=True)
    all_p = pd.concat([mdn_p, rf_p], ignore_index=True)
    r = add_run_metrics(all_runs, all_p)
    summary = summarize(r)
    r.to_csv(RES / "step22_significance_runs.csv", index=False)
    summary.to_csv(RES / "step22_significance_summary.csv", index=False)
    rf_samples.to_csv(RES / "step22_rf_significance_samples.csv", index=False)
    verification = {
        "alternative": ALTERNATIVE,
        "method": METHOD,
        "zero_method": ZERO_METHOD,
        "alpha": ALPHA,
        "effect_delta_r2": EFFECT,
        "scipy": scipy.__version__,
        "mdn_max_abs_p_two_sided_diff_vs_legacy": mdn_p_diff,
        "rf_max_abs_delta_r2_diff_vs_legacy": rf_delta_diff,
        "n_run_rows": len(r),
        "n_summary_rows": len(summary),
        "n_inert_s_runs_not_evaluated": int((r["significance_evaluable"] == False).sum()),
        "duplicate_run_keys": int(r.duplicated(["carrier", "scenario", "method", "seed"]).sum()),
        "missing_p_values": int(r[["p_one_sided", "p_two_sided", "p_holm"]].isna().sum().sum()),
        "legacy_files_overwritten": False,
    }
    (RES / "step22_significance_verification.json").write_text(
        json.dumps(verification, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(verification, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
