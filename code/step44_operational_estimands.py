"""R12: harmonized all-clean, paired-covered and actual-adapt estimands."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def pooled(g, col):
    return float(np.sqrt(np.sum(g.n * g[col] ** 2) / np.sum(g.n)))


def summarize(df, study, estimand):
    rows = []
    for seed, g in df.groupby("seed"):
        rows.append({"seed": seed, "rmse_frozen": pooled(g, "rmse_frozen"),
                     "rmse_uncond": pooled(g, "rmse_uncond"),
                     "rmse_gated_eval": pooled(g, "rmse_gated_eval")})
    r = pd.DataFrame(rows)
    return {"study": study, "estimand": estimand, "n_events": len(df),
            "n_seeds": df.seed.nunique(), "n_adapt": int(df.decision.eq("adapt").sum()),
            "n_harm_uncond": int(df.harm_uncond.sum()),
            "n_harm_gated": int(df.harm_gated_eval.sum()),
            "rmse_frozen": r.rmse_frozen.mean(), "rmse_uncond": r.rmse_uncond.mean(),
            "rmse_gated": r.rmse_gated_eval.mean()}


def prepare(path, study):
    d = pd.read_csv(path)
    d = d[~d.corrupt].copy()
    # Rejection is explicit in every stream. WEIS stores the frozen fallback RMSE
    # on rejected rows, so isna() alone would incorrectly retain them as covered.
    d["fallback"] = d.decision.eq("reject") | d.rmse_gated.isna()
    d["rmse_gated_eval"] = d.rmse_gated.fillna(d.rmse_frozen)
    d["harm_gated_eval"] = np.where(d.fallback, False, d.harm_gated)
    rows = [summarize(d, study, "all_clean_frozen_fallback"),
            summarize(d[~d.fallback].copy(), study, "paired_common_covered"),
            summarize(d[d.decision.eq("adapt")].copy(), study, "actual_adapt_conditional")]
    return rows, d


def main():
    rows = []
    us, usd = prepare(RES / "step4_gate_batches.csv", "US_retrospective")
    rows += us
    joint, jd = prepare(RES / "step18_date_sorted_causal_batches.csv", "US_date_sorted_causal")
    rows += joint
    weis, wd = prepare(RES / "step37_weis_gate_batches.csv", "WEIS_primary")
    rows += weis
    out = pd.DataFrame(rows)
    out["harm_uncond_rate"] = out.n_harm_uncond / out.n_events
    out["harm_gated_rate"] = out.n_harm_gated / out.n_events
    out.to_csv(RES / "step44_operational_estimands.csv", index=False)
    assert len(usd) == 280 and len(wd) == 110
    assert len(usd[~usd.fallback]) == 271 and int(usd.decision.eq("adapt").sum()) == 49
    assert len(wd[~wd.fallback]) == 108 and int(wd.decision.eq("adapt").sum()) == 15
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
