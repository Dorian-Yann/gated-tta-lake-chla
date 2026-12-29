"""R9: matched augmentation-granularity ablation on cross-sensor scenarios.

Arms: no augmentation, per-sample/per-band independent jitter, and batch-shared
per-band jitter. The source data, protocol, seeds and AdaBN executor are matched.
Outputs are independent of legacy files.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "code"))
from step18_variants import run_variant  # noqa: E402

MODES = ["none", "sample_independent", "batch_shared"]
SCENARIOS = ["L8->S2", "S2->L8"]


def main() -> None:
    t0 = time.time()
    summaries = []
    for mode in MODES:
        tag = f"step23_aug_{mode}"
        rdf, bdf = run_variant("baseline", [{"name": "adabn", "executor": "adabn"}],
                               scen_filter=SCENARIOS, out_tag=tag, augment_mode=mode)
        for sc, g in rdf.groupby("scenario"):
            summaries.append({
                "augment_mode": mode, "scenario": sc,
                "n_seeds": len(g),
                "mean_rmse_frozen": float(g.rmse_frozen.mean()),
                "mean_rmse_uncond": float(g.rmse_uncond.mean()),
                "mean_rmse_gated": float(g.rmse_gated.mean()),
                "mean_harm_rate_uncond": float(g.harm_rate_uncond.mean()),
                "mean_harm_rate_gated": float(g.harm_rate_gated.mean()),
                "n_trusted": int(g.trusted.sum()),
            })
    out = pd.DataFrame(summaries)
    out.to_csv(RES / "step23_augmentation_ablation_summary.csv", index=False)
    verification = {
        "modes": MODES,
        "scenarios": SCENARIOS,
        "n_summary_rows": len(out),
        "runtime_minutes": (time.time() - t0) / 60,
        "legacy_files_overwritten": False,
    }
    (RES / "step23_augmentation_ablation_verification.json").write_text(
        json.dumps(verification, indent=2), encoding="utf-8")
    print(out.to_string(index=False), flush=True)
    print(json.dumps(verification, indent=2), flush=True)


if __name__ == "__main__":
    main()
