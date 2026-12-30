"""R20: verify reviewer-driven manuscript, results and delivery corrections."""
from pathlib import Path
import hashlib
import io
import json
import re
import subprocess
import zipfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper_mdpi"
RES = ROOT / "results"
CODE = ROOT / "code"
MAIN_PACKAGE_CHECK = ROOT / "output/r20_main_package_check_20261230_003747"
checks = []


def add(cid, status, evidence, result):
    if isinstance(status, (bool, np.bool_)):
        status = "passed" if bool(status) else "issues_found"
    checks.append({"check_id": cid, "status": status, "evidence": evidence, "result": result})


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pages(path):
    info = subprocess.check_output(["pdfinfo", str(path)], text=True, encoding="utf-8", errors="replace")
    return int(re.search(r"^Pages:\s+(\d+)", info, re.M).group(1))


def log_ok(path):
    text = Path(path).read_text(encoding="utf-8", errors="replace").lower()
    return "fatal error" not in text and "undefined references" not in text and "undefined control sequence" not in text


def main():
    tex = (PAPER / "main_mdpi.tex").read_text(encoding="utf-8")
    supp = (PAPER / "supplement/supplement.tex").read_text(encoding="utf-8")
    old = [
        "Landsat 8 (L8) matchups", "zero labels (none)", "Both signals observe",
        "best RMSE in this study", "Out-of-Sample Threshold Re-Derivation",
        "bounds diel-scale", "not unique to the U.S. archive",
        "retained-gain levels of about 21--45", "1{,}561$ lakes",
    ]
    add("OLD_MAIN_TEXT_ABSENT", all(x not in tex for x in old), "main_mdpi.tex", [x for x in old if x in tex])
    old_supp = ["WEIS primary & Paired covered & 110", "same order as these confounders",
                "below $10^{-16}$", "two U.S. actual-adapt rows contain four"]
    add("OLD_SUPP_TEXT_ABSENT", all(x not in supp for x in old_supp), "supplement.tex", [x for x in old_supp if x in supp])
    required = ["0.8--44.7", "sampling sites", "labelled audit development",
                "Leave-One-Seed-Out", "0.764", "step50\\_weis\\_lake\\_sensitivity.csv",
                "sample standard deviation across seeds, ddof=1", "tab:data_layers"]
    add("NEW_MAIN_TEXT_PRESENT", all(x in tex for x in required), "main_mdpi.tex", [x for x in required if x not in tex])
    required_supp = ["WEIS primary & Paired covered & 108", "four and five represented seeds",
                     "median interval width (trusted segments)", "0.764--214.346",
                     "mean over seeds of each seed's pooled RMSE"]
    add("NEW_SUPP_TEXT_PRESENT", all(x in supp for x in required_supp), "supplement.tex", [x for x in required_supp if x not in supp])

    op = pd.read_csv(RES / "step44_operational_estimands.csv")
    w = op[(op.study == "WEIS_primary") & (op.estimand == "paired_common_covered")].iloc[0]
    paired_ok = (int(w.n_events) == 108 and int(w.n_adapt) == 15 and int(w.n_harm_uncond) == 58
                 and int(w.n_harm_gated) == 2 and round(w.rmse_frozen, 4) == 0.5590
                 and round(w.rmse_uncond, 4) == 0.5837 and round(w.rmse_gated, 4) == 0.5586)
    add("WEIS_PAIRED_COVERED", paired_ok, "step44_operational_estimands.csv", w.to_dict())
    us = op[(op.study == "US_date_sorted_causal") & (op.estimand == "actual_adapt_conditional")].iloc[0]
    add("US_CAUSAL_SEEDS", int(us.n_seeds) == 5, "step44_operational_estimands.csv", {"n_seeds": int(us.n_seeds)})

    grid = pd.read_csv(RES / "step22_joint_feasibility_grid_uniform5.csv")
    zero = grid[(grid.n_adapt > 0) & (grid.n_harm == 0)]
    range_ok = len(zero) == 51 and round(zero.l8s2_window_rmse_retained_pct.min(), 1) == 0.8 and round(zero.l8s2_window_rmse_retained_pct.max(), 1) == 44.7
    add("JOINT_ZERO_RANGE", range_ok, "step22_joint_feasibility_grid_uniform5.csv", {
        "n_cells": len(zero), "min": zero.l8s2_window_rmse_retained_pct.min(),
        "max": zero.l8s2_window_rmse_retained_pct.max()})
    inp = json.loads((RES / "step42_r12_input_label_verification.json").read_text())
    add("RECONSTRUCTION_BOUND", round(inp["max_band_abs_diff"], 18) == round(1.1102230246251565e-16, 18)
        and "1.12\\times10^{-16}" in tex and "1.12\\times10^{-16}" in supp,
        "step42_r12_input_label_verification.json and manuscript", inp["max_band_abs_diff"])

    china = pd.read_csv(RES / "step27_real_satellite_seed_reconciliation.csv")
    weis_sd = pd.read_csv(RES / "step38_weis_zero_transfer_seed_reconciliation.csv")
    sd_ok = (round(china.delta_pooled.std(ddof=1), 3) == 0.039 and round(china.delta_macro.std(ddof=1), 3) == 0.026
             and round(weis_sd[weis_sd.qc_track == "same_day"].delta_adabn_minus_frozen.std(ddof=1), 3) == 0.014
             and round(weis_sd[weis_sd.qc_track == "within_1d"].delta_adabn_minus_frozen.std(ddof=1), 3) == 0.010
             and round(weis_sd[weis_sd.qc_track == "within_3d"].delta_adabn_minus_frozen.std(ddof=1), 3) == 0.010)
    add("SAMPLE_SD", sd_ok, "step50_sd_reconciliation.csv and manuscript", "ddof=1 for Tables 8, 10 and 11")

    anchor = json.loads((RES / "step50_r20_analysis_anchor.json").read_text())
    guard_ok = (round(anchor["adapted_prediction_ugL_min"], 3) == 0.764
                and round(anchor["adapted_prediction_ugL_max"], 3) == 214.346
                and anchor["guardrail_violations_below"] == 0 and anchor["guardrail_violations_above"] == 0)
    add("GUARDRAIL", guard_ok, "step50_r20_analysis_anchor.json", {
        "min_ugL": anchor["adapted_prediction_ugL_min"], "max_ugL": anchor["adapted_prediction_ugL_max"]})
    add("WEIS_LAKE_COUNTS", anchor["weis_adapt_by_lake"] == {"14744": 12, "14788": 1, "14822": 2}
        and anchor["weis_paired_common_covered_events"] == 108,
        "step50_weis_lake_sensitivity.csv", anchor["weis_adapt_by_lake"])

    figmap = {"fig2_transfer_failure.png": "fig2_transfer_failure.png",
              "fig4_tta_reversal.png": "fig3_tta_reversal.png",
              "fig6_threshold_robustness.png": "fig6_threshold_robustness.png",
              "fig7_gate_e2e.png": "fig4_gate_e2e.png",
              "fig8_drift_typing.png": "fig5_drift_typing.png",
              "fig9_supp_experiments.png": "fig7_supp_experiments.png"}
    fig_ok = all(sha(RES / "mdpi" / src) == sha(PAPER / dst) for src, dst in figmap.items())
    fig1_ok = sha(PAPER / "fig1_schematic.png") == sha(ROOT / "diagram-2026-12-29.png")
    add("FIGURES", fig_ok and fig1_ok, "results/mdpi and final author Figure 1", {"generated": fig_ok, "figure1": fig1_ok})

    add("PDF_PAGES", pages(PAPER / "main_mdpi.pdf") == 36 and pages(PAPER / "supplement/supplement.pdf") == 13,
        "main_mdpi.pdf and supplement.pdf", {"main": 36, "supplement": 13})
    add("LOGS", log_ok(PAPER / "main_mdpi.log") and log_ok(PAPER / "supplement/supplement.log")
        and log_ok(MAIN_PACKAGE_CHECK / "main_mdpi.log"),
        "main, supplement and independent package logs", True)
    add("INDEPENDENT_PAGES", pages(MAIN_PACKAGE_CHECK / "main_mdpi.pdf") == 36,
        str(MAIN_PACKAGE_CHECK / "main_mdpi.pdf"), 36)

    main_zip = PAPER / "water_main_package.zip"
    with zipfile.ZipFile(main_zip) as z:
        zip_ok = z.testzip() is None
        for name in ["main_mdpi.tex", "main_mdpi.pdf", "main_mdpi.bbl", "references.bib", "fig1_schematic.png"]:
            zip_ok &= z.read(name) == (PAPER / name).read_bytes()
    add("MAIN_ZIP", zip_ok, str(main_zip), {"bytes": main_zip.stat().st_size, "md5": hashlib.md5(main_zip.read_bytes()).hexdigest()})

    supp_zip = PAPER / "water_supplementary_files.zip"
    with zipfile.ZipFile(supp_zip) as z:
        supp_ok = z.testzip() is None and z.read("supplement.pdf") == (PAPER / "supplement/supplement.pdf").read_bytes()
        ds18 = zipfile.ZipFile(io.BytesIO(z.read("supplementary_data/DS18_weis_operational_and_rebatch_sensitivity.zip")))
        ds15 = zipfile.ZipFile(io.BytesIO(z.read("supplementary_data/DS15_weis_windows_requests_and_code.zip")))
        supp_ok &= ds18.testzip() is None and ds15.testzip() is None
        supp_ok &= ds18.read("step44_operational_estimands.csv") == (RES / "step44_operational_estimands.csv").read_bytes()
        supp_ok &= ds15.read("code/step44_operational_estimands.py") == (CODE / "step44_operational_estimands.py").read_bytes()
        supp_ok &= ds18.read("step50_weis_lake_sensitivity.csv") == (RES / "step50_weis_lake_sensitivity.csv").read_bytes()
        supp_ok &= ds15.read("code/step50_r20_revision_anchors.py") == (CODE / "step50_r20_revision_anchors.py").read_bytes()
    add("SUPPLEMENTARY_ZIP", supp_ok, str(supp_zip), {"bytes": supp_zip.stat().st_size, "md5": hashlib.md5(supp_zip.read_bytes()).hexdigest()})

    ai_expected = "During the preparation of this work, the authors used an AI assistant (WorkBuddy) for language polishing and \\LaTeX{} typesetting only."
    add("AI_DISCLOSURE_UNCHANGED", ai_expected in tex, "main_mdpi.tex Acknowledgments", "language polishing and LaTeX typesetting only")

    status = "passed" if all(x["status"] == "passed" for x in checks) else "issues_found"
    report = {"status": status, "revision": "R20 reviewer-driven correction and delivery verification",
              "n_checks": len(checks), "checks": checks,
              "scope": "Confirmed internal errors, method wording, figures, manuscript/supplement logs, independent compilation and nested delivery archives"}
    (RES / "step51_r20_revision_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"status": status, "n_checks": len(checks),
                      "issues": [x for x in checks if x["status"] != "passed"]}, indent=2))


if __name__ == "__main__":
    main()
