# Gated Three-State Test-Time Adaptation for Lake Chlorophyll-a Retrieval

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25466751.svg)](https://doi.org/10.5281/zenodo.25466751)

Code and results for the manuscript **"When to adapt, refuse, or stay frozen:
a gated three-state deployment framework for lake chlorophyll-a retrieval"**
(under review). The gate audits each deployment segment with two label-free
signals of the deployed executor — movement coherence of trial-adaptation
prediction shifts and a gain-explained drift-type ratio — and decides per
batch among *accept* / *adapt* / *reject*.

This repository contains only the experimental pipeline and its outputs.
The manuscript sources are not part of this release.

## Contents

```
code/               41 Python scripts (pipeline + figures)
data/
  README.md           provenance of the matchup tables (companion data package)
  LICENSE-DATA.txt    CC BY 4.0 licence covering the derived matchup tables
  data/
    matchups_all.csv  Landsat-8 OLI matchups (4,920 samples)
    s2_matchups.csv   Sentinel-2 MSI matchups (2,219 samples, incl. red-edge)
results/              all result tables (CSV/JSON) and the manuscript figures
  mdpi/               the 7 manuscript figures (PNG)
```

## Environment

- Python 3.14 (3.10+ expected to work)
- `pip install -r requirements.txt`
- PyTorch with CUDA is used for the MDN training steps (a CPU works too,
  at longer runtimes). Development stack: numpy 2.4.4, pandas 3.0.2,
  scipy 1.17.1, scikit-learn 1.8.0, torch 2.14.1, matplotlib 3.10.9.

No absolute paths are used: every script anchors itself with
`Path(__file__).resolve().parents[1]`, so the pipeline runs from a fresh
clone with `python code/<script>.py` executed from any working directory.

## Data provenance

The matchup tables are redistributed under **CC BY 4.0** from the companion
data package (see `data/README.md` and `data/LICENSE-DATA.txt`):
*"Spatial separation, not lake-level data leakage, governs the
generalisation of machine-learning lake chlorophyll-a retrieval from
Landsat."* In-situ chlorophyll-a provenance is the Water Quality Portal.
If you use these tables, cite the companion package as required by CC BY 4.0.

## Reproducing the pipeline

Scripts are numbered in execution order; each writes its outputs to
`results/`, so any later stage can be re-run directly against the released
tables without retraining the earlier ones. Main stages:

| Stage | Script(s) | Key outputs |
|---|---|---|
| Transfer-failure reproduction | `step1_h1_validation.py` | `step1_metrics.csv`, `h1_signals.csv` |
| Ungated-TTA reversal + signal AUC | `step15_16_tta_physics.py` | `step15_tta_runs.csv`, `step15_tta_reversal.csv` |
| MDN carrier + 5 TTA operators | `step2_nn_tta.py` | `step2_nn_tta_runs.csv`, `step2_nn_tta_summary.csv` |
| Gate (initial split) | `step3_gate.py` | `step3_gate_*.csv` |
| Leak-controlled protocol (main experiments) | `step4_protocol.py` | `step4_gate_*.csv` |
| Ablation replay (no retraining) | `step5_ablation.py` | `step5_ablation*.csv` |
| Red-edge 7-band scenario | `step6_rededge.py`, `step6b_rededge_dump.py` | `step6_rededge_*.csv`, `step6b_*.csv` |
| Leave-one-seed-out threshold re-derivation | `step7_threshold_loso.py` | `step7_threshold_loso.csv` |
| Executor swap (CORAL / Tent) | `step8_executor.py` | `step8_executor_runs.csv` |
| Synthetic drift injection (2 / 4 seeds) | `step9_synth_drift.py`, `step9_synth_drift_v2.py` | `step9_synth_drift*.csv`, `step9_matched_pairs*.csv` |
| Practical alternatives | `step10_practical.py` | `step10_practical_alternatives.csv` |
| Family hold-out threshold re-derivation | `step11_family_loso.py` | `step11_family_loso.csv` |
| Segment-level baseline statistics | `step12_segment_baselines.py` | `step12_segment_baselines.csv` |
| Statistics bundle (CI, accounting, two-sided+Holm, composition, pairing) | `step13_quickstats.py` | `step13_quickstats.csv` |
| Calibrated thresholds + window sensitivity | `step14_rerun.py` | `step14_calibrated_thresholds.csv`, `step14_coherence_windows.csv` |
| Site-blocked correlation variants | `step14b_rho_blocked.py` | `step14b_rho_blocked.csv` |
| Label-agency QC + AC residual screen | `step17a_label_ac_qc.py` | `step17_label_qc.csv`, `step17_ac_screen.csv` |
| Stabilized (SAR-style) executor swap | `step17_stabilized.py` | `step17_stabilized_runs.csv` |
| SAR hyperparameter sweep + harm-threshold sweep | `step17b_sar_scan.py` | `step17b_sar_scan.csv`, `step17b_harm_delta_sweep.csv` |
| Agency-restricted composition linkage | `step17c_agency_linkage.py` | `step17c_agency_linkage.csv` |
| Faithful SAR variant (batch-statistics prediction) + 2x2 decomposition | `step17d_sar_batchstats.py` | `step17d_sar_batchstats_runs.csv`, `step17d_sar_bs_scan.csv` |
| E0-quantile check under the faithful prediction path | `step17e_e0_check.py` | `step17e_e0_check.csv` |
| Protocol-sensitivity suite: 9 full re-run variants, leak-controlled recomputation, harmonized-label gate, online (causal) audit, adopted-point margin and momentum tradeoff, measurement-chain checks | `step18_variants.py`, `step18_recompute.py`, `step18_analyze.py`, `step18_measchain.py`, `step18_thresholds.py`, `step18_harmonized_gate.py`, `step18_protocol_table.py`, `step18_protocol_summary.py`, `step18_secmat.py` | `step18_*.csv` |
| Manuscript figures | `mdpi_figures.py`, `fig1_schematic.py` | `results/mdpi/*.png` |

Auxiliary scripts: `step3_figures.py`, `step4_figures.py` (figure drafts),
`redraw_palettes.py` (palette variants), `audit_panel_alignment.py`
(figure-layout QA gate used by `mdpi_figures.py`).

Each script begins with a docstring stating its inputs, outputs, and the
claim it supports. The full pipeline (20 scenario×seed trainings) takes
roughly 5 minutes on an RTX-class GPU; the replay/audit stages
(`step5`, `step7`, `step11`–`step14b`) need no training and finish in
seconds.

## Licences

- **Code**: MIT (see `LICENSE`).
- **Matchup tables**: CC BY 4.0 (see `data/LICENSE-DATA.txt`); attribution
  to the companion data package is required.
