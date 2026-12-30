# Protocol-Conditional Auditing of Test-Time Adaptation for Lake Chlorophyll-a Retrieval

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25466751.svg)](https://doi.org/10.5281/zenodo.25466751)

Code, result tables and derived data for reproducing the experiments in
**"Protocol-Conditional Auditing of Test-Time Adaptation for Lake
Chlorophyll-a Retrieval with a Three-State Gate"** (R20).

The study evaluates when test-time adaptation of a chlorophyll-a retrieval
model becomes worse than frozen prediction. The three-state gate audits each
deployment segment using movement coherence and a gain-explained drift ratio,
then chooses among *accept*, *adapt* and *reject*. The evidence supports a
protocol-conditional audit, not a portable zero-harm guarantee.

## Contents

```
code/                    67 Python scripts and five analysis/delivery protocols
data/
  README.md              provenance of the U.S. matchup tables
  EXTERNAL_DATA.md       official sources and roles of external archives
  LICENSE-DATA.txt       CC BY 4.0 licence for the derived U.S. tables
  data/                  Mixed-Landsat (LC08/LC09/LE07) and Sentinel-2 U.S. matchup tables
  r20_derived_data.zip   DS1-DS19 derived evidence only; no manuscript files
results/                 CSV/JSON evidence tables and verification records
  mdpi/                  manuscript figures
```

This repository intentionally contains **no manuscript source, manuscript PDF,
supplement PDF, cover letter, review report or submission package**.

The current revision verification is
`results/step51_r20_revision_verification.json` (`status = passed`). R20 fixes
the WEIS paired-covered denominator and records source-backed reviewer
corrections while preserving the main experimental pipeline and headline harm
results. The R20 analysis protocol is `code/r20_revision_protocol.json`.

## Environment

- Python 3.14 (Python 3.10+ is expected to cover the main numerical pipeline).
- `pip install -r requirements.txt`
- PyTorch with CUDA is used for MDN training; CPU execution is possible but
  slower. Development stack includes numpy 2.4.4, pandas 3.0.2, scipy 1.17.1,
  scikit-learn 1.8.0, torch 2.14.1 and matplotlib 3.10.9.
- External stages additionally use rasterio, shapely and pyarrow. Satellite
  downloads use public Microsoft Planetary Computer STAC/Data APIs and public
  product metadata. No private API key is embedded in this repository.

Scripts anchor paths to the repository root. The U.S. stages can use the
included matchup tables directly. External stages require the official source
archives described in `data/EXTERNAL_DATA.md`; large raw imagery and third-party
source archives are not redistributed here.

## Main reproduction stages

Scripts are numbered by experiment stage and write outputs to `results/`.
Later replay and audit stages can run against the released result tables
without retraining earlier models.

| Stage | Script(s) | Main evidence |
|---|---|---|
| Transfer-failure reproduction | `step1_h1_validation.py` | Cross-domain transfer failure |
| Ungated-TTA reversal and signal AUC | `step15_16_tta_physics.py` | Scenario-dependent benefit and harm |
| MDN carrier and TTA operators | `step2_nn_tta.py` | Frozen and adapted carriers |
| Initial gate and leak-controlled protocol | `step3_gate.py`, `step4_protocol.py` | Three-state gate and main batches |
| Ablation, red-edge and threshold studies | `step5_ablation.py`, `step6_rededge.py`, `step7_threshold_loso.py` | Signal and threshold sensitivity |
| Executor and synthetic-drift studies | `step8_executor.py`, `step9_synth_drift*.py` | Executor dependence and drift typing |
| Practical alternatives and segment baselines | `step10_practical.py`, `step11_family_loso.py`, `step12_segment_baselines.py` | Same-budget and family controls |
| Statistics and calibrated thresholds | `step13_quickstats.py`, `step14_rerun.py`, `step14b_rho_blocked.py` | Intervals, accounting and composition |
| Agency and stabilized-executor audits | `step17*.py` | Label-agency and prediction-path diagnostics |
| Protocol-sensitivity suite | `step18_*.py` | Nine variants, causal audit and uncertainty comparison |
| R9 statistical and implementation rebuild | `step22_*.py`, `step23_augmentation_ablation.py` | Significance, augmentation and feasibility replay |
| RSR-equivalent external pilots | `step24_rsr_external_*.py` | GLORIA and China-18 equivalent-spectrum pilots |
| China real Sentinel-2 pilot | `step25_*.py`, `step26_*.py`, `step27_*.py` | Same-day matchups, QC and reconciliation |
| AquaCorr feasibility audit | `step30_*.py`, `step31_*.py`, `step32_*.py`, `step34_*.py` | Coverage and non-U.S. feasibility limits |
| Korean WEIS external pilot | `step35_*.py`, `step36_*.py`, `step37_*.py`, `step38_*.py` | Real matchups, chronological gate and reconciliation |
| R12 input, label and batch checks | `step42_*.py`, `step43_*.py`, `step44_*.py` | Full-window reconstruction, rebuilt batches and common estimands |
| R20 reviewer corrections | `step50_r20_revision_anchors.py`, `step51_r20_revision_verification.py`, `step52_r20_package_sync.py` | Corrected WEIS support, lake sensitivity, sample SD, guardrail and delivery checks |
| Manuscript figures | `mdpi_figures.py`, `fig1_schematic.py` | Publication figures |

Auxiliary figure and layout scripts are retained under `code/`. Delivery-only
scripts that depend on local backups are not presented as fresh-clone pipeline
steps; their final verification records are included under `results/`.

## External data and derived evidence

The Chinese, GLORIA, AquaCorr and Korean WEIS archives have different data
roles and licences. See `data/EXTERNAL_DATA.md` before redistribution or reuse.
`data/r20_derived_data.zip` contains DS1-DS19, including derived matchup
tables, quality-control records, product-radiometry metadata, per-sample
predictions, gate decisions, reconciliation outputs, small extraction windows,
request metadata and executable protocols. It contains no manuscript or PDF.
It does not contain full satellite scenes or the 377 MB AquaCorr source table.

AquaCorr is used only for a feasibility audit. The strict non-U.S. primary
validation was not executable under the preregistered coverage requirements;
this is not reported as a successful validation.

## Licences

- **Code**: MIT (see `LICENSE`).
- **Derived U.S. matchup tables**: CC BY 4.0 (see `data/LICENSE-DATA.txt`).
- **Third-party external archives and satellite products**: retain their
  original terms and attribution requirements; see `data/EXTERNAL_DATA.md`.
