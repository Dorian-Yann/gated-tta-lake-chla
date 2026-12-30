# External data sources and permitted roles

This file records the official sources used by the R9-R20 external experiments.
The repository does not relicense third-party archives. The licence, citation
and redistribution terms on each linked official record remain controlling.
Large source archives and full satellite scenes are intentionally excluded from
the GitHub repository.

## U.S. matchup archive

The included mixed-Landsat (LC08, LC09 and LE07) and Sentinel-2 tables are
derived from the companion package described in `data/README.md` and are
distributed under CC BY 4.0.
These tables support the main source-domain experiments.

## GLORIA hyperspectral archive

- Source: Lehmann et al. (2023), *GLORIA -- A globally representative
  hyperspectral in situ dataset for optical sensing of water quality*,
  **Scientific Data 10, 100**. Use the official GLORIA release linked from the
  publication.
- Local pipeline role: RSR-equivalent pilot only. It is not a real-satellite
  validation archive and does not supply independent satellite truth.
- Scripts: `step24_rsr_external_pilot.py`, `step24_rsr_external_summary.py`.

## China 18-lake in-situ archive

- Source: Zhai et al. (2024), *Satellite-ground synchronous in-situ dataset of
  water optical parameters and surface temperature for typical lakes in China*,
  **Scientific Data 11, 883**, DOI
  [10.1038/s41597-024-03704-3](https://doi.org/10.1038/s41597-024-03704-3).
- Expected tables: `Water parameter.csv`, `Remote sensing reflectance.csv` and
  `Meta.csv` under `data/external/china18/`.
- Roles: RSR-equivalent pilot and, after matching to actual Sentinel-2 Level-2A
  products, the same-day real-satellite pilot.

## Sentinel-2 Level-2A and spectral response functions

- Sentinel-2 products: Microsoft Planetary Computer STAC collection
  <https://planetarycomputer.microsoft.com/dataset/sentinel-2-l2a>.
- Access: public STAC/Data API and public product metadata. No credentials are
  stored in this repository. Full scenes are not redistributed.
- Relative spectral response data: Dybbroe et al., Zenodo DOI
  [10.5281/zenodo.12743289](https://doi.org/10.5281/zenodo.12743289).
- Scripts: `step25_real_satellite_matchup.py` and
  `step36_weis_satellite_matchup.py` use 50 m by 50 m, 5 by 5 windows with
  nearest-neighbour resampling, SCL quality control and product-specific
  radiometric metadata.

## AquaCorr-Global

- Concept DOI: [10.5281/zenodo.21927414](https://doi.org/10.5281/zenodo.21927414).
- Audited version: record 21927415, including `aquacorr_matchups.parquet` and
  `aquacorr_metadata.json`.
- Role: coverage and feasibility audit only. The strict non-U.S. primary
  validation was not executable. The source Parquet is not redistributed.
- Natural Earth country and lake boundaries are used for spatial assignment;
  see <https://github.com/nvkelso/natural-earth-vector>.

## Korean WEIS archive

Two public Zenodo packages are required to reconstruct the candidate archive:

1. Lee and Kim (2026), *A 1-km Gridded Decadal (2016-2024) Inland Water Quality
   Dataset for South Korea*, v4, DOI
   [10.5281/zenodo.23750573](https://doi.org/10.5281/zenodo.23750573).
   Used for published overpass dates, HydroLAKES station mapping and raw/OOF
   consistency diagnostics. Model predictions are never used as truth.
2. Kim (2026), *National Multi-Network River Water Quality Benchmark with
   River-Flow Topology for South Korea (2015-2025)*, DOI
   [10.5281/zenodo.20770526](https://doi.org/10.5281/zenodo.20770526).
   Used for original `itemCloa` observations, station identifiers, sampling
   dates, depths and curated station coordinates.

Expected local root: `data/external/korea_weis/`. The public raw benchmark is
large and is not duplicated in GitHub. The preregistered WEIS analysis uses the
raw `itemCloa` label, preserves the raw/OOF discrepancy as a limitation, and
separates same-day, plus/minus-one-day and plus/minus-three-day tracks.

## Derived evidence included with the submission

`data/r20_derived_data.zip` contains the derived DS1-DS19 files:
matchup and QC tables, radiometric metadata, per-sample predictions, gate
batches, independent reconciliation, extraction windows and request metadata.
It contains no manuscript source, PDF or cover letter. These derived files
support auditing of the published results; they do not replace the official
source archives or their licences. R20 updates DS18 and DS15 with the corrected
WEIS paired-covered support, per-lake sensitivity anchors, sample-SD
reconciliation and current executable scripts.
