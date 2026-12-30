# U.S. matchup tables and original companion-package provenance

This file preserves the provenance of the included U.S. mixed-Landsat (LC08,
LC09 and LE07) and Sentinel-2 matchup tables. For the Chinese, GLORIA, AquaCorr,
WEIS and actual Sentinel-2 external stages added in R9-R20, see
`EXTERNAL_DATA.md`. The `src/`
and `out/` paths quoted in the original companion-package instructions below
refer to that upstream package; this repository's current pipeline is under
`../code/` and `../results/`.

# Original companion package: Spatial separation, not lake-level data leakage, governs the generalisation of machine-learning lake chlorophyll-a retrieval from Landsat

This package contains the derived matchup tables, the analysis code and the
result tables for the manuscript. Raw satellite imagery is not redistributed;
it is obtained from public archives by the scripts below.

## Contents

| Path | Description |
|---|---|
| `data/matchups_all.csv` | 4,920 Landsat matchups (LC08, LC09 and LE07; site, date, in-situ Chl-a, reflectance, indices) |
| `data/s2_matchups.csv` | 2,219 Sentinel-2 matchups for the same site-dates |
| `data/mn_only.csv` | Minnesota-only Landsat subset used for the early check |
| `src/*.py` | Analysis code, numbered in execution order |
| `out/*.csv` | Result tables referenced in the manuscript |
| `figures/*.png` | Publication figures |

## Provenance

**In-situ chlorophyll-a.** Water Quality Portal (WQP), which aggregates USGS
NWIS and EPA STORET records: https://www.waterqualitydata.us. Lake, reservoir and
impoundment sites in Minnesota, Wisconsin and Florida, 2020-2024, restricted to
May-October, units of µg L⁻¹ or mg m⁻³, aggregated to site-date medians. Read et
al. (2017), https://doi.org/10.1002/2016WR019993.

**Landsat.** Landsat Collection 2 Level-2 LC08, LC09 and LE07 surface reflectance and QA_PIXEL
via the Microsoft Planetary Computer STAC API. Samples within one day of the
in-situ date; 5 x 5 pixel window; pixels flagged as fill, cloud, cloud shadow,
cirrus or snow removed; median of water pixels retained.

**Sentinel-2.** Sentinel-2 MSI Level-2A via the same STAC API. Bands B02, B03,
B04, B08 (10 m) and B05, B06, B8A (20 m) plus the Scene Classification Layer.
Only samples whose window was at least 50% water and less than 20% bad classes
were kept. Products with processing baseline >= 04.00 carry a +1000 DN offset;
the offset is read from `s2:processing_baseline` and removed before scaling.

## How to reproduce

```bash
python src/01_download_wqp.py --states MN WI MI FL OH NY --start 2020-01-01 --end 2024-12-31
python src/03_build_matchups.py --states MN WI FL --start-year 2020 --end-year 2024 --cap 2000 --workers 24
python src/13_build_s2_matchups.py --states MN WI FL --start-year 2020 --end-year 2024 --workers 16
python src/04_baseline.py
python src/05_domain_adaptation.py
python src/06_robustness.py
python src/07_revision_analyses.py
python src/11_fix_indices.py
python src/14_sensor_analysis.py
python src/10_figures.py
python src/12_build_docx.py
```

Steps 2 and 3 download imagery and take on the order of one hour each on a
desktop connection; they write per-state-year part files and can be resumed.

## Environment

Python 3.14 with numpy, pandas, scikit-learn, matplotlib, rasterio,
pyproj, shapely, pystac-client and planetary-computer. Satellite access needs
only network reachability of the Planetary Computer STAC API; no account is
required for the Landsat or Sentinel-2 assets used here.

## Licence

Code is released under the MIT licence. The derived matchup tables are released
under CC BY 4.0. The source data remain subject to the terms of the Water
Quality Portal, the USGS Landsat programme and the ESA Copernicus programme.

## Citation

Please cite the manuscript and this dataset:

> [Authors] ([Year]). Data and code for: Spatial separation, not lake-level data
> leakage, governs the generalisation of machine-learning lake chlorophyll-a
> retrieval from Landsat. [Repository]. https://doi.org/[DOI]
