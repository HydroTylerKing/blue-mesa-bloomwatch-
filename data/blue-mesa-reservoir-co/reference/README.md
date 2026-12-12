# Reference data

From King, T.V., Bean, R.A., and Gohring, E.J., *Remote sensing and in-situ data to
support chlorophyll-a mapping in Blue Mesa Reservoir from Sentinel-2 imagery*,
U.S. Geological Survey data release, https://doi.org/10.5066/P9XULQAS

* `chl_rs_values.csv` — Random Forest modeled chlorophyll a by basin, May–Oct 2016–2023.
* `chl_model_training.csv` — in-situ chlorophyll a paired with Sentinel-2 imagery.
* `calibration_matchups.json` — those in-situ samples paired with ACOLITE-DSF NDCI
  (3×3 median at 20 m on the matched date), made by this repo. 58 cloud-free pairs:
  chl < 5 µg/L → median NDCI −0.19; 5–10 → −0.10; 10–20 → +0.06; > 20 → +0.22.

Basin boundaries (from the release metadata): Iola east of 107.1438° W, Cebolla
107.2533–107.1438° W, Sapinero west of 107.2533° W.

From Qi, S.L., Mast, M.A., Gohring, E.J., Bean, R.A., Walton-Day, K., and Day, N.K., 2025,
*Phytoplankton, algal toxin, and water-quality data for Blue Mesa Reservoir, Colorado,
1970–2023*, U.S. Geological Survey data release, https://doi.org/10.5066/P14VZMGQ

* `AlgalToxinConcData.csv` — total microcystins (µg/L) by site and basin, 2018–2023.
  Shown as toxin samples; "Below method detection limit" is plotted as a non-detect at 0.
* `PhytoplanktonCount_trad.csv` — phytoplankton counts by taxon (2022–2023). Cyanobacteria
  cells/mL are summed per sample and shown with the cyanobacteria data.
