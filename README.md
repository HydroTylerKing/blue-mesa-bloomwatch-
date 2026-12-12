# Blue Mesa Reservoir bloom monitor

Algal bloom extent on Blue Mesa Reservoir, Colorado, from every Sentinel-2 image
in the USGS ACOLITE-DSF aquatic reflectance archive (2015–present), with water
samples from the Water Quality Portal and two USGS data releases. A daily
scheduled task adds new imagery as USGS processes it.

* **Dashboard:** see `site.json` → `dashboard_url`.
* **How the daily update works:** [MONITORING.md](MONITORING.md).
* **Method, options and limits of the `bloomwatch` tool:** [BLOOMWATCH.md](BLOOMWATCH.md).

## Layout

```
site.json                      lake, thresholds (season Apr–Nov), basins, dashboard ids
monitor.py                     update / record / build (see MONITORING.md)
bloomwatch/, bloomseg/         the analysis package (pip install -e .)
dashboard/index.html           the dashboard page
data/blue-mesa-reservoir-co/
  lake.geojson, grid.json, lake_mask.tif   NHD outline and 20 m analysis grid
  results/timeseries.csv       every acquisition, usable flag and bloom metrics
  results/maps/*.tif           per-date bloom maps (0 water, 1 bloom, 2 outside, 255 cloud)
  results/png/                 the same as PNG
  results/frequency/           bloom-frequency maps by year and overall
  results/wqp/                 Water Quality Portal results and sites
  reference/                   King et al. and Qi et al. data releases, calibration pairs
  publish/                     dashboard data files and uploaded-asset ledger
```

## Data sources

* USGS Sentinel-2 ACOLITE-DSF Aquatic Reflectance for the Conterminous United States
  (s3://usgs-wma-sentinel-2-aqr-acolite-dsf).
* USGS National Hydrography Dataset (lake outline).
* Water Quality Portal, waterqualitydata.us.
* King, Bean & Gohring, https://doi.org/10.5066/P9XULQAS (modeled chlorophyll, in-situ chlorophyll, basins).
* Qi et al. 2025, https://doi.org/10.5066/P14VZMGQ (microcystins, phytoplankton counts).
