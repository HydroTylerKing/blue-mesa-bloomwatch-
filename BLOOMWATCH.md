# bloomwatch

Algal bloom time series for any lake, pond or reservoir in the conterminous US,
from USGS Sentinel-2 ACOLITE-DSF aquatic reflectance (2015–present, 20 m, every
2–5 days).

```bash
bloomwatch run "Upper Klamath Lake, OR"
```

finds the lake's outline in the USGS National Hydrography Dataset, reads just
that lake from every Sentinel-2 scene on AWS, screens out cloud, ice, haze and
wildfire smoke, and measures bloom extent on each clear date.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .            # core: numpy, rasterio, shapely, pyproj, mgrs, matplotlib
pip install -e ".[sam]"     # optional SAM2 model (PyTorch); a GPU helps
```

No accounts or keys are needed. The tool reads from two public services:
`hydro.nationalmap.gov` (lake outlines) and
`usgs-wma-sentinel-2-aqr-acolite-dsf.s3.us-west-2.amazonaws.com` (imagery).

## Use

```bash
# 1. Find the lake (names are often shared; add the state)
bloomwatch find "Clear Lake, CA"

# 2. Run it. Resumes where it stopped if interrupted.
bloomwatch run "Clear Lake, CA" --pick 1 --start 2019-01-01 --maps

# Many lakes, one name per line
bloomwatch batch lakes.txt --start 2020-01-01

# Your own outline, or just a box (no lake lookup)
bloomwatch run "My pond" --geojson pond.geojson
bloomwatch run "Upper Klamath" --bbox=-122.05,42.22,-121.75,42.58
```

Results go to `bloomwatch-data/<lake>/results/`:

| file | contents |
|---|---|
| `timeseries.csv` | one row per acquisition: visible %, water and bloom area (km², %), NDCI, haze checks, `usable`, and the `reason` a date was excluded |
| `summary.json` | per-year June–October mean, median and peak; monthly medians; counts of excluded dates by reason |
| `bloom_timeseries.png` | every usable date plus yearly averages |
| `dashboard.json` | `{rows, meta}` for a Claude Data dashboard (same layout as the Lake Cascade one) |
| `maps/*.tif` | with `--maps`: per-date map, 0 water, 1 bloom, 255 cloud |

**Lake lookup** takes 10–20 s when the USGS NHD service is quick, and a few
minutes when it is busy: its response time varies a lot from minute to minute.
Save an outline once with `bloomwatch find "Name, ST" --save lake.geojson` and
pass `--geojson lake.geojson` to skip the lookup on later runs.

**Speed** (2-CPU machine): Lake Cascade (94 km², one tile), one year: 50 s.
Upper Klamath (4 tiles), five months: 3 min. Clear Lake, CA, May–October
2023 by name, lookup included: 4 min. Cloudy dates cost ~2 s because only
the quality flags and blue band are read before deciding. A full 2015–2026 run
for a mid-sized lake is roughly 10–30 minutes. Band files are deleted after each
date is measured unless you pass `--keep-scenes`.

## Method

For each acquisition, on a 20 m grid in the lake's UTM zone (tiles merged):

* **Lake** = NHD outline minus a 1-pixel shoreline; within it, **open water** =
  MNDWI > 0 or ACOLITE water flag, holes filled (so dense scum stays in),
  specks under 2% of the main water body dropped. Reservoir drawdown lowers the
  water area rather than counting dry bed.
* **Bloom** = NDCI = (B05 − B04)/(B05 + B04) ≥ 0.10 (≈ 25 µg/L chlorophyll-a by
  Mishra & Mishra 2012) with red-edge B05 ≥ 0.01, **or** Floating Algae Index > 0.01
  (surface scum).
* **Usable** only if all of these hold:
  * ≥ 80% of the lake is free of cloud, cirrus, ice and swath edge.
  * At least 30% of the outline is open water.
  * Median blue reflectance over the water is ≤ 0.03 (haze or smoke screen).
  * The scum index alone flags ≤ 10% of the lake. Smoke leaves a scum-like
    signal without the chlorophyll signal a real scum also has.

Each threshold is a command-line option (`--ndci-bloom`, `--fai-scum`,
`--min-b05`, `--min-visible`, `--max-blue`, `--max-scum-only`).

The screens came from checking the largest "blooms" on Lake Cascade against
true-color images: before them, wildfire smoke (2017, 2020, 2021, 2024) and very
dark water produced false lake-wide blooms.

## Optional SAM2 model

```bash
bloomwatch train "Clear Lake, CA" --checkpoint sam2.1_hiera_tiny.pt   # after a run
bloomwatch run   "Clear Lake, CA" --sam-weights bloomwatch-data/clear-lake-ca/sam/best.pt
```

`train` fine-tunes SAM2 on index-derived labels from up to 30 of the lake's own
usable dates, spread from clear to bloom conditions. Its results are added as
`sam_bloom_*` columns beside the index ones.

**Caution:** on Lake Cascade a model trained on a single summer over-called
blooms by a median of 27 points. It seemed to learn where blooms usually appear
rather than what they look like. Spreading training dates helps, but check its
maps against true color before trusting it. The index results do not depend on it.

## Limits

* **Conterminous US only:** that is what the USGS archive covers.
* **Small lakes:** under about 0.1 km² (a few hundred 20 m pixels) the results
  get noisy. Narrow arms and shorelines mix land and water.
* **Very large lakes:** lakes over 3,000 km² (the Great Lakes, Great Salt Lake)
  need `--res 60` or a higher `--max-area`.
* **What NDCI measures:** it tracks chlorophyll, not toxins or cyanobacteria
  specifically. Spring sediment and dense aquatic plants can raise it too. Use it
  for screening and trends, and confirm with water samples.
* **Excluded dates are not random:** smoke and cloud screening removes them,
  which can bias a season's mean where smoke coincides with blooms.
  `summary.json` reports how many dates were dropped and why.

## Layout

```
bloomwatch/   lakes.py (NHD lookup)  archive.py (tiles, fetch, merge)
              analyze.py (screens, metrics)  pipeline.py  report.py  cli.py
bloomseg/     spectral indices, SAM2 wrapper and training (used by bloomwatch)
tools/        earlier single-lake scripts (superseded by bloomwatch)
tests/        python -m pytest tests/
```
