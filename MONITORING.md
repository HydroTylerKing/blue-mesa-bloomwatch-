# Daily update procedure

This repo keeps the Blue Mesa Reservoir bloom record current. A Claude scheduled
task follows these steps once a day; a person can follow them by hand too.

The dashboard is a Claude Data artifact (slug in `site.json` → `dashboard_slug`).
It reads five datasets, each an uploaded JSON file:

| dataset id | file | contents |
|---|---|---|
| `scenes` | `data/<slug>/publish/scenes.json` | every acquisition: usable flag, bloom km² and %, NDCI, haze checks |
| `maps` | `data/<slug>/publish/maps.json` | one row per usable date with its map image URL |
| `freq` | `data/<slug>/publish/freq.json` | bloom-frequency maps (per year and all years) |
| `wqp` | `data/<slug>/publish/wqp.json` | Water Quality Portal results (chlorophyll, toxins, phycocyanin, Secchi, turbidity) |
| `wqp_sites` | `data/<slug>/publish/wqp_sites.json` | WQP monitoring locations in the reservoir |

Map images are uploaded to the artifact as assets; `data/<slug>/publish/assets.json`
records each uploaded file's URL and hash so nothing is uploaded twice.

## Steps

1. `pip install -e .` (first time in a fresh environment).
2. `python monitor.py update`
   * processes only acquisitions not yet in `results/timeseries.csv`;
   * refreshes Water Quality Portal data if the last pull is 7+ days old (`--wqp` forces it);
   * renders PNGs for new maps and rebuilds the bloom-frequency maps;
   * prints `images_to_upload`.
3. If `images_to_upload` is not empty: upload them to the dashboard artifact
   (up to 25 per call), write `{"<repo path>": "<returned /_blob/ url>", ...}`
   to `urls.json`, and run `python monitor.py record urls.json`.
4. `python monitor.py build` — prints `data_files_to_upload`.
5. For each file listed: upload it, then update the matching dataset document
   `datasets/<id>`: set `source.url` to the new `/_blob/` URL and `updated.at`
   to the current UTC time (read the document first for its version). Record
   the URLs with `python monitor.py record urls.json`.
6. Commit everything except `data/*/scenes/` (already in `.gitignore`) and push
   to `main` with a message like `update 2026-12-12: 2 new acquisitions`.

If there are no new acquisitions and no WQP refresh, steps 3–5 find nothing to do;
still commit `publish/last_update.json` so the repo shows the last check.

## Notes

* The USGS archive lags acquisition by days to weeks; a daily check picks scenes up
  as soon as they are processed.
* If the archive reprocesses a scene, the newer version is not re-analyzed unless its
  row is removed from `timeseries.csv`.
* Thresholds live in `site.json` → `settings` (see `BLOOMWATCH.md`). Changing them
  only affects new acquisitions unless `timeseries.csv` is deleted and rebuilt.


## Chlorophyll model (since December 2026)

Bloom detection uses a random forest chlorophyll-a model after King et al. (2025, JAWRA),
saved in `data/blue-mesa-reservoir-co/model/chl_rf.joblib` (scikit-learn version pinned in
pyproject.toml). Rebuild it with `python train_chl.py` (add `--extract` to re-read the archive
at the sample points in `reference/chl_model_training.csv`, USGS data release 10.5066/P9XULQAS).

Map classes (results/maps/*_bloom.tif): 0 chl < 10 µg/L, 1 10–25 µg/L, 3 ≥ 25 µg/L,
4 surface scum (FAI > 0.01, B11 < 0.25·B08, ≥ 40 m from shore), 2 outside water, 255 cloud
(plus a 40 m ring). Series columns: elevated_pct/km2 (≥ 10 or scum), bloom25_pct/km2
(≥ 25 or scum), scum_pct/km2, chl_median, chl_p90, method.

Images: results/png/<key>_bloom.png (map), results/truecolor/<key>_truecolor.jpg, and
results/pair/<key>_pair.jpg (both side by side; git-ignored, rebuilt by `update`). Only the
pairs and frequency maps are uploaded to the dashboard; the email attaches the two singles.
