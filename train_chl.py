"""Train the Blue Mesa chlorophyll-a random forest (after King et al. 2025, JAWRA).

    python train_chl.py            # CV + fit from reference/model_matchups.json
    python train_chl.py --extract  # first rebuild the matchups from the S3 archive

Samples: King, Bean & Gohring, USGS data release 10.5066/P9XULQAS
(reference/chl_model_training.csv: in-situ chl a with matched Sentinel-2 dates).
Predictors are re-extracted from the USGS ACOLITE-DSF archive (5x5 pixel median at each
sample), because the reflectance in the release table comes from a different
atmospheric correction and does not transfer to the archive.
Writes data/<slug>/model/chl_rf.joblib (+ .json) and chl_rf_cv.json.
"""

import argparse
import csv
import datetime as dt
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
SITE = json.load(open(os.path.join(ROOT, "site.json")))
WS = os.path.join(ROOT, "data", SITE["slug"])
MATCH = os.path.join(WS, "reference", "model_matchups.json")


def extract():
    import rasterio
    from rasterio.warp import transform
    from bloomwatch import archive as A
    from bloomwatch.chl import BANDS
    grid = A.Grid.from_json(json.load(open(os.path.join(WS, "grid.json"))))
    with rasterio.open(os.path.join(WS, "lake_mask.tif")) as src:
        lake = src.read(1).astype(bool)
    obs = list(csv.DictReader(open(os.path.join(WS, "reference", "chl_model_training.csv"))))
    acqs = {}
    tiles = A.tiles_for(json.load(open(os.path.join(WS, "lake.geojson")))["geometry"])
    for a in A.list_acquisitions(tiles):
        acqs[a.key] = a
    cache, rows = {}, []
    for o in obs:
        d = dt.datetime.strptime(o["sat_date"], "%m/%d/%Y").date()
        key = f"{d.isoformat()}_S2{o['sat_scene_name'][2]}"
        folder = os.path.join(WS, "scenes", key)
        if key not in cache:
            with A.gdal_env():
                A.fetch_acquisition(acqs[key], grid, lake, folder, 0.0, force=True, extra_bands=A.MODEL_BANDS)
            b = {}
            for band in BANDS:
                with rasterio.open(os.path.join(folder, f"{key}_{band}.tif")) as src:
                    arr = src.read(1).astype("float32")
                arr[arr == -32768] = np.nan
                b[band] = arr / 10000
            with rasterio.open(os.path.join(folder, f"{key}_SCL.tif")) as src:
                cache[key] = (b, src.read(1))
        b, scl = cache[key]
        xs, ys = transform("EPSG:4326", grid.crs, [float(o["obs_lon"])], [float(o["obs_lat"])])
        c, r = ~grid.transform * (xs[0], ys[0])
        sl = (slice(int(r) - 2, int(r) + 3), slice(int(c) - 2, int(c) + 3))
        rows.append({"obs_date": o["obs_date"], "sat_date": d.isoformat(), "key": key,
                     "chl": float(o["obs_chl_conc_ug_per_liter"]), "lat": float(o["obs_lat"]),
                     "lon": float(o["obs_lon"]), "cloud": bool((scl[sl] == 9).any()),
                     **{f"arc_{k}": float(np.nanmedian(v[sl])) for k, v in b.items()},
                     **{f"pub_{k}": float(o[k.lower() + "_median"]) for k in BANDS}})
    json.dump(rows, open(MATCH, "w"), indent=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--trees", type=int, default=300)
    args = ap.parse_args()
    if args.extract:
        extract()
    from sklearn.ensemble import RandomForestRegressor
    from scipy.stats import spearmanr
    from bloomwatch.chl import BANDS, ChlModel, features
    R = [r for r in json.load(open(MATCH)) if not r["cloud"]]
    X = features({b: np.array([r["arc_" + b] for r in R]) for b in BANDS})
    y = np.array([r["chl"] for r in R])
    g = np.array([r["sat_date"] for r in R])
    pred = np.full(len(y), np.nan)
    for d in np.unique(g):     # leave one image date out
        te, tr = g == d, g != d
        m = RandomForestRegressor(args.trees, max_features=1 / 3, random_state=0, n_jobs=-1)
        pred[te] = np.exp(m.fit(X[tr], np.log(y[tr])).predict(X[te]))
    rho = spearmanr(pred, y)[0]
    r2 = 1 - np.sum((np.log(pred) - np.log(y)) ** 2) / np.sum((np.log(y) - np.log(y).mean()) ** 2)
    mae = float(np.median(np.abs(pred - y)))
    hit = lambda t: f"{int(((pred >= t) & (y >= t)).sum())} of {int((y >= t).sum())} caught, {int(((pred >= t) & (y < t)).sum())} false"
    cv = (f"Leave-one-date-out ({len(np.unique(g))} dates, {len(y)} samples): Spearman {rho:.2f}, R² (ln) {r2:.2f}, "
          f"median absolute error {mae:.1f} µg/L. ≥10 µg/L: {hit(10)}. ≥25 µg/L: {hit(25)}.")
    method = ("Random forest on ln(chl a); predictors: 9 Sentinel-2 bands (B01–B8A) and 16 published indices "
              "(King et al. 2025, JAWRA), from USGS ACOLITE-DSF reflectance")
    print(cv)
    model = ChlModel.train(X, y, n_estimators=args.trees, method=method, cv=cv,
                           source="Samples: USGS data release 10.5066/P9XULQAS",
                           training_dates=sorted(set(g.tolist())))
    os.makedirs(os.path.join(WS, "model"), exist_ok=True)
    model.save(os.path.join(WS, "model", "chl_rf.joblib"))
    json.dump({"method": method, "cv": cv, "rows": [
        {"obs_date": r["obs_date"], "sat_date": r["sat_date"], "chl": r["chl"], "pred_cv": round(float(p), 2),
         "lat": r["lat"], "lon": r["lon"]} for r, p in zip(R, pred)]},
        open(os.path.join(WS, "model", "chl_rf_cv.json"), "w"), indent=0)


if __name__ == "__main__":
    main()
