"""Run the bloom time series for one waterbody."""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import rasterio

from . import archive as A
from .analyze import FIELDS, Settings, analysis_mask, load_acquisition, metrics
from .lakes import Waterbody


def log(*a):
    print(*a, file=sys.stderr, flush=True)


class LakeWorkspace:
    """<workdir>/<lake slug>/ holding the outline, grid, cached scenes and results."""

    def __init__(self, root: str, wb: Waterbody, res: float = 20.0):
        self.wb = wb
        self.dir = os.path.join(root, wb.slug)
        self.scenes = os.path.join(self.dir, "scenes")
        self.results = os.path.join(self.dir, "results")
        os.makedirs(self.scenes, exist_ok=True)
        os.makedirs(self.results, exist_ok=True)
        gpath = os.path.join(self.dir, "grid.json")
        if os.path.exists(gpath):
            with open(gpath) as f:
                saved = json.load(f)
            self.grid = A.Grid.from_json(saved)
            if abs(self.grid.transform.a - res) > 1e-6:
                raise SystemExit(f"{self.dir} was made at {self.grid.transform.a} m; use another --workdir for {res} m")
        else:
            self.grid = A.make_grid(wb.geometry, res=res)
            with open(gpath, "w") as f:
                json.dump(self.grid.to_json(), f)
        with open(os.path.join(self.dir, "lake.geojson"), "w") as f:
            json.dump(wb.to_geojson(), f)
        self.lake = A.lake_mask(wb.geometry, self.grid)
        if not self.lake.any():
            self.lake = A.lake_mask(wb.geometry, self.grid, all_touched=True)
        with rasterio.open(os.path.join(self.dir, "lake_mask.tif"), "w",
                           **self.grid.profile("uint8", 0)) as dst:
            dst.write(self.lake.astype("uint8"), 1)
        self.amask = analysis_mask(self.lake)
        self.csv = os.path.join(self.results, "timeseries.csv")


def run(wb: Waterbody, workdir: str, start=None, end=None, threads: int = 8, st: Settings = Settings(),
        res: float = 20.0, model=None, maps: bool = False, keep_scenes: bool = False,
        max_area_km2: float = 3000.0, chl_model=None, truecolor: bool = False):
    if wb.area_km2 > max_area_km2:
        raise SystemExit(f"{wb.name} is {wb.area_km2:,.0f} km2. Use --res 60 (or raise --max-area) "
                         "for very large lakes; at 20 m it needs a lot of memory and download.")
    if wb.source == "bbox":
        from dataclasses import replace
        st = replace(st, min_water_frac=0.0)
    ws = LakeWorkspace(workdir, wb, res)
    px = ws.grid.pixel_km2
    if ws.amask.sum() < 25:
        log(f"Warning: {wb.name} covers only {int(ws.amask.sum())} pixels at {res:g} m; "
            "results will be noisy. Sentinel-2 suits lakes larger than about 0.1 km2.")
    tiles = A.tiles_for(wb.geometry)
    log(f"{wb.name}: {wb.area_km2:,.2f} km2, tiles {', '.join(tiles)}, grid {ws.grid.width}x{ws.grid.height} @ {res:g} m")
    acqs = A.list_acquisitions(tiles, start, end)
    done = set()
    if os.path.exists(ws.csv):
        with open(ws.csv) as f:
            done = {(r["date"], r["satellite"]) for r in csv.DictReader(f)}
    todo = [a for a in acqs if (a.date.isoformat(), a.satellite) not in done]
    log(f"{len(acqs)} acquisitions, {len(todo)} to process")

    new = not os.path.exists(ws.csv)
    out = open(ws.csv, "a", newline="")
    wr = csv.DictWriter(out, FIELDS)
    if new:
        wr.writeheader()
    maps_dir = os.path.join(ws.results, "maps")
    if maps:
        os.makedirs(maps_dir, exist_ok=True)

    def fetch(acq):
        with A.gdal_env():
            folder = os.path.join(ws.scenes, acq.key)
            need = st.min_visible if acq.date.month in st.months else 1.01   # flags only out of season
            vis, complete = A.fetch_acquisition(acq, ws.grid, ws.amask, folder, need,
                                                extra_bands=A.MODEL_BANDS if chl_model is not None else ())
            return acq, folder, vis, complete

    t0, n = time.time(), 0
    with ThreadPoolExecutor(threads) as ex:
        futs = [ex.submit(fetch, a) for a in todo]
        for fut in as_completed(futs):
            n += 1
            try:
                acq, folder, vis, complete = fut.result()
            except Exception as e:   # network trouble: leave it for the next run
                log(f"[{n}/{len(todo)}] fetch failed: {e}")
                continue
            row = {"date": acq.date.isoformat(), "satellite": acq.satellite,
                   "tiles": " ".join(t for t, _ in acq.parts), "lake_km2": round(float(ws.amask.sum() * px), 3)}
            if acq.date.month not in st.months:
                row.update({k: None for k in FIELDS if k not in row})
                row.update(visible_pct=round(100 * vis, 1), usable=0, reason="outside season")
            elif not complete:
                row.update({k: None for k in FIELDS if k not in row})
                row.update(visible_pct=round(100 * vis, 1), usable=0, reason="cloud/ice")
            else:
                s = load_acquisition(folder, acq.key)
                m, cls, _ = metrics(s, ws.amask, px, st, model=model, chl_model=chl_model)
                row.update(m)
                if maps and row["usable"]:
                    from .maps import CLASS_COLORS, truecolor_png
                    with rasterio.open(os.path.join(maps_dir, f"{acq.key}_bloom.tif"), "w",
                                       **ws.grid.profile("uint8", 255)) as dst:
                        dst.write(cls, 1)
                        dst.write_colormap(1, {k: v for k, v in CLASS_COLORS.items()})
                    if truecolor:
                        tc_dir = os.path.join(ws.results, "truecolor")
                        os.makedirs(tc_dir, exist_ok=True)
                        truecolor_png(s, ws.amask, os.path.join(tc_dir, f"{acq.key}_truecolor.jpg"))
            if not keep_scenes:
                # Band files are only needed again for SAM2 training, which re-fetches them.
                for fn in os.listdir(folder):
                    if fn.endswith(".tif"):
                        os.remove(os.path.join(folder, fn))
            wr.writerow(row)
            out.flush()
            el = time.time() - t0
            log(f"[{n}/{len(todo)}] {row['date']} {row['satellite']} visible {row['visible_pct']}% "
                f"{"bloom " + str(row.get("elevated_pct", row["index_bloom_pct"])) + "%" if row["usable"] else row["reason"]}"
                f"  eta {el / n * (len(todo) - n) / 60:.0f} min")
    out.close()
    _sort_csv(ws.csv)
    return ws


def _sort_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: (r["date"], r["satellite"]))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
