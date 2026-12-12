"""Per-zone (e.g. reservoir basin) bloom statistics from the per-date bloom maps."""

from __future__ import annotations

import glob
import os
import re

import numpy as np
import rasterio
from rasterio.warp import transform


def zone_masks(zones, lake, profile):
    """zones: [{"name", "min_lon"?, "max_lon"?, "min_lat"?, "max_lat"?}] -> {name: mask}."""
    h, w = lake.shape
    t = profile["transform"]
    cols, rows = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    xs, ys = t * (cols.ravel(), rows.ravel())
    lon, lat = transform(profile["crs"], "EPSG:4326", list(xs), list(ys))
    lon, lat = np.array(lon).reshape(h, w), np.array(lat).reshape(h, w)
    out = {}
    for z in zones:
        m = lake.copy()
        if "min_lon" in z: m &= lon >= z["min_lon"]
        if "max_lon" in z: m &= lon < z["max_lon"]
        if "min_lat" in z: m &= lat >= z["min_lat"]
        if "max_lat" in z: m &= lat < z["max_lat"]
        out[z["name"]] = m
    return out


def zone_stats(map_dir, masks, pixel_km2):
    """One row per (date, zone): open water, bloom area and share, cloud share."""
    rows = []
    for tif in sorted(glob.glob(os.path.join(map_dir, "*_bloom.tif"))):
        m = re.match(r"(\d{4}-\d{2}-\d{2})_(S2\w)_bloom\.tif", os.path.basename(tif))
        if not m:
            continue
        with rasterio.open(tif) as src:
            c = src.read(1)
        for name, zm in masks.items():
            water = zm & np.isin(c, (0, 1, 3, 4))
            bloom = zm & np.isin(c, (1, 3, 4))
            b25 = zm & np.isin(c, (3, 4))
            cloud = zm & (c == 255)
            nw = int(water.sum())
            rows.append({"date": m.group(1), "satellite": m.group(2), "zone": name,
                         "visible_water_km2": round(nw * pixel_km2, 3),
                         "bloom_km2": round(float(bloom.sum()) * pixel_km2, 3),
                         "bloom_pct": round(100 * float(bloom.sum()) / nw, 2) if nw else None,
                         "bloom25_km2": round(float(b25.sum()) * pixel_km2, 3),
                         "bloom25_pct": round(100 * float(b25.sum()) / nw, 2) if nw else None,
                         "cloud_pct": round(100 * float(cloud.sum()) / max(int(zm.sum()), 1), 1)})
    return rows
