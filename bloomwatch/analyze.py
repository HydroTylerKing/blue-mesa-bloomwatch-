"""Bloom metrics for one acquisition of one lake."""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from bloomseg import indices as ix
from bloomseg.s2io import Scene

FIELDS = ["date", "satellite", "tiles", "lake_km2", "visible_pct", "water_km2", "visible_water_km2",
          "index_bloom_km2", "index_bloom_pct", "ndci_median", "ndci_p90", "chla_est_median",
          "haze_blue", "scum_only_pct", "usable", "reason", "sam_bloom_km2", "sam_bloom_pct"]


@dataclass
class Settings:
    ndci_bloom: float = 0.10
    fai_scum: float = 0.01
    min_b05: float = 0.01
    min_visible: float = 0.8
    max_blue: float = 0.03
    max_scum_only: float = 10.0
    # Open water must cover this share of the outline (catches ice and extreme
    # drawdown). Set to 0 when the "outline" is only a bounding box.
    min_water_frac: float = 0.3
    # Months to analyze. Elsewhere a date is recorded but marked "outside season"
    # (ice and low winter sun give false blooms on northern and mountain lakes).
    months: tuple = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)


def load_acquisition(folder: str, key: str) -> Scene:
    bands = {}
    for b in ["B02", "B03", "B04", "B05", "B08", "B11"]:
        import rasterio
        with rasterio.open(os.path.join(folder, f"{key}_{b}.tif")) as src:
            a = src.read(1).astype(np.float32)
            profile = src.profile
        a[a == -32768] = np.nan
        bands[b] = a / 10000.0
    import rasterio
    with rasterio.open(os.path.join(folder, f"{key}_SCL.tif")) as src:
        scl = src.read(1)
    return Scene(bands=bands, scl=scl, profile=profile, name=key)


def analysis_mask(lake: np.ndarray):
    """The lake outline minus its 1-pixel shoreline, which mixes land and water."""
    if lake.sum() > 400:
        inner = ndimage.binary_erosion(lake, iterations=1)
        if inner.sum() > 0.5 * lake.sum():
            return inner
    return lake


def scene_water(s: Scene, lake: np.ndarray):
    """Open water inside the outline (shrinks with reservoir drawdown)."""
    with np.errstate(invalid="ignore"):
        w = ix.mndwi(s) > 0.0
    if s.scl is not None:
        w |= s.scl == ix.SCL_WATER
    w = ndimage.binary_fill_holes(w & lake) & lake   # keep scum patches, drop islands
    # Drop specks well apart from the main water body: cloud shadows, ponds and
    # flooded fields, which matter most when the outline is only a bounding box.
    lab, n = ndimage.label(w)
    if n > 1:
        sizes = ndimage.sum(w, lab, range(1, n + 1))
        w = np.isin(lab, 1 + np.flatnonzero(sizes >= 0.02 * sizes.max()))
    return w


def metrics(s: Scene, lake: np.ndarray, px_km2: float, st: Settings, model=None, sam_tile=512):
    inv = ix.invalid_mask(s)
    visible = float((lake & ~inv).sum() / max(int(lake.sum()), 1))
    water = scene_water(s, lake)
    vw = water & ~inv
    t = ix.Thresholds(ndci_bloom=st.ndci_bloom, fai_scum=st.fai_scum, min_b05=st.min_b05)
    with np.errstate(invalid="ignore"):
        n = ix.ndci(s)
        bloom = ix.bloom_by_index(s, vw, t)
        chl = ix.bloom_by_index(s, vw, ix.Thresholds(t.ndci_bloom, t.ndci_clear, np.inf, t.min_b05))
    nvw = max(int(vw.sum()), 1)
    scum_only = 100 * float((bloom & ~chl).sum()) / nvw
    haze = ix.haze_level(s, vw) if vw.any() else float("nan")

    reason = ""
    if visible < st.min_visible:
        reason = "cloud/ice"
    elif vw.sum() < st.min_water_frac * lake.sum() or not vw.any():
        reason = "little open water"
    elif not (haze <= st.max_blue):
        reason = "haze/smoke"
    elif scum_only > st.max_scum_only:
        reason = "haze/smoke (scum index only)"

    nv = n[vw]
    row = {
        "visible_pct": round(100 * visible, 1),
        "water_km2": round(float(water.sum() * px_km2), 4),
        "visible_water_km2": round(float(vw.sum() * px_km2), 4),
        "index_bloom_km2": round(float(bloom.sum() * px_km2), 4),
        "index_bloom_pct": round(100 * float(bloom.sum()) / nvw, 2),
        "ndci_median": round(float(np.nanmedian(nv)), 4) if nv.size else None,
        "ndci_p90": round(float(np.nanpercentile(nv, 90)), 4) if nv.size else None,
        "chla_est_median": round(float(ix.chla_from_ndci(np.nanmedian(n[bloom]))), 1) if bloom.any() else None,
        "haze_blue": round(haze, 4) if haze == haze else None,
        "scum_only_pct": round(scum_only, 2),
        "usable": int(reason == ""),
        "reason": reason,
        "sam_bloom_km2": None, "sam_bloom_pct": None,
    }
    sam = None
    if model is not None and row["usable"]:
        from bloomseg.cli import predict_probability
        prob = predict_probability(model, ix.composite(s, "rededge"), water, sam_tile, 128, 2, "cpu")
        sam = vw & (prob >= 0.5)
        row["sam_bloom_km2"] = round(float(sam.sum() * px_km2), 4)
        row["sam_bloom_pct"] = round(100 * float(sam.sum()) / nvw, 2)
    cls = np.full(lake.shape, 2, np.uint8)       # 0 water, 1 bloom, 2 outside lake, 255 cloud
    cls[water] = 0
    cls[bloom] = 1
    cls[lake & inv] = 255
    return row, cls, sam
