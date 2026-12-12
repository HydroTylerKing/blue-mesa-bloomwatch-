"""Spectral indices, water/cloud masks, pseudo-labels and SAM2 input composites."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .s2io import Scene

IGNORE = 255

# Sen2Cor SCL classes
SCL_NODATA, SCL_SATURATED, SCL_SHADOW, SCL_CLOUD_SHADOW = 0, 1, 2, 3
SCL_WATER = 6
SCL_CLOUD_MED, SCL_CLOUD_HIGH, SCL_CIRRUS, SCL_SNOW = 8, 9, 10, 11


def _nd(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a - b) / (a + b)


def ndci(s: Scene):
    """Normalized Difference Chlorophyll Index (Mishra & Mishra 2012): (B05-B04)/(B05+B04)."""
    return _nd(s.bands["B05"], s.bands["B04"])


def mndwi(s: Scene):
    """Modified NDWI (Xu 2006): (B03-B11)/(B03+B11). Water > 0."""
    return _nd(s.bands["B03"], s.bands["B11"])


def fai(s: Scene):
    """Floating Algae Index (Hu 2009) with Sentinel-2 wavelengths.

    FAI = NIR - [Red + (SWIR - Red) * (842 - 665) / (1610 - 665)]
    Positive values indicate floating material such as surface scum.
    """
    r, n, sw = s.bands["B04"], s.bands["B08"], s.bands["B11"]
    return n - (r + (sw - r) * (842 - 665) / (1610 - 665))


def chla_from_ndci(x):
    """Rough chlorophyll-a (mg/m3) from NDCI using Mishra & Mishra (2012).

    The calibration comes from specific lakes; treat the number as an
    order-of-magnitude indicator unless you recalibrate with in-situ samples.
    """
    return 14.039 + 86.115 * x + 194.325 * x ** 2


def invalid_mask(s: Scene):
    """Clouds, cloud shadow, snow, saturated pixels and no-data."""
    bad = np.isnan(s.bands["B04"])
    if s.scl is not None:
        bad |= np.isin(s.scl, [SCL_NODATA, SCL_SATURATED, SCL_CLOUD_SHADOW,
                               SCL_CLOUD_MED, SCL_CLOUD_HIGH, SCL_CIRRUS, SCL_SNOW])
    else:
        # Fallback brightness test when no SCL is available: clouds are bright in blue.
        bad |= s.bands["B02"] > 0.2
    return bad


def water_mask(s: Scene, external: np.ndarray | None = None, min_pixels: int = 50):
    """Open-water mask, including dense scum that does not look like water.

    Thick surface blooms reflect strongly in the NIR and can fail water
    tests, so holes inside water bodies are filled.
    """
    if external is not None:
        return external.astype(bool)
    with np.errstate(invalid="ignore"):
        w = mndwi(s) > 0.0
    if s.scl is not None:
        w |= s.scl == SCL_WATER
    w = ndimage.binary_opening(w, iterations=1)
    w = ndimage.binary_fill_holes(w)
    lab, n = ndimage.label(w)
    if n:
        sizes = ndimage.sum(w, lab, range(1, n + 1))
        w = np.isin(lab, 1 + np.flatnonzero(sizes >= min_pixels))
    return w


@dataclass
class Thresholds:
    ndci_bloom: float = 0.10   # ~25 mg/m3 chl-a by Mishra & Mishra 2012
    ndci_clear: float = 0.00   # ~14 mg/m3; below this water is labeled clear
    fai_scum: float = 0.0      # floating scum
    # NDCI is a ratio of two small numbers and becomes noise over very dark
    # water. Real blooms raise red-edge (B05) reflectance; require a floor.
    min_b05: float = 0.01


def bloom_by_index(s: Scene, water: np.ndarray, t: Thresholds = Thresholds()):
    """Pixels flagged as bloom by the spectral indices."""
    with np.errstate(invalid="ignore"):
        n, f = ndci(s), fai(s)
        return water & (((n >= t.ndci_bloom) & (s.bands["B05"] >= t.min_b05)) | (f > t.fai_scum))


def haze_level(s: Scene, water: np.ndarray) -> float:
    """Median blue reflectance over water. Clear inland water is ~0.005-0.025;
    smoke or thin haze left after atmospheric correction pushes it higher."""
    v = s.bands["B02"][water]
    return float(np.nanmedian(v)) if v.size else float("nan")


def pseudo_labels(s: Scene, water: np.ndarray, invalid: np.ndarray,
                  t: Thresholds = Thresholds()):
    """Bootstrap training masks: 1 = bloom, 0 = not bloom, 255 = ignore.

    Only confident pixels get a label. Water between ``ndci_clear`` and
    ``ndci_bloom`` is left unlabeled so SAM2 learns the boundary from
    spatial context instead of copying a hard threshold.
    """
    with np.errstate(invalid="ignore"):
        n, f = ndci(s), fai(s)
        bloom = bloom_by_index(s, water, t)
        clear = water & ~bloom & ((n < t.ndci_clear) | (s.bands["B05"] < t.min_b05)) & (f <= t.fai_scum)
    lab = np.full(water.shape, IGNORE, np.uint8)
    lab[~water] = 0          # land is "not bloom" so the model learns to reject vegetation
    lab[clear] = 0
    lab[bloom] = 1
    lab[invalid] = IGNORE
    # Don't train on the 1-pixel shoreline, where land and water mix.
    edge = water ^ ndimage.binary_erosion(water, iterations=1)
    lab[edge] = IGNORE
    return lab


def _stretch(x, lo, hi):
    x = np.nan_to_num((x - lo) / (hi - lo), nan=0.0)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def composite(s: Scene, kind: str = "rededge"):
    """3-channel uint8 image for SAM2 (which expects RGB-like input).

    truecolor  B04, B03, B02
    rededge    B05, B04, B03 - chlorophyll-rich water is bright in red edge,
               so blooms stand out from clear water (default)
    index      NDCI, FAI, MNDWI scaled to 0-255
    """
    b = s.bands
    if kind == "truecolor":
        return np.dstack([_stretch(b["B04"], 0, 0.15), _stretch(b["B03"], 0, 0.15),
                          _stretch(b["B02"], 0, 0.15)])
    if kind == "rededge":
        return np.dstack([_stretch(b["B05"], 0, 0.12), _stretch(b["B04"], 0, 0.12),
                          _stretch(b["B03"], 0, 0.12)])
    if kind == "index":
        return np.dstack([_stretch(ndci(s), -0.2, 0.4), _stretch(fai(s), -0.05, 0.1),
                          _stretch(mndwi(s), -0.5, 0.8)])
    raise ValueError(f"Unknown composite {kind!r}")
