"""Reading Sentinel-2 L2A scenes and writing georeferenced outputs."""

from __future__ import annotations

import glob
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds

# Bands used by the pipeline. B05 (705 nm red edge) and B11 (1610 nm SWIR)
# are 20 m bands and get resampled onto the 10 m grid of B04.
BANDS = ["B02", "B03", "B04", "B05", "B08", "B11"]
OPTIONAL = ["SCL"]


@dataclass
class Scene:
    bands: dict[str, np.ndarray]          # surface reflectance, float32, 0..~1
    scl: np.ndarray | None                # Sen2Cor scene classification (uint8)
    profile: dict                         # rasterio profile of the output grid
    name: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.bands["B04"].shape


def _find_band_file(folder: str, band: str) -> str | None:
    """Find the file for a band, preferring the finest resolution."""
    pat = re.compile(rf"(?<![A-Za-z0-9]){band}(?![0-9])", re.IGNORECASE)
    cands = [
        p for p in glob.glob(os.path.join(folder, "**", "*"), recursive=True)
        if p.lower().endswith((".jp2", ".tif", ".tiff")) and pat.search(os.path.basename(p))
    ]
    if not cands:
        return None

    def res_key(p):
        m = re.search(r"_(10|20|60)m", os.path.basename(p))
        return int(m.group(1)) if m else 0

    return sorted(cands, key=res_key)[0]


def _boa_offset_from_safe(folder: str) -> float | None:
    """Read BOA_ADD_OFFSET from a .SAFE product (processing baseline >= 04.00)."""
    for mtd in glob.glob(os.path.join(folder, "**", "MTD_MSIL2A.xml"), recursive=True):
        try:
            root = ET.parse(mtd).getroot()
        except ET.ParseError:
            continue
        offs = [float(e.text) for e in root.iter() if e.tag.endswith("BOA_ADD_OFFSET")]
        return offs[0] if offs else 0.0
    return None


def load_scene(
    path: str,
    bbox_lonlat: tuple[float, float, float, float] | None = None,
    scale: float = 10000.0,
    offset: float | None = None,
    band_order: list[str] | None = None,
) -> Scene:
    """Load a Sentinel-2 L2A scene onto a common 10 m grid.

    path         A .SAFE folder, a folder of per-band GeoTIFF/JP2 files whose
                 names contain the band ids (B02, B03, ...), or a single
                 multi-band GeoTIFF together with ``band_order``.
    bbox_lonlat  Optional (min_lon, min_lat, max_lon, max_lat) crop. Strongly
                 recommended: a full tile is 10980 x 10980 pixels.
    scale/offset Reflectance = (DN + offset) / scale. For L2A products from
                 processing baseline 04.00 (Jan 2022) onward the offset is
                 -1000; it is read automatically from a .SAFE folder.
    """
    if os.path.isfile(path):
        if not band_order:
            raise ValueError("A single multi-band file needs --band-order, e.g. B02,B03,B04,B05,B08,B11")
        files = {b: (path, i + 1) for i, b in enumerate(band_order)}
    else:
        files = {}
        for b in BANDS + OPTIONAL:
            f = _find_band_file(path, b)
            if f:
                files[b] = (f, 1)
        missing = [b for b in BANDS if b not in files]
        if missing:
            raise FileNotFoundError(f"Missing bands {missing} in {path}")
        if offset is None:
            offset = _boa_offset_from_safe(path)
    if offset is None:
        offset = 0.0

    # The reference grid is B04 (10 m), optionally cropped to the bbox.
    ref_path, ref_idx = files["B04"]
    with rasterio.open(ref_path) as ref:
        if bbox_lonlat:
            b = transform_bounds("EPSG:4326", ref.crs, *bbox_lonlat)
            win = from_bounds(*b, transform=ref.transform).round_offsets().round_lengths()
            win = win.intersection(Window(0, 0, ref.width, ref.height))
        else:
            win = Window(0, 0, ref.width, ref.height)
        transform = ref.window_transform(win)
        bounds = rasterio.windows.bounds(win, ref.transform)
        profile = ref.profile.copy()
        profile.update(
            driver="GTiff", width=int(win.width), height=int(win.height),
            transform=transform, count=1, compress="deflate",
        )
        out_shape = (int(win.height), int(win.width))

    def read(b, resampling):
        f, idx = files[b]
        with rasterio.open(f) as src:
            w = from_bounds(*bounds, transform=src.transform)
            return src.read(idx, window=w, out_shape=out_shape, resampling=resampling,
                            boundless=True, fill_value=0)

    nodata_vals = {}
    for b in BANDS:
        with rasterio.open(files[b][0]) as src:
            nodata_vals[b] = src.nodata

    bands, nodata = {}, None
    for b in BANDS:
        dn = read(b, Resampling.bilinear).astype(np.float32)
        # Integer L2A uses 0 as no-data; float products (e.g. USGS ACOLITE-DSF
        # aquatic reflectance) use NaN or a declared nodata value.
        nd = ~np.isfinite(dn) | (dn == 0)
        if nodata_vals.get(b) is not None:
            nd |= dn == nodata_vals[b]
        nodata = nd if nodata is None else (nodata | nd)
        bands[b] = (dn + offset) / scale
    for b in bands:
        bands[b][nodata] = np.nan

    scl = read("SCL", Resampling.nearest).astype(np.uint8) if "SCL" in files else None
    return Scene(bands=bands, scl=scl, profile=profile,
                 name=os.path.basename(os.path.normpath(path)),
                 meta={"offset": offset, "scale": scale})


def write_raster(path: str, arr: np.ndarray, profile: dict, nodata=None, colormap=None):
    p = profile.copy()
    p.update(dtype=arr.dtype.name, count=1, nodata=nodata, driver="GTiff", compress="deflate")
    p.pop("blockxsize", None); p.pop("blockysize", None); p.pop("tiled", None)
    with rasterio.open(path, "w", **p) as dst:
        dst.write(arr, 1)
        if colormap:
            dst.write_colormap(1, colormap)
