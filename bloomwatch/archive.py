"""USGS Sentinel-2 ACOLITE-DSF aquatic reflectance on AWS, read for one lake.

Bucket: s3://usgs-wma-sentinel-2-aqr-acolite-dsf/version_01/<MGRS tile>/ (public,
us-west-2, conterminous US only). Files are int16 cloud-optimized GeoTIFFs,
reflectance x 10000; the l2_flags band is stored x 10000 as well.

For a lake this module
  * finds the MGRS tiles that cover it,
  * lists every acquisition on those tiles and groups them by date and satellite,
  * warps each tile onto one 20 m grid in the lake's UTM zone and merges them,
  * reads the quality flags first and skips the other bands when clouds, ice or
    the swath edge hide most of the lake.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_geom

BUCKET = "usgs-wma-sentinel-2-aqr-acolite-dsf"
PREFIX = "version_01"
BASE = f"https://{BUCKET}.s3.us-west-2.amazonaws.com"
BANDS = ["B02", "B03", "B04", "B05", "B08", "B11"]
# Extra bands used by the chlorophyll model (King et al. 2025 predictors).
MODEL_BANDS = ["B01", "B06", "B07", "B8A"]
SCENE_RE = re.compile(r"(S2[ABC]_MSIAQR_(\d{8})T(\d{6})_N\d{4}_R(\d{3})_T(\w{5})_(\d{8}T\d{6}))_B04\.tif$")


def gdal_env():
    ca = os.environ.get("CURL_CA_BUNDLE") or os.environ.get("REQUESTS_CA_BUNDLE")
    opts = dict(AWS_NO_SIGN_REQUEST="YES", AWS_REGION="us-west-2",
                GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MULTIRANGE="YES",
                GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2", VSI_CACHE="TRUE")
    if ca:
        opts["GDAL_CURL_CA_BUNDLE"] = ca
    return rasterio.Env(**opts)


# ----------------------------------------------------------------------------- grid
@dataclass
class Grid:
    crs: str
    transform: object
    width: int
    height: int

    @property
    def shape(self):
        return (self.height, self.width)

    @property
    def pixel_km2(self):
        return abs(self.transform.a * self.transform.e) / 1e6

    def profile(self, dtype="int16", nodata=None):
        return dict(driver="GTiff", crs=self.crs, transform=self.transform, width=self.width,
                    height=self.height, count=1, dtype=dtype, nodata=nodata, compress="deflate",
                    tiled=True, blockxsize=256, blockysize=256) if min(self.width, self.height) >= 256 else \
            dict(driver="GTiff", crs=self.crs, transform=self.transform, width=self.width,
                 height=self.height, count=1, dtype=dtype, nodata=nodata, compress="deflate")

    def to_json(self):
        t = self.transform
        return {"crs": self.crs, "transform": [t.a, t.b, t.c, t.d, t.e, t.f],
                "width": self.width, "height": self.height}

    @classmethod
    def from_json(cls, d):
        from affine import Affine
        return cls(d["crs"], Affine(*d["transform"]), d["width"], d["height"])


def utm_crs(lon, lat):
    zone = int((lon + 180) // 6) + 1
    return f"EPSG:{32600 + zone if lat >= 0 else 32700 + zone}"


def make_grid(geom_lonlat, res=20.0, buffer_m=300.0) -> Grid:
    c = geom_lonlat.representative_point()
    crs = utm_crs(c.x, c.y)
    g = transform_geom("EPSG:4326", crs, geom_lonlat.__geo_interface__)
    from shapely.geometry import shape
    minx, miny, maxx, maxy = shape(g).buffer(buffer_m).bounds
    minx, miny = math.floor(minx / res) * res, math.floor(miny / res) * res
    maxx, maxy = math.ceil(maxx / res) * res, math.ceil(maxy / res) * res
    return Grid(crs, from_origin(minx, maxy, res, res), int((maxx - minx) / res), int((maxy - miny) / res))


def lake_mask(geom_lonlat, grid: Grid, all_touched=False):
    g = transform_geom("EPSG:4326", grid.crs, geom_lonlat.__geo_interface__)
    return rasterize([(g, 1)], out_shape=grid.shape, transform=grid.transform,
                     fill=0, all_touched=all_touched, dtype="uint8").astype(bool)


# ----------------------------------------------------------------------------- tiles & listing
def tiles_for(geom_lonlat, step_deg=0.02):
    """MGRS tile ids (e.g. 'T11TNK') covering a lon/lat geometry."""
    import mgrs
    m = mgrs.MGRS()
    minx, miny, maxx, maxy = geom_lonlat.bounds
    nx = max(2, int((maxx - minx) / step_deg) + 2)
    ny = max(2, int((maxy - miny) / step_deg) + 2)
    from shapely.geometry import Point
    from shapely.prepared import prep
    pg = prep(geom_lonlat.buffer(0.005))
    tiles = set()
    for x in np.linspace(minx, maxx, nx):
        for y in np.linspace(miny, maxy, ny):
            if pg.contains(Point(x, y)):
                tiles.add("T" + m.toMGRS(float(y), float(x), MGRSPrecision=0))
    if not tiles:
        c = geom_lonlat.representative_point()
        tiles.add("T" + m.toMGRS(c.y, c.x, MGRSPrecision=0))
    return sorted(tiles)


def list_tile(tile, session=None):
    """All B04 keys in a tile folder (one per acquisition), via S3 ListObjectsV2."""
    sess = session or requests.Session()
    keys, token = [], None
    while True:
        params = {"list-type": "2", "prefix": f"{PREFIX}/{tile}/S2"}
        if token:
            params["continuation-token"] = token
        r = sess.get(BASE + "/", params=params, timeout=120)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        ns = {"s": root.tag.split("}")[0].strip("{")}
        keys += [k.text for k in root.findall("s:Contents/s:Key", ns) if k.text.endswith("_B04.tif")]
        if root.findtext("s:IsTruncated", namespaces=ns) != "true":
            break
        token = root.findtext("s:NextContinuationToken", namespaces=ns)
    return keys


@dataclass
class Acquisition:
    date: dt.date
    satellite: str
    parts: list            # [(tile, scene_id)] newest processing per tile

    @property
    def key(self):
        return f"{self.date.isoformat()}_{self.satellite}"


def list_acquisitions(tiles, start=None, end=None):
    """Group scenes on the lake's tiles into one acquisition per date and satellite."""
    sess = requests.Session()
    found = defaultdict(dict)  # (date, sat) -> tile -> scene_id (newest processing)
    for tile in tiles:
        keys = list_tile(tile, sess)
        if not keys:
            raise LookupError(f"No ACOLITE-DSF scenes for tile {tile}. The archive covers the "
                              "conterminous US only.")
        for k in keys:
            m = SCENE_RE.search(k)
            if not m:
                continue
            d = dt.datetime.strptime(m.group(2), "%Y%m%d").date()
            if (start and d < start) or (end and d > end):
                continue
            sid, sat = m.group(1), m.group(1)[:3]
            prev = found[(d, sat)].get(tile)
            if prev is None or sid.split("_")[-1] > prev.split("_")[-1]:
                found[(d, sat)][tile] = sid
    return [Acquisition(d, sat, sorted(parts.items())) for (d, sat), parts in sorted(found.items())]


# ----------------------------------------------------------------------------- reading
def _url(tile, sid, band):
    return f"/vsis3/{BUCKET}/{PREFIX}/{tile}/{sid}_{band}.tif"


def read_band(acq: Acquisition, band: str, grid: Grid, resampling=Resampling.bilinear):
    """Warp every tile of an acquisition onto the grid and merge. Missing = -32768."""
    out = np.full(grid.shape, -32768, np.int32)
    for tile, sid in acq.parts:
        with rasterio.open(_url(tile, sid, band)) as src:
            nodata = src.nodata if src.nodata is not None else -32768
            with WarpedVRT(src, crs=grid.crs, transform=grid.transform, width=grid.width,
                           height=grid.height, resampling=resampling, src_nodata=nodata,
                           nodata=-32768, dtype="int32") as vrt:
                a = vrt.read(1)
        fill = (out == -32768) & (a != -32768)
        out[fill] = a[fill]
    return out


def decode_flags(raw: np.ndarray, blue: np.ndarray | None = None):
    """ACOLITE l2_flags (x 10000 in this archive) -> Sen2Cor-like classes.

    bits: 0 non-water, 1 cirrus, 2 high TOA, 3 negative rhow, 4 out of scene.
    Returns 0 no data, 9 cloud, 6 water, 4 other. High TOA also fires over
    ordinary land, so it counts as cloud only where blue is bright too.
    """
    f = raw.astype(np.int64)
    nod = f == -32768
    f[nod | (f < 0)] = 1 << 4
    nz = f[(f > 0) & (f != 1 << 4)]
    if nz.size and np.all(nz % 10000 == 0):
        f = np.where(f == 1 << 4, f, f // 10000)
    scl = np.full(raw.shape, 4, np.uint8)
    scl[(f & 1) == 0] = 6
    cloud = (f & (1 << 1)) != 0
    high = (f & (1 << 2)) != 0
    if blue is not None:
        high &= blue > 1200
    scl[cloud | high] = 9
    scl[(f & (1 << 4)) != 0] = 0
    return scl


def acquisition_from_folder(folder: str) -> "Acquisition":
    """Rebuild an Acquisition from a cached folder's done.json (to fetch it again)."""
    with open(os.path.join(folder, "done.json")) as f:
        d = json.load(f)
    date, sat = os.path.basename(folder.rstrip("/")).split("_")
    return Acquisition(dt.date.fromisoformat(date), sat, [tuple(p) for p in d["parts"]])


def fetch_acquisition(acq: Acquisition, grid: Grid, lake: np.ndarray, out_dir: str,
                      min_visible: float = 0.5, force: bool = False, extra_bands=()):
    """Write the acquisition's bands for the lake grid to out_dir.

    Returns (visible_fraction, wrote_all_bands). The flags and blue band are
    read first; the other bands are read only if enough of the lake is visible.
    """
    os.makedirs(out_dir, exist_ok=True)
    done = os.path.join(out_dir, "done.json")
    if os.path.exists(done) and not force:
        with open(done) as f:
            d = json.load(f)
        have = all(os.path.exists(os.path.join(out_dir, f"{acq.key}_{b}.tif")) for b in list(BANDS) + list(extra_bands))
        if not d["complete"] or have:
            return d["visible"], d["complete"]

    blue = read_band(acq, "B02", grid)
    scl = decode_flags(read_band(acq, "l2_flags", grid, Resampling.nearest), blue)
    bad = (scl == 0) | (scl == 9) | (blue == -32768)
    visible = float((lake & ~bad).sum() / max(int(lake.sum()), 1))

    def write(name, a, dtype="int16", nodata=-32768):
        with rasterio.open(os.path.join(out_dir, f"{acq.key}_{name}.tif"), "w",
                           **grid.profile(dtype, nodata)) as dst:
            dst.write(a.astype(dtype), 1)

    write("SCL", scl, "uint8", None)
    write("B02", blue)
    complete = visible >= min_visible
    if complete:
        for b in list(BANDS[1:]) + list(extra_bands):
            if not os.path.exists(os.path.join(out_dir, f"{acq.key}_{b}.tif")) or force:
                write(b, read_band(acq, b, grid))
    with open(done, "w") as f:
        json.dump({"visible": visible, "complete": complete,
                   "parts": acq.parts}, f)
    return visible, complete
