"""PNG quicklooks of per-date bloom maps, and bloom-frequency maps."""

from __future__ import annotations

import glob
import os
import re
from collections import defaultdict

import numpy as np
import rasterio
from PIL import Image

WATER = (59, 125, 216, 255)      # chl < 10 µg/L
ELEVATED = (98, 163, 58, 255)    # 10-25 µg/L
BLOOM = (31, 110, 53, 255)        # >= 25 µg/L
SCUM = (138, 74, 168, 255)       # surface scum (FAI)
CLOUD = (190, 190, 190, 255)
DRY = (225, 225, 225, 255)
NONE = (0, 0, 0, 0)
CLASS_COLORS = {0: WATER, 1: ELEVATED, 2: NONE, 3: BLOOM, 4: SCUM, 255: CLOUD}
BLOOM_CODES = (1, 3, 4)          # anything at or above the lower level


def truecolor_png(s, lake, png, max_width=900, pad=40):
    """Natural-color quicklook (B04/B03/B02) cropped around the lake, shoreline drawn."""
    y0, y1, x0, x1 = _crop_box(lake, pad)
    rgb = np.stack([s.bands[b][y0:y1, x0:x1] for b in ("B04", "B03", "B02")], -1)
    rgb = np.nan_to_num(rgb, nan=0.0)
    # Water-leaving reflectance is dark: a gentle gamma keeps colour differences
    # in the water visible while land stays readable.
    img = (np.clip(rgb / 0.12, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    lk = lake[y0:y1, x0:x1]
    from scipy import ndimage
    edge = lk & ~ndimage.binary_erosion(lk)
    img[ndimage.binary_dilation(edge)] = (255, 255, 255)
    im = Image.fromarray(img, "RGB")
    if im.width > max_width:
        im = im.resize((max_width, round(im.height * max_width / im.width)), Image.BILINEAR)
    im.save(png, quality=85) if png.endswith(".jpg") else im.save(png)


def _crop_box(mask, pad=4):
    ys, xs = np.nonzero(mask)
    if not ys.size:
        return 0, mask.shape[0], 0, mask.shape[1]
    return (max(0, ys.min() - pad), min(mask.shape[0], ys.max() + pad + 1),
            max(0, xs.min() - pad), min(mask.shape[1], xs.max() + pad + 1))


def class_png(tif, png, lake, max_width=900, pad=40):
    """Map classes inside the lake; everything else transparent. Same crop as truecolor_png."""
    with rasterio.open(tif) as src:
        c = src.read(1)
    y0, y1, x0, x1 = _crop_box(lake, pad)
    c, lk = c[y0:y1, x0:x1], lake[y0:y1, x0:x1]
    rgba = np.zeros(c.shape + (4,), np.uint8)
    for code, col in CLASS_COLORS.items():
        if code != 2:
            rgba[lk & (c == code)] = col
    rgba[lk & (c == 2)] = DRY     # dry bed inside the outline (drawdown)
    im = Image.fromarray(rgba, "RGBA")
    if im.width > max_width:
        im = im.resize((max_width, round(im.height * max_width / im.width)), Image.NEAREST)
    im.save(png, optimize=False)


RAMP_MAX = 0.5   # frequencies at or above this get the darkest color


def _ramp(f):
    """Sequential light-to-dark green, 0 to RAMP_MAX (50% of dates)."""
    lo, hi = np.array([233, 245, 225]), np.array([0, 90, 50])
    return (lo + (hi - lo) * np.clip(f / RAMP_MAX, 0, 1)[..., None]).astype(np.uint8)


def frequency(map_dir, lake, profile, out_dir, season=(6, 10), min_scenes=5):
    """Share of usable in-season dates each pixel was bloom: per year and all years."""
    os.makedirs(out_dir, exist_ok=True)
    by_year = defaultdict(list)
    for tif in sorted(glob.glob(os.path.join(map_dir, "*_bloom.tif"))):
        m = re.match(r"(\d{4})-(\d{2})-\d{2}", os.path.basename(tif))
        if m and season[0] <= int(m.group(2)) <= season[1]:
            by_year[int(m.group(1))].append(tif)
    y0, y1, x0, x1 = _crop_box(lake)
    outputs = []
    total_b = total_v = None
    for year, tifs in sorted(by_year.items()):
        b = np.zeros(lake.shape, np.float32)
        v = np.zeros(lake.shape, np.float32)
        for t in tifs:
            with rasterio.open(t) as src:
                c = src.read(1)
            v += np.isin(c, (0,) + BLOOM_CODES)
            b += np.isin(c, BLOOM_CODES)
        total_b = b if total_b is None else total_b + b
        total_v = v if total_v is None else total_v + v
        if len(tifs) >= min_scenes:
            outputs.append(_write_freq(b, v, lake, profile, out_dir, str(year), (y0, y1, x0, x1), len(tifs)))
    if total_b is not None:
        n = sum(len(t) for t in by_year.values())
        outputs.append(_write_freq(total_b, total_v, lake, profile, out_dir, "all", (y0, y1, x0, x1), n))
    return outputs


def _write_freq(b, v, lake, profile, out_dir, label, box, n):
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(v > 0, b / v, np.nan)
    p = profile.copy()
    p.update(dtype="uint8", nodata=255, count=1)
    q = np.where(lake & np.isfinite(f), np.round(f * 100), 255).astype(np.uint8)
    with rasterio.open(os.path.join(out_dir, f"bloom_frequency_{label}.tif"), "w", **p) as dst:
        dst.write(q, 1)
    y0, y1, x0, x1 = box
    fc, lk = f[y0:y1, x0:x1], lake[y0:y1, x0:x1] & np.isfinite(f[y0:y1, x0:x1])
    rgba = np.zeros(fc.shape + (4,), np.uint8)
    rgba[..., :3] = _ramp(np.nan_to_num(fc))
    rgba[..., 3] = np.where(lk, 255, 0)
    im = Image.fromarray(rgba, "RGBA")
    if im.width > 900:
        im = im.resize((900, round(im.height * 900 / im.width)), Image.NEAREST)
    png = os.path.join(out_dir, f"bloom_frequency_{label}.png")
    im.save(png)
    return {"label": label, "scenes": n, "png": png,
            "lake_mean_pct": round(float(np.nanmean(f[lake & np.isfinite(f)]) * 100), 1) if lk.any() else None}


def pair_png(truecolor, classmap, png, gap=12, label_h=30):
    """True color and chlorophyll map side by side, labeled, on white (one image per date)."""
    from PIL import ImageDraw, ImageFont
    a = Image.open(truecolor).convert("RGB")
    b = Image.open(classmap).convert("RGBA")
    if b.size != a.size:
        b = b.resize(a.size, Image.NEAREST)
    W, H = a.width * 2 + gap, a.height + label_h
    out = Image.new("RGB", (W, H), (255, 255, 255))
    out.paste(a, (0, label_h))
    out.paste(b, (a.width + gap, label_h), mask=b.split()[3])
    d = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    d.text((4, 5), "True color (Sentinel-2)", fill=(60, 60, 60), font=font)
    d.text((a.width + gap + 4, 5), "Modeled chlorophyll a and scum", fill=(60, 60, 60), font=font)
    out.save(png, quality=82, optimize=False) if png.endswith(".jpg") else out.save(png)
