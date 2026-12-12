"""Write a fake Sentinel-2 L2A scene (per-band GeoTIFFs) for smoke tests.

A lake on vegetated land, with a chlorophyll bloom plume, a patch of
surface scum and a cloud. DNs use the post-2022 L2A convention:
DN = reflectance * 10000 + 1000.
"""

import os
import sys

import numpy as np
import rasterio
from rasterio.transform import from_origin

out = sys.argv[1] if len(sys.argv) > 1 else "synthetic_scene"
os.makedirs(out, exist_ok=True)
H = W = 1200
rng = np.random.default_rng(0)
yy, xx = np.mgrid[0:H, 0:W]

lake = ((yy - 600) / 420) ** 2 + ((xx - 600) / 500) ** 2 < 1
plume = np.exp(-(((yy - 450) / 140) ** 2 + ((xx - 420) / 220) ** 2))     # 0..1 bloom intensity
scum = (((yy - 760) / 50) ** 2 + ((xx - 780) / 70) ** 2) < 1
cloud = (((yy - 300) / 80) ** 2 + ((xx - 850) / 120) ** 2) < 1

# Reflectance spectra [B02, B03, B04, B05, B08, B11]
land = np.array([0.04, 0.07, 0.05, 0.12, 0.30, 0.18])
clear = np.array([0.04, 0.05, 0.03, 0.025, 0.01, 0.005])
bloomy = np.array([0.03, 0.07, 0.035, 0.065, 0.02, 0.006])   # red-edge peak -> NDCI ~0.3
scummy = np.array([0.03, 0.06, 0.04, 0.09, 0.20, 0.04])      # NIR high -> FAI > 0
cloudy = np.array([0.35, 0.36, 0.37, 0.38, 0.40, 0.30])

refl = np.where(lake[..., None], clear + plume[..., None] * (bloomy - clear), land)
refl[lake & scum] = scummy
refl[cloud] = cloudy
refl = refl + rng.normal(0, 0.003, refl.shape)
refl = np.clip(refl, 0.0005, 1)

scl = np.where(lake, 6, 4).astype(np.uint8)
scl[cloud] = 9
scl[lake & scum] = 4   # Sen2Cor often calls scum "vegetation"

crs, x0, y0 = "EPSG:32615", 500000, 4800000
names = ["B02", "B03", "B04", "B05", "B08", "B11"]
res = {"B02": 10, "B03": 10, "B04": 10, "B08": 10, "B05": 20, "B11": 20}

for i, b in enumerate(names):
    r = res[b]
    dn = (refl[..., i] * 10000 + 1000).astype(np.uint16)
    if r == 20:
        dn = dn.reshape(H // 2, 2, W // 2, 2).mean(axis=(1, 3)).astype(np.uint16)
    with rasterio.open(os.path.join(out, f"T15TXX_20250815_{b}_{r}m.tif"), "w", driver="GTiff",
                       height=dn.shape[0], width=dn.shape[1], count=1, dtype="uint16",
                       crs=crs, transform=from_origin(x0, y0, r, r)) as dst:
        dst.write(dn, 1)

scl20 = scl[::2, ::2]
with rasterio.open(os.path.join(out, "T15TXX_20250815_SCL_20m.tif"), "w", driver="GTiff",
                   height=scl20.shape[0], width=scl20.shape[1], count=1, dtype="uint8",
                   crs=crs, transform=from_origin(x0, y0, 20, 20)) as dst:
    dst.write(scl20, 1)

np.save(os.path.join(out, "truth_bloom.npy"), lake & ~cloud & ((plume > 0.3) | scum))
print("wrote", out)
