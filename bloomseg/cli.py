"""Command line: label -> train -> predict.

  python -m bloomseg label   --scene S2_SCENE.SAFE --bbox ... --out data/
  python -m bloomseg train   --data data/ --checkpoint sam2.1_hiera_small.pt --out runs/lake
  python -m bloomseg predict --scene S2_SCENE.SAFE --bbox ... --weights runs/lake/best.pt --out results/
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import time

import numpy as np
from PIL import Image

from . import indices as ix
from .s2io import load_scene, write_raster


# ----------------------------------------------------------------------------- helpers
def _bbox(s):
    return tuple(float(v) for v in s.split(",")) if s else None


def _bands(s):
    return [b.strip().upper() for b in s.split(",")] if s else None


def _load(args):
    return load_scene(args.scene, bbox_lonlat=_bbox(args.bbox), offset=args.offset,
                      scale=args.scale, band_order=_bands(args.band_order))


def _external_water(args, shape):
    if not getattr(args, "water_mask", None):
        return None
    import rasterio
    with rasterio.open(args.water_mask) as src:
        w = src.read(1)
    if w.shape != shape:
        raise ValueError(f"--water-mask shape {w.shape} != scene crop {shape}; export it on the same grid")
    return w > 0


def tile_starts(n, tile, stride):
    if n <= tile:
        return [0]
    s = list(range(0, n - tile + 1, stride))
    if s[-1] != n - tile:
        s.append(n - tile)
    return s


def _pad(a, tile, value):
    h, w = a.shape[:2]
    if h >= tile and w >= tile:
        return a
    pad = [(0, max(0, tile - h)), (0, max(0, tile - w))] + [(0, 0)] * (a.ndim - 2)
    return np.pad(a, pad, constant_values=value)


def overlay_png(path, rgb, cls):
    """Quicklook: true color with bloom in red, clouds hatched grey."""
    img = rgb.astype(np.float32)
    bloom = cls == 1
    img[bloom] = 0.45 * img[bloom] + 0.55 * np.array([255, 30, 30])
    cloud = cls == 255
    img[cloud] = 0.5 * img[cloud] + 0.5 * 160
    Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(path)


# ----------------------------------------------------------------------------- label
def cmd_label(args):
    scene = _load(args)
    invalid = ix.invalid_mask(scene)
    water = ix.water_mask(scene, _external_water(args, scene.shape))
    t = ix.Thresholds(args.ndci_bloom, args.ndci_clear, args.fai_scum)
    lab = ix.pseudo_labels(scene, water, invalid, t)
    comp = ix.composite(scene, args.composite)

    img_dir, lab_dir = os.path.join(args.out, "images"), os.path.join(args.out, "labels")
    os.makedirs(img_dir, exist_ok=True); os.makedirs(lab_dir, exist_ok=True)
    tag = args.name or os.path.splitext(scene.name)[0]

    T = args.tile
    comp, lab_p, water_p = _pad(comp, T, 0), _pad(lab, T, ix.IGNORE), _pad(water, T, False)
    H, W = lab_p.shape
    kept = 0
    for y in tile_starts(H, T, T // 2):
        for x in tile_starts(W, T, T // 2):
            l = lab_p[y:y + T, x:x + T]
            wfrac = water_p[y:y + T, x:x + T].mean()
            if wfrac < args.min_water or (l != ix.IGNORE).mean() < 0.3:
                continue
            name = f"{tag}_y{y}_x{x}.png"
            Image.fromarray(comp[y:y + T, x:x + T]).save(os.path.join(img_dir, name))
            Image.fromarray(l).save(os.path.join(lab_dir, name))
            kept += 1

    write_raster(os.path.join(args.out, f"{tag}_pseudolabels.tif"), lab, scene.profile, nodata=ix.IGNORE)
    with np.errstate(invalid="ignore"):
        stats = {
            "scene": scene.name, "tiles_written": kept, "composite": args.composite,
            "water_pixels": int(water.sum()),
            "bloom_pixels": int((lab == 1).sum()),
            "clear_pixels": int(((lab == 0) & water).sum()),
            "ignored_water_pixels": int(((lab == ix.IGNORE) & water).sum()),
            "thresholds": vars(t),
        }
    with open(os.path.join(args.out, f"{tag}_label_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))
    if kept == 0:
        print("No tiles kept: check the bbox covers water, or lower --min-water.")


# ----------------------------------------------------------------------------- train
class TileDataset:
    def __init__(self, files, img_dir, lab_dir, augment):
        self.files, self.img_dir, self.lab_dir, self.augment = files, img_dir, lab_dir, augment

    def __len__(self):
        return len(self.files)

    def files_raw(self, i):
        n = self.files[i]
        img = np.array(Image.open(os.path.join(self.img_dir, n)).convert("RGB"))
        lab = np.array(Image.open(os.path.join(self.lab_dir, n)))
        return img, lab

    def __getitem__(self, i):
        import torch
        img, lab = self.files_raw(i)
        if self.augment:
            k = random.randint(0, 3)
            img, lab = np.rot90(img, k), np.rot90(lab, k)
            if random.random() < 0.5:
                img, lab = img[:, ::-1], lab[:, ::-1]
        img = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)
        lab = torch.from_numpy(np.ascontiguousarray(lab)).long().unsqueeze(0)
        return img, lab


def _iou(logits, target):
    valid = target != ix.IGNORE
    p = (logits > 0) & valid
    t = (target == 1) & valid
    inter, union = (p & t).sum().item(), (p | t).sum().item()
    return inter, union


def cmd_train(args):
    import torch
    from torch.utils.data import DataLoader
    from .model import build, masked_loss, pick_device

    torch.manual_seed(args.seed); random.seed(args.seed)
    img_dir, lab_dir = os.path.join(args.data, "images"), os.path.join(args.data, "labels")
    files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(img_dir, "*.png")))
    if len(files) < 2:
        raise SystemExit(f"Need at least 2 tiles in {img_dir}; run `label` first.")
    random.shuffle(files)
    n_val = max(1, int(len(files) * args.val_frac))
    val_f, tr_f = files[:n_val], files[n_val:]

    # Class balance: blooms are usually a small share of pixels.
    pos = neg = 0
    for n in tr_f:
        l = np.array(Image.open(os.path.join(lab_dir, n)))
        pos += (l == 1).sum(); neg += (l == 0).sum()
    pos_weight = float(np.clip(neg / max(pos, 1), 1.0, args.max_pos_weight))

    device = pick_device(args.device)
    model = build(args.size, args.checkpoint, device, train_encoder=args.train_encoder)
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    tr = DataLoader(TileDataset(tr_f, img_dir, lab_dir, True), batch_size=args.batch,
                    shuffle=True, num_workers=args.workers)
    va = DataLoader(TileDataset(val_f, img_dir, lab_dir, False), batch_size=args.batch,
                    num_workers=args.workers)

    os.makedirs(args.out, exist_ok=True)
    print(f"device={device} train={len(tr_f)} val={len(val_f)} pos_weight={pos_weight:.2f}")

    cache = args.cache_embeddings and not args.train_encoder
    if cache:
        # The frozen encoder dominates compute: run it once per tile (and per
        # rotation/flip if --cache-augment) and train the decoder on stored features.
        def encode_all(ds, augment):
            out = []
            model.eval()
            with torch.no_grad():
                for k in range(len(ds)):
                    img, lab = ds.files_raw(k)
                    variants = [(r, fl) for r in range(4) for fl in (False, True)] if augment else [(0, False)]
                    for r, fl in variants:
                        im, lb = np.rot90(img, r), np.rot90(lab, r)
                        if fl:
                            im, lb = im[:, ::-1], lb[:, ::-1]
                        t = torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1)[None].to(device)
                        feats = [f.half().cpu() for f in model.encode(t)]
                        out.append((feats, torch.from_numpy(np.ascontiguousarray(lb)).long()[None, None]))
            return out
        t0 = time.time()
        tr_cache = encode_all(TileDataset(tr_f, img_dir, lab_dir, False), args.cache_augment)
        va_cache = encode_all(TileDataset(val_f, img_dir, lab_dir, False), False)
        print(f"cached {len(tr_cache)} train / {len(va_cache)} val embeddings in {time.time() - t0:.0f}s")

        def batches(items, shuffle):
            idx = list(range(len(items)))
            if shuffle:
                random.shuffle(idx)
            for i in range(0, len(idx), args.batch):
                ch = [items[j] for j in idx[i:i + args.batch]]
                feats = [torch.cat([c[0][l] for c in ch]).to(device) for l in range(3)]
                yield feats, torch.cat([c[1] for c in ch]).to(device)
        n_tr, n_va = len(tr_cache), len(va_cache)
        tr_iter = lambda: batches(tr_cache, True)
        va_iter = lambda: batches(va_cache, False)
    else:
        n_tr, n_va = len(tr_f), len(val_f)
        tr_iter = lambda: ((i.to(device), l.to(device)) for i, l in tr)
        va_iter = lambda: ((i.to(device), l.to(device)) for i, l in va)

    def run(x, lab):
        return model.decode(x, lab.shape[-2:]) if cache else model(x)

    best, log = -1.0, []
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); tl = 0.0
        for x, lab in tr_iter():
            loss = masked_loss(run(x, lab), lab, pos_weight=pos_weight)
            opt.zero_grad(); loss.backward(); opt.step()
            tl += loss.item() * lab.shape[0]
        sched.step()

        model.eval(); vl = 0.0; I = U = 0
        with torch.no_grad():
            for x, lab in va_iter():
                lg = run(x, lab)
                vl += masked_loss(lg, lab, pos_weight=pos_weight).item() * lab.shape[0]
                i, u = _iou(lg, lab); I += i; U += u
        iou = I / U if U else float("nan")
        rec = {"epoch": ep, "train_loss": tl / n_tr, "val_loss": vl / n_va,
               "val_bloom_iou": iou, "sec": round(time.time() - t0, 1)}
        log.append(rec); print(json.dumps(rec))

        # Save only what changed relative to the base checkpoint. Without a base
        # checkpoint the frozen weights are random, so everything must be saved.
        trainable = {k: v for k, v in model.state_dict().items()
                     if args.checkpoint is None or args.train_encoder
                     or k.startswith(("sam.sam_mask_decoder", "sam.sam_prompt_encoder"))}
        ckpt = {"model": trainable, "size": args.size, "base_checkpoint": args.checkpoint,
                "epoch": ep, "val_bloom_iou": iou}
        torch.save(ckpt, os.path.join(args.out, "last.pt"))
        score = iou if iou == iou else -rec["val_loss"]
        if score > best:
            best = score
            torch.save(ckpt, os.path.join(args.out, "best.pt"))
    with open(os.path.join(args.out, "train_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    print(f"Done. Best checkpoint: {os.path.join(args.out, 'best.pt')}")


# ----------------------------------------------------------------------------- predict
def predict_probability(model, comp, water, tile=512, overlap=128, batch=4, device="cpu"):
    """Tile a composite, run the model on tiles that touch water, blend into a probability map."""
    import torch
    H0, W0 = water.shape
    T = tile
    comp_p = _pad(comp, T, 0)
    H, W = comp_p.shape[:2]
    prob = np.zeros((H, W), np.float32)
    weight = np.zeros((H, W), np.float32)
    # Feather tile edges so overlapping predictions blend smoothly.
    r = np.minimum(np.arange(T) + 1, np.arange(T)[::-1] + 1).astype(np.float32)
    win = np.minimum.outer(r, r); win /= win.max()

    coords = [(y, x) for y in tile_starts(H, T, T - overlap) for x in tile_starts(W, T, T - overlap)]
    coords = [(y, x) for y, x in coords if water[y:y + T, x:x + T].any()]
    with torch.no_grad():
        for i in range(0, len(coords), batch):
            chunk = coords[i:i + batch]
            xb = torch.from_numpy(np.stack([comp_p[y:y + T, x:x + T] for y, x in chunk])).permute(0, 3, 1, 2)
            p = torch.sigmoid(model(xb.to(device))).squeeze(1).cpu().numpy()
            for (y, x), pi in zip(chunk, p):
                prob[y:y + T, x:x + T] += pi * win
                weight[y:y + T, x:x + T] += win
    prob = (prob / np.maximum(weight, 1e-6))[:H0, :W0]
    return prob


def cmd_predict(args):
    import torch
    from .model import build, pick_device

    device = pick_device(args.device)
    meta = torch.load(args.weights, map_location="cpu")
    size = meta.get("size", args.size)
    base = args.checkpoint or meta.get("base_checkpoint")
    model = build(size, base, device, finetuned=args.weights).eval()

    scene = _load(args)
    invalid = ix.invalid_mask(scene)
    water = ix.water_mask(scene, _external_water(args, scene.shape))
    comp = ix.composite(scene, args.composite)
    H0, W0 = water.shape

    prob = predict_probability(model, comp, water, args.tile, args.overlap, args.batch, device)

    # Classes: 0 clear water, 1 bloom, 2 land, 255 cloud / no data
    cls = np.full((H0, W0), 2, np.uint8)
    cls[water] = 0
    cls[water & (prob >= args.threshold)] = 1
    cls[invalid] = 255

    os.makedirs(args.out, exist_ok=True)
    tag = args.name or os.path.splitext(scene.name)[0]
    cmap = {0: (30, 90, 200, 255), 1: (220, 30, 30, 255), 2: (200, 200, 190, 255), 255: (0, 0, 0, 0)}
    write_raster(os.path.join(args.out, f"{tag}_bloom_class.tif"), cls, scene.profile, nodata=255, colormap=cmap)
    p8 = np.where(water & ~invalid, np.round(prob * 100), 255).astype(np.uint8)
    write_raster(os.path.join(args.out, f"{tag}_bloom_prob.tif"), p8, scene.profile, nodata=255)
    overlay_png(os.path.join(args.out, f"{tag}_overlay.png"), ix.composite(scene, "truecolor"), cls)

    px = abs(scene.profile["transform"].a * scene.profile["transform"].e) / 1e6  # km2 per pixel
    with np.errstate(invalid="ignore"):
        n = ix.ndci(scene)
        bloom = cls == 1
        clear_view = water & ~invalid
        report = {
            "scene": scene.name,
            "water_area_km2": round(float(water.sum() * px), 4),
            "cloud_free_water_km2": round(float(clear_view.sum() * px), 4),
            "bloom_area_km2": round(float(bloom.sum() * px), 4),
            "bloom_pct_of_visible_water": round(100 * float(bloom.sum()) / max(int(clear_view.sum()), 1), 2),
            "mean_ndci_in_bloom": float(np.nanmean(n[bloom])) if bloom.any() else None,
            "approx_chla_mg_m3_in_bloom": float(np.nanmedian(ix.chla_from_ndci(n[bloom]))) if bloom.any() else None,
            "threshold": args.threshold, "weights": args.weights,
        }
    with open(os.path.join(args.out, f"{tag}_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(prog="bloomseg", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def scene_args(p):
        p.add_argument("--scene", required=True, help=".SAFE folder, folder of band files, or one multi-band GeoTIFF")
        p.add_argument("--bbox", help="min_lon,min_lat,max_lon,max_lat crop (recommended)")
        p.add_argument("--offset", type=float, default=None,
                       help="DN offset; auto from .SAFE, use -1000 for L2A GeoTIFFs from 2022 onward")
        p.add_argument("--scale", type=float, default=10000.0,
                       help="reflectance = (DN + offset) / scale; use 1 for float reflectance "
                            "such as USGS ACOLITE-DSF")
        p.add_argument("--band-order", help="for a multi-band file, e.g. B02,B03,B04,B05,B08,B11,SCL")
        p.add_argument("--water-mask", help="optional raster on the same grid; >0 = water")
        p.add_argument("--composite", default="rededge", choices=["rededge", "truecolor", "index"])
        p.add_argument("--tile", type=int, default=512, help="tile size in 10 m pixels")
        p.add_argument("--name", help="output file prefix")

    p = sub.add_parser("label", help="make pseudo-labeled training tiles from a scene")
    scene_args(p)
    p.add_argument("--out", required=True)
    p.add_argument("--ndci-bloom", type=float, default=0.10)
    p.add_argument("--ndci-clear", type=float, default=0.00)
    p.add_argument("--fai-scum", type=float, default=0.0)
    p.add_argument("--min-water", type=float, default=0.05, help="skip tiles with less water than this")
    p.set_defaults(fn=cmd_label)

    p = sub.add_parser("train", help="fine-tune SAM2 on labeled tiles")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--checkpoint", help="Meta SAM2.1 checkpoint (.pt); omit only for smoke tests")
    p.add_argument("--size", default="small", choices=["tiny", "small", "base_plus", "large"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--max-pos-weight", type=float, default=10.0)
    p.add_argument("--train-encoder", action="store_true", help="also fine-tune the image encoder (needs a big GPU)")
    p.add_argument("--cache-embeddings", action="store_true",
                   help="run the frozen encoder once per tile; much faster, uses ~8 MB RAM per tile (tiny)")
    p.add_argument("--cache-augment", action="store_true",
                   help="with --cache-embeddings, also cache the 8 rotations/flips of each tile")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("predict", help="segment blooms in a scene")
    scene_args(p)
    p.add_argument("--weights", required=True, help="best.pt from train")
    p.add_argument("--checkpoint", help="Meta SAM2.1 checkpoint (defaults to the one used in training)")
    p.add_argument("--size", default="small", choices=["tiny", "small", "base_plus", "large"])
    p.add_argument("--out", required=True)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--overlap", type=int, default=128)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device")
    p.set_defaults(fn=cmd_predict)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
