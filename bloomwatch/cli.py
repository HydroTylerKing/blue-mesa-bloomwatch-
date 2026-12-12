"""bloomwatch: algal bloom time series for any lake in the conterminous US.

  bloomwatch find  "Clear Lake, CA"
  bloomwatch run   "Clear Lake, CA" --start 2019-01-01
  bloomwatch batch lakes.txt
  bloomwatch train "Clear Lake, CA" --checkpoint sam2.1_hiera_tiny.pt
  bloomwatch run   "Clear Lake, CA" --sam-weights bloomwatch-data/clear-lake-ca/sam/best.pt

Outputs go to <workdir>/<lake>/results/: timeseries.csv, summary.json,
bloom_timeseries.png, dashboard.json and (with --maps) a bloom map per date.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import random
import sys

from . import lakes as L
from .analyze import Settings


def _date(s):
    return dt.date.fromisoformat(s) if s else None


def resolve(args) -> L.Waterbody:
    """The waterbody from --geojson, --bbox or a name search."""
    if getattr(args, "geojson", None):
        return L.Waterbody.from_geojson(args.geojson, name=args.lake or None)
    if getattr(args, "bbox", None):
        return L.Waterbody.from_bbox([float(v) for v in args.bbox.split(",")], name=args.lake or "waterbody")
    if not args.lake:
        raise SystemExit("Give a lake name, --geojson or --bbox")
    found = L.search(args.lake, state=args.state)
    if not found:
        raise SystemExit(f"No waterbody named like {args.lake!r} found. Try `bloomwatch find` with a "
                         "shorter name, add the state (\"Name, ST\"), or pass --geojson.")
    pick = getattr(args, "pick", None)
    if pick:
        if pick > len(found):
            raise SystemExit(f"--pick {pick}, but only {len(found)} matches")
        return L.fetch_outline(found[pick - 1])
    exact = [w for w in found if w.name.lower() == L.parse_query(args.lake)[0].lower()]
    if len(found) > 1 and len({w.name.lower() for w in found}) > 1 and len(exact) != 1:
        _print_candidates(found)
        raise SystemExit("Several waterbodies match; rerun with --pick N (or add the state).")
    wb = L.fetch_outline((exact or found)[0])
    if len(found) > 1:
        print(f"Using {wb.name} ({', '.join(wb.states)}, {wb.area_km2:,.1f} km2); "
              "other matches: `bloomwatch find`", file=sys.stderr)
    return wb


def _print_candidates(found):
    print(f"{'#':>2}  {'name':40} {'state':6} {'km2':>9}  {'type':10} gnis_id   centre", file=sys.stderr)
    for i, w in enumerate(found, 1):
        c = w.geometry.representative_point()
        print(f"{i:>2}  {w.name[:40]:40} {','.join(w.states)[:6]:6} {w.area_km2:>9,.2f}  {w.ftype[:10]:10} "
              f"{w.gnis_id:9} {c.y:.4f},{c.x:.4f}", file=sys.stderr)


def settings(args):
    return Settings(ndci_bloom=args.ndci_bloom, fai_scum=args.fai_scum, min_b05=args.min_b05,
                    min_visible=args.min_visible / 100, max_blue=args.max_blue, max_scum_only=args.max_scum_only)


def load_model(args):
    if not getattr(args, "sam_weights", None):
        return None
    import torch
    from bloomseg.model import build
    meta = torch.load(args.sam_weights, map_location="cpu")
    return build(meta.get("size", "tiny"), args.checkpoint or meta.get("base_checkpoint"), "cpu",
                 finetuned=args.sam_weights).eval()


def cmd_find(args):
    found = L.search(args.lake, state=args.state, limit=args.limit)
    if not found:
        print("No matches.", file=sys.stderr)
        return
    _print_candidates(found)
    if args.save:
        w = L.fetch_outline(found[(args.pick or 1) - 1])
        with open(args.save, "w") as f:
            json.dump(w.to_geojson(), f)
        print(f"saved {w.name} outline to {args.save}", file=sys.stderr)


def cmd_run(args, wb=None):
    from . import pipeline, report
    wb = wb or resolve(args)
    st = settings(args)
    ws = pipeline.run(wb, args.workdir, _date(args.start), _date(args.end), threads=args.threads, st=st,
                      res=args.res, model=load_model(args), maps=args.maps, keep_scenes=args.keep_scenes,
                      max_area_km2=args.max_area)
    s = report.write_all(ws, st)
    pk = s["peak"]
    print(json.dumps({"waterbody": wb.name, "results": ws.results, "acquisitions": s["acquisitions"],
                      "usable": s["usable"], "peak": pk}, indent=2))
    return ws


def cmd_batch(args):
    with open(args.file) as f:
        names = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    ok = []
    for name in names:
        print(f"=== {name}", file=sys.stderr)
        args.lake = name
        try:
            wb = resolve(args)
            ws = cmd_run(args, wb)
            ok.append((name, wb.slug, "ok"))
        except SystemExit as e:
            ok.append((name, "", f"skipped: {e}"))
        except Exception as e:
            ok.append((name, "", f"error: {e}"))
    with open(os.path.join(args.workdir, "batch_status.csv"), "w", newline="") as f:
        csv.writer(f).writerows([("query", "folder", "status")] + ok)
    for row in ok:
        print(*row, sep="\t")


def cmd_train(args):
    """Fine-tune SAM2 for one lake on index labels from its own clear scenes."""
    from bloomseg.cli import main as bloomseg_main
    from .pipeline import LakeWorkspace
    wb = resolve(args)
    ws = LakeWorkspace(args.workdir, wb, args.res)
    if not os.path.exists(ws.csv):
        raise SystemExit("Run `bloomwatch run` for this lake first; training uses its usable scenes.")
    with open(ws.csv) as f:
        rows = [r for r in csv.DictReader(f) if r["usable"] == "1"]
    if len(rows) < 5:
        raise SystemExit(f"Only {len(rows)} usable scenes; need at least 5.")
    # Spread training dates over years and seasons so the model sees both clear
    # and bloom conditions, not one season's geography.
    random.Random(0).shuffle(rows)
    rows.sort(key=lambda r: float(r["index_bloom_pct"] or 0))
    k = min(args.max_scenes, len(rows))
    picks = [rows[int(i * (len(rows) - 1) / max(k - 1, 1))] for i in range(k)]
    from . import archive as A
    with A.gdal_env():
        for r in picks:      # bands are deleted after a run unless --keep-scenes
            folder = os.path.join(ws.scenes, f"{r['date']}_{r['satellite']}")
            A.fetch_acquisition(A.acquisition_from_folder(folder), ws.grid, ws.amask, folder, 0.0)
    data = os.path.join(ws.dir, "sam", "tiles")
    mask = os.path.join(ws.dir, "lake_mask.tif")
    for r in picks:
        key = f"{r['date']}_{r['satellite']}"
        bloomseg_main(["label", "--scene", os.path.join(ws.scenes, key), "--scale", "10000", "--offset", "0",
                       "--fai-scum", str(args.fai_scum), "--ndci-bloom", str(args.ndci_bloom),
                       "--water-mask", mask, "--tile", str(args.tile), "--min-water", "0.02",
                       "--out", data, "--name", key])
    out = os.path.join(ws.dir, "sam")
    bloomseg_main(["train", "--data", data, "--out", out, "--size", args.size, "--checkpoint", args.checkpoint,
                   "--epochs", str(args.epochs), "--batch", "4", "--lr", "2e-4", "--max-pos-weight", "2",
                   "--cache-embeddings", "--workers", "0"])
    print(f"weights: {os.path.join(out, 'best.pt')}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bloomwatch", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def lake_args(p, name_required=True):
        p.add_argument("lake", nargs=None if name_required else "?", help='name, e.g. "Lake Cascade, ID"')
        p.add_argument("--state", help="two-letter state, if not in the name")
        p.add_argument("--pick", type=int, help="which match to use when several share the name")

    def run_args(p):
        p.add_argument("--geojson", help="use this outline instead of a name search")
        p.add_argument("--bbox", help="min_lon,min_lat,max_lon,max_lat instead of a name search")
        p.add_argument("--workdir", default="bloomwatch-data")
        p.add_argument("--res", type=float, default=20.0, help="grid resolution, m (60 for very large lakes)")
        p.add_argument("--max-area", type=float, default=3000.0, help="refuse lakes larger than this at 20 m (km2)")
        p.add_argument("--ndci-bloom", type=float, default=0.10)
        p.add_argument("--fai-scum", type=float, default=0.01)
        p.add_argument("--min-b05", type=float, default=0.01)
        p.add_argument("--min-visible", type=float, default=80, help="%% of lake that must be clear")
        p.add_argument("--max-blue", type=float, default=0.03)
        p.add_argument("--max-scum-only", type=float, default=10.0)

    p = sub.add_parser("find", help="list waterbodies matching a name")
    lake_args(p)
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--save", help="write the chosen (--pick, default 1) outline to a GeoJSON file")
    p.set_defaults(fn=cmd_find)

    p = sub.add_parser("run", help="bloom time series for one waterbody")
    lake_args(p, name_required=False)
    run_args(p)
    p.add_argument("--start", help="YYYY-MM-DD (archive starts in 2015)")
    p.add_argument("--end", help="YYYY-MM-DD")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--maps", action="store_true", help="write a bloom map GeoTIFF for each usable date")
    p.add_argument("--keep-scenes", action="store_true", help="keep each date's band files (lake-sized GeoTIFFs)")
    p.add_argument("--sam-weights", help="fine-tuned SAM2 weights from `bloomwatch train` (optional)")
    p.add_argument("--checkpoint", help="base SAM2.1 checkpoint, if not where training found it")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("batch", help="run many waterbodies, one name per line")
    p.add_argument("file")
    run_args(p)
    p.add_argument("--state")
    p.add_argument("--pick", type=int)
    p.add_argument("--start")
    p.add_argument("--end")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--maps", action="store_true")
    p.add_argument("--keep-scenes", action="store_true")
    p.add_argument("--sam-weights")
    p.add_argument("--checkpoint")
    p.set_defaults(fn=cmd_batch, lake=None)

    p = sub.add_parser("train", help="fine-tune SAM2 for one waterbody (optional, needs a run first)")
    lake_args(p, name_required=False)
    run_args(p)
    p.add_argument("--checkpoint", required=True, help="Meta SAM2.1 checkpoint (.pt)")
    p.add_argument("--size", default="tiny", choices=["tiny", "small", "base_plus", "large"])
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--max-scenes", type=int, default=30)
    p.add_argument("--tile", type=int, default=512)
    p.set_defaults(fn=cmd_train)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
