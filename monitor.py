"""Keep one lake's bloom record current: new Sentinel-2 scenes, WQP data, maps, dashboard files.

  python monitor.py update     # new acquisitions, WQP refresh, maps; lists images to upload
  python monitor.py record urls.json   # {"<repo path>": "/_blob/<id>", ...} after uploading
  python monitor.py build      # dashboard data files; lists the ones that changed
  python monitor.py status     # what is pending

Settings are in site.json. Everything it writes is under data/<slug>/ and is
meant to be committed, except data/<slug>/scenes/ (download cache).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import hashlib
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from bloomwatch import analyze, lakes as L, maps, report  # noqa: E402


def load_site():
    with open(os.path.join(ROOT, "site.json")) as f:
        site = json.load(f)
    site["dir"] = os.path.join(ROOT, "data", site["slug"])
    site["results"] = os.path.join(site["dir"], "results")
    site["publish"] = os.path.join(site["dir"], "publish")
    os.makedirs(site["publish"], exist_ok=True)
    return site


def rel(p):
    return os.path.relpath(p, ROOT)


def sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def assets_path(site):
    return os.path.join(site["publish"], "assets.json")


def load_assets(site):
    p = assets_path(site)
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return {}


def save_assets(site, a):
    with open(assets_path(site), "w") as f:
        json.dump(a, f, indent=1, sort_keys=True)


def waterbody(site):
    gj = os.path.join(site["dir"], "lake.geojson")
    if os.path.exists(gj):                      # skip the (slow) NHD lookup after the first run
        wb = L.Waterbody.from_geojson(gj)
        wb.source = "NHD"
        return wb
    found = L.search(site["query"])
    return L.fetch_outline(found[site.get("pick", 1) - 1])


def lake_mask(site):
    import rasterio
    with rasterio.open(os.path.join(site["dir"], "lake_mask.tif")) as src:
        return src.read(1).astype(bool), src.profile


# ----------------------------------------------------------------------------- update
def cmd_update(args):
    from bloomwatch import pipeline
    site = load_site()
    wb = waterbody(site)
    cfg = dict(site.get("settings", {}))
    if "months" in cfg:
        cfg["months"] = tuple(cfg["months"])
    st = analyze.Settings(**cfg)
    before = _count_rows(site)
    chl_model = None
    mp = os.path.join(site["dir"], "model", "chl_rf.joblib")
    if os.path.exists(mp):
        from bloomwatch.chl import ChlModel
        chl_model = ChlModel.load(mp)
    ws = pipeline.run(wb, os.path.join(ROOT, "data"), start=None, end=None, threads=args.threads, st=st,
                      maps=True, max_area_km2=site.get("max_area_km2", 3000), chl_model=chl_model,
                      truecolor=True)
    if ws.dir != site["dir"]:
        raise SystemExit(f"workspace {ws.dir} != site dir {site['dir']}; check site.json slug")
    report.write_all(ws, st)
    after = _count_rows(site)

    # Water Quality Portal: refresh at most once a week (it changes slowly and is slow to query).
    wqp_dir = os.path.join(site["results"], "wqp")
    os.makedirs(wqp_dir, exist_ok=True)
    stamp = os.path.join(wqp_dir, "fetched.txt")
    stale = not os.path.exists(stamp) or \
        (dt.date.today() - dt.date.fromisoformat(open(stamp).read().strip()[:10])).days >= site.get("wqp_days", 7)
    wqp_note = "WQP up to date"
    if stale or args.wqp:
        try:
            from bloomwatch import wqp
            st_, res = wqp.fetch(wb.geometry, os.path.join(wqp_dir, "results.csv"), os.path.join(wqp_dir, "sites.csv"))
            with open(stamp, "w") as f:
                f.write(dt.date.today().isoformat())
            wqp_note = f"WQP refreshed: {len(st_)} sites, {len(res)} results"
        except Exception as e:                   # never let WQP block the satellite update
            wqp_note = f"WQP refresh failed: {e}"

    # Map PNGs for every usable date, and bloom-frequency maps.
    lake, profile = lake_mask(site)
    png_dir = os.path.join(site["results"], "png")
    os.makedirs(png_dir, exist_ok=True)
    uploaded = load_assets(site)
    for tif in sorted(glob.glob(os.path.join(site["results"], "maps", "*_bloom.tif"))):
        png = os.path.join(png_dir, os.path.basename(tif).replace(".tif", ".png"))
        if not os.path.exists(png):
            maps.class_png(tif, png, lake)
        key = os.path.basename(tif)[:-len("_bloom.tif")]
        tc = os.path.join(site["results"], "truecolor", f"{key}_truecolor.jpg")
        pair = os.path.join(site["results"], "pair", f"{key}_pair.jpg")
        # Pairs are git-ignored: on a fresh clone, rebuild only those not yet on the
        # dashboard (re-encoding a JPEG with another library version changes its bytes).
        if not os.path.exists(pair) and rel(pair) in uploaded:
            continue
        if os.path.exists(tc) and (not os.path.exists(pair) or os.path.getmtime(pair) < os.path.getmtime(png)):
            os.makedirs(os.path.dirname(pair), exist_ok=True)
            maps.pair_png(tc, png, pair)
    freq = maps.frequency(os.path.join(site["results"], "maps"), lake, profile,
                          os.path.join(site["results"], "frequency"))
    with open(os.path.join(site["results"], "frequency", "index.json"), "w") as f:
        json.dump([{**o, "png": rel(o["png"])} for o in freq], f, indent=1)

    pending = _pending_images(site)
    summary = {"new_acquisitions": after - before, "rows": after, "wqp": wqp_note,
               "images_to_upload": pending}
    with open(os.path.join(site["publish"], "last_update.json"), "w") as f:
        json.dump({**summary, "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}, f, indent=1)
    print(json.dumps(summary, indent=1))


def _count_rows(site):
    p = os.path.join(site["results"], "timeseries.csv")
    if not os.path.exists(p):
        return 0
    with open(p) as f:
        return sum(1 for _ in f) - 1


def _pending_images(site):
    a = load_assets(site)
    # Only the side-by-side pairs (true color + map) and frequency maps go to the dashboard;
    # the single PNGs stay in the repo and are used for the email.
    imgs = sorted(glob.glob(os.path.join(site["results"], "pair", "*.jpg")) +
                  glob.glob(os.path.join(site["results"], "frequency", "*.png")))
    return [rel(p) for p in imgs if a.get(rel(p), {}).get("sha") != sha(p)]


# ----------------------------------------------------------------------------- record
def cmd_record(args):
    site = load_site()
    a = load_assets(site)
    with open(args.urls) as f:
        urls = json.load(f)
    for path, url in urls.items():
        full = os.path.join(ROOT, path)
        if not url.startswith("/_blob/"):
            raise SystemExit(f"{path}: expected a /_blob/ url, got {url}")
        a[path] = {"url": url, "sha": sha(full)}
    save_assets(site, a)
    print(f"recorded {len(urls)} asset urls; {len(_pending_images(site))} images still pending")


# ----------------------------------------------------------------------------- build
def cmd_build(args):
    site = load_site()
    a = load_assets(site)
    pub = site["publish"]
    out = {}

    # 1. scenes: the bloom time series ({rows, meta} with the analysis code)
    src = os.path.join(site["results"], "dashboard.json")
    with open(src) as f:
        d = json.load(f)
    out["scenes"] = d

    # 2. maps: one row per usable date with its image url
    rows = report.load_rows(os.path.join(site["results"], "timeseries.csv"))
    mrows = []
    for r in rows:
        if not r["usable"]:
            continue
        pr = rel(os.path.join(site["results"], "pair", f"{r['date']}_{r['satellite']}_pair.jpg"))
        if pr in a:
            mrows.append({"date": r["date"], "satellite": r["satellite"], "url": a[pr]["url"],
                          "bloom_pct": r["bloom_pct"], "bloom_km2": r["bloom_km2"],
                          "bloom25_pct": r.get("bloom25_pct"), "bloom25_km2": r.get("bloom25_km2"),
                          "scum_pct": r.get("scum_pct"), "chl_median": r.get("chl_median"),
                          "chl_p90": r.get("chl_p90"), "visible_pct": r["visible_pct"]})
    out["maps"] = {"rows": mrows, "meta": [{"label": "Legend", "value": "blue = chl a < 10 µg/L, light green "
                                            "= 10–25 µg/L, dark green = ≥ 25 µg/L, purple = surface scum (FAI), "
                                            "grey = cloud, light grey = exposed bed inside the outline"}]}

    # 3. freq: bloom-frequency maps
    fi = os.path.join(site["results"], "frequency", "index.json")
    frows = []
    if os.path.exists(fi):
        with open(fi) as f:
            for o in json.load(f):
                if o["png"] in a:
                    frows.append({"label": o["label"], "scenes": o["scenes"], "lake_mean_pct": o["lake_mean_pct"],
                                  "url": a[o["png"]]["url"]})
    out["freq"] = {"rows": frows, "meta": [{"label": "Definition", "value": "Share of usable June–October "
                                            "dates on which each 20 m pixel had modeled chl a ≥ 10 µg/L or scum."}]}

    # 4. wqp + wqp_sites
    wd = os.path.join(site["results"], "wqp")
    for key, fn in (("wqp", "results.csv"), ("wqp_sites", "sites.csv")):
        p = os.path.join(wd, fn)
        rows_ = []
        if os.path.exists(p):
            with open(p) as f:
                for r in csv.DictReader(f):
                    for k in ("value", "lat", "lon", "nondetect"):
                        if k in r and r[k] not in ("", None):
                            try:
                                r[k] = float(r[k])
                            except ValueError:
                                pass
                    rows_.append(r)
        out[key] = {"rows": rows_, "meta": [{"label": "Source", "value": "Water Quality Portal "
                                             "(waterqualitydata.us), legacy and WQX 3.0 profiles, monitoring "
                                             "locations inside the reservoir outline"}]}

    # 4b. companion USGS data release (Qi et al. 2025): toxins and cyanobacteria counts
    ref = os.path.join(site["dir"], "reference")
    extra = []
    tox = os.path.join(ref, "AlgalToxinConcData.csv")
    if os.path.exists(tox):
        with open(tox, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                d = dt.datetime.strptime(r["Collection Date"], "%m/%d/%Y").date().isoformat()
                v = r["Total microcystins ug_l"].strip()
                nd = not v
                extra.append({"date": d, "site": r["Site Name"], "group": "toxins", "measure": "Total microcystins",
                              "name": "Total microcystins", "value": 0.0 if nd else float(v), "unit": "µg/L",
                              "nondetect": 1.0 if nd else 0.0, "detect": r["Comment"], "basin": r["Basin"],
                              "org": "USGS data release 10.5066/P14VZMGQ"})
                m = re.search(r"Anatoxin-a detected at ([\d.]+)", r["Comment"] or "")
                if m:
                    extra.append({"date": d, "site": r["Site Name"], "group": "toxins", "measure": "Anatoxin-a",
                                  "name": "Anatoxin-a", "value": float(m.group(1)), "unit": "µg/L", "nondetect": 0.0,
                                  "basin": r["Basin"], "org": "USGS data release 10.5066/P14VZMGQ"})
    phy = os.path.join(ref, "PhytoplanktonCount_trad.csv")
    if os.path.exists(phy):
        cells = {}
        with open(phy, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["DivType"] != "Cyanobacteria":
                    continue
                k = (r["USGSsitenumber"], r["CollectDate"], r["Depth_m"])
                cells[k] = cells.get(k, 0.0) + float(r["algal_cell_concentration_per_ml"] or 0)
        for (site_id, d, depth), v in cells.items():
            extra.append({"date": dt.datetime.strptime(d, "%m/%d/%Y").date().isoformat(), "site": site_id,
                          "group": "cyano", "measure": "Cyanobacteria cells", "name": "Cyanobacteria cells",
                          "value": round(v, 1), "unit": "cells/mL", "nondetect": 0.0, "depth": depth,
                          "depth_unit": "m", "org": "USGS data release 10.5066/P14VZMGQ"})
    if extra:
        out["wqp"]["rows"] = sorted(out["wqp"]["rows"] + extra, key=lambda r: r["date"] or "")
        out["wqp"]["meta"].append({"label": "Also included", "value": "Qi et al. 2025, USGS data release "
                                   "10.5066/P14VZMGQ: total microcystins (non-detects at 0) and cyanobacteria "
                                   "cell counts"})

    # 5. zones: per-basin bloom share from the per-date maps
    if site.get("zones"):
        import rasterio
        from bloomwatch.zones import zone_masks, zone_stats
        lake, profile = lake_mask(site)
        masks = zone_masks(site["zones"], lake, profile)
        px = abs(profile["transform"].a * profile["transform"].e) / 1e6
        out["zones"] = {"rows": zone_stats(os.path.join(site["results"], "maps"), masks, px),
                        "meta": [{"label": "Zones", "value": json.dumps(site["zones"])},
                                 {"label": "Source", "value": site.get("zones_source", "")}]}

    # 6. reference data shipped in data/<slug>/reference/
    ref = os.path.join(site["dir"], "reference")
    p = os.path.join(ref, "chl_rs_values.csv")
    if os.path.exists(p):
        with open(p) as f:
            rr = []
            for r in csv.DictReader(f):
                d = dt.datetime.strptime(r["date"], "%m/%d/%Y").date().isoformat()
                rr.append({"date": d, "basin": r["basin"], "median_chl": round(float(r["median_chl"]), 3),
                           "p90_chl": round(float(r["p90"]), 3)})
        out["ref_chl"] = {"rows": rr, "meta": [{"label": "Source", "value": "King, Bean & Gohring, USGS data "
                          "release 10.5066/P9XULQAS: Random Forest modeled chlorophyll a by basin"}]}
    p = os.path.join(site["dir"], "model", "chl_rf_cv.json")
    if os.path.exists(p):
        with open(p) as f:
            cv = json.load(f)
        out["model_cv"] = {"rows": cv["rows"], "meta": [{"label": "Model", "value": cv["method"]},
                                                         {"label": "Cross-validation", "value": cv["cv"]}]}
    p = os.path.join(ref, "calibration_matchups.json")
    if os.path.exists(p):
        with open(p) as f:
            cm = [r for r in json.load(f) if not r.get("cloud") and r.get("ndci") is not None]
        out["calib"] = {"rows": [{k: r[k] for k in ("obs_date", "chl", "ndci", "lat", "lon")} for r in cm],
                        "meta": [{"label": "Source", "value": "In-situ chlorophyll a from 10.5066/P9XULQAS paired "
                                  "with ACOLITE-DSF NDCI (3x3 median, 20 m) on the matched Sentinel-2 date"}]}

    changed = []
    for key, data in out.items():
        p = os.path.join(pub, f"{key}.json")
        with open(p, "w") as f:
            json.dump(data, f, allow_nan=False, separators=(",", ":"))
        if a.get(rel(p), {}).get("sha") != sha(p):
            changed.append(rel(p))
    print(json.dumps({"data_files_to_upload": changed,
                      "datasets": {k: rel(os.path.join(pub, f"{k}.json")) for k in out}}, indent=1))


def cmd_status(args):
    site = load_site()
    print(json.dumps({"images_pending": len(_pending_images(site)), "rows": _count_rows(site),
                      "assets_recorded": len(load_assets(site))}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("update")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--wqp", action="store_true", help="refresh WQP even if fetched this week")
    p.set_defaults(fn=cmd_update)
    p = sub.add_parser("record")
    p.add_argument("urls")
    p.set_defaults(fn=cmd_record)
    sub.add_parser("build").set_defaults(fn=cmd_build)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
