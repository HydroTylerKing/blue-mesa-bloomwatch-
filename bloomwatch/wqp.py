"""In-situ water-quality data for a lake from the Water Quality Portal (WQP).

waterqualitydata.us merges USGS, EPA WQX/STORET and state/tribal data. USGS
results added after March 2024 are only in the newer WQX 3.0 profile, so this
queries both the legacy and the WQX 3.0 services and merges them.

Only monitoring locations inside the lake outline (plus a small buffer for
sites on the shore or a dam) are kept, and results are grouped as:

  chlorophyll  chlorophyll a (lab or probe)
  toxins       microcystins, anatoxin-a, cylindrospermopsin, saxitoxin, nodularin
  cyano        phycocyanin, cyanobacteria cell counts / biovolume
  clarity      Secchi depth (converted to m)
  turbidity    turbidity
"""

from __future__ import annotations

import csv
import io
import re
import sys

import requests
from shapely.geometry import Point

WQP = "https://www.waterqualitydata.us"
GROUPS = [
    ("toxins", re.compile(r"microcystin|anatoxin|cylindrospermopsin|saxitoxin|nodularin", re.I)),
    ("cyano", re.compile(r"phycocyanin|cyanobacteria|cyanophyta|blue[- ]green", re.I)),
    ("chlorophyll", re.compile(r"chlorophyll[ -]?a\b|chlorophyll a", re.I)),
    ("clarity", re.compile(r"secchi|transparency", re.I)),
    ("turbidity", re.compile(r"turbidity", re.I)),
]

# (group, unit as reported, lowercased) -> (standard unit, factor)
UNITS = {
    "ug/l": ("µg/L", 1.0), "mg/m3": ("µg/L", 1.0), "ppb": ("µg/L", 1.0), "mg/l": ("µg/L", 1000.0),
    "ng/ml": ("µg/L", 1.0), "ng/l": ("µg/L", 0.001),
    "m": ("m", 1.0), "ft": ("m", 0.3048), "in": ("m", 0.0254), "cm": ("m", 0.01),
    "ntu": ("NTU", 1.0), "fnu": ("FNU", 1.0), "ntru": ("NTU", 1.0),
}


def standard_measure(group, name):
    """A short, common label so equivalent characteristics plot as one series."""
    n = name.lower()
    if group == "chlorophyll":
        return "Chlorophyll a (probe)" if "probe" in n or "fluoresc" in n else "Chlorophyll a"
    if group == "clarity":
        return "Secchi depth"
    if group == "turbidity":
        return "Turbidity"
    return name

# Column names in the legacy (WQX 2) and WQX 3.0 result profiles.
COLS = {
    "site": ["MonitoringLocationIdentifier", "Location_Identifier"],
    "date": ["ActivityStartDate", "Activity_StartDate"],
    "time": ["ActivityStartTime/Time", "Activity_StartTime"],
    "name": ["CharacteristicName", "Result_Characteristic"],
    "value": ["ResultMeasureValue", "Result_Measure"],
    "unit": ["ResultMeasure/MeasureUnitCode", "Result_MeasureUnit"],
    "fraction": ["ResultSampleFractionText", "Result_SampleFraction"],
    "depth": ["ActivityDepthHeightMeasure/MeasureValue", "Activity_DepthHeightMeasure"],
    "depth_unit": ["ActivityDepthHeightMeasure/MeasureUnitCode", "Activity_DepthHeightMeasureUnit"],
    "detect": ["ResultDetectionConditionText", "Result_ResultDetectionCondition"],
    "dql_value": ["DetectionQuantitationLimitMeasure/MeasureValue", "DetectionLimit_MeasureA"],
    "org": ["OrganizationIdentifier", "Org_Identifier"],
    "provider": ["ProviderName", "ProviderName"],
    "activity_type": ["ActivityTypeCode", "Activity_TypeCode"],
}
SITE_COLS = {
    "site": ["MonitoringLocationIdentifier", "Location_Identifier"],
    "name": ["MonitoringLocationName", "Location_Name"],
    "type": ["MonitoringLocationTypeName", "Location_Type"],
    "lat": ["LatitudeMeasure", "Location_Latitude"],
    "lon": ["LongitudeMeasure", "Location_Longitude"],
    "org": ["OrganizationIdentifier", "Org_Identifier"],
}


def _get(row, names):
    for n in names:
        if n in row and row[n] not in (None, ""):
            return row[n]
    return None


def _session():
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    s = requests.Session()
    s.headers["User-Agent"] = "bloomwatch/0.3 (algal bloom monitoring)"
    s.mount("https://", HTTPAdapter(max_retries=Retry(total=4, backoff_factor=3,
                                                       status_forcelist=(429, 500, 502, 503, 504))))
    return s


def _csv(sess, url, params):
    r = sess.get(url, params=params, timeout=600)
    if r.status_code == 404:          # WQP answers 404 when nothing matches
        return []
    r.raise_for_status()
    return list(csv.DictReader(io.StringIO(r.content.decode("utf-8-sig", errors="replace"))))


LAKE_TYPES = re.compile(r"lake|reservoir|impoundment", re.I)


def stations(geom, buffer_deg=0.005):
    """Lake/reservoir monitoring locations within the outline (buffered), from both profiles.

    Streams, wells, springs and atmospheric sites on the shore are left out.
    """
    minx, miny, maxx, maxy = geom.buffer(buffer_deg).bounds
    bbox = f"{minx:.5f},{miny:.5f},{maxx:.5f},{maxy:.5f}"
    sess = _session()
    rows = _csv(sess, f"{WQP}/data/Station/search", {"bBox": bbox, "mimeType": "csv", "zip": "no"})
    try:
        rows += _csv(sess, f"{WQP}/wqx3/Station/search", {"bBox": bbox, "mimeType": "csv", "zip": "no"})
    except requests.HTTPError as e:
        print(f"WQX 3.0 station query failed ({e}); using legacy only", file=sys.stderr)
    area = geom.buffer(buffer_deg)
    out = {}
    for r in rows:
        sid = _get(r, SITE_COLS["site"])
        try:
            lat, lon = float(_get(r, SITE_COLS["lat"])), float(_get(r, SITE_COLS["lon"]))
        except (TypeError, ValueError):
            continue
        typ = _get(r, SITE_COLS["type"]) or ""
        if sid and area.contains(Point(lon, lat)) and LAKE_TYPES.search(typ):
            out[sid] = {"site": sid, "name": _get(r, SITE_COLS["name"]) or "", "lat": lat, "lon": lon,
                        "type": _get(r, SITE_COLS["type"]) or "", "org": _get(r, SITE_COLS["org"]) or ""}
    return list(out.values())


def results(site_ids, start=None):
    """Results at the given sites in the four groups, legacy + WQX 3.0, de-duplicated."""
    if not site_ids:
        return []
    sess = _session()
    raw = []
    for i in range(0, len(site_ids), 50):        # keep URLs a sensible length
        chunk = site_ids[i:i + 50]
        p = {"siteid": chunk, "mimeType": "csv", "zip": "no", "sampleMedia": "Water"}
        if start:
            p["startDateLo"] = start.strftime("%m-%d-%Y")
        raw += _csv(sess, f"{WQP}/data/Result/search", {**p, "dataProfile": "resultPhysChem"})
        try:
            raw += _csv(sess, f"{WQP}/wqx3/Result/search", {**p, "dataProfile": "basicPhysChem"})
        except requests.HTTPError as e:
            print(f"WQX 3.0 result query failed ({e}); using legacy only", file=sys.stderr)

    seen, out = set(), []
    for r in raw:
        name = _get(r, COLS["name"]) or ""
        group = next((g for g, rx in GROUPS if rx.search(name)), None)
        if not group:
            continue
        rec = {k: _get(r, v) for k, v in COLS.items()}
        rec["group"] = group
        try:
            rec["value"] = float(rec["value"])
        except (TypeError, ValueError):
            rec["value"] = None
        nd = (rec.get("detect") or "").lower()
        rec["nondetect"] = int("not detected" in nd or "below" in nd or "<" in str(rec.get("value") or ""))
        if rec["value"] is None and rec["nondetect"]:
            try:
                rec["value"] = float(rec.get("dql_value"))       # report the limit, flagged
            except (TypeError, ValueError):
                pass
        if rec["value"] is None:
            continue
        u = (rec.get("unit") or "").strip().lower()
        if u in UNITS:
            rec["unit"], factor = UNITS[u]
            rec["value"] = round(rec["value"] * factor, 6)
        rec["measure"] = standard_measure(group, name)
        key = (rec["site"], rec["date"], rec.get("time"), name.lower(), rec["value"], rec.get("depth"))
        if key in seen:
            continue
        seen.add(key)
        out.append(rec)
    out.sort(key=lambda r: (r["date"] or "", r["site"] or ""))
    return out


FIELDS = ["date", "time", "site", "group", "measure", "name", "value", "unit", "fraction", "depth", "depth_unit",
          "nondetect", "detect", "org", "provider", "activity_type"]


def fetch(geom, out_csv, sites_csv):
    st = stations(geom)
    print(f"WQP: {len(st)} monitoring locations in the lake", file=sys.stderr)
    with open(sites_csv, "w", newline="") as f:
        w = csv.DictWriter(f, ["site", "name", "type", "org", "lat", "lon"])
        w.writeheader()
        w.writerows(st)
    res = results([s["site"] for s in st])
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(res)
    counts = {}
    for r in res:
        counts[r["group"]] = counts.get(r["group"], 0) + 1
    print(f"WQP: {len(res)} results {counts}", file=sys.stderr)
    return st, res
