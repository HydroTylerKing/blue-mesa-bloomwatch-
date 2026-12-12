"""Find a waterbody's outline by name in the USGS National Hydrography Dataset (NHD).

The NHD map service at hydro.nationalmap.gov holds an outline for every named
lake, pond and reservoir in the US. A query takes a name and, optionally, a
state; results are grouped by GNIS id so a lake stored in several pieces comes
back as one outline.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import requests
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union

NHD_SERVICE = "https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer"
USER_AGENT = "bloomwatch/0.2 (algal bloom monitoring)"

# Approximate state extents (lon/lat), used only to narrow a name search.
STATE_BBOX = {
    "AL": (-88.47, 30.22, -84.89, 35.01), "AZ": (-114.82, 31.33, -109.04, 37.00),
    "AR": (-94.62, 33.00, -89.64, 36.50), "CA": (-124.41, 32.53, -114.13, 42.01),
    "CO": (-109.06, 36.99, -102.04, 41.00), "CT": (-73.73, 40.98, -71.79, 42.05),
    "DE": (-75.79, 38.45, -75.05, 39.84), "DC": (-77.12, 38.79, -76.91, 38.99),
    "FL": (-87.63, 24.52, -80.03, 31.00), "GA": (-85.61, 30.36, -80.84, 35.00),
    "ID": (-117.24, 41.99, -111.04, 49.00), "IL": (-91.51, 36.97, -87.49, 42.51),
    "IN": (-88.10, 37.77, -84.78, 41.76), "IA": (-96.64, 40.38, -90.14, 43.50),
    "KS": (-102.05, 36.99, -94.59, 40.00), "KY": (-89.57, 36.50, -81.96, 39.15),
    "LA": (-94.04, 28.93, -88.82, 33.02), "ME": (-71.08, 43.06, -66.95, 47.46),
    "MD": (-79.49, 37.91, -75.05, 39.72), "MA": (-73.51, 41.24, -69.93, 42.89),
    "MI": (-90.42, 41.70, -82.41, 48.31), "MN": (-97.24, 43.50, -89.49, 49.38),
    "MS": (-91.66, 30.17, -88.10, 35.00), "MO": (-95.77, 35.99, -89.10, 40.61),
    "MT": (-116.05, 44.36, -104.04, 49.00), "NE": (-104.05, 40.00, -95.31, 43.00),
    "NV": (-120.01, 35.00, -114.04, 42.00), "NH": (-72.56, 42.70, -70.61, 45.31),
    "NJ": (-75.56, 38.93, -73.89, 41.36), "NM": (-109.05, 31.33, -103.00, 37.00),
    "NY": (-79.76, 40.50, -71.86, 45.02), "NC": (-84.32, 33.84, -75.46, 36.59),
    "ND": (-104.05, 45.94, -96.55, 49.00), "OH": (-84.82, 38.40, -80.52, 41.98),
    "OK": (-103.00, 33.62, -94.43, 37.00), "OR": (-124.57, 41.99, -116.46, 46.29),
    "PA": (-80.52, 39.72, -74.69, 42.27), "RI": (-71.91, 41.15, -71.12, 42.02),
    "SC": (-83.35, 32.03, -78.54, 35.22), "SD": (-104.06, 42.48, -96.44, 45.95),
    "TN": (-90.31, 34.98, -81.65, 36.68), "TX": (-106.65, 25.84, -93.51, 36.50),
    "UT": (-114.05, 37.00, -109.04, 42.00), "VT": (-73.44, 42.73, -71.46, 45.02),
    "VA": (-83.68, 36.54, -75.24, 39.47), "WA": (-124.85, 45.54, -116.92, 49.00),
    "WV": (-82.64, 37.20, -77.72, 40.64), "WI": (-92.89, 42.49, -86.25, 47.31),
    "WY": (-111.06, 40.99, -104.05, 45.01),
}
STATE_NAMES = {
    "alabama": "AL", "arizona": "AZ", "arkansas": "AR", "california": "CA", "colorado": "CO",
    "connecticut": "CT", "delaware": "DE", "district of columbia": "DC", "florida": "FL",
    "georgia": "GA", "idaho": "ID", "illinois": "IL", "indiana": "IN", "iowa": "IA",
    "kansas": "KS", "kentucky": "KY", "louisiana": "LA", "maine": "ME", "maryland": "MD",
    "massachusetts": "MA", "michigan": "MI", "minnesota": "MN", "mississippi": "MS",
    "missouri": "MO", "montana": "MT", "nebraska": "NE", "nevada": "NV", "new hampshire": "NH",
    "new jersey": "NJ", "new mexico": "NM", "new york": "NY", "north carolina": "NC",
    "north dakota": "ND", "ohio": "OH", "oklahoma": "OK", "oregon": "OR", "pennsylvania": "PA",
    "rhode island": "RI", "south carolina": "SC", "south dakota": "SD", "tennessee": "TN",
    "texas": "TX", "utah": "UT", "vermont": "VT", "virginia": "VA", "washington": "WA",
    "west virginia": "WV", "wisconsin": "WI", "wyoming": "WY",
}
GENERIC = {"lake", "lakes", "reservoir", "pond", "the", "of", "res", "lk"}


@dataclass
class Waterbody:
    name: str
    geometry: object                 # shapely geometry, lon/lat
    area_km2: float
    gnis_id: str = ""
    ftype: str = ""
    states: list[str] = field(default_factory=list)
    source: str = "NHD"

    @property
    def slug(self):
        s = re.sub(r"[^a-z0-9]+", "-", self.name.lower()).strip("-")
        st = "-".join(self.states[:1]).lower()
        return f"{s}-{st}" if st else s

    def to_geojson(self):
        return {"type": "Feature", "geometry": mapping(self.geometry),
                "properties": {"name": self.name, "area_km2": self.area_km2, "gnis_id": self.gnis_id,
                               "ftype": self.ftype, "states": self.states, "source": self.source}}

    @classmethod
    def from_geojson(cls, path, name=None):
        with open(path) as f:
            gj = json.load(f)
        feats = gj["features"] if gj.get("type") == "FeatureCollection" else [gj]
        geom = unary_union([shape(f["geometry"]) for f in feats])
        props = feats[0].get("properties") or {}
        return cls(name=name or props.get("name") or "waterbody", geometry=geom,
                   area_km2=props.get("area_km2") or geodesic_area_km2(geom),
                   gnis_id=str(props.get("gnis_id") or ""), states=states_for(geom),
                   source=props.get("source", "file"))

    @classmethod
    def from_bbox(cls, bbox, name="waterbody"):
        geom = box(*bbox)
        return cls(name=name, geometry=geom, area_km2=geodesic_area_km2(geom),
                   states=states_for(geom), source="bbox")


def geodesic_area_km2(geom):
    from pyproj import Geod
    return abs(Geod(ellps="WGS84").geometry_area_perimeter(geom)[0]) / 1e6


def states_for(geom):
    c = geom.representative_point()
    return [s for s, b in STATE_BBOX.items() if b[0] <= c.x <= b[2] and b[1] <= c.y <= b[3]]


def parse_query(q: str):
    """'Lake Cascade, ID' -> ('Lake Cascade', 'ID')."""
    state = None
    parts = [p.strip() for p in q.split(",")]
    if len(parts) > 1:
        tail = parts[-1].lower()
        if tail.upper() in STATE_BBOX:
            state, parts = tail.upper(), parts[:-1]
        elif tail in STATE_NAMES:
            state, parts = STATE_NAMES[tail], parts[:-1]
    return ", ".join(parts), state


def _session():
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    retry = Retry(total=4, connect=4, read=3, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=("GET",))
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


def _waterbody_layer(sess):
    """Find the large-scale waterbody layer id (layer numbers change between releases)."""
    info = sess.get(NHD_SERVICE, params={"f": "json"}, timeout=60).json()
    layers = info.get("layers", [])
    for want in ("waterbody - large scale", "waterbody"):
        for l in layers:
            if want in l["name"].lower() and not l.get("subLayerIds"):
                return l["id"]
    raise RuntimeError("No waterbody layer found in the NHD service")


def _esri_to_shape(g):
    """Esri JSON polygon -> shapely, outer rings only (good enough to locate a lake)."""
    from shapely.geometry import Polygon
    polys = []
    for ring in g.get("rings", []):
        if len(ring) >= 4:
            p = Polygon(ring)
            if not p.exterior.is_ccw:          # Esri: clockwise = outer ring
                polys.append(p.buffer(0))
    return unary_union(polys) if polys else None


def _query(sess, layer, where, envelope=None, generalized=True, offset_deg=0.003):
    """All features matching `where`, following the service's paging."""
    params = {"where": where, "outFields": "OBJECTID,GNIS_NAME,GNIS_ID,AREASQKM,FTYPE", "returnGeometry": "true",
              "outSR": 4326, "f": "json", "resultRecordCount": 2000}
    if generalized:
        params.update(maxAllowableOffset=offset_deg, geometryPrecision=4 if offset_deg >= 0.001 else 6)
    if envelope:
        params.update(geometry=json.dumps({**envelope, "spatialReference": {"wkid": 4326}}),
                      geometryType="esriGeometryEnvelope", inSR=4326, spatialRel="esriSpatialRelIntersects")
    feats, offset = [], 0
    while True:
        r = sess.get(f"{NHD_SERVICE}/{layer}/query", params={**params, "resultOffset": offset}, timeout=180)
        r.raise_for_status()
        d = r.json()
        if "error" in d:
            raise RuntimeError(f"NHD query failed: {d['error']}")
        page = d.get("features", [])
        feats += page
        if not d.get("exceededTransferLimit") or not page:
            return feats
        offset += len(page)


def _sql(s):
    return s.upper().replace("'", "''")


def search(query: str, state: str | None = None, limit: int = 10, min_area_km2: float = 0.05):
    """Waterbodies whose name matches, best first: exact name, then size.

    Outlines returned here are simplified (for ranking and locating). Call
    fetch_outline() on the one you use to get its full-detail outline.
    """
    name, st = parse_query(query)
    state = (state or st or "").upper() or None
    tokens = [t for t in re.findall(r"[a-z0-9']+", name.lower()) if t not in GENERIC] or \
        re.findall(r"[a-z0-9']+", name.lower())
    if not tokens:
        raise ValueError("Give a lake name, e.g. 'Lake Cascade, ID'")
    envelope = None
    if state:
        b, pad = STATE_BBOX[state], 0.25
        envelope = {"xmin": b[0] - pad, "ymin": b[1] - pad, "xmax": b[2] + pad, "ymax": b[3] + pad}

    import sys
    print(f"Searching USGS NHD for {name!r}{' in ' + state if state else ''} "
          "(the service can take a minute or more when busy)...", file=sys.stderr, flush=True)
    sess = _session()
    layer = _waterbody_layer(sess)
    area = f" AND AREASQKM >= {min_area_km2 / 4}"            # pieces of a lake can be small
    # The service answers a single exact name in seconds but is slow on IN (...),
    # LIKE, a spatial filter or a GNIS id. So try exact names one at a time,
    # stopping at the first that matches (in the state, if one was given).
    variants = [name]
    core = " ".join(tokens)
    for v in (f"lake {core}", f"{core} lake", f"{core} reservoir", core):
        if v.lower() != name.lower() and v not in variants:
            variants.append(v)

    def in_state(fs):
        if not state:
            return bool(fs)
        return any(state in states_for(g) for g in
                   filter(None, (_esri_to_shape(f.get("geometry") or {}) for f in fs)))

    feats = []
    for v in variants:
        fs = _query(sess, layer, f"UPPER(GNIS_NAME) = '{_sql(v)}'" + area)
        feats += fs
        if in_state(fs) and len({f["attributes"].get("GNIS_ID") for f in feats}) >= 1:
            if v == name or len(feats) >= limit:
                break
    if not in_state(feats):
        log_slow = "searching names containing " + ", ".join(tokens) + " (slower)..."
        import sys
        print(log_slow, file=sys.stderr, flush=True)
        like = " AND ".join(f"UPPER(GNIS_NAME) LIKE '%{_sql(t)}%'" for t in tokens)
        feats = _query(sess, layer, like + area)
    variants = {v.lower() for v in variants}

    groups = {}
    for f in feats:
        a = {k.upper(): v for k, v in f["attributes"].items()}
        key = a.get("GNIS_ID") or a.get("GNIS_NAME")
        g = groups.setdefault(key, {"name": a.get("GNIS_NAME") or "", "geoms": [], "area": 0.0,
                                    "ftype": a.get("FTYPE"), "gnis_id": a.get("GNIS_ID") or "", "seen": set()})
        sig = (a.get("AREASQKM"), json.dumps(f.get("geometry"))[:200])
        if sig in g["seen"]:                     # same piece from both queries
            continue
        g["seen"].add(sig)
        g["area"] += a.get("AREASQKM") or 0.0
        geom = _esri_to_shape(f.get("geometry") or {})
        if geom is not None:
            g["geoms"].append(geom)

    out = []
    for g in groups.values():
        if g["area"] < min_area_km2 or not g["geoms"]:
            continue
        geom = unary_union(g["geoms"])
        wb = Waterbody(name=g["name"], geometry=geom, area_km2=round(g["area"], 3), gnis_id=str(g["gnis_id"]),
                       ftype=FTYPES.get(g["ftype"], str(g["ftype"] or "")), states=states_for(geom),
                       source="NHD (simplified)")
        if state and state not in wb.states:
            continue
        out.append(wb)
    want = name.lower().strip()
    out.sort(key=lambda w: (w.name.lower() != want, w.name.lower() not in variants, -w.area_km2))
    return out[:limit]


def fetch_outline(wb: Waterbody) -> Waterbody:
    """Replace a search result's simplified outline with NHD's full-detail one."""
    if not wb.gnis_id or not wb.source.startswith("NHD"):
        return wb
    import sys
    print(f"Downloading the outline of {wb.name} (GNIS {wb.gnis_id})...", file=sys.stderr, flush=True)
    sess = _session()
    layer = _waterbody_layer(sess)
    # Query by exact name (fast) and keep this lake's pieces by GNIS id.
    feats = [f for f in _query(sess, layer, f"UPPER(GNIS_NAME) = '{_sql(wb.name)}'",
                                 offset_deg=0.0001)   # ~10 m: well under a 20 m pixel, and fast
             if str(f["attributes"].get("GNIS_ID") or "") == wb.gnis_id]
    from shapely.geometry import Polygon
    polys = []
    for f in feats:
        rings = (f.get("geometry") or {}).get("rings", [])
        outers = [Polygon(r) for r in rings if len(r) >= 4 and not Polygon(r).exterior.is_ccw]
        holes = [Polygon(r) for r in rings if len(r) >= 4 and Polygon(r).exterior.is_ccw]
        if outers:
            p = unary_union([o.buffer(0) for o in outers])
            if holes:
                p = p.difference(unary_union([h.buffer(0) for h in holes]))   # islands
            polys.append(p)
    if not polys:
        return wb
    geom = unary_union(polys)
    return Waterbody(name=wb.name, geometry=geom, area_km2=round(geodesic_area_km2(geom), 3),
                     gnis_id=wb.gnis_id, ftype=wb.ftype, states=wb.states, source="NHD")


FTYPES = {390: "Lake/Pond", 436: "Reservoir", 361: "Playa", 378: "Ice Mass", 466: "Swamp/Marsh",
          493: "Estuary", "390": "Lake/Pond", "436": "Reservoir"}
