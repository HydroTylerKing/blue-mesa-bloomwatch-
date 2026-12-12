"""Offline tests: python -m pytest tests/"""

import json
import os

import numpy as np
import pytest
from shapely.geometry import box, mapping

from bloomseg.s2io import Scene
from bloomwatch import analyze, archive as A, lakes as L, report

HERE = os.path.dirname(__file__)


# ----------------------------------------------------------------------------- lakes
def test_parse_query():
    assert L.parse_query("Lake Cascade, ID") == ("Lake Cascade", "ID")
    assert L.parse_query("Clear Lake, California") == ("Clear Lake", "CA")
    assert L.parse_query("Utah Lake") == ("Utah Lake", None)
    assert L.parse_query("Lake of the Woods, MN") == ("Lake of the Woods", "MN")


class FakeResp:
    def __init__(self, data):
        self._d = data

    def json(self):
        return self._d

    def raise_for_status(self):
        pass


def _feat(name, gnis, bounds, ftype=436, oid=0):
    x0, y0, x1, y1 = bounds
    ring = [[x0, y0], [x0, y1], [x1, y1], [x1, y0], [x0, y0]]      # clockwise = outer (Esri)
    from bloomwatch.lakes import geodesic_area_km2
    return {"attributes": {"OBJECTID": oid, "GNIS_NAME": name, "GNIS_ID": gnis, "FTYPE": ftype,
                           "AREASQKM": geodesic_area_km2(box(*bounds))},
            "geometry": {"rings": [ring]}}


LAKE = [_feat("Lake Cascade", "396000", (-116.15, 44.50, -116.05, 44.60), oid=1),
        _feat("Lake Cascade", "396000", (-116.15, 44.60, -116.05, 44.72), oid=2)]   # two pieces


def test_search_exact_name_then_outline(monkeypatch):
    calls = []

    def fake_get(self, url, params=None, timeout=None):
        if url == L.NHD_SERVICE:
            return FakeResp({"layers": [{"id": 3, "name": "Flowline"}, {"id": 12, "name": "Waterbody - Large Scale"}]})
        calls.append(params)
        assert url.endswith("/12/query")
        assert "geometry" not in params                      # state filtered client-side
        if params["where"].startswith("UPPER(GNIS_NAME) = 'LAKE CASCADE'"):
            return FakeResp({"features": LAKE + [_feat("Lake Cascade", "999", (-71.5, 44.0, -71.4, 44.05), oid=3)]})
        return FakeResp({"features": []})

    monkeypatch.setattr("requests.Session.get", fake_get)
    out = L.search("Lake Cascade, ID")
    assert len(calls) == 1                                   # exact hit in ID: no further queries
    assert [w.name for w in out] == ["Lake Cascade"]           # the NH namesake is dropped
    assert out[0].gnis_id == "396000" and out[0].area_km2 > 150 and out[0].states == ["ID"]
    full = L.fetch_outline(out[0])
    assert full.source == "NHD" and abs(full.area_km2 - out[0].area_km2) < 1
    assert calls[-1]["maxAllowableOffset"] == 0.0001


def test_search_falls_back_to_like(monkeypatch):
    wheres = []

    def fake_get(self, url, params=None, timeout=None):
        if url == L.NHD_SERVICE:
            return FakeResp({"layers": [{"id": 12, "name": "Waterbody - Large Scale"}]})
        wheres.append(params["where"])
        if "LIKE" in params["where"]:
            return FakeResp({"features": LAKE + [_feat("Little Cascade Lake", "222", (-114.9, 44.0, -114.85, 44.03), 390, 4)]})
        return FakeResp({"features": []})

    monkeypatch.setattr("requests.Session.get", fake_get)
    out = L.search("Cascade Reservoir, ID")
    assert any("LIKE '%CASCADE%'" in w for w in wheres)
    assert [w.name for w in out] == ["Lake Cascade", "Little Cascade Lake"]


def test_waterbody_from_geojson():
    wb = L.Waterbody.from_geojson(os.path.join(HERE, "lake_cascade_traced.geojson"))
    assert 80 < wb.area_km2 < 110 and wb.states == ["ID"]


# ----------------------------------------------------------------------------- archive
def test_tiles_and_grid():
    g = box(-116.15, 44.48, -116.05, 44.72)
    assert A.tiles_for(g) == ["T11TNK"]
    assert len(A.tiles_for(box(-122.05, 42.22, -121.75, 42.58))) == 4
    grid = A.make_grid(g)
    assert grid.crs == "EPSG:32611" and grid.transform.a == 20
    m = A.lake_mask(g, grid)
    assert abs(m.sum() * grid.pixel_km2 - L.geodesic_area_km2(g)) / L.geodesic_area_km2(g) < 0.03
    assert A.Grid.from_json(json.loads(json.dumps(grid.to_json()))).shape == grid.shape


def test_decode_flags():
    raw = np.array([[0, 10000, 50000, 20000], [160000, -32768, 40000, 40000]], np.int32)
    blue = np.array([[100, 100, 2000, 100], [100, 100, 2000, 300]])
    scl = A.decode_flags(raw, blue)
    assert scl.tolist() == [[6, 4, 9, 9], [0, 0, 9, 6]]
    # high-TOA over dark (land) pixels is not cloud
    assert A.decode_flags(np.array([[50000]]), np.array([[300]]))[0, 0] == 4


def test_scene_regex():
    k = "version_01/T11TNK/S2B_MSIAQR_20220622T182919_N0510_R027_T11TNK_20240702T105924_B04.tif"
    m = A.SCENE_RE.search(k)
    assert m.group(2) == "20220622" and m.group(5) == "11TNK"


# ----------------------------------------------------------------------------- analysis
def _scene(kind="bloom", n=60):
    """A square lake in land. kind: clear, bloom, haze, dark."""
    spectra = {
        "land": [0.04, 0.07, 0.05, 0.12, 0.30, 0.18],
        "clear": [0.015, 0.02, 0.012, 0.008, 0.004, 0.002],
        "bloom": [0.015, 0.04, 0.02, 0.04, 0.012, 0.003],
        "haze": [0.06, 0.07, 0.06, 0.06, 0.07, 0.02],
        "dark": [0.006, 0.005, 0.002, 0.003, 0.001, 0.0005],
    }
    lake = np.zeros((n, n), bool)
    lake[10:50, 10:50] = True
    names = ["B02", "B03", "B04", "B05", "B08", "B11"]
    bands = {}
    for i, b in enumerate(names):
        a = np.full((n, n), spectra["land"][i], np.float32)
        a[lake] = spectra["clear"][i]
        if kind == "bloom":
            a[10:30, 10:50] = spectra["bloom"][i]           # half the lake
        elif kind in ("haze", "dark"):
            a[lake] = spectra[kind][i]
        bands[b] = a
    scl = np.where(lake, 6, 4).astype(np.uint8)
    return Scene(bands=bands, scl=scl, profile={}), lake


@pytest.mark.parametrize("kind,usable,lo,hi", [
    ("clear", 1, 0, 1), ("bloom", 1, 45, 56), ("haze", 0, 0, 100), ("dark", 1, 0, 1)])
def test_metrics(kind, usable, lo, hi):
    s, lake = _scene(kind)
    row, cls, _ = analyze.metrics(s, analyze.analysis_mask(lake), 0.0004, analyze.Settings())
    assert row["usable"] == usable, row
    if usable:
        assert lo <= row["index_bloom_pct"] <= hi, row
    else:
        assert row["reason"].startswith("haze")


def test_cloud_makes_unusable():
    s, lake = _scene("bloom")
    s.scl[10:40, 10:50] = 9
    row, cls, _ = analyze.metrics(s, lake, 0.0004, analyze.Settings())
    assert row["usable"] == 0 and row["reason"] == "cloud/ice" and (cls == 255).any()


def test_summary_and_outputs(tmp_path):
    rows = [{"date": f"202{y}-0{m}-15", "satellite": "S2A", "year": 2020 + y, "month": m, "usable": 1,
             "reason": "", "visible_pct": 100.0, "visible_water_km2": 10.0, "index_bloom_km2": float(m),
             "index_bloom_pct": 10.0 * m, "sam_bloom_km2": None, "sam_bloom_pct": None, "ndci_median": 0.0,
             "haze_blue": 0.01, "scum_only_pct": 0.0} for y in (2, 3) for m in (6, 7, 8)]
    rows.append(dict(rows[0], date="2023-09-01", usable=0, reason="cloud/ice"))
    s = report.summarize(rows)
    assert s["usable"] == 6 and s["excluded"] == {"cloud/ice": 1}
    assert s["years"][0]["mean_bloom_pct"] == 70.0 and s["peak"]["index_bloom_km2"] == 8.0
    report.figure(rows, s, "test", str(tmp_path / "f.png"))
    wb = L.Waterbody.from_bbox((-116.1, 44.5, -116.0, 44.6), "Test")
    report.dashboard_json(rows, wb, analyze.Settings(), str(tmp_path / "d.json"))
    d = json.load(open(tmp_path / "d.json"))
    assert len(d["rows"]) == 7 and d["meta"][0]["type"] == "code"
