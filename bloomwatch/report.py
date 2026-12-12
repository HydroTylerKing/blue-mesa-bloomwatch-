"""Summaries, a figure and a dashboard data file from a lake's timeseries.csv."""

from __future__ import annotations

import csv
import datetime as dt
import inspect
import json
import os
from collections import defaultdict
from statistics import mean, median


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load_rows(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            d = dt.date.fromisoformat(r["date"])
            row = {k: _num(v) if k not in ("date", "satellite", "tiles", "reason", "method") else v for k, v in r.items()}
            row.update(date=r["date"], year=d.year, month=d.month, usable=int(float(r["usable"] or 0)))
            _headline(row)
            rows.append(row)
    return rows


def _headline(row):
    """Headline bloom measure: modeled chl >= lower level (or scum) when the chlorophyll
    model ran, else the NDCI/FAI index."""
    if "bloom_pct" not in row:
        rf = row.get("method") == "rf-chl"
        row["bloom_pct"] = row.get("elevated_pct") if rf else row.get("index_bloom_pct")
        row["bloom_km2"] = row.get("elevated_km2") if rf else row.get("index_bloom_km2")
    return row


def summarize(rows, season=(6, 10)):
    """Per-year stats over usable scenes in the bloom season (default June-October)."""
    rows = [_headline(r) for r in rows]
    u = [r for r in rows if r["usable"]]
    by_year = defaultdict(list)
    for r in u:
        if season[0] <= r["month"] <= season[1]:
            by_year[r["year"]].append(r)
    years = []
    for y, rs in sorted(by_year.items()):
        pk = max(rs, key=lambda r: r["bloom_km2"] or 0)
        sam = [r["sam_bloom_pct"] for r in rs if r["sam_bloom_pct"] is not None]
        years.append({
            "year": y, "scenes": len(rs),
            "mean_bloom_pct": round(mean(r["bloom_pct"] for r in rs), 1),
            "median_bloom_pct": round(median(r["bloom_pct"] for r in rs), 1),
            "peak_bloom_km2": pk["bloom_km2"], "peak_bloom_pct": pk["bloom_pct"], "peak_date": pk["date"],
            "scenes_over_25pct": sum(1 for r in rs if (r["bloom_pct"] or 0) >= 25),
            "mean_bloom25_pct": round(mean(r.get("bloom25_pct") or 0 for r in rs), 1),
            "sam_mean_pct": round(mean(sam), 1) if sam else None,
        })
    pk = max(u, key=lambda r: r["bloom_km2"] or 0) if u else None
    months = defaultdict(list)
    for r in u:
        months[r["month"]].append(r["bloom_pct"])
    reasons = defaultdict(int)
    for r in rows:
        if not r["usable"]:
            reasons[r["reason"] or "unknown"] += 1
    return {
        "acquisitions": len(rows), "usable": len(u), "excluded": dict(reasons),
        "first_date": rows[0]["date"] if rows else None, "last_date": rows[-1]["date"] if rows else None,
        "peak": {k: pk.get(k) for k in ("date", "bloom_km2", "bloom_pct", "bloom25_pct", "visible_pct")} if pk else None,
        "monthly_median_bloom_pct": {m: round(median(v), 1) for m, v in sorted(months.items())},
        "years": years,
    }


def figure(rows, summary, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    u = [_headline(r) for r in rows if r["usable"]]
    blue, orange, grey = "#2a6fdb", "#e07b1f", "#9aa0a6"
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 7.5), gridspec_kw={"height_ratios": [3, 2]})
    d = [dt.date.fromisoformat(r["date"]) for r in u]
    a1.scatter(d, [r["bloom_pct"] for r in u], s=14, color=blue, label="Chl a ≥ 10 µg/L or scum", zorder=3)
    b25 = [(x, r.get("bloom25_pct")) for x, r in zip(d, u) if r.get("bloom25_pct") is not None]
    if b25:
        a1.scatter([x for x, _ in b25], [y for _, y in b25], s=14, color="#1f6e35", label="Chl a ≥ 25 µg/L or scum", zorder=4)
    sam = [(x, r["sam_bloom_pct"]) for x, r in zip(d, u) if r["sam_bloom_pct"] is not None]
    if sam:
        a1.scatter([x for x, _ in sam], [y for _, y in sam], s=14, facecolors="none", edgecolors=orange,
                   label="SAM2 model", zorder=2)
    a1.set_ylim(0, 100)
    a1.set_ylabel("Bloom, % of visible lake")
    span_days = (max(d) - min(d)).days if d else 0
    if span_days < 730:
        a1.xaxis.set_major_locator(mdates.MonthLocator())
        a1.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y" if span_days > 300 else "%b"))
    else:
        a1.xaxis.set_major_locator(mdates.YearLocator())
        a1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    a1.grid(axis="y", color="#e5e5e5")
    a1.legend(frameon=False, loc="upper left")
    a1.set_title(title, loc="left", fontsize=13)
    ys = summary["years"]
    if len(ys) >= 2:
        x = [y["year"] for y in ys]
        a2.bar(x, [y["mean_bloom_pct"] for y in ys], color=blue, width=0.6, label="≥ 10 µg/L, Jun–Oct mean")
        sm = [(y["year"], y["sam_mean_pct"]) for y in ys if y["sam_mean_pct"] is not None]
        if sm:
            a2.scatter([a for a, _ in sm], [b for _, b in sm], color=orange, zorder=3, label="SAM2, Jun–Oct mean")
        top = max([y["mean_bloom_pct"] for y in ys] + [b for _, b in sm] + [1])
        for y in ys:
            a2.text(y["year"], y["mean_bloom_pct"] + top * 0.02, f"n={y['scenes']}", ha="center", va="bottom",
                    fontsize=7, color=grey)
        a2.set_xticks(x)
        a2.set_xlim(min(x) - 0.6, max(x) + 0.6)
        a2.set_ylim(0, top * 1.15)
        a2.set_ylabel("Jun–Oct mean bloom %")
    else:
        mm = summary["monthly_median_bloom_pct"]
        x = [int(m) for m in mm]
        a2.bar(x, list(mm.values()), color=blue, width=0.6, label="≥ 10 µg/L, median by month")
        a2.set_xticks(range(1, 13))
        a2.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
        a2.set_xlim(0.4, 12.6)
        a2.set_ylabel("Median bloom %")
    a2.set_axisbelow(True)
    a2.grid(axis="y", color="#e5e5e5")
    a2.legend(frameon=False, loc="upper left", fontsize=8)
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.005, f"USGS Sentinel-2 ACOLITE-DSF aquatic reflectance. {summary['usable']} of "
             f"{summary['acquisitions']} acquisitions usable (cloud, ice, haze and smoke screened).",
             fontsize=8, color=grey)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def dashboard_json(rows, wb, settings, path):
    """{rows, meta}: the format the Data-dashboard template reads."""
    from . import analyze
    out_rows = []
    for r in map(_headline, rows):
        out_rows.append({
            "date": r["date"], "year": r["year"], "month": r["month"], "satellite": r["satellite"],
            "usable": r["usable"], "reason": r["reason"], "visible_pct": r["visible_pct"],
            "visible_water_km2": r["visible_water_km2"], "index_bloom_km2": r["bloom_km2"],
            "index_bloom_pct": r["bloom_pct"], "sam_bloom_km2": r["sam_bloom_km2"],
            "sam_bloom_pct": r["sam_bloom_pct"], "ndci_median": r["ndci_median"],
            "haze_blue": r["haze_blue"], "scum_only_pct": r["scum_only_pct"],
            "bloom_pct": r["bloom_pct"], "bloom_km2": r["bloom_km2"],
            "elevated_pct": r.get("elevated_pct"), "elevated_km2": r.get("elevated_km2"),
            "bloom25_pct": r.get("bloom25_pct"), "bloom25_km2": r.get("bloom25_km2"),
            "scum_pct": r.get("scum_pct"), "scum_km2": r.get("scum_km2"),
            "chl_median": r.get("chl_median"), "chl_p90": r.get("chl_p90"), "method": r.get("method"),
        })
    meta = [
        {"label": "analyze.py", "value": inspect.getsource(analyze), "type": "code", "lang": "python"},
        {"label": "Waterbody", "value": f"{wb.name} ({', '.join(wb.states)}), {wb.area_km2:,.2f} km2, "
                                         f"outline from {wb.source} {wb.gnis_id}".strip()},
        {"label": "Imagery", "value": "USGS Sentinel-2 ACOLITE-DSF aquatic reflectance, s3://usgs-wma-sentinel-2-aqr-acolite-dsf"},
        {"label": "Settings", "value": json.dumps(vars(settings))},
    ]
    with open(path, "w") as f:
        json.dump({"rows": out_rows, "meta": meta}, f, allow_nan=False)


def write_all(ws, settings):
    rows = load_rows(ws.csv)
    s = summarize(rows)
    s["waterbody"] = ws.wb.to_geojson()["properties"]
    with open(os.path.join(ws.results, "summary.json"), "w") as f:
        json.dump(s, f, indent=2)
    title = f"{ws.wb.name}{', ' + ws.wb.states[0] if ws.wb.states else ''}: algal bloom extent from Sentinel-2"
    if rows:
        figure(rows, s, title, os.path.join(ws.results, "bloom_timeseries.png"))
    dashboard_json(rows, ws.wb, settings, os.path.join(ws.results, "dashboard.json"))
    return s
