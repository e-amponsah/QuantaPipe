"""Pipeline corridor: EIA natural-gas transmission routes cut into fixed-length segments, with the
public attributes each segment can honestly carry.

Corridor: San Joaquin Valley, California (fastest land subsidence in the US; crossed by the PG&E
"California Gas Transmission" and SoCalGas transmission systems). Routes: EIA U.S. Energy Atlas
"Natural Gas Interstate and Intrastate Pipelines" (public ArcGIS feature service), queried for the
corridor bounding box only.

What is public per segment: route geometry, operator, interstate/intrastate, location (and hence
InSAR ground motion, src/insar). What is NOT public per segment: grade, vintage, wall thickness,
MAOP (US pipeline attribute data, NPMS, is restricted to operators and officials). Those enter as
the operator's reported state-level mileage distributions (PHMSA annual report Parts J/K/H), i.e.
priors, labelled as such, until an operator supplies its own records (the startup's data partnership).

Usage:  python -m src.data.corridor build
"""
from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, MultiLineString
from shapely.ops import substring

from . import phmsa, steel

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "eia"
PROCESSED = ROOT / "data" / "processed"
EIA_SERVICE = ("https://services2.arcgis.com/FiaPA4ga0iQKduv3/arcgis/rest/services/"
               "Natural_Gas_Interstate_and_Intrastate_Pipelines_1/FeatureServer/0/query")
BBOX = (-120.6, 35.5, -118.9, 37.0)          # lon_min, lat_min, lon_max, lat_max
CRS_METRIC = "EPSG:3310"                     # California Albers (metres)
SEGMENT_M = 1000.0
INCIDENT_BUFFER_M = 1000.0
# EIA operator name -> PHMSA operator ID (PHMSA annual report, California)
OPERATORS = {"California Gas Transmission Co": (15007, "PACIFIC GAS & ELECTRIC CO"),
             "Southern California Gas Co": (18484, "SOUTHERN CALIFORNIA GAS CO")}


def fetch_routes(bbox=BBOX, out: Path = RAW / "pipelines_sjv.geojson") -> Path:
    if out.exists():
        return out
    q = dict(where="1=1", geometry=",".join(map(str, bbox)), geometryType="esriGeometryEnvelope", inSR=4326,
             spatialRel="esriSpatialRelIntersects", outFields="*", outSR=4326, f="geojson")
    out.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(EIA_SERVICE + "?" + urllib.parse.urlencode(q), timeout=120) as r:
        out.write_bytes(r.read())
    return out


def _parts(geom):
    return list(geom.geoms) if isinstance(geom, MultiLineString) else [geom]


def segments(routes: gpd.GeoDataFrame, length_m: float = SEGMENT_M, bbox=BBOX) -> gpd.GeoDataFrame:
    """Cut every route (clipped to the corridor box) into pieces of `length_m` (the last piece of a
    line keeps the remainder if it is at least half a segment, else it joins the previous one)."""
    from shapely.geometry import box
    r = routes.clip(box(*bbox)).to_crs(CRS_METRIC)
    rows = []
    for i, row in r.reset_index(drop=True).iterrows():
        for p, line in enumerate(_parts(row.geometry)):
            if not isinstance(line, LineString) or line.length < 0.5 * length_m:
                continue
            n = max(1, int(round(line.length / length_m)))
            edges = np.linspace(0.0, line.length, n + 1)
            for k in range(n):
                rows.append(dict(route=int(row.get("FID", i)), part=p, k=k, operator=row["Operator"],
                                 pipe_type=row["TYPEPIPE"], status=row.get("Status"),
                                 geometry=substring(line, edges[k], edges[k + 1])))
    seg = gpd.GeoDataFrame(rows, crs=CRS_METRIC)
    seg["segment_id"] = [f"R{a}_{b}_{c:03d}" for a, b, c in zip(seg.route, seg.part, seg.k)]
    seg["length_m"] = seg.length
    mid = seg.geometry.interpolate(0.5, normalized=True)
    ll = gpd.GeoSeries(mid, crs=CRS_METRIC).to_crs(4326)
    seg["lon"], seg["lat"] = ll.x.values, ll.y.values
    return seg


def attach_incidents(seg: gpd.GeoDataFrame, buffer_m: float = INCIDENT_BUFFER_M) -> gpd.GeoDataFrame:
    inc = phmsa.incidents().dropna(subset=["lat", "lon"])
    inc = gpd.GeoDataFrame(inc, geometry=gpd.points_from_xy(inc.lon, inc.lat), crs=4326).to_crs(CRS_METRIC)
    buf = seg[["segment_id", "geometry"]].copy()
    buf["geometry"] = buf.buffer(buffer_m)
    j = gpd.sjoin(inc, buf, predicate="within")
    agg = j.groupby("segment_id").agg(incidents_2010_on=("report_number", "nunique"),
                                      incident_causes=("cause", lambda s: "; ".join(sorted(set(s)))))
    out = seg.merge(agg, on="segment_id", how="left")
    out["incidents_2010_on"] = out["incidents_2010_on"].fillna(0).astype(int)
    return out


def operator_priors() -> dict:
    """Per EIA operator: PHMSA state-level mileage shares by decade and %SMYS class (priors)."""
    out = {}
    for name, (oid, pname) in OPERATORS.items():
        p = phmsa.operator_profile(oid, "California")
        tot_d = sum(p["miles_by_decade"].values()) or 1.0
        tot_s = sum(p["miles_by_pct_smys"].values()) or 1.0
        out[name] = dict(phmsa_operator_id=oid, phmsa_name=pname, ca_onshore_miles=p["onshore_miles"],
                         decade_share={k: v / tot_d for k, v in p["miles_by_decade"].items()},
                         pct_smys_share={k: v / tot_s for k, v in p["miles_by_pct_smys"].items()},
                         miles_by_diameter=p["miles_by_diameter"])
    return out


def build() -> gpd.GeoDataFrame:
    routes = gpd.read_file(fetch_routes())
    seg = attach_incidents(segments(routes))
    pri = operator_priors()
    for name, p in pri.items():
        m = seg.operator == name
        # expected install year and expected hoop stress (%SMYS) under the operator's mileage mix
        seg.loc[m, "prior_mean_install_year"] = sum(phmsa.DECADE_MID[k] * v for k, v in p["decade_share"].items()
                                                    if k in phmsa.DECADE_MID)
        seg.loc[m, "prior_share_pre1970"] = sum(p["decade_share"].get(k, 0) for k in ("PRE1940", "194049", "195059", "196069"))
        for cls, share in steel.class_shares_from_decades(p["decade_share"]).items():
            seg.loc[m, f"prior_share_{cls}"] = share
        seg.loc[m, "prior_share_above_60pct_smys"] = sum(p["pct_smys_share"].get(k, 0) for k in ("6172", "7380", "80MORE"))
    PROCESSED.mkdir(parents=True, exist_ok=True)
    seg.to_crs(4326).to_file(PROCESSED / "corridor_segments.geojson", driver="GeoJSON")
    (PROCESSED / "operator_priors.json").write_text(json.dumps(pri, indent=1))
    return seg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.parse_args()
    seg = build()
    print(f"{len(seg)} segments, {seg.length_m.sum() / 1000:.0f} km; by operator:")
    print(seg.groupby("operator").agg(n=("segment_id", "size"), km=("length_m", lambda x: x.sum() / 1000),
                                      incidents=("incidents_2010_on", "sum")).to_string())


if __name__ == "__main__":
    main()
