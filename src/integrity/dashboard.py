"""QuantaPipe web dashboard: one self-contained page (dashboard/index.html).

Google-Earth-style layout: full-screen satellite map, floating cards, an icon rail, a search bar and
a bottom dock that sets the hydrogen blend. Only decision-relevant information is shown:
  * Inspect first: segments ranked for the selected blend (risk relative to the national rate)
  * segment card: risk, its three drivers (history, ground strain, hydrogen), ground motion
  * sinking ground: segments flagged by fastest subsidence (InSAR, GNSS-validated), a hazard list
    separate from the risk ranking (localised subsidence hazards are below the resolved strain)
  * layers: risk, InSAR ground motion, hazard flags; satellite or map basemap
  * why quantum: how energy accuracy decides whether the risk is known
  * data: every input and whether it is live, a fallback or pending
A guided tour runs on first launch (replay with "?").

Usage:  python -m src.integrity.dashboard          (serve: python -m http.server 8765 --directory dashboard)
"""
from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "dashboard" / "index.html"
M4 = ROOT / "results" / "m4"
BLENDS = ("0.00", "0.05", "0.20", "1.00")
SHORT = {"California Gas Transmission Co": "PG&E", "Southern California Gas Co": "SoCalGas"}


def insar_overlay() -> dict | None:
    """Vertical velocity map reprojected to Web Mercator as a PNG (data URI) with its lat/lon bounds."""
    f = ROOT / "data" / "processed" / "insar_velocity_F38502.npz"
    if not f.exists():
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pyproj import Transformer
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, calculate_default_transform, reproject

    z = np.load(f, allow_pickle=False)
    v, x, y, crs = z["v_mm_yr"].astype("f4"), z["x"], z["y"], str(z["crs"])
    dx, dy = float(x[1] - x[0]), float(y[0] - y[1])
    src_t = from_origin(x[0] - dx / 2, y[0] + dy / 2, dx, dy)
    t, w, h = calculate_default_transform(crs, "EPSG:3857", v.shape[1], v.shape[0],
                                          *(x[0] - dx / 2, y[-1] - dy / 2, x[-1] + dx / 2, y[0] + dy / 2))
    dst = np.full((h, w), np.nan, "f4")
    reproject(v, dst, src_transform=src_t, src_crs=crs, dst_transform=t, dst_crs="EPSG:3857",
              resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)
    lim = 300.0                                      # mm/yr: colour range (subsidence is negative)
    cmap = matplotlib.colormaps["RdYlBu"]
    rgba = cmap(np.clip((dst + lim) / (2 * lim), 0, 1))
    rgba[..., 3] = np.where(np.isfinite(dst), 0.72, 0.0)
    buf = io.BytesIO()
    plt.imsave(buf, rgba, format="png")
    tr = Transformer.from_crs(3857, 4326, always_xy=True)
    west, north = tr.transform(t.c, t.f)
    east, south = tr.transform(t.c + t.a * w, t.f + t.e * h)
    return dict(png="data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
                bounds=[[south, west], [north, east]], limit_mm_yr=lim, kind=str(z["kind"]),
                period=f"{z['first']} to {z['last']}", n_dates=int(z["n_dates"]),
                min_mm_yr=float(np.nanmin(v)))


def payload() -> dict:
    seg = gpd.read_file(ROOT / "data" / "processed" / "corridor_segments.geojson")[["segment_id", "geometry"]]
    from .rank import hazard
    risk = pd.read_csv(M4 / "segment_risk.csv")
    summ = json.loads((M4 / "summary.json").read_text())
    risk, hz = hazard(risk)
    national = summ["baseline"]["rate_per_1000mi_yr"]
    g = seg.merge(risk, on="segment_id")
    g["geometry"] = g.geometry.simplify(0.0002)
    feats = []
    for _, s in g.iterrows():
        m = re.match(r"R(\d+)_(\d+)_(\d+)", s.segment_id)
        props = dict(id=s.segment_id, op=SHORT.get(s.operator, s.operator), route=m.group(1), km=int(m.group(3)) + 1,
                     len=round(float(s.length_km), 2), hist=round(float(s.r_base / national), 3),
                     ground=round(float(s.M_G), 3),
                     v=None if pd.isna(s.get("v_mean_mm_yr")) else round(float(s.v_mean_mm_yr), 1),
                     vmin=None if pd.isna(s.v_min) else round(float(s.v_min), 1),
                     grad=None if pd.isna(s.grad_max) else round(float(s.grad_max), 1),
                     settle=None if pd.isna(s.settlement_m) else round(float(s.settlement_m), 2), hz=s.hazard)
        for b in BLENDS:
            props[f"h{b}"] = round(float(s[f"M_H_{b}"]), 4)
            props[f"r{b}"] = round(float(s[f"rate_{b}"] / national), 4)        # x national rate
            props[f"e{b}"] = float(s[f"expected_per_yr_{b}"])
        feats.append(dict(type="Feature", properties=props, geometry=json.loads(gpd.GeoSeries([s.geometry]).to_json())["features"][0]["geometry"]))
    corridor = {b: dict(expected=float(risk[f"expected_per_yr_{b}"].sum())) for b in BLENDS}
    abl = summ["ablation"]
    en = summ["energies"]
    insar = insar_overlay()
    gvf = ROOT / "data" / "processed" / "gnss_validation.json"
    gv = json.loads(gvf.read_text()) if gvf.exists() else None
    m2_live = not en["E_sol_source"].startswith("fallback")
    sources = [
        dict(name="Incident history", detail=f"PHMSA gas transmission, {summ['baseline']['years'][0]}–{summ['baseline']['years'][-1]}, "
                                            f"{summ['baseline']['n_events']} incidents over {summ['baseline']['mile_years'] / 1e6:.2f} M mile-years",
             status="live"),
        dict(name="Pipeline routes", detail="EIA natural gas transmission routes, cut into 1 km segments", status="live"),
        dict(name="Pipe vintage & stress", detail="Operator mileage mix from PHMSA annual reports (priors, not segment records)",
             status="prior"),
        dict(name="Ground motion", detail=("NASA OPERA DISP-S1, Sentinel-1 frame F38502, " + insar["period"]) if insar
             else "NASA OPERA DISP-S1, frame F38502: processing", status="live" if insar else "pending"),
        *([dict(name="GNSS check", detail=f"Subsidence matches {gv['zones']['valley']['vertical']['n']} valley GNSS stations "
                                          f"(r = {gv['zones']['valley']['vertical']['corr']:.2f}); horizontal ground motion is "
                                          f"small, so ground strain adds at most {(summ['M_G']['max'] - 1) * 100:.1f} % risk",
                status="live")] if gv else []),
        dict(name="Hydrogen physics", detail=(f"Solution energy from {en['E_sol_source']}" if m2_live else
                                              "Experimental solution energy (0.296 eV) until the quantum-corrected M2 value is computed"
                                              + (f"; 54-atom PBE gives {en['E_sol_pbe']:.3f} eV ({en['E_sol_pbe'] - en['E_sol_zpe']:+.2f} eV), "
                                                 "the DFT error the correction targets" if en.get("E_sol_pbe") else "")),
             status="live" if m2_live else "fallback"),
    ]
    return dict(type="FeatureCollection", features=feats, corridor=corridor, national=national,
                ablation=dict(dft=[abl["DFT_0.10eV"]["expected_ruptures_p05"], abl["DFT_0.10eV"]["p95"]],
                              quantum=[abl["quantum_target_0.02eV"]["expected_ruptures_p05"], abl["quantum_target_0.02eV"]["p95"]]),
                insar=insar, sources=sources,
                hazard=dict(sigma=round(hz["sigma_mm_yr"], 1), fast=round(hz["thresholds_mm_yr"]["fast"]),
                            sinking=round(hz["thresholds_mm_yr"]["sinking"]), years=hz["record_years"],
                            km={k: round(v) for k, v in hz["km"].items()}))


def build() -> Path:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    html = (ROOT / "src" / "integrity" / "dashboard_template.html").read_text(encoding="utf-8")
    OUT.write_text(html.replace("/*__DATA__*/null", json.dumps(payload(), default=float, separators=(",", ":"))),
                   encoding="utf-8")
    return OUT


if __name__ == "__main__":
    print(build())
