"""InSAR ground motion along the pipelines from NASA OPERA DISP-S1 (Sentinel-1, 30 m, 2016-present).

DISP-S1 granules are line-of-sight (LOS) displacement maps of one frame between a reference date
and a secondary date; the reference changes every "ministack". A frame-wide time series is
chained across ministacks: the cumulative displacement at each new reference date is the
previous ministack's displacement at that date. We read only the corridor window of each granule
(HTTP range requests through Earthdata Login, no full-file download), coarsened to COARSEN x 30 m.

Per pixel: linear LOS velocity (least squares over the chained series), converted to vertical
assuming vertical motion (subsidence; horizontal motion is small away from faults) with the
frame's LOS up-component from the DISP-S1-STATIC layer.

Per pipeline segment (src/data/corridor.py), sampled every SAMPLE_M along the route:
  v_mean      mean vertical velocity (mm/yr; negative = subsidence)
  grad_max    max |dv/ds| (mm/yr per km): differential settlement, i.e. axial / shear demand
  curv_max    max |d2v/ds2| (1/km/yr ... reported as mm/yr per km^2): bending demand
  bend_strain_rate = (D/2) * curvature for a reference diameter (strain/yr), if D is given

Frame: F38502 (descending), which covers the corridor box. Usage:
  python -m src.insar.disp plan                 # granules to read (CMR, no login)
  python -m src.insar.disp fetch                # corridor windows -> data/raw/insar/F38502/*.npz
  python -m src.insar.disp velocity             # chained series -> velocity map
  python -m src.insar.disp segments             # per-segment ground-motion features
"""
from __future__ import annotations

import argparse
import json
import re
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FRAME = "F38502"
COLLECTION = "C3294057315-ASF"          # OPERA_L3_DISP-S1_V1
STATIC_COLLECTION = "C3959290248-ASF"   # OPERA_L3_DISP-S1-STATIC_V1
RAW = ROOT / "data" / "raw" / "insar" / FRAME
PROCESSED = ROOT / "data" / "processed"
COARSEN = 3                              # 3 x 30 m = 90 m pixels
SAMPLE_M = 90.0
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"


@dataclass(frozen=True)
class Granule:
    name: str
    url: str
    ref: datetime
    sec: datetime


def parse_name(name: str) -> tuple[datetime, datetime]:
    m = re.search(r"_(\d{8}T\d{6})Z_(\d{8}T\d{6})Z_", name)
    f = "%Y%m%dT%H%M%S"
    return datetime.strptime(m.group(1), f), datetime.strptime(m.group(2), f)


def list_granules(frame: str = FRAME, point=(-119.56, 36.10)) -> list[Granule]:
    out, page = [], 1
    while True:
        q = f"{CMR}?collection_concept_id={COLLECTION}&point={point[0]},{point[1]}&page_size=2000&page_num={page}"
        with urllib.request.urlopen(q, timeout=120) as r:
            items = json.load(r)["items"]
        if not items:
            break
        for it in items:
            name = it["umm"]["GranuleUR"]
            if f"_{frame}_" not in name:
                continue
            url = next(u["URL"] for u in it["umm"]["RelatedUrls"] if u["URL"].endswith(".nc") and u["URL"].startswith("https"))
            ref, sec = parse_name(name)
            out.append(Granule(name, url, ref, sec))
        page += 1
    # keep the newest processing version of each (ref, sec) pair
    best = {}
    for g in sorted(out, key=lambda g: g.name):
        best[(g.ref, g.sec)] = g
    return sorted(best.values(), key=lambda g: (g.ref, g.sec))


def chain_plan(granules: list[Granule]) -> list[Granule]:
    """The granules that carry the cumulative series: for each ministack reference r_i, the
    granule (r_{i-1} -> r_i) links it to the previous ministack, and all granules of the last
    ministack. Within a ministack, its granules give the displacement at every secondary date;
    here one granule per ministack boundary is enough for a decade-long linear rate, plus the
    whole last ministack for the most recent motion."""
    refs = sorted({g.ref for g in granules})
    by = {(g.ref, g.sec): g for g in granules}
    plan = []
    for a, b in zip(refs, refs[1:]):
        if (a, b) not in by:
            raise RuntimeError(f"no granule links ministack {a:%Y-%m-%d} to {b:%Y-%m-%d}: series cannot be chained")
        plan.append(by[(a, b)])
    plan += [g for g in granules if g.ref == refs[-1]]
    return plan


def chain(series: list[tuple[datetime, datetime, np.ndarray]]) -> tuple[list[datetime], np.ndarray]:
    """Cumulative displacement at each date from (ref, sec, displacement ref->sec) maps, where every
    ref is either the first date or a date already reached."""
    t0 = min(r for r, _, _ in series)
    cum = {t0: np.zeros_like(series[0][2])}
    for ref, sec, d in sorted(series, key=lambda x: (x[0], x[1])):
        if ref not in cum:
            raise RuntimeError(f"reference {ref:%Y-%m-%d} not reached by the chain")
        cum[sec] = cum[ref] + d
    dates = sorted(cum)
    return dates, np.stack([cum[t] for t in dates])


def linear_rate(dates: list[datetime], stack: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares velocity (units of stack per year) and its standard error, per pixel; NaNs ignored."""
    t = np.array([(d - dates[0]).days / 365.25 for d in dates])
    y = stack.reshape(len(t), -1)
    ok = np.isfinite(y)
    n = ok.sum(0)
    tm = np.where(ok, t[:, None], 0).sum(0) / np.maximum(n, 1)
    ym = np.where(ok, y, 0).sum(0) / np.maximum(n, 1)
    dt = np.where(ok, t[:, None] - tm, 0)
    dy = np.where(ok, y - ym, 0)
    sxx = (dt ** 2).sum(0)
    v = np.where(sxx > 0, (dt * dy).sum(0) / np.where(sxx > 0, sxx, 1), np.nan)
    res = np.where(ok, dy - v * dt, 0)
    se = np.sqrt((res ** 2).sum(0) / np.maximum(n - 2, 1) / np.where(sxx > 0, sxx, np.nan))
    v[n < 3] = np.nan
    return v.reshape(stack.shape[1:]), se.reshape(stack.shape[1:])


def coarsen(a: np.ndarray, f: int = COARSEN) -> np.ndarray:
    h, w = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    b = a[:h, :w].reshape(h // f, f, w // f, f)
    with np.errstate(invalid="ignore"):
        return np.nanmean(b, axis=(1, 3))


def _block_mean(c: np.ndarray, f: int) -> np.ndarray:
    """Pixel-centre coordinates of the coarsened grid (consistent with coarsen())."""
    n = (len(c) // f) * f
    return c[:n].reshape(-1, f).mean(1)


def profile_features(dist_m: np.ndarray, v_mm_yr: np.ndarray, diameter_m: float | None = None) -> dict:
    """Ground-motion demand along a route profile v(s): mean velocity, max |dv/ds| (mm/yr per km)
    and max |d2v/ds2| (mm/yr per km^2), from finite differences over valid samples."""
    ok = np.isfinite(v_mm_yr)
    out = dict(n_samples=int(ok.sum()), v_mean=np.nan, v_min=np.nan, grad_max=np.nan, curv_max=np.nan)
    if ok.sum() < 3:
        return out
    s, v = dist_m[ok] / 1000.0, v_mm_yr[ok]
    g = np.gradient(v, s)
    c = np.gradient(g, s)
    out.update(v_mean=float(v.mean()), v_min=float(v.min()), grad_max=float(np.abs(g).max()),
               curv_max=float(np.abs(c).max()))
    if diameter_m:   # bending strain rate = (D/2) * curvature; mm/yr/km^2 -> 1/m/yr: 1e-3 / 1e6
        out["bend_strain_rate_per_yr"] = float(diameter_m / 2 * out["curv_max"] * 1e-9)
    return out


def _crs_of(h) -> str:
    sr = h["spatial_ref"].attrs
    for k in ("crs_wkt", "spatial_ref"):
        if k in sr:
            v = sr[k]
            return v.decode() if isinstance(v, bytes) else str(v)
    raise KeyError("no CRS in spatial_ref")


def _window(x: np.ndarray, y: np.ndarray, crs: str, bbox) -> tuple[slice, slice]:
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, crs, always_xy=True)
    lon = np.linspace(bbox[0], bbox[2], 50)
    lat = np.linspace(bbox[1], bbox[3], 50)
    X, Y = tr.transform(*np.meshgrid(lon, lat))
    ix = np.where((x >= X.min()) & (x <= X.max()))[0]
    iy = np.where((y >= Y.min()) & (y <= Y.max()))[0]
    return slice(iy.min(), iy.max() + 1), slice(ix.min(), ix.max() + 1)


def earthdata_token() -> str | None:
    """EARTHDATA_TOKEN from the environment, or from the Windows user environment (registry), which
    processes started before it was set do not inherit. Never printed or stored."""
    import os
    tok = os.environ.get("EARTHDATA_TOKEN")
    if not tok and os.name == "nt":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                tok = winreg.QueryValueEx(k, "EARTHDATA_TOKEN")[0]
        except OSError:
            tok = None
    return tok or None


def signed_url(g: "Granule") -> str:
    """Time-limited CloudFront link for a granule: ASF's download host accepts the Earthdata bearer
    token and answers with a redirect (303) to a signed URL that serves byte ranges without auth.
    (Through the datapool URL the token is dropped on the cross-host redirect.)"""
    import requests
    tok = earthdata_token()
    if not tok:
        raise RuntimeError("set EARTHDATA_TOKEN (urs.earthdata.nasa.gov -> Generate Token)")
    url = f"https://cumulus.asf.alaska.edu/DISP/OPERA-S1/OPERA_L3_DISP-S1_V1/{g.name}/{g.name}.nc"
    r = requests.get(url, headers={"Authorization": f"Bearer {tok}", "Range": "bytes=0-0"},
                     allow_redirects=False, timeout=120)
    if r.status_code not in (301, 302, 303, 307) or "Location" not in r.headers:
        raise RuntimeError(f"ASF did not redirect {g.name} (HTTP {r.status_code}); token expired or ASF app not authorised?")
    return r.headers["Location"]


def fetch(bbox=None, coarsen_by: int = COARSEN) -> int:
    """Read the corridor window of every planned granule (Earthdata token or ~/.netrc) and store
    it coarsened: displacement (m, LOS), masked where DISP-S1's recommended_mask is 0."""
    import h5py
    from src.data.corridor import BBOX

    import fsspec
    import fsspec.exceptions
    bbox = bbox or BBOX
    fs = fsspec.filesystem("https")
    RAW.mkdir(parents=True, exist_ok=True)
    n = 0
    for g in chain_plan(list_granules()):
        out = RAW / f"{g.ref:%Y%m%d}_{g.sec:%Y%m%d}.npz"
        if out.exists():
            continue
        for attempt in range(4):                     # transient CloudFront/ASF timeouts: fresh signed URL each try
            try:
                with fs.open(signed_url(g), block_size=8 << 20) as f, h5py.File(f, "r") as h:
                    x, y = h["x"][:], h["y"][:]
                    crs = _crs_of(h)
                    sy, sx = _window(x, y, crs, bbox)
                    d = h["displacement"][sy, sx].astype("f4")
                    if "recommended_mask" in h:
                        d[h["recommended_mask"][sy, sx] == 0] = np.nan
                break
            except (fsspec.exceptions.FSTimeoutError, OSError, TimeoutError) as e:
                if attempt == 3:
                    raise
                print(f"{g.name}: {type(e).__name__}, retrying ({attempt + 1}/3)", flush=True)
        np.savez_compressed(out, displacement=coarsen(d, coarsen_by), x=_block_mean(x[sx], coarsen_by),
                            y=_block_mean(y[sy], coarsen_by), crs=crs, name=g.name)
        n += 1
        print(f"{out.name}  {d.shape} -> coarsened x{coarsen_by}", flush=True)
    return n


STATIC_NAME = {"F38502": "OPERA_L3_DISP-S1-STATIC_F38502_20140403_S1A_v1.0"}


def fetch_los_enu(coarsen_by: int = COARSEN) -> Path:
    """Ground-to-satellite LOS unit vector (east, north, up; DISP-S1-STATIC line_of_sight_enu.tif
    bands 1-3) on the coarsened corridor grid of the displacement windows."""
    import rasterio
    import requests

    from rasterio.windows import from_bounds

    out = RAW.parent / f"{FRAME}_los_enu.npz"
    if out.exists():
        return out
    z = np.load(sorted(RAW.glob("*.npz"))[0], allow_pickle=False)
    x, y = z["x"], z["y"]
    half = 30.0 * coarsen_by / 2
    name = STATIC_NAME[FRAME]
    url = f"https://cumulus.asf.earthdatacloud.nasa.gov/OPERA/OPERA_L3_DISP-S1-STATIC_V1/{name}/{name}_line_of_sight_enu.tif"
    r = requests.get(url, headers={"Authorization": f"Bearer {earthdata_token()}", "Range": "bytes=0-0"},
                     allow_redirects=False, timeout=120)
    comp = {}
    with rasterio.open("/vsicurl/" + r.headers["Location"]) as src:
        win = from_bounds(x.min() - half, y.min() - half, x.max() + half, y.max() + half, src.transform)
        win = win.round_offsets().round_lengths()
        for band, key in ((1, "east"), (2, "north"), (3, "up")):
            a = src.read(band, window=win).astype("f4")
            comp[key] = a
    nod = (comp["east"] == 0) & (comp["north"] == 0) & (comp["up"] == 0)
    for key in comp:
        comp[key][nod] = np.nan
        comp[key] = coarsen(comp[key], coarsen_by)[: len(y), : len(x)]
    np.savez_compressed(out, x=x, y=y, **comp)
    return out


QC_SE_MAX_MM_YR = 5.0        # max standard error of the linear rate
QC_MIN_DATE_FRAC = 0.75      # min share of the chained dates present
QC_MIN_SPAN_YR = 8.0         # min time span of the valid dates


def velocity(up_component: float | np.ndarray | None = None) -> dict:
    """Chained cumulative LOS series -> velocity (mm/yr); vertical = LOS / up-component of the LOS
    unit vector (from DISP-S1-STATIC) when given, assuming purely vertical ground motion."""
    files = sorted(RAW.glob("*.npz"))
    series, meta = [], None
    for f in files:
        z = np.load(f, allow_pickle=False)
        r, s = (datetime.strptime(p, "%Y%m%d") for p in f.stem.split("_"))
        series.append((r, s, z["displacement"]))
        meta = meta or dict(x=z["x"], y=z["y"], crs=str(z["crs"]))
    dates, stack = chain(series)
    v, se = linear_rate(dates, stack * 1000.0)
    kind = "LOS"
    if up_component is not None:
        v, se, kind = v / up_component, se / np.abs(up_component), "vertical"
    # quality control: the trend must be well determined over most of the record. Coherent pixels fit
    # with SE ~2 mm/yr; decorrelated ones (foothills, orchards) form a tail at 20-60 mm/yr that produces
    # spurious +100 mm/yr "uplift". A gap in one window also cuts the chained series short after it.
    t = np.array([(d - dates[0]).days / 365.25 for d in dates])
    fin = np.isfinite(stack)
    n_valid = fin.sum(0)
    span = np.where(fin, t[:, None, None], -np.inf).max(0) - np.where(fin, t[:, None, None], np.inf).min(0)
    good = np.isfinite(v) & (se <= QC_SE_MAX_MM_YR) & (n_valid >= QC_MIN_DATE_FRAC * len(dates)) & (span >= QC_MIN_SPAN_YR)
    v_raw, v = v, np.where(good, v, np.nan)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PROCESSED / f"insar_velocity_{FRAME}.npz", v_mm_yr=v, v_raw_mm_yr=v_raw, se_mm_yr=se,
                        n_valid=n_valid.astype("i2"), kind=kind, first=str(dates[0].date()), last=str(dates[-1].date()),
                        n_dates=len(dates), **meta)
    raw_ok = np.isfinite(v_raw)
    return dict(kind=kind, first=dates[0], last=dates[-1], n_dates=len(dates),
                qc_kept=float(good.sum() / max(raw_ok.sum(), 1)),
                v_min=float(np.nanmin(v)), v_max=float(np.nanmax(v)), v_median=float(np.nanmedian(v)))


def segment_features(diameter_m: float | None = None) -> "pd.DataFrame":
    """Sample the ground-motion maps along every corridor segment every SAMPLE_M (nearest 90 m pixel).
    With the strain product (python -m src.insar.strain) present, the compaction-model (Riesz) axial
    ground strain rate along the pipe (before the GNSS amplitude calibration) is
    eps_tt = t_e^2 eps_ee + t_n^2 eps_nn + 2 t_e t_n eps_en (t: unit tangent of the route)."""
    import geopandas as gpd
    import pandas as pd
    from pyproj import Transformer
    from src.data.corridor import CRS_METRIC

    z = np.load(PROCESSED / f"insar_velocity_{FRAME}.npz", allow_pickle=False)
    v, x, y, crs = z["v_mm_yr"], z["x"], z["y"], str(z["crs"])
    sf = PROCESSED / f"insar_strain_{FRAME}.npz"
    st = np.load(sf, allow_pickle=False) if sf.exists() else None
    seg = gpd.read_file(PROCESSED / "corridor_segments.geojson").to_crs(CRS_METRIC)
    tr = Transformer.from_crs(CRS_METRIC, crs, always_xy=True)
    rows = []
    for _, s in seg.iterrows():
        d = np.arange(0.0, s.geometry.length + 1e-6, SAMPLE_M)
        pts = [s.geometry.interpolate(t) for t in d]
        px, py = (np.asarray(c) for c in tr.transform([p.x for p in pts], [p.y for p in pts]))
        ix = np.clip(np.searchsorted(x, px) if x[1] > x[0] else len(x) - 1 - np.searchsorted(x[::-1], px), 0, len(x) - 1)
        iy = np.clip(len(y) - 1 - np.searchsorted(y[::-1], py) if y[1] < y[0] else np.searchsorted(y, py), 0, len(y) - 1)
        inside = (px >= x.min()) & (px <= x.max()) & (py >= y.min()) & (py <= y.max())
        prof = np.where(inside, v[iy, ix], np.nan)
        row = dict(segment_id=s.segment_id, **profile_features(d, prof, diameter_m))
        if st is not None:
            te, tn = np.gradient(px), np.gradient(py)
            nrm = np.hypot(te, tn)
            nrm[nrm == 0] = np.nan
            te, tn = te / nrm, tn / nrm
            eps = np.where(inside, te ** 2 * st["eps_ee_per_yr"][iy, ix] + tn ** 2 * st["eps_nn_per_yr"][iy, ix]
                           + 2 * te * tn * st["eps_en_per_yr"][iy, ix], np.nan)
            ok = np.isfinite(eps)
            row.update(eps_ax_max_per_yr=float(eps[ok].max()) if ok.any() else np.nan,
                       eps_ax_min_per_yr=float(eps[ok].min()) if ok.any() else np.nan,
                       vh_max_mm_yr=float(np.nanmax(np.where(inside, np.hypot(st["ve_mm_yr"][iy, ix], st["vn_mm_yr"][iy, ix]), np.nan)))
                       if ok.any() else np.nan)
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(PROCESSED / "segment_ground_motion.csv", index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "fetch", "velocity", "segments"])
    a = ap.parse_args()
    if a.cmd == "fetch":
        print(f"{fetch()} granule windows fetched into {RAW}")
    elif a.cmd == "velocity":
        up = np.load(fetch_los_enu(), allow_pickle=False)["up"]
        print(velocity(up_component=up))
    elif a.cmd == "segments":
        # requires: python -m src.insar.strain (after velocity) for the LOS-corrected vertical and axial strain
        print(segment_features().describe().to_string())
    elif a.cmd == "plan":
        gs = list_granules()
        plan = chain_plan(gs)
        print(f"{FRAME}: {len(gs)} granules, {len({g.ref for g in gs})} ministacks; chained plan {len(plan)} granules, "
              f"{plan[0].ref:%Y-%m-%d} -> {max(g.sec for g in plan):%Y-%m-%d}")


if __name__ == "__main__":
    main()
