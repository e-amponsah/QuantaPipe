"""Independent check of the InSAR ground motion with GNSS, and calibration of horizontal strain.

GNSS: Nevada Geodetic Laboratory MIDAS velocities, IGS20, North-America-fixed frame
(geodesy.unr.edu/gps_timeseries/IGS20/midas/midas.NA.txt; Blewitt et al., JGR 121 (2016) 2054).
Stations inside the velocity grid with >= MIN_YEARS of data overlapping 2016-2026.

1. Vertical: InSAR LOS/e_up (5x5-pixel median at the station) vs GNSS up, after one common offset
   (InSAR is relative to its own reference). Also LOS/e_up vs the GNSS 3-D velocity projected on the
   same LOS (a pure data check, independent of any vertical assumption).
2. Horizontal: GNSS east/north minus a tectonic plane fitted to the stable valley stations
   (|v_up| < STABLE_MM_YR) gives the subsidence-related horizontal residual. It is compared with the
   compaction-model (Riesz) prediction from src/insar/strain.py.
3. Calibration: the horizontal strain used for the pipes is the Riesz strain pattern times
   k_ub = rms(GNSS residual) / rms(Riesz anomaly) over the subsiding valley stations. The residual
   contains GNSS noise and unmodelled tectonics, so k_ub is an upper bound on the true amplitude.
Stations west of SAF_LON (San Andreas / Coast Ranges, tectonic motion) are reported separately and
excluded from the calibration.

Usage:  python -m src.insar.gnss
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .disp import FRAME, PROCESSED, RAW, ROOT

MIDAS = ROOT / "data" / "raw" / "gnss" / "midas.NA.txt"
MIDAS_URL = "https://geodesy.unr.edu/gps_timeseries/IGS20/midas/midas.NA.txt"
MIN_YEARS = 4.0
STABLE_MM_YR = 5.0
SUBSIDING_MM_YR = -20.0
SAF_LON = -120.3
COLS = (["sta", "ver", "t0", "t1", "dur", "nep", "ngood", "nvel", "ve", "vn", "vu", "sve", "svn", "svu"]
        + [f"c{i}" for i in range(15, 25)] + ["lat", "lon", "h"])


def load_midas() -> pd.DataFrame:
    if not MIDAS.exists():
        import requests
        MIDAS.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(MIDAS_URL, timeout=300)
        r.raise_for_status()
        MIDAS.write_bytes(r.content)
    g = pd.read_csv(MIDAS, sep=r"\s+", header=None, names=COLS)
    for c in ("ve", "vn", "vu"):
        g[c + "_g"] = g[c] * 1000.0                      # m/yr -> mm/yr
    return g


def _stats(d: pd.DataFrame, a: str, b: str) -> dict:
    r = d[a] - d[b]
    off = float(r.median())
    return dict(n=int(len(d)), corr=float(np.corrcoef(d[a], d[b])[0, 1]), offset_mm_yr=off,
                rms_mm_yr=float(np.sqrt(((r - off) ** 2).mean())))


def validate() -> dict:
    from pyproj import Transformer
    z = np.load(PROCESSED / f"insar_velocity_{FRAME}.npz", allow_pickle=False)
    s = np.load(PROCESSED / f"insar_strain_{FRAME}.npz", allow_pickle=False)
    los = np.load(RAW.parent / f"{FRAME}_los_enu.npz", allow_pickle=False)
    x, y = z["x"], z["y"]
    g = load_midas()
    g["px"], g["py"] = Transformer.from_crs(4326, str(z["crs"]), always_xy=True).transform(g.lon.values, g.lat.values)
    g = g[(g.px > x.min()) & (g.px < x.max()) & (g.py > y.min()) & (g.py < y.max())
          & (g.dur >= MIN_YEARS) & (g.t1 >= 2020) & (g.t0 <= 2022)].copy()

    def samp(a, px, py, r=2):
        j, i = np.abs(x - px).argmin(), np.abs(y - py).argmin()
        w = a[max(i - r, 0):i + r + 1, max(j - r, 0):j + r + 1]
        return float(np.nanmedian(w)) if np.isfinite(w).any() else np.nan

    for k, a in (("v_insar", z["v_mm_yr"]), ("ve_riesz", s["ve_mm_yr"]), ("vn_riesz", s["vn_mm_yr"]),
                 ("eE", los["east"]), ("eN", los["north"]), ("eU", los["up"])):
        g[k] = [samp(a, p, q) for p, q in zip(g.px, g.py)]
    g = g.dropna(subset=["v_insar"]).copy()
    g["los_over_up_gnss"] = (g.eE * g.ve_g + g.eN * g.vn_g + g.eU * g.vu_g) / g.eU
    g["zone"] = np.where(g.lon < SAF_LON, "saf_coast_ranges", "valley")

    out = dict(source=MIDAS_URL, n_stations=int(len(g)), zones={})
    for zn, d in g.groupby("zone"):
        out["zones"][zn] = dict(vertical=_stats(d, "v_insar", "vu_g"), los_data_check=_stats(d, "v_insar", "los_over_up_gnss"))

    v = g[g.zone == "valley"].copy()
    st = v[v.vu_g.abs() < STABLE_MM_YR]
    A = lambda d: np.c_[np.ones(len(d)), d.lon, d.lat]
    for c in ("ve_g", "vn_g"):
        coef, *_ = np.linalg.lstsq(A(st), st[c], rcond=None)
        v[c + "_res"] = v[c] - A(v) @ coef
    st = v[v.vu_g.abs() < STABLE_MM_YR]
    noise = float(np.sqrt(np.mean(np.r_[st.ve_g_res, st.vn_g_res] ** 2)))
    v["ve_riesz_anom"] = v.ve_riesz - v.ve_riesz.median()
    v["vn_riesz_anom"] = v.vn_riesz - v.vn_riesz.median()
    sub = v[v.vu_g < SUBSIDING_MM_YR]
    obs = np.r_[sub.ve_g_res, sub.vn_g_res]
    pred = np.r_[sub.ve_riesz_anom, sub.vn_riesz_anom]
    k_ub = float(np.sqrt(np.mean(obs ** 2)) / np.sqrt(np.mean(pred ** 2)))
    out["horizontal"] = dict(
        n_stable=int(len(st)), stable_residual_rms_mm_yr=noise, n_subsiding=int(len(sub)),
        subsiding_residual_rms_mm_yr=float(np.sqrt(np.mean(obs ** 2))),
        riesz_anomaly_rms_mm_yr=float(np.sqrt(np.mean(pred ** 2))),
        riesz_skill_corr=float(np.corrcoef(pred, obs)[0, 1]),
        median_horizontal_over_vertical=float(np.median(np.hypot(sub.ve_g_res, sub.vn_g_res) / sub.vu_g.abs())),
        k_upper_bound=k_ub)
    g.merge(v[["sta", "ve_g_res", "vn_g_res"]], on="sta", how="left").drop(columns=[f"c{i}" for i in range(15, 25)]) \
        .to_csv(PROCESSED / "gnss_insar_check.csv", index=False)
    (PROCESSED / "gnss_validation.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    print(json.dumps(validate(), indent=1))
