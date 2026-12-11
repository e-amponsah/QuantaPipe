"""Statistical baseline from PHMSA: onshore gas transmission line-pipe incident rates per mile-year.

Exposure: operators' annual reports (Part J miles by decade of installation, Part K miles by hoop
stress %SMYS), summed over all operators and states, report years YEARS. Events: incidents in the
same years on onshore line pipe, for the threats where steel toughness and imposed strain decide
the outcome (THREATS: material/weld failure, natural-force damage). Rates by decade and by %SMYS
class; combined as rate = r0 * RR_decade * RR_smys (independence of the two factors is an
assumption: the public data give them only as marginals). Poisson 95 % intervals (Garwood).

This is the "empirical" layer: what integrity-management risk scoring can say from history alone,
for natural gas. The hydrogen and ground-strain factors (src/model/risk.py) act on top of it.
"""
from __future__ import annotations

import zipfile
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import chi2

from ..data import phmsa

YEARS = tuple(range(2017, 2026))
THREATS = ("MATERIAL FAILURE OF PIPE OR WELD", "NATURAL FORCE DAMAGE")
DEC_EDGES = {"PRE1940": (0, 1940), "194049": (1940, 1950), "195059": (1950, 1960), "196069": (1960, 1970),
             "197079": (1970, 1980), "198089": (1980, 1990), "199099": (1990, 2000), "200009": (2000, 2010),
             "201019": (2010, 2020), "202029": (2020, 2030)}


def _garwood(k: int, exposure: float) -> tuple[float, float]:
    lo = chi2.ppf(0.025, 2 * k) / 2 if k > 0 else 0.0
    hi = chi2.ppf(0.975, 2 * (k + 1)) / 2
    return lo / exposure, hi / exposure


@lru_cache(maxsize=1)
def exposure() -> dict:
    """Mile-years by decade and by %SMYS class, onshore transmission, all operators, YEARS."""
    dec = {k: 0.0 for k in phmsa.DECADES}
    smys = {k: 0.0 for k in phmsa.SMYS_CLASSES}
    for y in YEARS:
        j, k = phmsa._annual_part(y, "Part J"), phmsa._annual_part(y, "Part K")
        for d in dec:
            dec[d] += float(phmsa._num(j[f"PARTJTON{d}"]).sum())
        for c in smys:
            smys[c] += float(sum(phmsa._num(k[f"PARTK{c}C{n}"]).sum() for n in range(1, 5)))
    return dict(decade=dec, smys=smys)


def events() -> pd.DataFrame:
    d = phmsa.incidents()
    m = d.year.isin(YEARS) & d.onshore_line_pipe & d.cause.isin(THREATS)
    e = d[m].copy()
    e["decade"] = [next((k for k, (a, b) in DEC_EDGES.items() if a <= y < b), None) if y == y else None
                   for y in e.install_year]
    e["smys_class"] = [next((k for k, (a, b) in phmsa.SMYS_CLASSES.items() if a <= h < b), None) if h == h else None
                       for h in e.hoop_pct_smys]
    return e


def rates() -> dict:
    exp, ev = exposure(), events()
    n_all = len(ev)
    mi_all = sum(exp["decade"].values())
    r0 = n_all / mi_all
    out = dict(years=list(YEARS), threats=list(THREATS), n_events=n_all, mile_years=mi_all,
               rate_per_1000mi_yr=1000 * r0, decade={}, smys={})
    for key, col, edges in (("decade", "decade", exp["decade"]), ("smys", "smys_class", exp["smys"])):
        known = ev[col].notna()
        # events with unknown bin are spread pro rata, so the factors average to 1 over the exposure
        scale = n_all / max(known.sum(), 1)
        for b, mi in edges.items():
            k = int((ev[col] == b).sum())
            if mi <= 0:
                continue
            lo, hi = _garwood(k, mi)
            out[key][b] = dict(events=k, mile_years=mi, rate_per_1000mi_yr=1000 * k * scale / mi,
                               ci95=(1000 * lo * scale, 1000 * hi * scale), RR=(k * scale / mi) / r0)
    return out


def segment_rate(decade_share: dict, smys_share: dict, r: dict | None = None) -> float:
    """Expected baseline incident rate (per 1000 mile-years) of a segment whose decade and %SMYS are
    known only as the operator's mileage shares (priors)."""
    r = r or rates()
    rr_d = sum(decade_share.get(b, 0) * v["RR"] for b, v in r["decade"].items()) / max(
        sum(decade_share.get(b, 0) for b in r["decade"]), 1e-12)
    rr_s = sum(smys_share.get(b, 0) * v["RR"] for b, v in r["smys"].items()) / max(
        sum(smys_share.get(b, 0) for b in r["smys"]), 1e-12)
    return r["rate_per_1000mi_yr"] * rr_d * rr_s
