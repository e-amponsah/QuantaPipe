"""Integrity layer: ranked inspection list per hydrogen-blend scenario, against the empirical baseline.

Plugs into gas transmission integrity management (49 CFR 192 Subpart O): threat identification ->
risk ranking -> inspection scheduling. Two rankings of the same segments:
  empirical  history-only risk scoring (PHMSA rate by vintage / %SMYS mix x length): what an
             operator's relative-risk model gives without ground motion or hydrogen physics
  hybrid     M4: empirical x InSAR ground-strain factor x hydrogen toughness factor (blend x)
Ground hazard flag (separate from the risk score): at InSAR/GNSS-resolved scales subsidence adds
little continuum strain (docs/M4_RISK_MODEL.md), but fast subsidence is where localised hazards
(earth fissures, abrupt settlement at crossings and structures) occur. Segments are flagged by their
fastest sinking point v_min, in units of the InSAR-vs-GNSS scatter sigma (valley rms,
src/insar/gnss.py): "fast" v_min <= -3 sigma, "sinking" <= -2 sigma, "none" otherwise, "no data"
where the quality mask leaves fewer than 3 samples on the segment.
Outputs: the ranked list, and how much of the hybrid-model risk the first k km of each list cover
(risk-capture curve), i.e. what the empirical list misses for a fixed inspection budget.

Usage:
  python -m src.integrity.rank --blend 0.20 --top 25
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
M4 = ROOT / "results" / "m4"
OUT = ROOT / "results" / "m5"
BUDGETS_KM = (10, 25, 50, 100)
PROC = ROOT / "data" / "processed"
HAZARD_SIGMAS = {"fast": 3.0, "sinking": 2.0}


def hazard(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Add v_min, grad_max, settlement over the record and the hazard tier to a segment table."""
    gm = pd.read_csv(PROC / "segment_ground_motion.csv")[["segment_id", "v_min", "grad_max"]]
    sigma = json.loads((PROC / "gnss_validation.json").read_text())["zones"]["valley"]["vertical"]["rms_mm_yr"]
    years = json.loads((M4 / "summary.json").read_text())["parameters"]
    years = next(p["value"] for p in years if p["k"] == "insar_years")
    df = df.drop(columns=[c for c in ("v_min", "grad_max") if c in df]).merge(gm, on="segment_id", how="left")
    thr = {k: -m * sigma for k, m in HAZARD_SIGMAS.items()}
    df["hazard"] = np.select([df.v_min.isna(), df.v_min <= thr["fast"], df.v_min <= thr["sinking"]],
                             ["no data", "fast", "sinking"], "none")
    df["settlement_m"] = df.v_min * years / 1000.0
    info = dict(sigma_mm_yr=sigma, thresholds_mm_yr=thr, record_years=years,
                km={k: float(df.loc[df.hazard == k, "length_km"].sum()) for k in ("fast", "sinking", "none", "no data")})
    return df, info


def load(blend: float) -> pd.DataFrame:
    df = pd.read_csv(M4 / "segment_risk.csv")
    k = f"{blend:.2f}"
    if f"expected_per_yr_{k}" not in df:
        raise SystemExit(f"blend {blend} not computed by M4; available: "
                         f"{sorted(c.split('_')[-1] for c in df if c.startswith('expected_per_yr_'))}")
    df["risk_hybrid"] = df[f"expected_per_yr_{k}"]
    df["risk_empirical"] = df.r_base / 1000 * df.length_km / 1.609344
    return df


def capture(df: pd.DataFrame, by: str, budgets=BUDGETS_KM) -> dict:
    """Share of the total hybrid-model risk inside the first `b` km of the list ranked by `by`."""
    d = df.sort_values(by, ascending=False)
    km = d.length_km.cumsum().values
    risk = d.risk_hybrid.cumsum().values / d.risk_hybrid.sum()
    return {b: float(risk[np.searchsorted(km, b, side="right") - 1]) if km[0] <= b else 0.0 for b in budgets}


def rank(blend: float = 0.20, top: int = 25) -> dict:
    df = load(blend)
    df = df.sort_values("risk_hybrid", ascending=False).reset_index(drop=True)
    df["rank_hybrid"] = np.arange(1, len(df) + 1)
    df["rank_empirical"] = df.risk_empirical.rank(ascending=False, method="min").astype(int)
    df, hz = hazard(df)
    tied = df.risk_empirical.nunique()
    out = dict(blend=blend, segments=len(df), km=float(df.length_km.sum()),
               expected_ruptures_per_yr=dict(hybrid=float(df.risk_hybrid.sum()), empirical=float(df.risk_empirical.sum())),
               distinct_empirical_scores=int(tied),
               capture=dict(hybrid=capture(df, "risk_hybrid"), empirical=capture(df, "risk_empirical")),
               hazard=hz, insar=bool(df.get("curvature_per_m", pd.Series([0])).fillna(0).gt(0).any()))
    cols = ["rank_hybrid", "rank_empirical", "segment_id", "operator", "lat", "lon", "length_km", "risk_hybrid",
            "risk_empirical", "M_G", f"M_H_{blend:.2f}", "v_mean_mm_yr", "v_min", "settlement_m", "hazard", "curvature_per_m"]
    lst = df[[c for c in cols if c in df]]
    OUT.mkdir(parents=True, exist_ok=True)
    lst.to_csv(OUT / f"inspection_list_h2_{int(round(blend * 100)):03d}.csv", index=False)
    (OUT / f"summary_h2_{int(round(blend * 100)):03d}.json").write_text(json.dumps(out, indent=1))
    out["top"] = lst.head(top)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Ranked pipeline inspection list under hydrogen blending")
    ap.add_argument("--blend", type=float, default=0.20, help="H2 volume fraction, e.g. 0.05, 0.20, 1.0")
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()
    r = rank(a.blend, a.top)
    print(f"H2 blend {a.blend:.0%}: {r['segments']} segments, {r['km']:.0f} km; expected ruptures/yr "
          f"hybrid {r['expected_ruptures_per_yr']['hybrid']:.4f} vs history-only {r['expected_ruptures_per_yr']['empirical']:.4f}"
          + ("" if r["insar"] else "   [InSAR ground motion not yet included]"))
    print("share of risk captured by inspecting the first k km:")
    for b in BUDGETS_KM:
        print(f"  {b:4d} km   hybrid list {r['capture']['hybrid'][b]:6.1%}   history-only list {r['capture']['empirical'][b]:6.1%}")
    h = r["hazard"]
    print(f"ground hazard (sigma {h['sigma_mm_yr']:.1f} mm/yr): " + ", ".join(f"{k} {v:.0f} km" for k, v in h["km"].items()))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(r["top"].to_string(index=False, float_format=lambda x: f"{x:.3g}"))


if __name__ == "__main__":
    main()
