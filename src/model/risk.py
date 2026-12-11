"""M4 hybrid risk model: segment rupture rate under hydrogen blending, from history + physics + InSAR.

  rate(segment, x_H2) = r_base(segment)        PHMSA history: decade and %SMYS mix (src/model/baseline.py)
                        * M_G(segment)          ground strain from InSAR: imposed bending + axial stress
                        * M_H(segment, x_H2)    hydrogen: toughness loss from quantum-informed physics

Flaw-population argument (one assumption, q, varied in the sensitivity analysis): with flaw sizes
distributed as n(a) ~ a^-q, failures need a > a_c ~ (K/sigma)^2, so the rate scales as
(K/sigma)^(2(1-q)). Hence
  M_H = r^(2(1-q))                 r = K_H/K_0 from src/model/hydrogen.py
  M_G = sum over flaw orientation of sigma^(2(q-1)), relative to no ground strain:
        axial flaws see the hoop stress S_h; circumferential flaws the longitudinal stress
        S_L = nu S_h + S_b + S_ax (tensile part, capped at SMYS), with S_b = E (D/2) kappa,
        kappa = InSAR curvature accumulated over the record, and S_ax = E k eps_tt T: eps_tt the
        compaction-model (Riesz) axial ground strain rate along the route, k its GNSS-calibrated
        upper-bound amplitude (src/insar/gnss.py), T the record length. Pipe follows the soil (upper bound).
Per segment, unknown pipe attributes (vintage, steel class, %SMYS, diameter) enter as the operator's
PHMSA mileage mix (priors), MOP and SMYS as the operator's PHMSA incident-report medians.

Ablation (what the quantum layer changes): the energies that control M_H (E_sol at the T site and
E_b at the decohesion site) are sampled with DFT-level uncertainty (sigma = 0.10 eV) and with the
chemical-accuracy target of the quantum solver (sigma = 0.02 eV, ~1.6 mEh / 0.04 eV at 2 sigma); the
spread of the predicted risk and the stability of the top-ranked segments are compared.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import phmsa, steel
from . import baseline, hydrogen
from .parameters import P

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "m4"
PROC = ROOT / "data" / "processed"
BLENDS = (0.0, 0.05, 0.20, 1.0)
SIGMA_DFT_EV, SIGMA_QC_EV = 0.10, 0.02
DIAM_IN = {"4LESS": 4, "58OVER": 58}


def m2_energies() -> dict:
    """E_sol^ZPE (T site) and the decohesion-site binding from M2 when available, else fallbacks."""
    out = dict(E_sol_zpe=P["E_sol_zpe_T_eV"].value, E_sol_source="fallback: experimental heat of solution",
               E_b=P["E_b_interface_eV"].value, E_b_source=P["E_b_interface_eV"].source)
    f = ROOT / "results" / "steel" / "dft" / "summary.json"
    if f.exists():
        s = json.loads(f.read_text())
        v = s.get("experiment", {}).get("solution", {}).get("dft_zpe")
        if v and v.get("value") is not None:
            # uncorrected PBE is recorded but not used: it is less accurate than experiment (the
            # point of the quantum correction); the model switches to M2 once the correction exists
            out.update(E_sol_pbe=v["value"], E_sol_pbe_cell=v["cell"])
            c = ROOT / "results" / "steel" / "cluster" / "summary.json"
            if c.exists():
                d = json.loads(c.read_text()).get("corrections", {}).get("solution_T_eV")
                if d is not None:
                    out.update(E_sol_zpe=v["value"] + d,
                               E_sol_source=f"M2 PBE ({v['cell']}) + cluster correction {d:+.3f} eV")
    return out


def operator_mechanics(op_id: int) -> dict:
    """Operator's typical MOP (psig) and SMYS (psi) per steel class from its PHMSA incident reports
    (all states); national class medians where the operator has none."""
    d = phmsa.incidents()
    d = d.assign(cls=[steel.classify(g, y) for g, y in zip(d.grade, d.install_year)])
    own = d[d.operator_id == op_id]
    mop = own.mop_psig.median() if own.mop_psig.notna().sum() >= 3 else d.mop_psig.median()
    smys = {}
    for c in steel.CLASSES:
        s = own[own.cls == c].smys_psi.dropna()
        s = s if len(s) >= 3 else d[d.cls == c].smys_psi.dropna()
        smys[c] = float(s.median())
    return dict(mop_psig=float(mop), smys_psi=smys)


def M_H(r: float, q: float = P["flaw_exponent_q"].value) -> float:
    return float(max(r, 1e-6) ** (2 * (1 - q)))


def M_G(s_h: float, s_b: float, s_ax: float = 0.0, s_cap: float = np.inf,
        q: float = P["flaw_exponent_q"].value, nu: float = P["nu"].value) -> float:
    """s_b >= 0 bending (adds tension at one fibre); s_ax axial (signed, tension > 0); compressive
    longitudinal stress does not open circumferential flaws; elastic stress capped at s_cap."""
    e = 2 * (q - 1)
    s_l = min(max(nu * s_h + s_ax + s_b, 0.0), s_cap)
    return float((s_h ** e + s_l ** e) / (s_h ** e + abs(nu * s_h) ** e))


def segment_table() -> pd.DataFrame:
    import geopandas as gpd
    seg = gpd.read_file(PROC / "corridor_segments.geojson")
    gm = PROC / "segment_ground_motion.csv"
    if gm.exists():
        seg = seg.merge(pd.read_csv(gm), on="segment_id", how="left")
    else:
        seg["curv_max"] = np.nan
    return pd.DataFrame(seg.drop(columns="geometry"))


def run(blends=BLENDS, n_samples: int = 400, seed: int = 0) -> dict:
    from ..data.corridor import OPERATORS
    rng = np.random.default_rng(seed)
    pri = json.loads((PROC / "operator_priors.json").read_text())
    rates = baseline.rates()
    en = m2_energies()
    T, E = P["T_K"].value, P["E_GPa"].value * 1e9
    seg = segment_table()
    k_h = P["horizontal_strain_scale"].value
    gv = PROC / "gnss_validation.json"
    if gv.exists():
        k_h = json.loads(gv.read_text())["horizontal"]["k_upper_bound"]
    rows = []
    for name, (op_id, _) in OPERATORS.items():
        p = pri[name]
        mech = operator_mechanics(op_id)
        cls_share = steel.class_shares_from_decades(p["decade_share"])
        r_base = baseline.segment_rate(p["decade_share"], p["pct_smys_share"], rates)
        f_smys = sum(p["pct_smys_share"].get(k, 0) * (lo + hi) / 200 for k, (lo, hi) in phmsa.SMYS_CLASSES.items())
        diam = p["miles_by_diameter"]
        D_in = sum(float(DIAM_IN.get(k, k)) * v for k, v in diam.items()) / max(sum(diam.values()), 1e-9)
        mop_bar = mech["mop_psig"] * 0.0689476
        for _, s in seg[seg.operator == name].iterrows():
            eps_ax = s.get("eps_ax_max_per_yr")
            # tensile part only: no credit is taken for axial compression (integrity practice)
            eps_ax = max(float(eps_ax), 0.0) * k_h * P["insar_years"].value if eps_ax == eps_ax and eps_ax is not None else 0.0
            kappa = (s.get("curv_max") or 0.0) * 1e-9 * P["insar_years"].value if s.get("curv_max") == s.get("curv_max") else 0.0
            row = dict(segment_id=s.segment_id, operator=name, lon=s.lon, lat=s.lat, length_km=s.length_m / 1000,
                       r_base=r_base, curvature_per_m=kappa, axial_strain=eps_ax, v_mean_mm_yr=s.get("v_mean"), D_in=D_in, mop_bar=mop_bar)
            mg = 0.0
            for c, w in cls_share.items():
                s_h = f_smys * mech["smys_psi"][c] * 6894.76
                s_b = E * (D_in * 0.0254 / 2) * kappa
                mg += w * M_G(s_h, s_b, E * eps_ax, mech["smys_psi"][c] * 6894.76)
            row["M_G"] = mg
            for x in blends:
                mh = 0.0
                for c, w in cls_share.items():
                    y = P["yield_over_smys"].value * mech["smys_psi"][c] * 6894.76 / 1e6
                    rr = hydrogen.chain(x * mop_bar, y, en["E_sol_zpe"], en["E_b"], T)["toughness_ratio"]
                    mh += w * M_H(rr)
                row[f"M_H_{x:.2f}"] = mh
                row[f"rate_{x:.2f}"] = r_base * mg * mh          # per 1000 mile-years
                row[f"expected_per_yr_{x:.2f}"] = row[f"rate_{x:.2f}"] / 1000 * row["length_km"] / 1.609344
            rows.append(row)
    df = pd.DataFrame(rows)
    abl = ablation(df, blends, en, n_samples, rng)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "segment_risk.csv", index=False)
    summary = dict(energies=en, baseline=dict(rate_per_1000mi_yr=rates["rate_per_1000mi_yr"], n_events=rates["n_events"],
                                              mile_years=rates["mile_years"], years=rates["years"]),
                   corridor={f"{x:.2f}": dict(expected_ruptures_per_yr=float(df[f"expected_per_yr_{x:.2f}"].sum()),
                                              mean_M_H=float(df[f"M_H_{x:.2f}"].mean())) for x in blends},
                   M_G=dict(max=float(df.M_G.max()), n_above_1_1=int((df.M_G > 1.1).sum()), horizontal_strain_scale=k_h,
                            axial_strain_max=float(df.axial_strain.max()), axial_stress_max_MPa=float(df.axial_strain.max() * E / 1e6),
                            insar_available=bool(df.curvature_per_m.gt(0).any())),
                   ablation=abl, parameters=[dict(k=k, status=v.status, value=v.value) for k, v in P.items()])
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    return summary


def ablation(df: pd.DataFrame, blends, en: dict, n: int, rng) -> dict:
    """Spread of the corridor's expected ruptures and stability of the top-20 segments when the
    controlling energies carry DFT-level vs chemical-accuracy uncertainty (20 % H2 blend)."""
    x = 0.20 if 0.20 in blends else blends[-1]
    T = P["T_K"].value
    key = f"{x:.2f}"
    out = {}
    base_rank = set(df.sort_values(f"rate_{key}", ascending=False).segment_id[:20])
    for label, sig in (("DFT_0.10eV", SIGMA_DFT_EV), ("quantum_target_0.02eV", SIGMA_QC_EV)):
        tot, overlap = [], []
        for _ in range(n):
            es, eb = en["E_sol_zpe"] + rng.normal(0, sig), en["E_b"] + rng.normal(0, sig)
            mh_by_op = {}
            for op, g in df.groupby("operator"):
                y = 400.0   # MPa; the energy sensitivity, not the strength, is under test here
                rr = hydrogen.chain(x * g.mop_bar.iloc[0], y, es, eb, T)["toughness_ratio"]
                mh_by_op[op] = M_H(rr)
            rate = df.r_base * df.M_G * df.operator.map(mh_by_op)
            tot.append(float((rate / 1000 * df.length_km / 1.609344).sum()))
            top = set(df.assign(r=rate).sort_values("r", ascending=False).segment_id[:20])
            overlap.append(len(top & base_rank) / 20)
        tot = np.array(tot)
        out[label] = dict(sigma_eV=sig, expected_ruptures_p05=float(np.percentile(tot, 5)),
                          median=float(np.median(tot)), p95=float(np.percentile(tot, 95)),
                          p95_over_p05=float(np.percentile(tot, 95) / max(np.percentile(tot, 5), 1e-12)),
                          top20_overlap_mean=float(np.mean(overlap)))
    return out


def main() -> None:
    s = run()
    print(json.dumps({k: s[k] for k in ("energies", "baseline", "corridor", "M_G", "ablation")}, indent=1, default=float))


if __name__ == "__main__":
    main()
