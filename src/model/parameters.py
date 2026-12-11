"""Every number the M4 risk model uses, with its source and how far it is verified.

status:
  verified     read in the cited source during this project
  M2           computed by this project (src/steel); the value here is the fallback until M2 lands
  unverified   literature value quoted from memory; check against the cited source before relying on it
  assumption   modelling choice, varied in the sensitivity analysis
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Param:
    value: float
    unit: str
    source: str
    status: str
    low: float | None = None       # sensitivity range
    high: float | None = None


P = {
    # --- hydrogen in the lattice (M2) ---
    "E_sol_zpe_T_eV": Param(0.296, "eV", "ZPE-inclusive solution energy at T sites. Fallback: experimental heat of "
                            "solution, Hirth (1980) via src/steel/reference.py; replaced by M2 E_sol_zpe (PBE 54-atom, "
                            "+ cluster correction)", "M2"),
    "zpe_H2_eV": Param(0.2676, "eV", "M2 fe_dft_ref (PBE H2, harmonic); exp. ~0.27", "verified"),
    "H2_bond_A": Param(0.7414, "A", "H2 r_e (rotational constant of the gas)", "verified"),
    "T_sites_per_Fe": Param(6.0, "-", "bcc: 6 tetrahedral interstitial sites per Fe atom (crystallography)", "verified"),
    "V_H_cm3_mol": Param(2.0, "cm^3/mol", "partial molar volume of H in Fe: Valiveti & Neeraj, arXiv:2408.15414, Table 1", "verified"),
    "V_M_cm3_mol": Param(7.116, "cm^3/mol", "molar volume of Fe: Valiveti & Neeraj, arXiv:2408.15414, Table 1", "verified"),
    "E_b_dislocation_eV": Param(20.2 / 96.485, "eV", "dislocation binding 20.2 kJ/mol: Valiveti & Neeraj, arXiv:2408.15414, Table 1", "verified"),
    # --- decohesion site (interface trap) and cohesion law ---
    "E_b_interface_eV": Param(0.31, "eV", "H binding at the decohesion site (grain boundary / carbide interface); "
                              "~30 kJ/mol used by Serebrinsky, Carter & Ortiz, JMPS 52 (2004) 2403", "unverified", 0.2, 0.6),
    "cohesion_c1": Param(1.0467, "-", "cohesive strength ratio 1 - c1*theta + c2*theta^2 (Fe), Serebrinsky et al. JMPS 52 (2004) 2403",
                         "unverified"),
    "cohesion_c2": Param(0.1687, "-", "as above", "unverified"),
    "crack_tip_hydrostatic_over_yield": Param(2.5, "-", "peak hydrostatic stress ahead of a blunting crack tip / yield "
                                              "(Sofronis & McMeeking type analyses report ~2.5-4)", "unverified", 2.0, 4.0),
    # --- pipe mechanics ---
    "E_GPa": Param(200.0, "GPa", "Young's modulus of steel: Valiveti & Neeraj, arXiv:2408.15414, Table 1", "verified"),
    "nu": Param(0.3, "-", "Poisson's ratio: Valiveti & Neeraj, arXiv:2408.15414, Table 1", "verified"),
    "yield_over_smys": Param(1.1, "-", "actual yield / SMYS for line pipe", "assumption", 1.0, 1.3),
    "flaw_exponent_q": Param(2.0, "-", "flaw-size density n(a) ~ a^-q; rupture rate ~ a_c^(1-q), a_c ~ (K/sigma)^2, "
                             "so rate ~ (K/sigma)^(2(1-q))", "assumption", 1.5, 3.0),
    "T_K": Param(288.15, "K", "buried pipe temperature (15 C)", "assumption", 278.15, 308.15),
    "insar_years": Param(10.34, "yr", "DISP-S1 record 2016-07-24 to 2026-11-24 (43 chained dates); ground curvature accumulated over it, pipe assumed to follow the soil "
                         "(upper bound on imposed bending)", "assumption"),
    "horizontal_strain_scale": Param(0.1146, "-", "amplitude of horizontal ground strain relative to the elastic half-space "
                                     "compaction (Riesz) prediction: upper bound from 13 subsiding NGL MIDAS GNSS stations "
                                     "(src/insar/gnss.py, overwritten from data/processed/gnss_validation.json when present)",
                                     "calibrated", 0.0, 0.1146),
}


def table() -> list[dict]:
    return [dict(name=k, value=v.value, unit=v.unit, status=v.status, range=(v.low, v.high), source=v.source)
            for k, v in P.items()]
