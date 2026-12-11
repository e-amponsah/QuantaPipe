"""Diagnostic: does hardened ROHF-UCCSD(T) converge for FeH in the core-valence basis,
and what bond energy results (frozen Ar and frozen Ne)?"""
import json, sys
from src.quantum.classical import ccsd_t_full
from src.quantum.constants import HARTREE_TO_EV
from src.quantum.meanfield import Species, build_mol, run_mean_field
basis = {"Fe": "cc-pwcvtz-dk", "H": "cc-pvtz-dk"}
sp = {"H": Species("H", [("H", (0, 0, 0))], 1), "Fe": Species("Fe", [("Fe", (0, 0, 0))], 4),
      "FeH": Species("FeH", [("Fe", (0, 0, 0)), ("H", (0, 0, 1.563))], 3)}
out = {}
for fc, nf in (("Ar", 9), ("Ne", 5)):
    E = {}
    for k, s in sp.items():
        mol = build_mol(s, basis, max_memory_mb=10000)
        mf = run_mean_field(mol, "rohf", guesses=("minao",)).mf
        if mol.nelectron == 1:
            E[k] = mf.e_tot
            continue
        r = ccsd_t_full(mf, nf)
        E[k] = r.e_ccsd_t
        out[f"{k}_{fc}"] = dict(e=r.e_ccsd_t, attempt=r.attempt, t1_diag=r.t1_diagnostic, max_t1=r.max_t1)
        print(k, fc, out[f"{k}_{fc}"], flush=True)
    out[f"De_{fc}_ev"] = (E["Fe"] + E["H"] - E["FeH"]) * HARTREE_TO_EV
    print("De", fc, round(out[f"De_{fc}_ev"], 3), "eV", flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
