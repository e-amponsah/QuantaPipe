"""M2 step 2: correlated correction to the PBE energetics of H at Fe sites, from Fe clusters.

Periodic PBE (step 1) gives the H site energies; PBE's error for them comes from the local
Fe-H bond: open-shell Fe 3d electrons, the physics M1 validates on FeH (where PBE overbinds by
~1 eV). For each site X the cluster cut from the periodic structure around H gives

  dE_m(X)  = E_m(Fe_n H) - E_m(Fe_n) - 1/2 E_m(H2)       (Fe_n at the same positions, H removed)
  delta(X) = dE_composite(X) - dE_PBE(X)

with the M1 composite: E = E_UCCSD(T)[full cluster, Ar core frozen]
                           + (E_DMRG[CAS] - E_UCCSD(T)[CAS]),
CAS = AVAS(H 1s + 3d/4s of every Fe in the cluster), i.e. every unpaired electron of the cluster
(ROHF-based CASCI treats everything outside the CAS as doubly occupied, so no open shell may
stay outside). Small CAS (FCI dimension <= EXACT_MAX_DIM) are solved exactly instead of by DMRG.

Corrections to the periodic quantities:
  E_sol(T)          += delta(T)
  barrier X-T       += delta(X) - delta(T)           (X = O, TT)
  vacancy binding   += delta(T) - delta(vac)          (E_b > 0 = trapped)
Spin: bare Fe clusters have several close high-spin states. Every species is scanned with PBE
over 2S in [2n, 3.5n] (Fe_n; odd values bracketing it for Fe_n H); UCCSD(T) is run on the
PBE-lowest states within SPIN_WINDOW_EV, and each method takes its own lowest state.

Geometry: the relaxed 54-atom PBE structure when results/steel/dft has it, else the ideal site.
Cluster k1 = Fe bonded to H (<= 2.1 A): T Fe4, O Fe6, TT Fe5, vacancy Fe5. Cluster k2 adds the
next Fe shell where UCCSD(T) is still affordable (T: Fe8), as the cluster-size check.

Usage:
  python -m src.steel.cluster_correction run --task T_k1_FeH     (one species; cluster campaign)
  python -m src.steel.cluster_correction list
  python -m src.steel.cluster_correction summarise
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "steel" / "cluster"
DFT = ROOT / "results" / "steel" / "dft"
log = logging.getLogger("cluster")

BASIS = "x2c-svpall"
RELATIVISTIC = "x2c"
FROZEN = "Ar"
H2_BOND_A = 0.7414                     # experimental r_e; the same geometry for every method
SITE_CONFIG = {"T": "H_T_n3", "O": "H_O_n3", "TT": "H_TT_n3", "vac": "vac_H_n3"}
BONDED_A = 2.1                         # k1: Fe within this distance of H
K2_RADIUS_A = {"T": 2.6}               # k2 (cluster-size check) where UCCSD(T) is affordable
SPIN_WINDOW_EV = 0.30                  # UCCSD(T) on PBE states within this window of the PBE minimum
MAX_CC_SPINS = 2
EXACT_MAX_DIM = 20_000_000             # exact CASCI below this many determinants, DMRG above
DMRG_BOND_DIMS = (250, 500, 1000, 1500)
HARTREE_TO_EV = 27.211386245988


# ------------------------------------------------------------------ geometry
def site_structure(site: str, a0: float | None = None):
    """(Atoms of the periodic configuration, source): relaxed 54-atom PBE if available, else ideal."""
    from ase import Atoms
    from .structures import all_configs

    name = SITE_CONFIG[site]
    cfg = all_configs(a0 or _a0())[name]
    for d, src in ((DFT / "configs", "relaxed+zpe"), (DFT / "relaxed", "relaxed")):
        f = d / f"{name}.json"
        if f.exists():
            s = json.loads(f.read_text())["structure"]
            return Atoms(s["symbols"], positions=s["positions"], cell=s["cell"], pbc=True), f"{src}:{name}"
    return cfg.atoms, f"ideal:{name}"


def _a0() -> float:
    f = DFT / "reference" / "a0.json"
    return json.loads(f.read_text())["a0_A"] if f.exists() else 2.8305


def carve(atoms, radius: float) -> list[tuple[str, tuple[float, float, float]]]:
    """Fe within `radius` of the (single) H, as a molecule centred on H; Fe ordered by distance."""
    sym = atoms.get_chemical_symbols()
    h = [i for i, s in enumerate(sym) if s == "H"]
    assert len(h) == 1, "one H per configuration"
    fe = [i for i, s in enumerate(sym) if s == "Fe"]
    vec = atoms.get_distances(h[0], fe, mic=True, vector=True)
    d = np.linalg.norm(vec, axis=1)
    keep = [j for j in np.argsort(d) if d[j] <= radius]
    return [("Fe", tuple(float(x) for x in vec[j])) for j in keep] + [("H", (0.0, 0.0, 0.0))]


@dataclass(frozen=True)
class Task:
    key: str          # e.g. T_k1_FeH, T_k1_Fe, H2
    site: str | None
    k: int | None
    with_h: bool


def tasks() -> list[Task]:
    out = [Task("H2", None, None, True)]
    for site in SITE_CONFIG:
        for k in (1, 2):
            if k == 2 and site not in K2_RADIUS_A:
                continue
            out += [Task(f"{site}_k{k}_FeH", site, k, True), Task(f"{site}_k{k}_Fe", site, k, False)]
    return out


def task_atoms(t: Task) -> tuple[list, str]:
    if t.site is None:
        return [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, H2_BOND_A))], "H2 at the experimental r_e"
    atoms, src = site_structure(t.site)
    mol_atoms = carve(atoms, BONDED_A if t.k == 1 else K2_RADIUS_A[t.site])
    if not t.with_h:
        mol_atoms = [a for a in mol_atoms if a[0] != "H"]
    return mol_atoms, src


def spin_candidates(n_fe: int, with_h: bool) -> list[int]:
    """2S for Fe_n: even values covering 2.0-3.5 unpaired electrons per Fe (bare Fe clusters carry
    ~3 mu_B/atom); Fe_n H: the odd values bracketing them. H2: singlet."""
    if n_fe == 0:
        return [0]
    even = list(range(2 * n_fe, int(math.floor(3.5 * n_fe)) + 1, 2))
    return sorted({s + d for s in even for d in (-1, 1)}) if with_h else even


# ------------------------------------------------------------------ one species
def run_species(t: Task, max_memory_mb: int = 60000, threads: int | None = None) -> dict:
    from ..quantum.active_space import select_active_space
    from ..quantum.classical import CCConvergenceError, ccsd_t_cas, ccsd_t_full, dmrg_cas, exact_cas
    from ..quantum.constants import FROZEN_CORE_ORBITALS
    from ..quantum.meanfield import Species, build_mol, run_mean_field
    from ..quantum.resources import fci_dimension

    atoms, src = task_atoms(t)
    n_fe = sum(1 for a in atoms if a[0] == "Fe")
    rec = dict(key=t.key, site=t.site, k=t.k, with_h=t.with_h, n_fe=n_fe, geometry=src, atoms=atoms,
               basis=BASIS, relativistic=RELATIVISTIC, frozen_core=FROZEN)
    t0 = time.time()

    # 1) PBE over the spin candidates (the DFT side of delta, and the spin-state ranking)
    pbe = {}
    dms = {}
    for s2 in spin_candidates(n_fe, t.with_h):
        mol = build_mol(Species(t.key, atoms, s2), BASIS, max_memory_mb=max_memory_mb)
        try:
            r = run_mean_field(mol, "uks", xc="PBE", relativistic=RELATIVISTIC, guesses=("minao", "atom"))
            pbe[s2] = dict(energy=r.energy, stable=r.stable, guess=r.guess)
            dms[s2] = r.mf.make_rdm1()
        except Exception as exc:
            pbe[s2] = dict(energy=None, error=str(exc))
        log.info("  %s PBE 2S=%d: %s", t.key, s2, pbe[s2].get("energy"))
    rec["pbe"] = {str(k): v for k, v in pbe.items()}
    ok = {s: v["energy"] for s, v in pbe.items() if v.get("energy") is not None}
    if not ok:
        raise RuntimeError(f"{t.key}: no PBE solution converged")
    s_pbe = min(ok, key=ok.get)
    rec["PBE"] = dict(energy=ok[s_pbe], spin=s_pbe)
    nao = build_mol(Species(t.key, atoms, s_pbe), BASIS).nao
    rec["nao"] = nao

    # 2) ROHF + UCCSD(T) on the lowest PBE states (from the PBE density)
    window = sorted((s for s in ok if (ok[s] - ok[s_pbe]) * HARTREE_TO_EV <= SPIN_WINDOW_EV), key=ok.get)
    cc = {}
    mfs = {}
    for s2 in window[:MAX_CC_SPINS]:
        mol = build_mol(Species(t.key, atoms, s2), BASIS, max_memory_mb=max_memory_mb)
        mfr = run_mean_field(mol, "rohf", relativistic=RELATIVISTIC, dm0=dms[s2], guesses=("minao",))
        entry = dict(rohf=mfr.energy, rohf_stable=mfr.stable)
        nfz = sum(FROZEN_CORE_ORBITALS[FROZEN][a[0]] for a in atoms)
        if mol.nelectron - 2 * nfz <= 1:
            entry.update(ccsd=mfr.energy, ccsd_t=mfr.energy)
        else:
            try:
                r = ccsd_t_full(mfr.mf, nfz)
                entry.update(ccsd=r.e_ccsd, ccsd_t=r.e_ccsd_t, t1_diagnostic=r.t1_diagnostic, max_t1=r.max_t1,
                             attempt=r.attempt)
            except CCConvergenceError as exc:
                entry.update(ccsd=None, ccsd_t=None, error=str(exc))
        cc[s2] = entry
        mfs[s2] = mfr.mf
        log.info("  %s UCCSD(T) 2S=%d: %s (%.0fs)", t.key, s2, entry.get("ccsd_t"), time.time() - t0)
    rec["cc"] = {str(k): v for k, v in cc.items()}
    cc_ok = {s: v["ccsd_t"] for s, v in cc.items() if v.get("ccsd_t") is not None}
    if not cc_ok:
        rec["CCSD(T)"] = rec["composite"] = None
        rec["seconds"] = time.time() - t0
        return rec
    s_cc = min(cc_ok, key=cc_ok.get)
    rec["CCSD(T)"] = dict(energy=cc_ok[s_cc], spin=s_cc)

    # 3) active-space correction on the CCSD(T)-lowest state
    if n_fe == 0:   # H2: 2 electrons, CCSD is exact in the basis
        rec["composite"] = dict(energy=cc_ok[s_cc], spin=s_cc, solver="CCSD=FCI (2 electrons)")
    else:
        labels = ["Fe 3d", "Fe 4s"] + (["H 1s"] if t.with_h else [])
        asp = select_active_space(mfs[s_cc], labels, minao="minao")
        dim = fci_dimension(asp.norb, asp.nelec)
        cas = dict(norb=asp.norb, nelec=[int(x) for x in asp.nelec], qubits=asp.n_qubits, fci_dim=int(dim))
        OUT.joinpath("cas").mkdir(parents=True, exist_ok=True)
        asp.save(OUT / "cas" / f"{t.key}.npz")            # for FTQC estimates and a hardware run
        try:
            ccc = ccsd_t_cas(asp)
            cas.update(ccsd_t=ccc.e_ccsd_t, t1_diagnostic=ccc.t1_diagnostic)
        except (CCConvergenceError, ValueError) as exc:
            ccc = None
            cas["ccsd_t_error"] = str(exc)
        if dim <= EXACT_MAX_DIM:
            sol = exact_cas(asp)
            cas.update(solver="exact", energy=sol.energy, s2=sol.s2)
        else:
            sol = dmrg_cas(asp, bond_dims=DMRG_BOND_DIMS, n_threads=threads)
            cas.update(solver=f"DMRG(SU2, M={DMRG_BOND_DIMS[-1]})", energy=sol.energy,
                       sweep_energies=sol.extra.get("sweep_energies"))
        rec["cas"] = cas
        rec["composite"] = None if ccc is None else dict(
            energy=cc_ok[s_cc] + sol.energy - ccc.e_ccsd_t, spin=s_cc, solver=cas["solver"])
        log.info("  %s CAS(%de,%do) %s: composite %s (%.0fs)", t.key, sum(asp.nelec), asp.norb, cas["solver"],
                 rec["composite"] and rec["composite"]["energy"], time.time() - t0)
    rec["seconds"] = time.time() - t0
    return rec


# ------------------------------------------------------------------ analysis
def _energy(rec: dict | None, method: str) -> float | None:
    v = rec and rec.get(method)
    return v["energy"] if v else None


def summarise() -> dict:
    pts = {f.stem: json.loads(f.read_text()) for f in (OUT / "points").glob("*.json")}
    out = dict(method=__doc__.split("\n\n")[1], sites={}, corrections={})
    for site in SITE_CONFIG:
        for k in (1, 2):
            fh, f, h2 = pts.get(f"{site}_k{k}_FeH"), pts.get(f"{site}_k{k}_Fe"), pts.get("H2")
            if not (fh and f and h2):
                continue
            row = dict(n_fe=fh["n_fe"], geometry=fh["geometry"], spins={})
            for m in ("PBE", "CCSD(T)", "composite"):
                e = [_energy(fh, m), _energy(f, m), _energy(h2, m)]
                row[f"dE_{m}_eV"] = None if None in e else (e[0] - e[1] - 0.5 * e[2]) * HARTREE_TO_EV
                row["spins"][m] = [fh.get(m, {}) and fh[m]["spin"], f.get(m, {}) and f[m]["spin"]]
            for m in ("CCSD(T)", "composite"):
                a, b = row[f"dE_{m}_eV"], row["dE_PBE_eV"]
                row[f"delta_{m}_eV"] = None if a is None or b is None else a - b
            row["cas"] = fh.get("cas", {}) and {x: fh["cas"].get(x) for x in ("norb", "nelec", "qubits", "fci_dim", "solver")}
            out["sites"][f"{site}_k{k}"] = row
    d = {s: out["sites"].get(f"{s}_k1", {}).get("delta_composite_eV") for s in SITE_CONFIG}
    c = out["corrections"]
    c["solution_T_eV"] = d["T"]
    for x in ("O", "TT"):
        c[f"barrier_{x}-T_eV"] = None if None in (d[x], d["T"]) else d[x] - d["T"]
    c["vacancy_binding_eV"] = None if None in (d["T"], d["vac"]) else d["T"] - d["vac"]
    if "T_k2" in out["sites"] and "T_k1" in out["sites"]:
        a, b = out["sites"]["T_k2"].get("delta_composite_eV"), out["sites"]["T_k1"].get("delta_composite_eV")
        c["cluster_size_change_T_eV"] = None if None in (a, b) else a - b
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--task", required=True, choices=[t.key for t in tasks()])
    p.add_argument("--max-memory-mb", type=int, default=60000)
    sub.add_parser("list")
    sub.add_parser("summarise")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s %(message)s")
    if a.cmd == "run":
        t = next(t for t in tasks() if t.key == a.task)
        threads = int(os.environ.get("OMP_NUM_THREADS") or 0) or None   # the job's cores, not the node's
        rec = run_species(t, max_memory_mb=a.max_memory_mb, threads=threads)
        (OUT / "points").mkdir(parents=True, exist_ok=True)
        tmp = OUT / "points" / f"{t.key}.tmp"
        tmp.write_text(json.dumps(rec, indent=1, default=float))
        tmp.replace(OUT / "points" / f"{t.key}.json")
        log.info("%s done in %.0fs", t.key, rec["seconds"])
    elif a.cmd == "list":
        for t in tasks():
            atoms, src = task_atoms(t)
            n_fe = sum(1 for x in atoms if x[0] == "Fe")
            print(f"{t.key:12s} Fe{n_fe}{'H' if t.with_h else ''}  2S in {spin_candidates(n_fe, t.with_h)}  {src}")
    else:
        print(json.dumps(summarise(), indent=1))


if __name__ == "__main__":
    main()
