"""M1 validation experiment: FeH bond dissociation energy and the breakdown of CCSD(T).

For every species (H, Fe, FeH(r)) we compute
  ROHF, ROHF-UCCSD, ROHF-UCCSD(T)                       (full molecule, frozen core)
  exact CASCI, CCSD(T)-in-CAS, SQD (UCJ), SKQD             (active space)
  composite  E = E_CCSD(T)[full] + (E_solver[CAS] - E_CCSD(T)[CAS])
  NEVPT2[solver] = E_solver[CAS] + SC-NEVPT2(Psi_solver)     (multireference, all-electron)
  CASSCF-NEVPT2                                             (best classical multireference)
  UKS with a panel of density functionals                   (lowest stable solution)
and derive re, we, anharmonic ZPE, De, D0 (with the Fe 5D fine-structure correction),
compared with experiment.

Every point is checkpointed as JSON, so jobs can be resumed or split across cluster
HTCondor jobs (--only-points).

Usage:
  python -m src.quantum.experiments.feh_validation --config configs/feh_svp.toml
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

from ..active_space import select_active_space
from ..classical import CCConvergenceError, ccsd_t_cas, ccsd_t_full, dmrg_cas, exact_cas
from ..constants import FROZEN_CORE_ORBITALS
from ..multireference import casci_nevpt2, casscf_nevpt2, sci_to_fci
from ..meanfield import Species, build_mol, orbital_populations, run_mean_field
from ..resources import fci_dimension, ftqc_estimate
from ..skqd import KrylovSpec, skqd
from ..sqd import build_ucj, sample_exact, sqd_from_bitstrings

ROOT = Path(__file__).resolve().parents[3]
log = logging.getLogger("feh")


def species_list(cfg) -> list[tuple[str, Species, float | None]]:
    out = [("H", Species("H", [("H", (0.0, 0.0, 0.0))], 1), None),
           ("Fe", Species("Fe", [("Fe", (0.0, 0.0, 0.0))], 4), None)]
    for r in sorted(set(cfg["r_grid"])):
        out.append((f"FeH_r{r:.3f}", Species("FeH", [("Fe", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, r))], 3), r))
    return out


def n_frozen(sp: Species, scheme: str) -> int:
    return sum(FROZEN_CORE_ORBITALS[scheme][s] for s in sp.symbols())


def wavefunction_block(sp: Species, mol, cfg, dm0=None, cas_path: Path | None = None) -> tuple[dict, np.ndarray]:
    out: dict = {}
    t0 = time.time()
    mfr = run_mean_field(mol, "rohf", relativistic=cfg["relativistic"], dm0=dm0)
    mf = mfr.mf
    out["ROHF"] = mfr.energy
    out["_scf"] = dict(stable=mfr.stable, guess=mfr.guess, tried=mfr.tried, populations=orbital_populations(mf))
    if mol.nelectron == 1:  # one electron: ROHF is exact within the basis
        out["CCSD"] = out["CCSD(T)"] = mfr.energy
        return out, mf.make_rdm1()
    # Single-reference CC can genuinely fail for this system (core-valence basis); that is a
    # result, not a crash: record it and keep the multireference and quantum branches.
    try:
        full = ccsd_t_full(mf, n_frozen(sp, cfg["frozen_core"]))
        out["CCSD"], out["CCSD(T)"] = full.e_ccsd, full.e_ccsd_t
        out["_cc_converged"] = True
        out["_cc_diagnostics"] = dict(t1_diagnostic=full.t1_diagnostic, max_t1=full.max_t1, attempt=full.attempt)
    except CCConvergenceError as exc:
        out["CCSD"] = out["CCSD(T)"] = None
        out["_cc_converged"] = False
        out["_cc_error"] = str(exc)
        log.warning("  %s full UCCSD failed: %s", sp.name, exc)
    log.info("  %s ROHF/CCSD(T) done (%.0fs)", sp.name, time.time() - t0)

    acfg = cfg["active_space"]
    asp = select_active_space(mf, acfg["aolabels"], threshold=acfg["threshold"], minao=acfg["minao"])
    out["_cas"] = dict(norb=asp.norb, nelec=[int(x) for x in asp.nelec], ncore=asp.ncore,
                       qubits=asp.n_qubits, fci_dim=fci_dimension(asp.norb, asp.nelec))
    ex = exact_cas(asp)
    try:
        ccc = ccsd_t_cas(asp)
    except CCConvergenceError as exc:
        ccc = None
        log.warning("  %s CAS UCCSD failed: %s", sp.name, exc)
    if cas_path is not None:  # everything a hardware run needs, plus the exact reference
        asp.save(cas_path)
        if ccc is not None:
            np.savez_compressed(cas_path.with_name(cas_path.stem + "_cc.npz"), t1a=ccc.t1[0], t1b=ccc.t1[1],
                                t2aa=ccc.t2[0], t2ab=ccc.t2[1], t2bb=ccc.t2[2],
                                e_ccsd_t_cas=ccc.e_ccsd_t, e_exact_cas=ex.energy)
    ci = np.asarray(ex.extra["ci"]).ravel()
    out["_cas"].update(s2=ex.s2, hf_weight=float(ci[0] ** 2) if ci.size else None,
                       max_weight=float(np.max(ci**2)),
                       ccsd_t_cas=ccc.e_ccsd_t if ccc else None, ccsd_cas=ccc.e_ccsd if ccc else None,
                       cas_cc_diagnostics=dict(t1_diagnostic=ccc.t1_diagnostic, max_t1=ccc.max_t1) if ccc else None)
    out["CASCI"] = ex.energy
    solvers = {"exact": ex.energy}
    states = {"exact": ex.extra["ci"]}

    q = cfg.get("sqd_ucj", {})
    if q.get("enabled") and ccc is None:
        log.warning("  %s SQD-UCJ skipped: no CCSD amplitudes to seed the circuit", sp.name)
    elif q.get("enabled"):
        t1 = time.time()
        ucj = build_ucj(asp, ccc, n_reps=q.get("n_reps") or None, topology=q["topology"])
        bits = sample_exact(asp, ucj, shots=q["shots"], seed=q.get("seed", 0))
        r = sqd_from_bitstrings(asp, bits, q["samples_per_batch"], q["num_batches"], q["max_iterations"], q.get("seed", 0))
        solvers["SQD-UCJ"] = r.energy
        states["SQD-UCJ"] = sci_to_fci(r.state, asp.norb, asp.nelec)
        out["_sqd_ucj"] = dict(energy=r.energy, dim=r.subspace_dim, err_mEh=1e3 * (r.energy - ex.energy), sec=time.time() - t1)

    k = cfg.get("skqd", {})
    if k.get("enabled"):
        t1 = time.time()
        spec = KrylovSpec(dt=k["dt"], n_states=k["n_states"], shots=k["shots"])
        r = skqd(asp, spec, backend=k["backend"], samples_per_batch=k["samples_per_batch"],
                 num_batches=k["num_batches"], max_iterations=k["max_iterations"], seed=k.get("seed", 0))
        solvers["SKQD"] = r.energy
        states["SKQD"] = sci_to_fci(r.state, asp.norb, asp.nelec)
        out["_skqd"] = dict(energy=r.energy, dim=r.subspace_dim, err_mEh=1e3 * (r.energy - ex.energy), sec=time.time() - t1)

    d = cfg.get("dmrg", {})
    if d.get("enabled"):
        r = dmrg_cas(asp, bond_dims=tuple(d["bond_dims"]))
        out["_dmrg"] = dict(energy=r.energy, err_mEh=1e3 * (r.energy - ex.energy))

    if out["CCSD(T)"] is not None and ccc is not None:
        for name, e_solver in solvers.items():
            out[f"composite[{name}]"] = out["CCSD(T)"] + (e_solver - ccc.e_ccsd_t)

    m = cfg.get("nevpt2", {})
    if m.get("enabled"):
        t1 = time.time()
        out["_nevpt2"] = {}
        for name, vec in states.items():
            r = casci_nevpt2(mf, asp, ci=vec)
            out[f"NEVPT2[{name}]"] = r.e_total
            out["_nevpt2"][name] = dict(e_cas=r.e_cas, e_pt2=r.e_pt2, s2=r.s2)
        if m.get("casscf"):
            r, info = casscf_nevpt2(mf, asp)
            out["CASSCF"], out["CASSCF-NEVPT2"] = r.e_cas, r.e_total
            out["_nevpt2"]["casscf"] = dict(e_pt2=r.e_pt2, s2=r.s2, **info)
        log.info("  %s NEVPT2 done (%.0fs)", sp.name, time.time() - t1)

    if cfg.get("resources", {}).get("enabled"):
        try:
            out["_ftqc"] = ftqc_estimate(asp)
        except ImportError:  # cluster batch env has no pennylane: filled in later from <key>_cas.npz
            out["_ftqc"] = None
    return out, mf.make_rdm1()


def dft_block(mol, cfg) -> dict:
    out = {}
    for xc in cfg["dft_functionals"]:
        try:
            r = run_mean_field(mol, "uks", xc=xc, relativistic=cfg["relativistic"])
            out[f"DFT:{xc}"] = r.energy
        except Exception as exc:
            out[f"DFT:{xc}"] = None
            log.warning("  DFT %s failed: %s", xc, exc)
    return out


def run(cfg: dict, only: list[str] | None, skip_dft: bool) -> Path:
    outdir = ROOT / "results" / "feh" / cfg["name"]
    (outdir / "points").mkdir(parents=True, exist_ok=True)
    (outdir / "config.json").write_text(json.dumps(cfg, indent=2))
    prev_dm = None
    for key, sp, r in species_list(cfg):
        if only and key not in only:
            continue
        path = outdir / "points" / f"{key}.json"
        if path.exists():
            log.info("%s: cached", key)
            continue
        t0 = time.time()
        mol = build_mol(sp, cfg["basis"], max_memory_mb=cfg.get("max_memory_mb", 8000))
        rec = dict(key=key, species=sp.name, r=r, spin=sp.spin, basis=cfg["basis"], nao=mol.nao)
        wf, dm = wavefunction_block(sp, mol, cfg, dm0=prev_dm if r is not None else None,
                                    cas_path=outdir / "points" / f"{key}_cas.npz")
        if r is not None:
            prev_dm = dm
        rec.update(wf)
        if not skip_dft:
            rec.update(dft_block(mol, cfg))
        rec["seconds"] = time.time() - t0
        path.write_text(json.dumps(rec, indent=2, default=float))
        log.info("%s done in %.0fs", key, rec["seconds"])
    return outdir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--only", nargs="*", help="point keys to run, e.g. Fe H FeH_r1.600")
    ap.add_argument("--skip-dft", action="store_true")
    args = ap.parse_args()
    cfg = tomllib.loads(Path(args.config).read_text())
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s %(message)s")
    outdir = run(cfg, args.only, args.skip_dft)
    log.info("points written to %s", outdir)


if __name__ == "__main__":
    main()
