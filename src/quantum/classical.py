"""Classical reference solvers.

* exact_cas      - full CI in the active space (exact for that Hamiltonian), spin-pure
* dmrg_cas       - DMRG (block2, SU(2) spin-adapted) for active spaces beyond exact FCI
* ccsd_t_cas     - ROHF-UCCSD(T) restricted to the active-space Hamiltonian
* ccsd_t_full    - ROHF-UCCSD(T) on the full molecule (frozen core)

The composite scheme (see composite.py) needs CCSD(T) evaluated on *exactly* the same
active-space Hamiltonian the quantum solver sees, so its error inside that space can be
measured and replaced.
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass

import numpy as np
from pyscf import ao2mo, cc, fci, gto, scf

from .active_space import ActiveSpace
from .meanfield import semicanonical_uhf


@dataclass
class SolverResult:
    energy: float
    s2: float | None = None
    extra: dict | None = None


def exact_cas(asp: ActiveSpace, spin_pure: bool = True, nroots: int = 1) -> SolverResult:
    """Full CI in the active space. With spin_pure, the target S = (Na-Nb)/2 is enforced."""
    na, nb = asp.nelec
    solver = fci.direct_spin1.FCI()
    solver.conv_tol = 1e-11
    solver.max_cycle = 1000
    solver.max_space = 30
    if spin_pure:
        s = (na - nb) / 2
        solver = fci.addons.fix_spin_(solver, ss=s * (s + 1), shift=0.5)
    e, ci = solver.kernel(asp.h1, asp.h2, asp.norb, asp.nelec, ecore=asp.ecore, nroots=nroots)
    e0, ci0 = (e[0], ci[0]) if nroots > 1 else (e, ci)
    s2, _ = fci.spin_op.spin_square(ci0, asp.norb, asp.nelec)
    dim = fci.cistring.num_strings(asp.norb, na) * fci.cistring.num_strings(asp.norb, nb)
    return SolverResult(float(e0), float(s2), {"determinants": int(dim), "ci": ci0})


def dmrg_cas(asp: ActiveSpace, bond_dims=(250, 500, 1000, 1500), n_threads: int | None = None,
             scratch: str | None = None) -> SolverResult:
    """Spin-adapted DMRG; returns the energy at the largest bond dimension plus a
    linear extrapolation in discarded weight is left to the analysis (all sweeps kept)."""
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes

    na, nb = asp.nelec
    scratch = scratch or tempfile.mkdtemp(prefix="dmrg_")
    driver = DMRGDriver(scratch=scratch, symm_type=SymmetryTypes.SU2,
                        n_threads=n_threads or os.cpu_count(), stack_mem=4 << 30)
    driver.initialize_system(n_sites=asp.norb, n_elec=na + nb, spin=na - nb)
    mpo = driver.get_qc_mpo(h1e=asp.h1, g2e=asp.h2, ecore=asp.ecore, iprint=0)
    ket = driver.get_random_mps(tag="KET", bond_dim=bond_dims[0], nroots=1)
    schedule_m, noises, thrds = [], [], []
    for m in bond_dims:
        schedule_m += [m] * 4
        noises += [1e-5] * 4
        thrds += [1e-10] * 4
    schedule_m += [bond_dims[-1]] * 4
    noises += [0.0] * 4
    thrds += [1e-12] * 4
    energy = driver.dmrg(mpo, ket, n_sweeps=len(schedule_m), bond_dims=schedule_m,
                         noises=noises, thrds=thrds, iprint=0)
    sweep_e = [float(x) for x in np.array(driver.get_dmrg_results()[2]).ravel()] if hasattr(driver, "get_dmrg_results") else []
    return SolverResult(float(energy), None, {"bond_dims": list(bond_dims), "sweep_energies": sweep_e})


def _model_rohf(asp: ActiveSpace):
    """A PySCF ROHF object whose 'molecule' is the active-space Hamiltonian itself."""
    na, nb = asp.nelec
    mol = gto.M(verbose=0)
    mol.nelectron = na + nb
    mol.spin = na - nb
    mol.incore_anyway = True
    mol.nao_nr = lambda *a, **k: asp.norb
    mf = scf.ROHF(mol)
    mf.get_hcore = lambda *a, **k: asp.h1
    mf.get_ovlp = lambda *a, **k: np.eye(asp.norb)
    mf.energy_nuc = lambda *a, **k: asp.ecore
    mf._eri = ao2mo.restore(8, asp.h2, asp.norb)
    occ = np.zeros(asp.norb)
    occ[:nb] = 2
    occ[nb:na] = 1
    dm = np.stack([np.diag((occ > 0).astype(float)), np.diag((occ > 1).astype(float))])
    mf.conv_tol = 1e-12
    mf.max_cycle = 1  # the ROHF determinant is given; do not let SCF move it
    mf.mo_coeff = np.eye(asp.norb)
    mf.mo_occ = occ
    mf.e_tot = mf.energy_tot(dm=dm)
    mf.converged = True
    return mf


@dataclass
class CCResult:
    e_ccsd: float
    e_ccsd_t: float
    t1: tuple[np.ndarray, np.ndarray]           # amplitudes in the common ROHF orbital basis
    t2: tuple[np.ndarray, np.ndarray, np.ndarray]
    converged: bool
    t1_diagnostic: float = float("nan")         # sqrt(|t1|^2 / N_correlated); > ~0.05 flags multireference
    max_t1: float = float("nan")
    attempt: str = ""


class CCConvergenceError(RuntimeError):
    """CCSD failed to converge with every stabilisation strategy; (T) on it would be meaningless."""


def _rohf_basis_amplitudes(t1, t2, rots):
    """Map amplitudes from spin-specific semicanonical orbitals back to the ROHF basis."""
    (uoa, uva), (uob, uvb) = rots
    t1a = uoa @ t1[0] @ uva.T
    t1b = uob @ t1[1] @ uvb.T
    t2aa = np.einsum("ik,jl,klcd,ac,bd->ijab", uoa, uoa, t2[0], uva, uva, optimize=True)
    t2ab = np.einsum("ik,jl,klcd,ac,bd->ijab", uoa, uob, t2[1], uva, uvb, optimize=True)
    t2bb = np.einsum("ik,jl,klcd,ac,bd->ijab", uob, uob, t2[2], uvb, uvb, optimize=True)
    return (t1a, t1b), (t2aa, t2ab, t2bb)


# Escalating stabilisation: plain DIIS, then level-shifted + damped iterations, then a
# longer DIIS space restarted from the best amplitudes so far.
_CC_ATTEMPTS = (
    ("diis", dict(max_cycle=300)),
    ("level_shift_0.3+damping", dict(max_cycle=500, level_shift=0.3, iterative_damping=0.5)),
    ("level_shift_0.6+diis12", dict(max_cycle=800, level_shift=0.6, diis_space=12)),
)


def _triples(mycc) -> float:
    """(T) correction. PySCF's UCCSD(T) kernel divides by the number of alpha virtuals, so
    an active space with no virtual orbital in a spin channel (e.g. high-spin Fe 3d6 in a
    bare 3d+4s space) is rejected explicitly instead of failing inside the kernel."""
    nva, nvb = mycc.t1[0].shape[1], mycc.t1[1].shape[1]
    if min(nva, nvb) == 0:
        raise ValueError(f"(T) undefined here: active space has {nva} alpha / {nvb} beta virtual orbitals; "
                         "enlarge the active space (every production space has both)")
    return float(mycc.ccsd_t())


def _run_uccsd_t(mf_u, frozen) -> tuple[float, float, object, str]:
    t1 = t2 = None
    for name, opts in _CC_ATTEMPTS:
        mycc = cc.UCCSD(mf_u, frozen=frozen)
        mycc.conv_tol = 1e-9
        mycc.conv_tol_normt = 1e-7
        for k, v in opts.items():
            setattr(mycc, k, v)
        mycc.kernel(t1=t1, t2=t2)
        if mycc.converged:
            return float(mycc.e_tot), float(mycc.e_tot + _triples(mycc)), mycc, name
        t1, t2 = mycc.t1, mycc.t2
    raise CCConvergenceError(
        f"UCCSD did not converge after {[a for a, _ in _CC_ATTEMPTS]}; last max|t1| = "
        f"{max(abs(t1[0]).max(), abs(t1[1]).max()):.3f}")


def _t1_diagnostics(mycc) -> tuple[float, float]:
    t1a, t1b = mycc.t1
    n_corr = sum(x.shape[0] for x in (t1a, t1b))
    return (float(np.sqrt((np.sum(t1a**2) + np.sum(t1b**2)) / max(n_corr, 1))),
            float(max(abs(t1a).max(initial=0), abs(t1b).max(initial=0))))


def ccsd_t_cas(asp: ActiveSpace) -> CCResult:
    mf = _model_rohf(asp)
    mf_u, rots = semicanonical_uhf(mf)
    e_ccsd, e_t, mycc, how = _run_uccsd_t(mf_u, frozen=None)
    t1, t2 = _rohf_basis_amplitudes(mycc.t1, mycc.t2, rots)
    diag, mx = _t1_diagnostics(mycc)
    return CCResult(e_ccsd, e_t, t1, t2, True, diag, mx, how)


def ccsd_t_full(mf_rohf, n_frozen: int) -> CCResult:
    mf_u, _ = semicanonical_uhf(mf_rohf)
    e_ccsd, e_t, mycc, how = _run_uccsd_t(mf_u, frozen=n_frozen if n_frozen else None)
    diag, mx = _t1_diagnostics(mycc)
    return CCResult(e_ccsd, e_t, (np.empty(0), np.empty(0)), (np.empty(0),) * 3, True, diag, mx, how)
