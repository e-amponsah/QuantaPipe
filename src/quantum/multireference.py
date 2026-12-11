"""Multireference classical reference: CASCI/CASSCF + strongly contracted NEVPT2.

Why this exists: in the core-valence basis ROHF-UCCSD for FeH diverges (largest t1 =
0.52, σ-bond 4s/4p re-hybridisation), so the single-reference composite
E_CCSD(T)[full] + (E_solver - E_CCSD(T))[CAS] has no valid base there. SC-NEVPT2
(Angeli et al., JCP 117, 9138 (2002)) is the standard multireference alternative: the
active space is treated exactly by the reference wavefunction, and dynamic correlation of
the remaining orbitals is added perturbatively. It is intruder-state free and size
consistent, and the PySCF implementation is spin-free (uses spin-summed RDMs), so it is
valid for the high-spin states used here. tests/test_quantum.py checks Ms invariance.

Quantum solvers plug in naturally: NEVPT2 needs only the active-space wavefunction, so
  NEVPT2[solver] = E_solver[CAS] + E_NEVPT2(Psi_solver)
with Psi_solver the SQD / SKQD subspace eigenvector embedded in the CAS determinant space.
With the exact CAS wavefunction this is ordinary CASCI-NEVPT2.

Conventions: NEVPT2 correlates all electrons outside the active space (PySCF has no frozen
core for NEVPT2). It is therefore a self-contained method, never mixed with frozen-core
CCSD(T) energies; bond energies are formed within the method.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pyscf import fci, mcscf, mrpt

from .active_space import ActiveSpace


def _spin_fixed_solver(mol, nelec):
    na, nb = nelec
    s = (na - nb) / 2
    solver = fci.direct_spin1.FCI(mol)
    solver.conv_tol = 1e-11
    solver.max_cycle = 1000
    solver.max_space = 30
    return fci.addons.fix_spin_(solver, ss=s * (s + 1), shift=0.5)


def sci_to_fci(state, norb: int, nelec: tuple[int, int]) -> np.ndarray:
    """Embed a selected-CI vector (qiskit_addon_sqd SCIState) in the full CAS space."""
    na, nb = nelec
    ia = fci.cistring.strs2addr(norb, na, np.asarray(state.ci_strs_a, dtype=np.int64))
    ib = fci.cistring.strs2addr(norb, nb, np.asarray(state.ci_strs_b, dtype=np.int64))
    vec = np.zeros((fci.cistring.num_strings(norb, na), fci.cistring.num_strings(norb, nb)))
    vec[np.ix_(ia, ib)] = np.asarray(state.amplitudes).real
    return vec / np.linalg.norm(vec)


@dataclass
class MRResult:
    e_cas: float          # reference energy of the active-space wavefunction
    e_pt2: float          # SC-NEVPT2 correlation energy
    s2: float

    @property
    def e_total(self) -> float:
        return self.e_cas + self.e_pt2


def _casci(mf_rohf, asp: ActiveSpace):
    mc = mcscf.CASCI(mf_rohf, asp.norb, asp.nelec)
    mc.fcisolver = _spin_fixed_solver(mf_rohf.mol, asp.nelec)
    mc.verbose = 0
    return mc


def casci_nevpt2(mf_rohf, asp: ActiveSpace, ci: np.ndarray | None = None) -> MRResult:
    """CASCI-NEVPT2 in the (AVAS/ROHF) orbitals of `asp`. If `ci` is given (e.g. a quantum
    solver's wavefunction), it is used instead of the exact CASCI vector."""
    mc = _casci(mf_rohf, asp)
    if ci is None:
        mc.kernel(asp.mo_coeff)
    else:
        ci = np.asarray(ci).reshape(fci.cistring.num_strings(asp.norb, asp.nelec[0]),
                                    fci.cistring.num_strings(asp.norb, asp.nelec[1]))
        mc.mo_coeff = asp.mo_coeff
        mc.ci = ci / np.linalg.norm(ci)
        h1, ecore = mc.get_h1eff(asp.mo_coeff)
        h2 = mc.get_h2eff(asp.mo_coeff)
        # bare <H>: the spin-penalised solver's energy() would add the penalty for an
        # approximately spin-pure solver vector
        mc.e_tot = float(fci.direct_spin1.energy(h1, h2, mc.ci, asp.norb, asp.nelec) + ecore)
        mc.e_cas = mc.e_tot - ecore
        mc.converged = True
    s2, _ = fci.spin_op.spin_square(mc.ci, asp.norb, asp.nelec)
    e_cas = float(mc.e_tot)
    nev = mrpt.NEVPT(mc)
    nev.verbose = 0
    return MRResult(e_cas, float(nev.kernel()), float(s2))


def casscf_nevpt2(mf_rohf, asp: ActiveSpace, max_cycle: int = 200) -> tuple[MRResult, dict]:
    """State-specific, spin-pure CASSCF started from the AVAS orbitals, then SC-NEVPT2."""
    mc = mcscf.CASSCF(mf_rohf, asp.norb, asp.nelec)
    mc.fcisolver = _spin_fixed_solver(mf_rohf.mol, asp.nelec)
    mc.conv_tol = 1e-9
    mc.conv_tol_grad = 1e-5
    mc.max_cycle_macro = max_cycle
    mc.verbose = 0
    mc.kernel(asp.mo_coeff)
    s2, _ = fci.spin_op.spin_square(mc.ci, asp.norb, asp.nelec)
    nev = mrpt.NEVPT(mc)
    nev.verbose = 0
    casdm1 = mc.fcisolver.make_rdm1(mc.ci, asp.norb, asp.nelec)
    info = dict(converged=bool(mc.converged),
                natural_occupations=[float(x) for x in np.sort(np.linalg.eigvalsh(casdm1))[::-1]])
    return MRResult(float(mc.e_tot), float(nev.kernel()), float(s2)), info
