"""Active-space Hamiltonians from an ROHF reference.

Orbitals are chosen with AVAS (atomic valence active space; Sayfutyarova et al.,
JCTC 13, 4063 (2017)) using openshell_option=3: every singly occupied ROHF orbital is
kept active, and AVAS rotates only within the doubly occupied and within the virtual
spaces. Canonicalisation is switched OFF on purpose: canonicalising would mix doubly
and singly occupied orbitals and destroy the ROHF determinant ordering that the quantum
circuit's reference state (first N_beta orbitals doubly, next N_alpha-N_beta singly
occupied) relies on.

The resulting Hamiltonian
    H = E_core + sum_pq h_pq a+_p a_q + 1/2 sum_pqrs (pq|rs) a+_p a+_r a_s a_q
is exactly what every solver (exact, DMRG, CCSD(T), SQD on hardware) receives.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pyscf import ao2mo, mcscf
from pyscf.mcscf import avas


@dataclass
class ActiveSpace:
    h1: np.ndarray          # (norb, norb) one-body integrals incl. frozen-core potential
    h2: np.ndarray          # (norb, norb, norb, norb) chemist-notation (pq|rs)
    ecore: float            # nuclear repulsion + inactive-core energy
    norb: int
    nelec: tuple[int, int]  # (N_alpha, N_beta) inside the active space
    ncore: int              # doubly occupied inactive orbitals
    mo_coeff: np.ndarray    # full MO matrix [core | active | virtual]
    labels: tuple[str, ...]

    @property
    def n_qubits(self) -> int:
        return 2 * self.norb

    def reference_energy(self) -> float:
        """Energy of the ROHF determinant inside the active space (must equal E_ROHF)."""
        na, nb = self.nelec
        h1, g = self.h1, self.h2
        e = self.ecore + np.trace(h1[:na, :na]) + np.trace(h1[:nb, :nb])
        j = np.einsum("iijj->ij", g)
        k = np.einsum("ijji->ij", g)
        e += 0.5 * (j[:na, :na].sum() - k[:na, :na].sum())
        e += 0.5 * (j[:nb, :nb].sum() - k[:nb, :nb].sum())
        e += j[:na, :nb].sum()
        return float(e)

    def save(self, path) -> None:
        np.savez_compressed(path, h1=self.h1, h2=self.h2, ecore=self.ecore, norb=self.norb,
                            nelec=np.array(self.nelec), ncore=self.ncore, labels=np.array(self.labels))


def load_active_space(path) -> ActiveSpace:
    d = np.load(path, allow_pickle=False)
    return ActiveSpace(d["h1"], d["h2"], float(d["ecore"]), int(d["norb"]),
                       tuple(int(x) for x in d["nelec"]), int(d["ncore"]), np.empty((0, 0)),
                       tuple(str(x) for x in d["labels"]))


def target_size(mol, aolabels, minao: str) -> int:
    """Number of projection-basis AOs matching the labels: the natural fixed CAS size."""
    from pyscf import gto
    pmol = mol.copy()
    pmol.basis = minao
    pmol.build(False, False)
    return len(pmol.search_ao_label(list(aolabels)))


def _avas(mf, aolabels, threshold, minao):
    return avas.kernel(mf, list(aolabels), threshold=threshold, minao=minao,
                       openshell_option=3, canonicalize=False, verbose=0)


def select_active_space(mf_rohf, aolabels, threshold: float = 0.2, minao: str = "minao",
                        fixed_size: int | str | None = "auto") -> ActiveSpace:
    """AVAS active space. With fixed_size, the AVAS threshold is bisected so every geometry
    gets the same number of active orbitals; otherwise potential-energy curves acquire
    kinks where AVAS changes its selection (observed for FeH between 1.70 and 1.80 A)."""
    mol = mf_rohf.mol
    if fixed_size == "auto":
        fixed_size = target_size(mol, aolabels, minao)
    ncas, nelecas, mo = _avas(mf_rohf, aolabels, threshold, minao)
    if fixed_size is not None and ncas != fixed_size:
        lo_t, hi_t = 1e-3, 0.95   # lower threshold -> more orbitals
        for _ in range(40):
            mid = 0.5 * (lo_t + hi_t)
            ncas, nelecas, mo = _avas(mf_rohf, aolabels, mid, minao)
            if ncas == fixed_size:
                break
            lo_t, hi_t = (mid, hi_t) if ncas > fixed_size else (lo_t, mid)
        if ncas != fixed_size:
            raise RuntimeError(f"AVAS cannot produce a {fixed_size}-orbital space (got {ncas})")
    nopen = mol.spin
    na, nb = (nelecas + nopen) // 2, (nelecas - nopen) // 2
    ncore = (mol.nelectron - nelecas) // 2
    mc = mcscf.CASCI(mf_rohf, ncas, (na, nb))
    h1, ecore = mc.get_h1eff(mo)
    h2 = ao2mo.restore(1, mc.get_h2eff(mo), ncas)
    asp = ActiveSpace(np.asarray(h1), np.asarray(h2), float(ecore), ncas, (na, nb), ncore, mo, tuple(aolabels))
    err = abs(asp.reference_energy() - mf_rohf.e_tot)
    if err > 1e-6:
        raise RuntimeError(f"Active-space reference energy deviates from ROHF by {err:.2e} Eh; "
                           "orbital ordering is inconsistent")
    return asp
