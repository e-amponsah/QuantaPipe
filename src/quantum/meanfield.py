"""Molecules and robust mean-field references (ROHF / UKS) with stability following.

Transition-metal SCF is the most common silent failure in this field: the solver
converges to an excited configuration (e.g. Fe 3d7 4s1 instead of 3d6 4s2) or to a
saddle point. We therefore
  * start from several initial guesses,
  * fall back to second-order (Newton) SCF when DIIS stalls,
  * follow internal instabilities until the solution is a true local minimum,
  * keep the lowest-energy stable solution, and
  * report the resulting orbital configuration so it can be checked against experiment.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from pyscf import dft, gto, lib, lo, scf

GUESSES = ("minao", "atom", "huckel")


@dataclass
class Species:
    """A molecular species: geometry in Angstrom, spin = 2S = N_alpha - N_beta."""

    name: str
    atoms: list[tuple[str, tuple[float, float, float]]]
    spin: int
    charge: int = 0

    def symbols(self) -> list[str]:
        return [a[0] for a in self.atoms]


def build_mol(sp: Species, basis: str | dict, max_memory_mb: int = 8000, verbose: int = 0) -> gto.Mole:
    return gto.M(
        atom=[(s, xyz) for s, xyz in sp.atoms],
        basis=basis,
        spin=sp.spin,
        charge=sp.charge,
        unit="Angstrom",
        symmetry=False,
        max_memory=max_memory_mb,
        verbose=verbose,
    )


def _new_mf(mol: gto.Mole, kind: str, xc: str | None, relativistic: str):
    if kind == "rohf":
        mf = scf.ROHF(mol)
    elif kind == "uhf":
        mf = scf.UHF(mol)
    elif kind == "uks":
        mf = dft.UKS(mol)
        mf.xc = xc
        mf.grids.level = 5
    else:
        raise ValueError(kind)
    if relativistic == "x2c":
        mf = mf.x2c()  # spin-free exact two-component (X2C-1e) Hamiltonian
    elif relativistic != "none":
        raise ValueError(relativistic)
    return mf


@dataclass
class MeanFieldResult:
    mf: object
    energy: float
    converged: bool
    stable: bool
    guess: str
    tried: dict = field(default_factory=dict)


def _converge(mf, dm0, conv_tol: float, max_cycle: int, stability_rounds: int):
    # 1) DIIS from the initial guess (cheap, gets close)
    mf.conv_tol = conv_tol
    mf.max_cycle = max_cycle
    mf.kernel(dm0=dm0)
    # 2) always polish with second-order (Newton) SCF: guarantees a stationary point
    newton = mf.newton()
    newton.conv_tol = conv_tol
    newton.max_cycle = max_cycle
    newton.kernel(mf.mo_coeff, mf.mo_occ)
    # 3) follow internal instabilities downhill until we sit in a true minimum
    stable = False
    for _ in range(stability_rounds):
        mo_i, _, stable, _ = newton.stability(return_status=True)
        if stable:
            break
        newton.kernel(mo_i, newton.mo_occ)
    return newton, bool(stable)


# Fe atom configurations as SO3 irrep occupations (alpha, beta).  Full spherical
# symmetry is required: in D2h the 4s and two 3d functions share irrep Ag, so a D2h
# constraint cannot distinguish 3d6 4s2 from 3d7 4s1 (verified: it silently gives 4s1).
# Without this targeting, unconstrained ROHF lands ~2.0 eV above the true 5D state.
_FE_CORE_P = {"p-1": (2, 2), "p+0": (2, 2), "p+1": (2, 2)}
FE_ATOM_CONFIGS = {
    # a 5D  3d6 4s2 (experimental ground term)
    "Fe_5D_3d6_4s2": {"s+0": (4, 4), **_FE_CORE_P,
                      "d-2": (1, 1), "d-1": (1, 0), "d+0": (1, 0), "d+1": (1, 0), "d+2": (1, 0)},
    # a 5F  3d7 4s1 (experimentally 0.87 eV higher; favoured by many DFT functionals)
    "Fe_5F_3d7_4s1": {"s+0": (4, 3), **_FE_CORE_P,
                      "d-2": (1, 1), "d-1": (1, 1), "d+0": (1, 0), "d+1": (1, 0), "d+2": (1, 0)},
}


def configuration_guesses(mol: gto.Mole, kind: str, xc: str | None, relativistic: str) -> dict:
    """Symmetry-constrained starting densities for species with known competing configurations."""
    if mol.natm != 1 or mol.atom_symbol(0) != "Fe" or mol.spin != 4 or mol.charge != 0:
        return {}
    out = {}
    for label, irrep_nelec in FE_ATOM_CONFIGS.items():
        msym = mol.copy()
        msym.symmetry = "SO3"
        msym.build(verbose=0)
        mf = _new_mf(msym, kind, xc, relativistic)
        mf.irrep_nelec = irrep_nelec
        mf.conv_tol = 1e-9
        mf.max_cycle = 300
        mf.kernel()
        if mf.converged:
            out[label] = np.asarray(mf.make_rdm1())
    return out


def run_mean_field(
    mol: gto.Mole,
    kind: str = "rohf",
    xc: str | None = None,
    relativistic: str = "x2c",
    conv_tol: float = 1e-10,
    max_cycle: int = 300,
    stability_rounds: int = 8,
    guesses: tuple[str, ...] = GUESSES,
    dm0: np.ndarray | None = None,
) -> MeanFieldResult:
    """Lowest-energy stable SCF solution over several initial guesses
    (generic guesses + configuration-targeted guesses for known difficult species)."""
    best: MeanFieldResult | None = None
    tried = {}
    starts = [("given", dm0)] if dm0 is not None else []
    starts += list(configuration_guesses(mol, kind, xc, relativistic).items())
    starts += [(g, None) for g in guesses]
    for label, dm in starts:
        mf = _new_mf(mol, kind, xc, relativistic)
        try:
            if dm is None:
                dm = mf.get_init_guess(key=label)
            mf, stable = _converge(mf, dm, conv_tol, max_cycle, stability_rounds)
        except Exception as exc:  # a guess can fail outright; record it and move on
            tried[label] = f"failed: {exc}"
            continue
        tried[label] = dict(energy=float(mf.e_tot), converged=bool(mf.converged), stable=stable)
        ok = mf.converged
        if ok and (best is None or mf.e_tot < best.energy - 1e-8 or (not best.stable and stable)):
            best = MeanFieldResult(mf, float(mf.e_tot), bool(mf.converged), stable, label)
    if best is None:
        raise RuntimeError(f"No SCF solution converged for {mol.atom}: {tried}")
    best.tried = tried
    return best


def spin_density_matrices(mf) -> np.ndarray:
    dm = np.asarray(mf.make_rdm1())
    if dm.ndim == 2:  # closed-shell RHF
        dm = np.stack([dm / 2, dm / 2])
    return dm


def orbital_populations(mf) -> dict:
    """Meta-Lowdin populations per atom and angular channel, split by spin.

    For a diatomic along z the Fe 3d channels map onto sigma (dz2), pi (dxz, dyz)
    and delta (dxy, dx2-y2), which identifies the molecular electronic state.
    """
    mol = mf.mol
    c = lo.orth_ao(mol, "meta_lowdin")
    s = mol.intor_symmetric("int1e_ovlp")
    dms = spin_density_matrices(mf)
    pops = [np.einsum("pi,pq,qr,rs,si->i", c, s, d, s, c, optimize=True) for d in dms]
    labels = mol.ao_labels(fmt=False)
    channels = {
        "4s": lambda l: l[2] == "4s",
        "3d_sigma": lambda l: l[2] == "3d" and l[3] == "z^2",
        "3d_pi": lambda l: l[2] == "3d" and l[3] in ("xz", "yz"),
        "3d_delta": lambda l: l[2] == "3d" and l[3] in ("xy", "x2-y2"),
        "4p": lambda l: l[2] == "4p",
        "H_1s": lambda l: l[1] == "H" and l[2] == "1s",
    }
    out = {}
    for name, sel in channels.items():
        idx = [i for i, l in enumerate(labels) if sel(l)]
        if idx:
            a, b = float(pops[0][idx].sum()), float(pops[1][idx].sum())
            out[name] = dict(alpha=round(a, 3), beta=round(b, 3), total=round(a + b, 3), spin=round(a - b, 3))
    return out


def semicanonical_uhf(mf_rohf):
    """Turn an ROHF solution into a semicanonical UHF-format object (same determinant).

    Perturbative triples, (T), assume (semi)canonical orbitals. ROHF orbitals are not,
    so we diagonalise the alpha and beta Fock matrices separately inside the
    occupied and the virtual blocks. Returns (mf_uhf, rotations) where rotations
    holds the occupied/virtual unitaries for each spin (used to map CC amplitudes
    back onto the common ROHF orbital basis).
    """
    mol = mf_rohf.mol
    c = mf_rohf.mo_coeff
    occ = mf_rohf.mo_occ
    na = int(np.count_nonzero(occ > 0))
    nb = int(np.count_nonzero(occ > 1))
    dm = spin_density_matrices(mf_rohf)
    h = mf_rohf.get_hcore()
    vj, vk = mf_rohf.get_jk(mol, dm)
    fock = (h + vj[0] + vj[1] - vk[0], h + vj[0] + vj[1] - vk[1])

    mo_c, mo_e, rots = [], [], []
    for f, n in zip(fock, (na, nb)):
        fmo = c.T @ f @ c
        eo, uo = np.linalg.eigh(fmo[:n, :n])
        ev, uv = np.linalg.eigh(fmo[n:, n:])
        u = np.zeros_like(fmo)
        u[:n, :n], u[n:, n:] = uo, uv
        mo_c.append(c @ u)
        mo_e.append(np.concatenate([eo, ev]))
        rots.append((uo, uv))

    mf_u = scf.UHF(mol)
    if hasattr(mf_rohf, "with_x2c"):
        mf_u = mf_u.x2c()
    if mol.natm == 0 and getattr(mf_rohf, "_eri", None) is not None:
        # model Hamiltonian (active space): carry the integrals over
        mf_u.get_hcore = mf_rohf.get_hcore
        mf_u.get_ovlp = mf_rohf.get_ovlp
        mf_u.energy_nuc = mf_rohf.energy_nuc
        mf_u._eri = mf_rohf._eri
    mf_u.mo_coeff = (mo_c[0], mo_c[1])
    mf_u.mo_energy = (mo_e[0], mo_e[1])
    mf_u.mo_occ = (np.array([1.0] * na + [0.0] * (len(occ) - na)), np.array([1.0] * nb + [0.0] * (len(occ) - nb)))
    mf_u.e_tot = mf_rohf.e_tot
    mf_u.converged = True
    return mf_u, rots


lib.num_threads()  # touch to honour OMP_NUM_THREADS early
