"""Atomic configurations for hydrogen in bcc iron: lattice sites, vacancy, solutes.

All structures are n x n x n supercells of the conventional bcc cell (2 atoms) at the PBE
lattice constant. Fractional coordinates refer to the conventional cell.

Interstitial sites of bcc (per conventional cell):
  T  tetrahedral, 12 sites, permutations of (0, 1/2, 1/4) and (0, 1/2, 3/4); 4 Fe at a*sqrt(5)/4
  O  octahedral,   6 sites, permutations of (1/2, 1/2, 0) and (1/2, 0, 0); 2 Fe at a/2, 4 at a/sqrt(2)
  TT midpoint of two nearest T sites (a*sqrt(2)/4 apart): the saddle point of T-T diffusion
O and TT are saddle points of the PBE energy surface, so H is held fixed there (Fe relax).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.constraints import FixAtoms

# Alloying elements of line-pipe steels (API 5L X52-X80): Mn, Si, Cr, Ni, Mo, Cu
# (alloying) and Nb, V, Ti (micro-alloying, carbide/nitride formers).
SUBSTITUTIONAL = ("Mn", "Si", "Cr", "Ni", "Mo", "Cu", "Nb", "V", "Ti")
# Solutes whose moment in Fe may align either way: both starting alignments are computed.
MAGNETIC_AMBIGUOUS = ("Mn", "Cr")
FE_START_MAG = 0.3          # QE starting_magnetization (fraction of valence charge)


def _perm_sites(base: list[tuple[float, float, float]]) -> np.ndarray:
    s = {tuple(np.round(np.mod(p, 1.0), 6)) for b in base for p in itertools.permutations(b)}
    return np.array(sorted(s))


T_FRAC = _perm_sites([(0, 0.5, 0.25), (0, 0.5, 0.75)])
O_FRAC = _perm_sites([(0.5, 0.5, 0), (0.5, 0, 0)])
assert len(T_FRAC) == 12 and len(O_FRAC) == 6


def supercell(a: float, n: int) -> Atoms:
    return bulk("Fe", "bcc", a=a, cubic=True).repeat((n, n, n))


def interstitials(a: float, n: int, kind: str) -> np.ndarray:
    """Cartesian positions of all interstitial sites of one kind in the n^3 supercell."""
    frac = {"T": T_FRAC, "O": O_FRAC}[kind]
    cells = np.array(list(itertools.product(range(n), repeat=3)))
    return a * (cells[:, None, :] + frac[None, :, :]).reshape(-1, 3)


def mic_dist(atoms: Atoms, p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Minimum-image distances from point p to points q (cubic cell)."""
    L = atoms.cell.lengths()
    d = np.asarray(q) - np.asarray(p)
    d -= L * np.round(d / L)
    return np.linalg.norm(d, axis=-1)


def centre_atom(atoms: Atoms) -> int:
    c = atoms.cell.lengths() / 2
    return int(np.argmin(np.linalg.norm(atoms.positions - c, axis=1)))


def site_shells(atoms: Atoms, centre: np.ndarray, sites: np.ndarray, n_shells: int, rmin: float = 0.0):
    """One representative site per distance shell around `centre` (closest shells first)."""
    d = mic_dist(atoms, centre, sites)
    out, seen = [], []
    for i in np.argsort(d):
        if d[i] < rmin or any(abs(d[i] - s) < 1e-3 for s in seen):
            continue
        seen.append(d[i])
        out.append((float(d[i]), sites[i]))
        if len(out) == n_shells:
            break
    return out


@dataclass
class Config:
    """One DFT calculation: structure, which H atoms (if any) are held fixed, magnetic start."""

    name: str
    atoms: Atoms
    start_mag: dict = field(default_factory=dict)   # species label -> starting_magnetization
    note: str = ""

    @property
    def h_indices(self) -> list[int]:
        return [i for i, s in enumerate(self.atoms.get_chemical_symbols()) if s == "H"]


def _add_h(atoms: Atoms, pos, fixed: bool) -> Atoms:
    at = atoms.copy()
    at += Atoms("H", positions=[pos])
    if fixed:
        at.set_constraint(FixAtoms(indices=[len(at) - 1]))
    return at


def _tt_midpoint(a: float, n: int, near: np.ndarray, atoms: Atoms) -> np.ndarray:
    T = interstitials(a, n, "T")
    i = int(np.argmin(mic_dist(atoms, near, T)))
    d = mic_dist(atoms, T[i], T)
    j = int(np.argsort(d)[1])
    assert abs(d[j] - a * np.sqrt(2) / 4) < 1e-6
    delta = T[j] - T[i]
    delta -= atoms.cell.lengths() * np.round(delta / atoms.cell.lengths())
    return T[i] + delta / 2


def lattice_configs(a: float, n: int) -> list[Config]:
    """Perfect lattice, H at T, H at O (fixed), H at the T-T saddle (fixed)."""
    fe = supercell(a, n)
    c = fe.cell.lengths() / 2
    t = interstitials(a, n, "T")[np.argmin(mic_dist(fe, c, interstitials(a, n, "T")))]
    o = interstitials(a, n, "O")[np.argmin(mic_dist(fe, c, interstitials(a, n, "O")))]
    mag = {"Fe": FE_START_MAG}
    return [
        Config(f"bulk_n{n}", fe, mag, "perfect bcc Fe"),
        Config(f"H_T_n{n}", _add_h(fe, t, False), mag, "H at a tetrahedral site"),
        Config(f"H_O_n{n}", _add_h(fe, o, True), mag, "H held at an octahedral site (saddle)"),
        Config(f"H_TT_n{n}", _add_h(fe, _tt_midpoint(a, n, c, fe), True), mag, "H held at the T-T diffusion saddle"),
    ]


def vacancy_configs(a: float, n: int) -> list[Config]:
    """Monovacancy, and one H trapped in it. H starts on the axis of an O site adjacent to the
    vacancy (a/2 from it), moved 0.25 Angstrom towards the vacancy; the relaxation decides."""
    fe = supercell(a, n)
    v = centre_atom(fe)
    pv = fe.positions[v].copy()
    vac = fe.copy()
    del vac[v]
    o_adj = pv + np.array([a / 2, 0.0, 0.0])
    h0 = o_adj - 0.25 * (o_adj - pv) / np.linalg.norm(o_adj - pv)
    mag = {"Fe": FE_START_MAG}
    return [
        Config(f"vac_n{n}", vac, mag, "monovacancy"),
        Config(f"vac_H_n{n}", _add_h(vac, h0, False), mag, "one H in a monovacancy"),
    ]


def solute_configs(a: float, n: int, element: str, n_shells: int = 2) -> list[Config]:
    """Substitutional solute alone, and with H at the nearest T sites (one per shell)."""
    fe = supercell(a, n)
    s = centre_atom(fe)
    ps = fe.positions[s].copy()
    sol = fe.copy()
    sol.symbols[s] = element
    T = interstitials(a, n, "T")
    starts = {"par": FE_START_MAG, "anti": -FE_START_MAG} if element in MAGNETIC_AMBIGUOUS else {"": 0.0}
    out = []
    for tag, m in starts.items():
        suffix = f"_{tag}" if tag else ""
        mag = {"Fe": FE_START_MAG, element: m}
        out.append(Config(f"{element}_n{n}{suffix}", sol, mag, f"substitutional {element}"))
        for k, (d, p) in enumerate(site_shells(sol, ps, T, n_shells), start=1):
            out.append(Config(f"{element}_H{k}_n{n}{suffix}", _add_h(sol, p, False), mag,
                              f"{element} + H at T-site shell {k} ({d:.3f} A from {element})"))
    return out


def carbon_configs(a: float, n: int, n_shells: int = 3) -> list[Config]:
    """Interstitial C at an O site (its stable site in ferrite), and with H at nearby T sites."""
    fe = supercell(a, n)
    c = fe.cell.lengths() / 2
    O = interstitials(a, n, "O")
    pc = O[np.argmin(mic_dist(fe, c, O))]
    fec = fe.copy()
    fec += Atoms("C", positions=[pc])
    mag = {"Fe": FE_START_MAG, "C": 0.0}
    out = [Config(f"C_n{n}", fec, mag, "interstitial C at an O site")]
    # H closer than 1.5 A to C is not a meaningful start (strong repulsion)
    for k, (d, p) in enumerate(site_shells(fec, pc, interstitials(a, n, "T"), n_shells, rmin=1.5), start=1):
        out.append(Config(f"C_H{k}_n{n}", _add_h(fec, p, False), mag, f"C + H at T-site shell {k} ({d:.3f} A from C)"))
    return out


# Order of the 54-atom campaign = order in which HTCondor starts the jobs: the lattice and
# vacancy energetics first (validation against experiment), then C and the line-pipe solutes by
# relevance to API 5L X52-X80 steels: Mn (main alloying element), the microalloying carbide
# formers Nb, V, Ti, then Mo, Cr, Ni, Si, Cu.
SOLUTE_PRIORITY = ("Mn", "Nb", "V", "Ti", "Mo", "Cr", "Ni", "Si", "Cu")


def cell_configs(a: float, n: int) -> list[Config]:
    """Every configuration in an n x n x n bcc cell, in campaign priority order."""
    assert sorted(SOLUTE_PRIORITY) == sorted(SUBSTITUTIONAL)
    cs = lattice_configs(a, n) + vacancy_configs(a, n) + carbon_configs(a, n)
    for e in SOLUTE_PRIORITY:
        cs += solute_configs(a, n, e)
    return cs


def all_configs(a: float, sizes: tuple[int, ...] = (4, 3)) -> dict[str, Config]:
    """54-atom (n = 3) and 128-atom (n = 4) cells: the 54-atom set is the M2 baseline; the
    128-atom set measures the remaining supercell-size error."""
    cs = []
    for n in sizes:
        cs += cell_configs(a, n)
    names = [c.name for c in cs]
    assert len(set(names)) == len(names), "duplicate configuration names"
    return {c.name: c for c in cs}
