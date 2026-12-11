"""Diatomic potential-energy-curve analysis.

Spectroscopic constants are obtained without harmonic shortcuts: the potential is
interpolated with a cubic spline and the vibrational Schroedinger equation is solved
with a Colbert-Miller sinc discrete-variable representation, giving the exact
(anharmonic) zero-point energy on that potential.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

from .constants import AMU_TO_ME, BOHR_TO_ANG, HARTREE_TO_CM1, HARTREE_TO_EV, MASS_AMU


def reduced_mass_me(a: str, b: str) -> float:
    ma, mb = MASS_AMU[a], MASS_AMU[b]
    return ma * mb / (ma + mb) * AMU_TO_ME


def sinc_dvr(r_bohr: np.ndarray, v_ha: np.ndarray, mu_me: float, n_levels: int = 3):
    """Colbert-Miller sinc-DVR. Returns (energies, wavefunctions on the grid)."""
    n = len(r_bohr)
    dx = r_bohr[1] - r_bohr[0]
    i = np.arange(n)
    d = i[:, None] - i[None, :]
    with np.errstate(divide="ignore"):
        t = np.where(d == 0, np.pi**2 / 3.0, 2.0 * (-1.0) ** d / d.astype(float) ** 2)
    t /= 2.0 * mu_me * dx**2
    e, c = np.linalg.eigh(t + np.diag(v_ha))
    return e[:n_levels], c[:, :n_levels]


def sinc_dvr_levels(r_bohr: np.ndarray, v_ha: np.ndarray, mu_me: float, n_levels: int = 3) -> np.ndarray:
    return sinc_dvr(r_bohr, v_ha, mu_me, n_levels)[0]


def analyse_curve(r_ang, e_mol_ha, e_atoms_ha: float, atoms=("Fe", "H"), n_dvr: int = 1500) -> dict:
    """re, De, harmonic we, anharmonic ZPE and D0(no SO) from E(r)."""
    r_ang = np.asarray(r_ang, float)
    e = np.asarray(e_mol_ha, float)
    order = np.argsort(r_ang)
    r_ang, e = r_ang[order], e[order]
    rb = r_ang / BOHR_TO_ANG
    spl = CubicSpline(rb, e)
    i0 = int(np.argmin(e))
    if i0 == 0 or i0 == len(e) - 1:
        return dict(ok=False, reason="minimum at grid edge")
    res = minimize_scalar(spl, bounds=(rb[i0 - 1], rb[i0 + 1]), method="bounded")
    re_b, vmin = float(res.x), float(res.fun)
    mu = reduced_mass_me(*atoms)
    k = float(spl(re_b, 2))
    we_cm = float(np.sqrt(k / mu) * HARTREE_TO_CM1)
    # DVR on the region covered by data near the well (spline only inside the grid)
    grid = np.linspace(rb[0], rb[-1], n_dvr)
    levels, wf = sinc_dvr(grid, spl(grid), mu, n_levels=3)
    zpe = float(levels[0] - vmin)
    de = float(e_atoms_ha - vmin)
    # Confinement check: probability of v=0 within 5% of either grid edge. A clipped grid
    # acts like a box and inflates the ZPE; refuse to report D0 from such a fit.
    edge = max(1, int(0.05 * len(grid)))
    p0 = wf[:, 0] ** 2
    edge_prob = float(p0[:edge].sum() + p0[-edge:].sum())
    zpe_harm_ev = 0.5 * we_cm / HARTREE_TO_CM1 * HARTREE_TO_EV
    converged = edge_prob < 1e-4
    return dict(ok=converged, reason=None if converged else f"v=0 wavefunction clipped by grid (edge probability {edge_prob:.1e})",
                edge_probability=edge_prob, zpe_harmonic_ev=zpe_harm_ev,
                re_ang=re_b * BOHR_TO_ANG, we_cm1=we_cm,
                fundamental_cm1=float((levels[1] - levels[0]) * HARTREE_TO_CM1),
                zpe_ev=zpe * HARTREE_TO_EV, De_ev=de * HARTREE_TO_EV, D0_noSO_ev=(de - zpe) * HARTREE_TO_EV)
