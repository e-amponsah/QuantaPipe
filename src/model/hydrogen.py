"""Hydrogen in pipeline steel from first principles: gas -> lattice -> crack tip -> interface -> toughness.

1. Lattice uptake (ab initio Sieverts' law). Equilibrium between H2 gas and H at tetrahedral sites:
     mu_H(lattice) = 1/2 mu_H2(gas)
     E_sol^ZPE + F_vib,H(T) + kT ln[theta/(1-theta)] = 1/2 [G_trans(T,p) + G_rot(T)]
   with E_sol^ZPE = E(Fe_n H) + ZPE_H - E(Fe_n) - 1/2 [E(H2) + ZPE_H2] (M2 'E_sol_zpe_eV'; the
   experimental heat of solution already includes the zero-point energies), the exact ideal-gas translational
   free energy and the rotational partition function of H2 summed over J with ortho/para nuclear-spin
   weights. No empirical solubility constant; the quantum correction to E_sol enters directly.
   C_L (H per Fe) = (T sites per Fe) * theta.
2. Crack-tip enhancement: C ~ exp(sigma_h V_H / RT), sigma_h = k * yield strength.
3. Interface coverage (Langmuir-McLean): theta_i/(1-theta_i) = theta_tip/(1-theta_tip) exp(E_b/kT).
4. Cohesion and toughness: cohesive strength ratio s(theta_i) = 1 - c1 theta_i + c2 theta_i^2
   (quantum-mechanically informed law, Serebrinsky-Carter-Ortiz 2004); toughness ratio
   r = K_H/K_0 = s (stress-controlled decohesion: K_c scales with cohesive strength at fixed length).
"""
from __future__ import annotations

import numpy as np

from .parameters import P

KB_EV = 8.617333262e-5
KB = 1.380649e-23
H = 6.62607015e-34
HBAR = H / (2 * np.pi)
AMU = 1.66053906660e-27
M_H = 1.00782503207 * AMU
R = 8.314462618
EV = 1.602176634e-19


def h2_rot_partition(T: float, bond_A: float = P["H2_bond_A"].value) -> float:
    """q_rot of H2 with nuclear-spin statistics (para: even J weight 1, ortho: odd J weight 3),
    divided by the 4 nuclear-spin states so that it tends to T/(2 theta_rot) at high T."""
    mu = M_H / 2
    I = mu * (bond_A * 1e-10) ** 2
    theta = HBAR ** 2 / (2 * I * KB)
    J = np.arange(0, 40)
    g = np.where(J % 2 == 0, 1.0, 3.0)
    return float(np.sum(g * (2 * J + 1) * np.exp(-J * (J + 1) * theta / T)) / 4.0)


def h2_gas_free_energy_eV(T: float, p_bar: float) -> float:
    """G_trans + G_rot of one H2 molecule (eV) relative to the motionless molecule (ideal gas)."""
    m = 2 * M_H
    p = p_bar * 1e5
    q_tr_over_V = (2 * np.pi * m * KB * T / H ** 2) ** 1.5
    g_tr = -KB * T * np.log(q_tr_over_V * KB * T / p)
    g_rot = -KB * T * np.log(h2_rot_partition(T))
    return float((g_tr + g_rot) / EV)


def lattice_vib_free_energy_eV(freqs_cm1, T: float) -> float:
    """Thermal (non-ZPE) harmonic free energy of the H modes in the lattice."""
    if not freqs_cm1:
        return 0.0
    e = np.array([f for f in freqs_cm1 if f > 0]) * 1.239841984e-4      # cm-1 -> eV
    return float(np.sum(KB_EV * T * np.log(1 - np.exp(-e / (KB_EV * T)))))


def lattice_occupancy(p_H2_bar: float, T: float, E_sol_zpe_eV: float, freqs_cm1=None) -> float:
    """Fraction theta of tetrahedral sites occupied by H in equilibrium with H2 at p_H2.
    E_sol_zpe_eV includes the zero-point energies of H in the lattice and of H2."""
    if p_H2_bar <= 0:
        return 0.0
    dmu = E_sol_zpe_eV + lattice_vib_free_energy_eV(freqs_cm1 or [], T) - 0.5 * h2_gas_free_energy_eV(T, p_H2_bar)
    x = np.exp(-dmu / (KB_EV * T))
    return float(x / (1 + x))


def crack_tip_occupancy(theta_L: float, sigma_h_Pa: float, T: float, V_H=P["V_H_cm3_mol"].value) -> float:
    f = np.exp(sigma_h_Pa * V_H * 1e-6 / (R * T))
    x = theta_L / (1 - theta_L) * f
    return float(x / (1 + x))


def interface_coverage(theta_tip: float, E_b_eV: float, T: float) -> float:
    x = theta_tip / (1 - theta_tip) * np.exp(E_b_eV / (KB_EV * T))
    return float(x / (1 + x))


def toughness_ratio(theta_i: float, c1=P["cohesion_c1"].value, c2=P["cohesion_c2"].value) -> float:
    return float(max(0.0, 1 - c1 * theta_i + c2 * theta_i ** 2))


def chain(p_H2_bar: float, yield_MPa: float, E_sol_zpe_eV: float, E_b_eV: float, T: float = P["T_K"].value,
          k_tip: float = P["crack_tip_hydrostatic_over_yield"].value) -> dict:
    """Gas -> lattice -> crack tip -> interface -> toughness ratio, for one set of conditions."""
    th_L = lattice_occupancy(p_H2_bar, T, E_sol_zpe_eV)
    th_tip = crack_tip_occupancy(th_L, k_tip * yield_MPa * 1e6, T)
    th_i = interface_coverage(th_tip, E_b_eV, T)
    return dict(C_L_H_per_Fe=P["T_sites_per_Fe"].value * th_L,
                C_L_wppm=P["T_sites_per_Fe"].value * th_L * 1.00794 / 55.845 * 1e6,
                theta_tip=th_tip, theta_interface=th_i, toughness_ratio=toughness_ratio(th_i))
