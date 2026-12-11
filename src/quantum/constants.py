"""Physical constants (CODATA 2018) and literature reference data.

Every literature number used anywhere in the project lives here, with its source,
so the write-ups and the code can never disagree.
"""

HARTREE_TO_EV = 27.211386245988
HARTREE_TO_KCAL = 627.5094740631
HARTREE_TO_CM1 = 219474.6313632
CM1_TO_EV = 1.0 / 8065.543937
BOHR_TO_ANG = 0.529177210903
AMU_TO_ME = 1822.888486209

# Isotopic masses (amu), AME2020
MASS_AMU = {"H": 1.00782503207, "Fe": 55.93493633}

# Number of core *spatial* orbitals frozen in correlated calculations
FROZEN_CORE_ORBITALS = {
    "none": {"H": 0, "Fe": 0},
    "Ne": {"H": 0, "Fe": 5},   # freeze 1s2s2p; correlate Fe 3s3p (needs a core-valence basis)
    "Ar": {"H": 0, "Fe": 9},   # freeze 1s-3p; valence-only correlation
}

# --- Experimental reference data -------------------------------------------------
# FeH bond dissociation energy D0 (ground X 4Delta state -> Fe(5D) + H(2S)).
# Guided-ion-beam thermochemistry: Schultz & Armentrout, J. Chem. Phys. 94, 2262 (1991).
FEH_D0_EXP_EV = 1.63
FEH_D0_EXP_UNC_EV = 0.08

# Fe I ground term a 5D fine-structure levels (cm^-1), NIST Atomic Spectra Database.
# Scalar-relativistic calculations give the J-averaged (2J+1 weighted) energy; the
# experimental ground level 5D4 lies below that average.
FE_5D_LEVELS_CM1 = {4: 0.0, 3: 415.933, 2: 704.007, 1: 888.132, 0: 978.074}


def fe_atom_spin_orbit_lowering_ev() -> float:
    """Energy of the Fe 5D4 level relative to the J-weighted 5D average (negative, eV)."""
    num = sum((2 * j + 1) * e for j, e in FE_5D_LEVELS_CM1.items())
    den = sum(2 * j + 1 for j in FE_5D_LEVELS_CM1)
    return -(num / den) * CM1_TO_EV
