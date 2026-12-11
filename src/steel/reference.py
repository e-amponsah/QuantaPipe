"""Experimental reference data for hydrogen in alpha-iron (validation targets of M2).

Only quantities measured directly enough to compare with a computed energy are listed.
"""

# Heat of solution of H in alpha-Fe (per H, relative to 1/2 H2 gas): 28.6 kJ/mol.
# J. P. Hirth, Metall. Trans. A 11, 861 (1980), review of permeation/solubility data.
H_SOLUTION_EXP_EV = 0.296

# Activation energy of lattice diffusion of H in alpha-Fe above ~300 K: 0.04-0.07 eV
# depending on the data set (Hirth 1980 compilation; Kiuchi & McLellan, Acta Metall. 31, 961 (1983)).
H_DIFFUSION_BARRIER_EXP_EV = (0.04, 0.07)

# Binding of H to a monovacancy in alpha-Fe (ion-implantation / thermal-release experiments):
# 0.63 eV for the first one or two H (Myers et al., Rev. Mod. Phys. 64, 559 (1992)).
H_VACANCY_BINDING_EXP_EV = 0.63

# Lattice constant of alpha-Fe, room temperature (for checking the PBE lattice constant).
FE_LATTICE_CONSTANT_EXP_A = 2.8665
