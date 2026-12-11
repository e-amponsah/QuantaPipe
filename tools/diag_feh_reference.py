"""Why does ROHF-UCCSD diverge for FeH in cc-pwCVTZ-DK? Check basis conditioning, the
character of the largest t1 amplitude, and UHF-reference CCSD(T) as an alternative."""
import json, sys
import numpy as np
from pyscf import cc, lo
from src.quantum.meanfield import Species, build_mol, run_mean_field, semicanonical_uhf
basis = {"Fe": "cc-pwcvtz-dk", "H": "cc-pvtz-dk"}
mol = build_mol(Species("FeH", [("Fe", (0, 0, 0)), ("H", (0, 0, 1.563))], 3), basis, max_memory_mb=10000)
s = np.linalg.eigvalsh(mol.intor("int1e_ovlp"))
print("overlap eigenvalues: min", s[0], "condition", s[-1] / s[0], flush=True)
rohf = run_mean_field(mol, "rohf", guesses=("minao",))
print("ROHF", rohf.energy, "stable", rohf.stable, flush=True)
mfu, _ = semicanonical_uhf(rohf.mf)
c = cc.UCCSD(mfu, frozen=9); c.max_cycle = 60; c.kernel()
labels = mol.ao_labels()
C = lo.orth_ao(mol, "meta_lowdin"); S = mol.intor("int1e_ovlp")
def character(mo):
    w = (C.T @ S @ mo) ** 2
    top = np.argsort(w)[::-1][:3]
    return ", ".join(f"{labels[i].strip()}:{w[i]:.2f}" for i in top)
for spin, t1 in enumerate(c.t1):
    i, a = np.unravel_index(np.argmax(abs(t1)), t1.shape)
    nocc = t1.shape[0]
    mo = mfu.mo_coeff[spin][:, 9:]
    print(f"spin {'ab'[spin]}: max|t1|={abs(t1[i,a]):.3f} occ#{i} [{character(mo[:, i])}] -> vir#{a} [{character(mo[:, nocc + a])}]", flush=True)
uhf = run_mean_field(mol, "uhf", guesses=("minao",))
ss = uhf.mf.spin_square()
print("UHF", uhf.energy, "stable", uhf.stable, "<S2>", ss[0], "(pure quartet 3.75)", flush=True)
cu = cc.UCCSD(uhf.mf, frozen=9); cu.max_cycle = 300; cu.kernel()
print("UHF-UCCSD converged", cu.converged, "max|t1|", max(abs(cu.t1[0]).max(), abs(cu.t1[1]).max()), flush=True)
