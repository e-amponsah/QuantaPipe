# Milestone 1: quantum chemistry engine and FeH validation

## Goal
Build the computational engine that later produces hydrogen-trap energetics in pipeline
steel (M2), and prove *before* using it on steel that
1. it reproduces experiment on a real Fe–H bond, and
2. it identifies exactly where classical methods fail and a quantum solver is needed.

FeH is the smallest system that contains the physics of hydrogen at an iron site: an
open-shell 3d transition metal, near-degenerate 3d⁶4s²/3d⁷4s¹ configurations, magnetism
(S = 3/2), and a bond whose correlation character changes from dynamic to static as it stretches.

## Method: composite energy with a quantum active-space correction

```
E = E_CCSD(T)[full molecule, frozen core]  +  ( E_solver[CAS] − E_CCSD(T)[CAS] )
```

* The first term is the classical gold standard on the full orbital space.
* The bracket replaces CCSD(T)'s error *inside the strongly correlated active space*
  with the result of a solver that treats that space accurately: exact diagonalisation
  (classical reference, possible only for small spaces), SQD or SKQD (quantum), or DMRG
  (best classical competitor at scale).
* The quantum computer is therefore used only where it adds information, and the
  method degrades gracefully: when the active space is weakly correlated, the bracket → 0.

| Component | Choice | Why |
|---|---|---|
| Hamiltonian | spin-free X2C-1e scalar relativistic | 3d metal; relativistic effects ≈ 0.05–0.1 eV on bond energies |
| Reference | ROHF, lowest stable solution over several guesses + symmetry-targeted configurations | open-shell, spin-pure reference; see "SCF pitfalls" |
| Correlation | ROHF-UCCSD(T) on semicanonical orbitals | (T) requires (semi)canonical orbitals |
| Multireference | CASCI/CASSCF + SC-NEVPT2 (all-electron), also on every quantum-solver wavefunction | valid where single-reference CC breaks down (see below) |
| Active space | AVAS (Fe 3d, 4d, 4s, 4p; H 1s), fixed size along the curve → CAS(9e,15o) = 30 qubits | chemically defined, reproducible; double-d shell for 3d radial correlation; 4p for σ-bond re-hybridisation |
| Quantum solvers | SQD (CCSD-seeded UCJ) and SKQD (Krylov, time evolution) | SQD: IBM's flagship chemistry method; SKQD: needs no classical amplitudes |
| Spectroscopy | cubic spline + sinc-DVR vibrational solve (exact anharmonic ZPE) | no harmonic approximation in D0 |
| Fine structure | Fe ⁵D₄ vs J-averaged ⁵D from NIST levels (−0.050 eV) | scalar calculations give the J-average |
| DFT panel | PBE, BP86, TPSS, r²SCAN, B3LYP, PBE0, TPSSh, M06-L (+ B97M-V, ωB97X-V in production) | the baseline used by today's hydrogen-in-steel modelling |

## Correctness safeguards found and fixed while building (each is now a regression test)
1. **Fe atom ground state.** Unconstrained ROHF from standard guesses converges to
   3d⁷4s¹ (⁵F-like), **2.0 eV above** the true 3d⁶4s² ⁵D state. D2h symmetry cannot fix this
   (4s and two 3d functions share irrep Ag). Fixed with SO3-symmetry-targeted starting
   densities. Without this, every Fe–H bond energy would be wrong by ~2 eV.
2. **AVAS open-shell handling.** The default option mixes doubly and singly occupied
   orbitals, destroying the ROHF determinant the quantum circuit starts from. We use
   `openshell_option=3`, no canonicalisation, and assert that the active-space Hamiltonian
   reproduces the ROHF energy to 1e-8 Eh.
3. **CC amplitudes for the circuit.** (T) needs spin-specific semicanonical orbitals, but the
   circuit needs amplitudes in the common ROHF basis; the back-rotation is verified against a
   direct CCSD in the ROHF basis (max difference ~1e-7).
4. **Hardware-truncated LUCJ fails for this system.** Heavy-hex interaction truncation
   leaves the state essentially at Hartree–Fock (energy error > 100 mEh); parameter
   compression does not recover it. Full UCJ reaches 0.15 mEh (7o) and SQD 0.4 mEh (12o).
   Consequence: hardware runs need either deeper/compiled UCJ or SKQD.

5. **Subspace-size reporting.** An early version reported the SQD subspace size from an
   array shape, which over-counted. Fixed to (#α strings) × (#β strings); the report now
   gives the fraction of the full determinant space, since a solver that samples the whole
   space is trivially exact and proves nothing about scalability.

## SKQD vs CCSD(T): exploratory study (CAS(9e,12o), x2c-SVPall, exact time evolution)
Error vs exact in the active space (mEh):

| r (Å) | HF weight | CCSD(T) | SKQD K=12, dt=0.5 | SKQD K=12, dt=1.0 | SKQD K=20, dt=1.0 |
|---|---|---|---|---|---|
| 1.6 | 0.95 | 0.31 | 0.04 | 0.03 | 0.002 |
| 2.4 | 0.75 | 2.58 | 0.55 | 0.18 | 0.02 |
| 3.2 | 0.26 | 13.94 | 2.66 | 1.23 | 0.07 |

SKQD improves systematically with Krylov dimension and stays accurate where CCSD(T)
fails. In a separate check at r = 1.6 Å, K = 6 Krylov states gave 0.17 mEh using only
**11% of the determinant space**. The subspace fraction needed per geometry is measured in
the full run. Caveat: these use exact time evolution; on hardware the Trotter error and
noise must be quantified (M2 hardware run).

## Hardware readiness (IBM Heron, calibrated FakeFez model)
Two-qubit gate counts after transpilation to the 156-qubit heavy-hex device:

| Circuit | 14 qubits, CAS(9e,7o) | 24 qubits, CAS(9e,12o) |
|---|---|---|
| Full UCJ | 4,344 | 118,532 |
| UCJ, 2 layers, all-to-all | 293 | 2,499 |
| UCJ, 2 layers, heavy-hex | 160 | 544 (inaccurate for this system) |
| SKQD, one Krylov step (DF Trotter) | ≈7,000 | larger |

Noisy emulation of the 14-qubit, 2-layer circuit (`results/hardware_emulation/feh_cas7_fez.json`):
39–40% of shots keep the correct (Nα, Nβ). After configuration recovery SQD returns the
exact energy, **but only because noise spread the samples over all 245 determinants**: the
subspace equals the full space. This validates the noise-repair pipeline end to end; it is
*not* evidence of advantage. The meaningful hardware test is the 24-qubit space
(203,280 determinants), where noise cannot cover the space. Its circuit (2 UCJ layers) is
2,621 CZ (r = 1.6 Å) and 2,320 CZ (r = 2.4 Å) after transpilation to FakeFez; noisy trajectory simulation costs ≈28 s per shot, so the
20,000-shot emulation per geometry is the cluster campaign `emu24_fez` (160 chunks sampling
one frozen circuit, SHA-256 checked). The real run uses IBM credits (M2).

Conclusion for the roadmap: near-term hardware runs SQD with shallow UCJ circuits; SKQD,
which is far more accurate for strongly correlated geometries, needs early fault-tolerant
depth (thousands of two-qubit gates per Krylov step).

## Finding: FeH is multireference in the σ bond, and single-reference CC breaks down
Diagnostics in the core-valence basis (cc-pwCVTZ-DK on Fe, cc-pVTZ-DK on H, r = 1.563 Å):
* **ROHF-UCCSD diverges** under every stabilisation strategy (plain DIIS, level shift +
  damping, larger DIIS space). The largest amplitude (0.52) excites the α electron of the
  singly-occupied σ orbital (Fe 4s / H 1s / Fe 4p_z hybrid) into a σ virtual of Fe p_z
  character: the open-shell σ bond wants to re-hybridise (4s–4p), which ROHF forbids.
* Basis conditioning is fine (min overlap eigenvalue 1.3e-4).
* **UHF is 2.0 eV below ROHF with ⟨S²⟩ = 4.74** (pure quartet: 3.75): the quartet mixes strongly
  with the nearby sextet. UHF-UCCSD converges but still has max|t1| = 0.31.
* **Spin-state ordering:** at r = 1.563 Å with x2c-TZVPall, ROHF-UCCSD(T) places ⁶Δ
  **0.056 eV below** ⁴Δ. Experiment: X⁴Δ is the ground state.

Consequences:
1. The active space must include **Fe 4p**: CAS(9e,15o) = 30 qubits (FCI dimension 2.3M,
   still exactly solvable classically, so it remains a validation case).
2. The composite base cannot always be single-reference CCSD(T). Production adds a
   multireference classical reference (CASSCF + NEVPT2) and treats CCSD(T) as valid
   only when it converges with T1 diagnostic < 0.05.
3. The code now refuses to run (T) on an unconverged CCSD (`CCConvergenceError`), and
   records T1 diagnostics for every point. Previously an unconverged CCSD produced
   an unphysical De of 5.1 eV. All local x2c-SVPall points were verified converged.

## Key scientific finding so far
CCSD(T) is excellent for FeH at equilibrium (0.3 mEh error in the active space) but
degrades as the bond stretches and the wavefunction becomes multi-configurational
(HF weight 0.95 → 0.26; CCSD(T) error rises to ≈14 mEh ≈ 9 kcal/mol). Hydrogen at
steel defects (vacancies, grain boundaries) sits in multi-centre Fe environments with
partially broken Fe–Fe and Fe–H bonding: this regime, not the equilibrium diatomic, is
where the quantum correction matters. M2 quantifies it on the actual trap sites.

## Results
See `results/feh/<run>/` (`feh_spectroscopy.csv`, `feh_correlation.csv`, figures),
generated by `python -m src.quantum.experiments.feh_report --run results/feh/<run>`.

## Multireference reference and quantum wavefunctions (SC-NEVPT2)
Where ROHF-UCCSD diverges, the composite has no valid base. Every point therefore also gets
* `NEVPT2[exact]`: CASCI-NEVPT2 with the exact CAS wavefunction,
* `NEVPT2[SQD-UCJ]`, `NEVPT2[SKQD]`: the same perturbation theory built on the **quantum
  solver's** wavefunction (its subspace eigenvector embedded in the CAS determinant space),
  so the quantum computer's output feeds a multireference method directly, not only an energy;
* `CASSCF-NEVPT2`: orbital-optimised, the strongest classical multireference reference.

NEVPT2 is spin-free in PySCF (checked: the Ms = 1 and Ms = 0 components of a triplet give the
same correction to 2e-8 Eh; regression test) and correlates all electrons outside the active
space; bond energies are formed within the method and never mixed with frozen-core CCSD(T).
If CCSD diverges, the point records the failure (`_cc_error`) and the multireference and
quantum branches still run. Cost: 62 s per NEVPT2 at CAS(9e,12o) on 16 threads; roughly 25×
more at CAS(9e,15o), hence the cluster.

## How to reproduce
```bash
pytest -q tests                                        # correctness (10 tests)
python -m src.jobs.campaigns list                      # feh_svp, feh_production, feh_spin_gap, emu24_fez
# on the cluster (jobs/hpc/README.md), or from Windows via  tools\hpc.ps1 submit feh_svp
bash jobs/hpc/submit.sh feh_svp
# back locally, after  .\tools\hpc.ps1 pull feh_svp :
python -m src.quantum.experiments.feh_report --run results/feh/feh_svp_cas15
# hardware (IBM), see jobs/ibm/run_hardware.py (always --dry-run first)
```
