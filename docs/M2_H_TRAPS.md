# Milestone 2: hydrogen-trap energetics in pipeline steel

## Goal
Hydrogen embrittlement is controlled by **where hydrogen sits** in the steel and **how strongly
each defect holds it** (the trap spectrum). M2 computes that spectrum for ferritic line-pipe
steel. The values feed the M4 risk model (trap spectrum → trapped H → toughness loss), which
replaces the single empirical derating factor of ASME B31.12.

| Quantity | Why it matters |
|---|---|
| Solution energy of H at T and O sites | how much H the lattice dissolves at a given H₂ partial pressure (Sieverts' law) |
| T–T and O–T saddle energies | lattice diffusion barrier: how fast H reaches cracks and traps |
| Binding to a monovacancy | deep trap; vacancies multiply during plastic deformation (ground strain → InSAR link) |
| Binding to Mn, Si, Cr, Ni, Mo, Cu, Nb, V, Ti | line-pipe chemistry (API 5L X52–X80), so the risk model can tell one steel grade from another |
| Binding near interstitial C | C is in every steel; first step towards carbide/ferrite interfaces |

## Method (two layers, the same composite logic as M1)

```
E_trap = E_PBE[periodic, 128 atoms]  +  ( E_correlated − E_PBE )[embedded Fe cluster]
          ── step 1 (this commit) ──      ── step 2: quantum correction ──
```

### Step 1: periodic DFT baseline (`src/steel`, cluster campaigns `fe_dft_ref`, `h_traps_n3`, `h_traps_dft`)
The standard method in today's hydrogen-in-steel modelling, done carefully so the quantum
correction lands on a well-converged baseline.

| Setting | Choice | Why |
|---|---|---|
| Code | Quantum ESPRESSO pw.x (conda-forge, MPI) | standard plane-wave PAW/US code; runs on an HTCondor cluster |
| Functional | PBE, spin-polarised | the functional of the hydrogen-in-Fe literature; ferromagnetism is essential |
| Pseudopotentials | SSSP 1.3.0 PBE efficiency, md5-pinned | verified library; every run checks the files |
| Cutoffs | 90 / 1080 Ry for every calculation | Fe sets them; one cutoff keeps energy differences consistent |
| Cell | 3×3×3 bcc (54 Fe) at the PBE lattice constant: the baseline; the same 43 configurations in 4×4×4 (128 Fe) measure the remaining size error | see *Compute budget* below |
| k-points | Monkhorst–Pack, density ≈ 34 Å (4×4×4 for 54 atoms, 3×3×3 for 128); 16³ for the lattice constant | |
| Smearing | Methfessel–Paxton, 0.02 Ry | metal |
| Relaxation | all atoms, forces < 10⁻³ Ry/bohr; H held fixed at the O and T–T saddles | the saddles are symmetric points |
| Zero-point energy | harmonic H modes by finite differences (±0.01 Å), Fe fixed | H is light: ZPE shifts site energies by ~0.1 eV, and the experiments include it |
| Magnetic solutes | Mn, Cr from both parallel and antiparallel starting moments, lower kept | their moments in Fe can align either way |

#### Compute budget (measured on the cluster, 16 cores, QE 7.6)
* `fe_dft_ref` (done): a₀ = 2.8305 Å (PBE literature ≈ 2.83; exp. 2.8665), 2.19 μB/Fe; H₂ bond
  0.750 Å, ZPE 0.268 eV (exp. 0.27).
* 128-atom cells: one SCF of perfect Fe took 12 h; the first SCF of H at a T site took 34 h (H
  breaks the symmetry: ~3× more k-points). A full relaxation plus 6 vibration SCFs is weeks per
  configuration, far beyond the 3-day HTCondor limit. These runs continue as the
  supercell-size check.
* 54-atom cells are the baseline. Every task is **checkpointed**: pw.x stops at `max_seconds`
  (from the job's `MaxRuntime`, minus 1 h), the last relaxed geometry or the finished
  finite-difference displacements are saved in `results/steel/dft/checkpoints/`, and resubmitting
  the campaign continues them. The relaxed energy is written to `results/steel/dft/relaxed/` as
  soon as the relaxation converges, so binding energies (without ZPE) are available before the
  vibrations finish; `summarise` marks such values `E_*_zpe_eV = null`.
* Campaign order = job start order: lattice sites and vacancy (validation), then C, Mn, Nb, V,
  Ti, Mo, Cr, Ni, Si, Cu.

Validation against experiment (`src/steel/reference.py`): heat of solution 0.296 eV (Hirth
1980); diffusion barrier 0.04–0.07 eV; vacancy binding 0.63 eV (Myers et al. 1992); lattice
constant 2.8665 Å.

### Step 2: quantum correction (`src/steel/cluster_correction.py`, cluster campaign `h_cluster_corr`)
DFT's error for H at a metal site comes from the local Fe–H bond: strongly correlated,
open-shell Fe 3d electrons, exactly the FeH physics M1 validates (where every functional
overbinds FeH by ~1 eV relative to NEVPT2). For each site X:

| | Choice | Why |
|---|---|---|
| Clusters | Fe within 2.1 Å of H (k1): T Fe₄H, O Fe₆H, T–T saddle Fe₅H, vacancy Fe₅H; T also Fe₈H (k2, next shell) | the Fe bonded to H; k2 measures the cluster-size dependence where UCCSD(T) is affordable |
| Geometry | relaxed 54-atom PBE structure when available, else the ideal site | δ is an electronic correction at fixed geometry; relaxation stays in the periodic PBE |
| Reference | the same Fe atoms without H, and H₂ at r_e = 0.7414 Å | ΔE(X) = E(FeₙH) − E(Feₙ) − ½E(H₂) |
| Spin | PBE scan over 2S ∈ [2n, 3.5n] (odd values for FeₙH); UCCSD(T) on PBE states within 0.3 eV; each method its own lowest state | bare Fe clusters have several close high-spin states |
| Correlated | M1 composite: UCCSD(T) (Ar core frozen, x2c-SVPall, X2C) + [E_DMRG/exact − E_UCCSD(T)] in CAS = AVAS(H 1s + Fe 3d4s of every cluster Fe) | the CAS holds every unpaired electron; the solver step is where a quantum computer replaces DMRG |
| Output | δ(X) = ΔE_composite − ΔE_PBE; also δ for plain UCCSD(T) | corrections: E_sol(T) + δ(T); barrier X–T + δ(X) − δ(T); vacancy binding + δ(T) − δ(vac) |

Check (run locally): a one-Fe "cluster" at 1.60 Å reproduces the M1 `feh_svp` FeH point, PBE to
10⁻¹⁰ Eh and UCCSD(T) to 10⁻⁸ Eh. CAS sizes: 25 orbitals (Fe₄H), 31 (Fe₅H), 37 (Fe₆H), 49
(Fe₈H): DMRG (SU2, bond dimension up to 1500, all sweeps saved). Every CAS Hamiltonian is saved
(`results/steel/cluster/cas/*.npz`) for the FTQC resource estimates. Honest limits: bare clusters
(no embedding), double-zeta basis, and cluster convergence measured at the T site only.

### Steps 3–4: hardware and fault tolerance
* IBM Heron run of the smallest cluster active space (after the `emu24_fez` noise emulation
  says which circuit survives).
* FTQC resource estimates for the converged cluster active spaces: the qubit and gate counts
  at which the correction becomes exact.

## Reproduce
```bash
# cluster, once:   bash jobs/hpc/setup_qe.sh        (QE + SSSP next to the venv, pw.x smoke test)
bash jobs/hpc/submit.sh fe_dft_ref                 # ~1 h
bash jobs/hpc/submit.sh h_traps_n3                 # 54-atom baseline, 43 tasks; re-run to continue checkpointed tasks
bash jobs/hpc/submit.sh h_traps_dft                # 128-atom size check (long; checkpointed the same way)
bash jobs/hpc/submit.sh h_cluster_corr             # step 2: 11 cluster species (PBE, UCCSD(T), DMRG)
# local:          .\tools\hpc.ps1 pull h_traps_n3 ; python -m src.steel.h_traps summarise
```
