# QuantaPipe: project plan

## One-line pitch
*From electrons to satellites:* predict hydrogen-driven toughness loss in gas-pipeline steel by combining
quantum-computed hydrogen-trapping physics, operating conditions and InSAR-measured ground motion,
and output a ranked inspection list for a pipeline integrity-management program.

## Design goals
| Goal | Approach |
|---|---|
| **Accuracy where classical methods fail** | Hydrogen binding at iron defects is a strongly correlated, open-shell transition-metal problem where DFT and Hartree–Fock are unreliable. The quantum layer (SQD, SKQD) is validated against exact results and against CCSD(T) and NEVPT2, with resource estimates for the defect clusters that need fault-tolerant hardware. What is *not* advantageous today is stated plainly. |
| **Real-world use** | The output plugs into an existing integrity-management (IM) workflow: **threat identification → risk ranking → inspection scheduling** (49 CFR 192 Subpart O). The classical method it improves on is the empirical hydrogen derating in **ASME B31.12** (material performance factor *H_f*) plus standard IM risk scoring. Hydrogen blending is the case where field history does not exist, which is exactly where empirical models break. |
| **Realistic roadmap** | Phase 0: small active-space simulations on simulators and current hardware. Phase 1: embedding (DMET / QM/MM) of Fe defect clusters plus a classical surrogate. Phase 2: early fault-tolerant chemistry on larger active spaces. Phase 3: NV-diamond quantum sensing for in-situ hydrogen and stress inspection. Each phase has a validation dataset and a go/no-go metric. |

## Architecture (three layers)
```
[1] QUANTUM LAYER            [2] HYBRID RISK MODEL               [3] INTEGRITY LAYER
H-trap energies at        →  H uptake, crack-tip enrichment,  →  segment risk score,
Fe sites (SQD / SKQD vs      toughness loss x PHMSA incident      ranked inspection list,
CCSD(T), NEVPT2, exact)      rates x InSAR ground strain          sinking-ground site checks
```

## Repo layout
```
src/quantum/     active spaces, CCSD(T), NEVPT2, exact/DMRG, SQD, SKQD, resource estimates
src/steel/       periodic DFT (Quantum ESPRESSO) of H traps in bcc Fe, cluster correction
src/data/        PHMSA incidents and annual reports, EIA corridor, steel classes
src/insar/       OPERA DISP-S1 ground motion, strain, GNSS validation
src/model/       hydrogen physics, PHMSA baseline, hybrid risk model
src/integrity/   segment ranking, hazard flags, web dashboard
results/         every table and figure
docs/            this plan and the milestone write-ups
```

## Milestones
| # | Milestone | Compute | Status |
|---|---|---|---|
| M1 | Quantum chemistry engine + FeH validation ([details](M1_QUANTUM_ENGINE.md)) | laptop, cluster | done |
| M2 | Hydrogen-trap energetics in bcc Fe: lattice, vacancy, solutes, carbides; periodic DFT baseline; quantum correction; hardware run; FTQC resource estimates ([details](M2_H_TRAPS.md)) | cluster, quantum hardware | in progress |
| M3 | Data layer: PHMSA incidents, EIA routes, InSAR ground deformation (NASA OPERA DISP-S1) and GNSS for a real corridor ([details](M3_DATA.md)) | laptop | done |
| M4 | Physics-informed hybrid risk model (trapped H → toughness loss), with ablation of the quantum descriptors ([details](M4_RISK_MODEL.md)) | laptop | done |
| M5 | Integrity tool: segment ranking, sinking-ground flags, CLI + web dashboard ([details](M5_INTEGRITY_TOOL.md)) | laptop | done |
| M6 | Documentation, figures, reproducibility check | laptop | done |

## Honesty rules
- Never claim a speedup today. Claim *accuracy where classical approximations fail*, with a credible path to scale.
- Label synthetic data as synthetic, and fallback values as fallbacks.
- Every number in the write-ups must be reproducible from a script and a file in `results/`.

## Open items
- [ ] Finish the 54-atom trap set and run the correlated cluster correction (replaces the experimental H solution energy)
- [ ] Verify the remaining *unverified* model parameters against their primary sources
- [ ] 24-qubit SQD run on quantum hardware
- [ ] A pilot corridor with operator pipe records
