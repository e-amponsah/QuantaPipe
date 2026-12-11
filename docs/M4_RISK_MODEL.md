# Milestone 4: hybrid risk model (history + quantum-informed physics + InSAR)

```
rate(segment, x_H2) = r_base(segment)       PHMSA history (2017–2025): install decade and %SMYS
                    × M_G(segment)          InSAR ground curvature -> imposed bending stress
                    × M_H(segment, x_H2)    hydrogen: gas -> lattice -> crack tip -> interface -> toughness
```

## Hydrogen chain (`src/model/hydrogen.py`), first principles where possible
1. **Ab initio Sieverts' law.** μ_H(lattice) = ½ μ_H2(gas): E_sol^ZPE (M2) + configurational entropy of the
   6 tetrahedral sites per Fe against the exact ideal-gas translational free energy and the rotational
   partition function of H2 with ortho/para statistics. No empirical solubility constant. Result at
   288 K: 9×10⁻⁸ H/Fe at 1 bar, C ∝ √p (tested).
2. Crack-tip enhancement exp(σ_h V_H/RT), V_H = 2.0 cm³/mol, σ_h = 2.5 × yield.
3. Langmuir–McLean coverage of the decohesion site (binding E_b).
4. Cohesion: s(θ) = 1 − 1.0467 θ + 0.1687 θ² (Serebrinsky, Carter & Ortiz 2004), toughness ratio r = s.

Every parameter, its source and its verification status: `src/model/parameters.py` (statuses: verified,
M2, unverified, assumption). Unverified items to check against the primary source:
the cohesion coefficients, E_b at the decohesion site (~30 kJ/mol), the crack-tip stress ratio.

## Statistical baseline (`src/model/baseline.py`)
135 onshore line-pipe incidents from material/weld failure and natural-force damage, 2017–2025, over
2.67 million mile-years (annual reports, all operators): 0.051 per 1000 mile-years.
Relative risk by install decade: pre-1940 2.2, 1940s 2.3, 1950s 1.2, 1960s 1.0, 1970s 0.63, 1980s–1990s 0.46,
2000s 0.24, 2010s 1.05, 2020s 4.0 (early-life construction defects). %SMYS: weak, wide intervals.

## Flaw-population link (one assumption, q = 2)
Flaw sizes n(a) ~ a^-q, critical size a_c ~ (K/σ)²  ⇒  rate ~ (K/σ)^(2(1−q)):
M_H = r^(2(1−q)) = r⁻²; M_G sums axial flaws (hoop stress) and circumferential flaws (ν S_h + E D κ/2).

## Results so far (fallback energies; InSAR pending)
* Corridor (826 km): 0.026 expected ruptures/yr today; ×1.02 at 5 % H2, ×1.04 at 20 %, ×1.10 at 100 %
  with E_sol = 0.296 eV (experiment) and E_b = 0.31 eV.
* **Sensitivity is the quantum-advantage argument.** At 10 bar H2 the toughness ratio falls from 0.87 to
  0.50 when E_b moves from 0.35 to 0.40 eV. Sampling the two controlling energies:

| energy uncertainty | corridor ruptures/yr at 20 % H2 (5th–95th pct.) | spread |
|---|---|---|
| DFT level, σ = 0.10 eV | 0.026 – 1.73 | **66×** |
| chemical accuracy (quantum-solver target), σ = 0.02 eV | 0.026 – 0.035 | **1.3×** |

  A DFT-level answer cannot tell an operator whether a 20 % blend is harmless or a 60-fold risk; a
  chemically accurate one can. This is what M1/M2 provide (CCSD(T)/DMRG/SQD/SKQD corrections) and what
  fault-tolerant quantum computers extend to realistic defect clusters.

## Reproduce
```bash
python -m src.model.risk        # -> results/m4/segment_risk.csv, results/m4/summary.json
```

## Ground strain: InSAR, compaction model and GNSS check (Dec 1)

Record: OPERA DISP-S1 frame F38502, 42 chained granules, 2016-07-24 to 2026-11-24 (43 dates).
Quality mask (src/insar/disp.py): linear-rate standard error <= 5 mm/yr, >= 75 % of dates, >= 8 yr
span; keeps 64 % of pixels and removes spurious +100 mm/yr "uplift" in decorrelated foothills.

**Bending** (curvature of the vertical profile): at most ~1.6e-5 1/m over the record, i.e. ~1 MPa
of bending stress against ~180 MPa hoop stress.

**Axial** (src/insar/strain.py): for compaction sources in an elastic half-space (Mogi/Geertsma),
horizontal displacement is the 2-D Riesz transform of the vertical, independent of source depth
and elastic constants; validated against the analytic Mogi solution (displacement 1.3 %, strain
0.17 %; tests/test_insar_strain.py). Pixel noise is suppressed by upward continuation, h = 500 m,
the smallest height at which Monte-Carlo strain noise is <= 5 % of the signal (99th percentiles).

**GNSS check** (src/insar/gnss.py, NGL MIDAS IGS20 NA-fixed, 70 stations in the grid):
| | valley (40) | SAF / Coast Ranges (30) |
|---|---|---|
| InSAR LOS/up vs GNSS up | r = 0.94, rms 16.6 mm/yr | r = 0.24 (tectonic horizontal motion in LOS) |
| InSAR vs GNSS projected on LOS | r = 0.94 | r = 0.97, rms 1.8 mm/yr |
| half-space horizontal vs GNSS residual | skill r = 0.09 | n/a |

Subsiding stations (13, up to -205 mm/yr) move horizontally by only 4.6 mm/yr rms after removing a
tectonic plane (stable-station scatter 3.0 mm/yr), against 40 mm/yr predicted by the half-space
model: confined-aquifer compaction moves the surface almost vertically. The half-space field is
therefore used only as the spatial pattern of horizontal strain, scaled by the GNSS upper bound
k = 0.115; the vertical velocity stays LOS/e_up (the LOS inversion of strain.invert_vertical is kept
and tested but worsens the GNSS fit).

**Result:** largest axial strain 1.3e-5 (2.6 MPa); M_G <= 1.013. At the scales InSAR and GNSS
resolve (>= 90 m, continuum strain), subsidence does not load these pipes appreciably; the ranking is
set by history and hydrogen. Subsidence hazard to pipelines is localised (earth fissures, abrupt
settlement at structures and canal crossings) below this resolution: InSAR's role in the tool is to
flag where the ground is moving fastest for those site checks, not a continuum strain multiplier.
