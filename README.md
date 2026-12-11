# QuantaPipe: From Electrons to Satellites
**Hydrogen-ready integrity management for natural gas pipelines**

QuantaPipe predicts how hydrogen blending changes the rupture risk of natural gas transmission
pipe, kilometre by kilometre, and turns it into an inspection plan. It joins three layers:

```
[1] Quantum layer                   ->  [2] Hybrid risk model               ->  [3] Integrity tool
H binding at Fe sites:                  H uptake at gas pressure, crack-tip      every km ranked by risk for any
SQD / SKQD vs CCSD(T), NEVPT2,          enrichment, toughness loss  x  PHMSA     H2 blend + a site-check list where
exact; periodic DFT trap sites          incident rates  x  InSAR ground strain   satellite radar shows fast sinking
```

![Dashboard](results/figures/dashboard.png)

**Live dashboard:** https://e-amponsah.github.io/QuantaPipe/ (published from `dashboard/` by
`.github/workflows/pages.yml`)

## Results (every number is reproducible from the scripts below)

| | Result | Where |
|---|---|---|
| **Quantum accuracy** | FeH, CAS(9e,15o) = 30 qubits, 14 bond lengths: **SKQD ≤ 0.06 mEh** from exact everywhere; SQD 1.2–1.8 mEh using 2–4 % of the determinants; **CCSD(T) up to 2.2 mEh**, missing chemical accuracy (1.6 mEh) as the bond stretches | `results/feh/feh_svp_cas15/` |
| **DFT is not enough** | PBE overbinds FeH by 0.9–1.1 eV against NEVPT2 (D0 without spin–orbit: PBE 2.33 eV; NEVPT2 1.19 eV on the exact CAS, 1.42 eV CASSCF-NEVPT2) | `results/feh/feh_svp_cas15/feh_spectroscopy.csv` |
| **Hardware readiness** | 24-qubit SQD circuits (2,320–2,621 two-qubit gates on IBM Heron / FakeFez), 20,000 noisy shots per geometry: runs end to end, but noise-dominated (5 % valid shots). Not an accuracy claim. | `results/hardware_emulation/cas12/*/summary.json` |
| **Why accuracy matters** | Corridor risk at 20 % H2: **66× uncertainty** with DFT-level energies (σ = 0.10 eV) vs **1.3×** at chemical accuracy (σ = 0.02 eV) | `results/m4/summary.json` (ablation) |
| **Corridor** | 826 km of PG&E and SoCalGas transmission, San Joaquin Valley: corridor rupture risk +2.2 / +4.5 / +10 % at 5 / 20 / 100 % H2 (one rupture per ~36 yr at 20 %) | `results/m4/`, `results/m5/` |
| **Ground motion** | NASA OPERA DISP-S1, 42 granules, 2016-07 to 2026-11, quality-masked; matches 40 valley GNSS stations (NGL MIDAS) with **r = 0.94** | `data/processed/gnss_validation.json` |
| **Ground strain** | GNSS shows subsidence moves the ground almost purely vertically: bending + GNSS-bounded axial strain add **≤ 1.3 %** risk | `docs/M4_RISK_MODEL.md` |
| **DFT error, measured** | 54-atom PBE puts H in iron 0.07 eV above experiment (0.368 vs 0.296 eV): the error size that gives the 66× spread above | `results/steel/dft/summary.json` |
| **Hazard flag** | **145 km** on fast-sinking ground (68 km ≥ 3σ ≈ 50 mm/yr); near Corcoran the pipe sank 1.6 m since 2016 yet ranks ~250th by rupture risk alone | `results/m5/inspection_list_h2_020.csv` |

## Status and honest limits
| Milestone | Status |
|---|---|
| M1 quantum engine and FeH validation (30 qubits) | ✅ done, [docs/M1_QUANTUM_ENGINE.md](docs/M1_QUANTUM_ENGINE.md) |
| M2 H-trap energetics in bcc Fe | 🔄 54-atom periodic DFT (Quantum ESPRESSO, PBE) of 43 trap configurations running on an HPC cluster. First result: H solution energy at the T site **0.368 eV with ZPE vs 0.296 eV experiment (+0.07 eV)**, O site 0.150 eV above T (`results/steel/dft/summary.json`); the correlated cluster correction is built and validated (reproduces PBE to 1e-10 Eh and CCSD(T) to 1e-8 Eh) but not yet run. **The risk model therefore uses the experimental H solution energy as a fallback**, labelled as such in the outputs and the dashboard. [docs/M2_H_TRAPS.md](docs/M2_H_TRAPS.md) |
| M3 data: PHMSA, EIA routes, InSAR, GNSS | ✅ done, [docs/M3_DATA.md](docs/M3_DATA.md) |
| M4 hybrid risk model | ✅ done, [docs/M4_RISK_MODEL.md](docs/M4_RISK_MODEL.md) |
| M5 integrity tool (CLI + dashboard) | ✅ done, [docs/M5_INTEGRITY_TOOL.md](docs/M5_INTEGRITY_TOOL.md) |

Other limits: per-segment pipe attributes are not public, so each segment carries its operator's
PHMSA mileage mix (a prior). Three model parameters are still flagged *unverified* in
`src/model/parameters.py` (cohesion-law coefficients, interface binding energy, crack-tip stress ratio).

## Quickstart
```bash
python -m venv .venv && .venv/Scripts/activate   # Windows (bin/activate on Linux/macOS)
pip install -r requirements.txt
pytest -q tests                                  # 32 tests, about 1 minute
```

Open the dashboard (already built, `dashboard/index.html`):
```bash
python -m http.server 8765 --directory dashboard   # then http://localhost:8765
```

## Reproduce the pipeline
```bash
# M3 data (PHMSA files in data/raw/phmsa; Earthdata token in EARTHDATA_TOKEN for InSAR)
python -m src.data.corridor                 # EIA routes -> 1 km segments, operator priors
python -m src.insar.disp fetch              # 42 DISP-S1 corridor windows (hours; HTTP range reads)
python -m src.insar.disp velocity           # chained series -> QC-masked vertical velocity
python -m src.insar.strain                  # compaction-model horizontal strain (noise-filtered)
python -m src.insar.gnss                    # GNSS validation and strain calibration
python -m src.insar.disp segments           # per-segment ground-motion features
# M4 / M5
python -m src.model.risk                    # segment risk, ablation -> results/m4
python -m src.integrity.rank --blend 0.20   # inspection list + hazard flags -> results/m5
python -m src.integrity.dashboard           # -> dashboard/index.html
python tools/make_corridor_map.py           # corridor map -> results/figures
# M1 (heavy; cluster campaigns, see jobs/hpc/README.md)
python -m src.quantum.experiments.feh_report --run results/feh/feh_svp_cas15
```
**From a clean clone**, `python -m src.model.risk`, `python -m src.integrity.rank` and
`python -m src.integrity.dashboard` run on committed data alone and reproduce `results/m4` and
`results/m5` exactly (checked). Committed inputs: the PHMSA incident archive, a Parquet cache of
the annual-report sheets the model reads (`data/processed/phmsa_annual/`; the 109 MB PHMSA zip
exceeds GitHub's file limit), EIA routes, the NGL GNSS table, and the per-segment InSAR features
(`data/processed/segment_ground_motion.csv`). Not committed: the raw InSAR windows and the two
large velocity/strain grids (`data/processed/insar_*.npz`), regenerated by the InSAR steps above
with an Earthdata token.

## Heavy computations (HTCondor cluster)
Long runs are campaigns of independent tasks, driven from the local machine with
`tools\hpc.ps1` (push, submit, status, pull). See [jobs/hpc/README.md](jobs/hpc/README.md).

## Repository
```
src/quantum   M1 engine: SCF safeguards, AVAS, CCSD(T), NEVPT2, exact/DMRG, SQD, SKQD, noise emulation
src/steel     M2 periodic DFT (Quantum ESPRESSO) and cluster correction
src/data      PHMSA, EIA corridor, steel classes
src/insar     DISP-S1 access, velocity, Riesz strain, GNSS validation
src/model     M4 hydrogen physics, PHMSA baseline, risk model
src/integrity M5 ranking CLI and dashboard
results/      every table and figure
docs/         milestone write-ups and the plan
```
