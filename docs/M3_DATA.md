# Milestone 3: data layer (real corridor, public data)

| Data | Source | Module | Status |
|---|---|---|---|
| Gas transmission incidents 2010–present (2,071): location, SMYS, grade, install year, seam, diameter, wall, MOP, cause, earth movement, hydrogen stress cracking | PHMSA form 7100.2 data (`incident_gas_transmission_gathering_jan2010_present.zip`, 2.3 MB) | `src/data/phmsa.py` | ✅ |
| Operators' annual reports 2010–2025: miles by install decade (Part J), hoop stress %SMYS (Part K), diameter (Part H), per state | PHMSA form 7100.2-1 data (`annual_gas_transmission_gathering_2010_present.zip`, 109 MB) | `src/data/phmsa.py` | ✅ |
| Pipeline routes, San Joaquin Valley corridor (lon −120.6…−118.9, lat 35.5…37.0) | EIA U.S. Energy Atlas, Natural Gas Interstate and Intrastate Pipelines (ArcGIS service) | `src/data/corridor.py` | ✅ 828 × 1 km segments (PG&E 559 km, SoCalGas 267 km) |
| Ground motion 2016–2026 | NASA OPERA DISP-S1 frame F38502 (descending), 42 chained granules | `src/insar/disp.py` | ⏳ code + tests done; needs a working Earthdata login |
| Steel classes by grade / era and their H traps | Battelle/INGAA *Integrity Characteristics of Vintage Pipelines* (PHMSA), pp. C-4, D-2, G-2, H-3 | `src/data/steel.py` | ✅ vintage semi-killed C–Mn (<1960), transition (1960–79, ≤X56), microalloyed HSLA (X60+ or ≥1980); the report has no tabulated wt%, so compositions enter M4 as ranges |

Raw files live in `data/raw/` (not committed; PHMSA blocks scripted downloads, so its zips are
fetched with a browser and placed in `data/raw/phmsa/`).

## What the data says about the corridor
* PG&E, California, 5,443 onshore transmission miles: 54 % installed 1950–1969, 26 % operated at
  61–72 % SMYS. SoCalGas, 3,341 miles: 52 % installed 1950–1969.
* 11 corridor incidents since 2010 (pipe SMYS 24–46 ksi, installed 1931–2001; mostly excavation
  damage). Nationally: 8 incidents with subsidence as the earth-movement subtype, 2 flagged as
  hydrogen stress cracking.

Corridor steel-class priors (PHMSA decade mix): PG&E 43 % vintage / 25 % transition / 33 % microalloyed;
SoCalGas 43 % / 31 % / 26 %.

## Honest limits
* Per-segment grade, vintage, wall thickness and MAOP are not public (NPMS attribute data is restricted
  to operators and officials). Segments carry the operator's state-level PHMSA mileage mix as
  **priors**, labelled as such; an operator's own records replace them (the startup's data partnership).
* The EIA routes are generalized and omit local transmission lines: the corridor incidents lie
  1.7–12 km from the nearest EIA route, so they are not used as per-segment labels. Incidents
  calibrate the risk model nationally (M4).

## InSAR processing (`src/insar/disp.py`)
DISP-S1 gives LOS displacement per ministack; the series is chained across the 42 ministack
references (2016-07-24 → 2026-11-24), only the corridor window is read (range requests), coarsened
to 90 m, masked with `recommended_mask`. Per pixel: least-squares velocity; vertical = LOS / LOS
up-component (subsidence assumption). Per segment, sampled every 90 m: mean and minimum velocity,
max |dv/ds| (differential settlement) and max |d²v/ds²| (bending curvature; bending strain rate =
D/2 · κ).

## Reproduce
```bash
python -m src.data.corridor build          # segments + operator priors -> data/processed/
python -m src.insar.disp plan              # granules (no login)
python -m src.insar.disp fetch             # needs ~/.netrc for urs.earthdata.nasa.gov
python -m src.insar.disp velocity && python -m src.insar.disp segments
```
