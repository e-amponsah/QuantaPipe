# Milestone 5: integrity tool (startup product seed)

Where it plugs in: gas transmission integrity management, 49 CFR 192 Subpart O —
threat identification → risk ranking → inspection scheduling. The tool answers one operator question:
*if we blend x % hydrogen into this corridor, which kilometres do we inspect first, and how much risk
does that cover?*

| Component | What it does |
|---|---|
| `python -m src.integrity.rank --blend 0.20 --top 25` | ranked inspection list (hybrid M4 model) next to the history-only ranking; share of total risk captured by the first 10/25/50/100 km of each list; CSV + JSON in `results/m5/` |
| `python -m src.integrity.dashboard` | `dashboard/index.html`, self-contained: corridor map coloured by ruptures/yr/km, blend selector (0/5/20/100 % H2), KPIs, risk-capture bars, top-25 list, energy-uncertainty ablation, provenance line (which inputs are live, which are fallbacks) |

Run the dashboard locally: `python -m http.server 8765 --directory dashboard` → http://localhost:8765

## Comparison with the empirical baseline
* History-only (what IM relative-risk scoring gives from PHMSA vintage / %SMYS data): segment scores
  differ only between operators and by length, so within an operator the list is arbitrary.
* Hybrid: InSAR ground curvature localises the risk along the route (M_G), and the hydrogen factor
  (M_H) scales it by blend and steel class. The risk-capture curve shows how much more risk the same
  inspection budget covers.

## Product roadmap (the startup)
1. **Pilot data partnership** with an operator: replace the PHMSA priors with the operator's segment
   records (grade, vintage, wall, MAOP, ILI results) — the model and dashboard take them as columns.
2. **Continuous InSAR monitoring**: OPERA DISP-S1 updates every 12 days; re-rank automatically.
3. **Quantum layer as a service**: trap energetics per steel chemistry, computed classically today
   (DFT + CCSD(T)/DMRG/SQD/SKQD corrections, M1/M2) and on fault-tolerant hardware as it arrives.

## Ground hazard flag (Dec 2)

Separate from the risk score (ground strain adds <= 1.3 % risk, docs/M4_RISK_MODEL.md). Segments are
flagged by their fastest sinking point in units of the InSAR-vs-GNSS valley scatter sigma = 16.6 mm/yr:
**sinking fast** <= -3 sigma (~ -50 mm/yr), **sinking** <= -2 sigma (~ -33 mm/yr), **no data** where
the quality mask leaves < 3 samples. Result: 68 km sinking fast, 77 km sinking, 289 km no data.
The fastest (SoCalGas route 23303, Corcoran) sank ~1.5 m since 2016 yet ranks ~250th by rupture
risk: the flag sends a site check (fissures, settlement at crossings) the risk list alone would miss.
Dashboard: "Sinking ground" tab in Inspect first, purple outlines on the map, banner in the card.
