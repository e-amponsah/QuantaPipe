"""Spin-state ordering of FeH: X 4Delta (ground state, experiment) vs 6Delta.

Diagnostic run (x2c-TZVPall, frozen Ar, r = 1.563 A) found ROHF-UCCSD(T) places the
sextet 0.056 eV BELOW the quartet, i.e. the wrong ground state. Spin-state energetics of
Fe are central to hydrogen in steel (local magnetism near H and defects changes binding),
and are where single-reference methods and DFT are least reliable.

Every (state, r) point goes through exactly the same pipeline as the FeH validation
(feh_validation.wavefunction_block: CCSD(T), exact/SQD/SKQD in CAS(9e,15o), composites,
NEVPT2 variants) plus the DFT panel, so each point is one independent HTCondor task.

Usage:
  python -m src.quantum.experiments.feh_spin_gap --config configs/feh_spin_gap.toml --list
  python -m src.quantum.experiments.feh_spin_gap --config configs/feh_spin_gap.toml --only quartet_r1.563
  python -m src.quantum.experiments.feh_spin_gap --config configs/feh_spin_gap.toml --summarise
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import tomllib
from pathlib import Path

from ..constants import HARTREE_TO_EV
from ..meanfield import Species, build_mol
from .feh_validation import dft_block, wavefunction_block

ROOT = Path(__file__).resolve().parents[3]
log = logging.getLogger("feh")


def out_dir(cfg) -> Path:
    return ROOT / "results" / "feh_spin_gap" / cfg["name"]


def tasks(cfg) -> list[tuple[str, str, int, float]]:
    return [(f"{state}_r{r:.3f}", state, spin, r) for state, spin in cfg["states"].items()
            for r in sorted(set(cfg["r_grid"]))]


def run_point(cfg, key: str) -> Path:
    (out_dir(cfg) / "points").mkdir(parents=True, exist_ok=True)
    _, state, spin, r = next(t for t in tasks(cfg) if t[0] == key)
    path = out_dir(cfg) / "points" / f"{key}.json"
    if path.exists():
        log.info("%s: cached", key)
        return path
    t0 = time.time()
    sp = Species("FeH", [("Fe", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, r))], spin)
    mol = build_mol(sp, cfg["basis"], max_memory_mb=cfg.get("max_memory_mb", 8000))
    rec = dict(key=key, state=state, spin=spin, r=r, basis=cfg["basis"], nao=mol.nao)
    wf, _ = wavefunction_block(sp, mol, cfg, cas_path=out_dir(cfg) / "points" / f"{key}_cas.npz")
    rec.update(wf)
    rec.update(dft_block(mol, cfg))
    rec["seconds"] = time.time() - t0
    path.write_text(json.dumps(rec, indent=1, default=float))
    log.info("%s done in %.0fs", key, rec["seconds"])
    return path


def summarise(cfg) -> dict:
    recs = [json.loads(p.read_text()) for p in (out_dir(cfg) / "points").glob("*.json")]
    spins = cfg["states"]
    methods = sorted({k for x in recs for k in x if not k.startswith("_")
                      and isinstance(x[k], (float, int)) and k not in ("spin", "r", "nao", "seconds")})
    summary = {}
    for m in methods:
        best, vert = {}, {}
        for state, s in spins.items():
            vals = [(x["r"], x.get(m)) for x in recs if x["spin"] == s and x.get(m) is not None]
            if len(vals) != len(cfg["r_grid"]):
                break                                   # incomplete curve: no adiabatic gap
            best[state] = min(v for _, v in vals)
            vert[state] = next((v for r, v in vals if abs(r - cfg["vertical_r"]) < 1e-6), None)
        else:
            summary[m] = dict(adiabatic_sextet_minus_quartet_ev=(best["sextet"] - best["quartet"]) * HARTREE_TO_EV,
                              vertical_ev=(vert["sextet"] - vert["quartet"]) * HARTREE_TO_EV
                              if None not in vert.values() else None)
    (out_dir(cfg) / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{'method':24s} {'adiabatic E(6D)-E(4D) eV':>26s} {'vertical eV':>12s}  (positive = correct 4Delta ground state)")
    for m, v in summary.items():
        vt = f"{v['vertical_ev']:12.3f}" if v["vertical_ev"] is not None else f"{'-':>12s}"
        print(f"{m:24s} {v['adiabatic_sextet_minus_quartet_ev']:26.3f} {vt}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--list", action="store_true", help="print task keys")
    ap.add_argument("--summarise", action="store_true")
    args = ap.parse_args()
    cfg = tomllib.loads(Path(args.config).read_text())
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s %(message)s")
    if args.list:
        print("\n".join(t[0] for t in tasks(cfg)))
    elif args.summarise:
        summarise(cfg)
    else:
        for key, *_ in tasks(cfg):
            if not args.only or key in args.only:
                run_point(cfg, key)


if __name__ == "__main__":
    main()
