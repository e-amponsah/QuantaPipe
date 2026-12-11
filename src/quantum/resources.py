"""Fault-tolerant resource estimates and classical-cost scaling.

Quantum phase estimation (QPE) on a double-factorised Hamiltonian with qubitization
(von Burg et al., PRR 3, 033055 (2021)), as implemented in pennylane.estimator.
Target accuracy defaults to 1.6 mHa (chemical accuracy).
"""
from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

from .active_space import ActiveSpace, load_active_space


def ftqc_estimate(asp: ActiveSpace, error_ha: float = 0.0016) -> dict:
    from pennylane.estimator import DoubleFactorization  # not installed on cluster batch nodes

    df = DoubleFactorization(asp.h1, asp.h2, error=error_ha, chemist_notation=True)
    return dict(norb=asp.norb, logical_qubits=int(df.qubits), toffoli_gates=float(df.gates),
                lambda_norm=float(df.lamb), target_error_ha=error_ha)


def fci_dimension(norb: int, nelec: tuple[int, int]) -> int:
    return comb(norb, nelec[0]) * comb(norb, nelec[1])


def fill_run(run: Path) -> int:
    """Add FTQC estimates to every point of a run that lacks them (cluster jobs skip them),
    from the saved active-space Hamiltonians <key>_cas.npz."""
    n = 0
    for js in sorted((run / "points").glob("*.json")):
        rec = json.loads(js.read_text())
        npz = js.with_name(js.stem + "_cas.npz")
        if rec.get("_ftqc") or not npz.exists():
            continue
        rec["_ftqc"] = ftqc_estimate(load_active_space(npz))
        js.write_text(json.dumps(rec, indent=2, default=float))
        n += 1
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="fill FTQC resource estimates into a finished run")
    ap.add_argument("--run", required=True, type=Path)
    print(fill_run(ap.parse_args().run), "points updated")
