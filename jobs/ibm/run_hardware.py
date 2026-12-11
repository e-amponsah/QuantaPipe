"""Run SKQD (or CCSD-seeded SQD) for a saved active space on IBM Quantum hardware.

Prerequisites (done once, never commit the token):
    from qiskit_ibm_runtime import QiskitRuntimeService
    QiskitRuntimeService.save_account(channel="ibm_quantum_platform", token="...", instance="...")

Two stages, so expensive hardware time is never wasted on a post-processing bug:
    # 1) submit circuits and store raw bitstrings
    python jobs/ibm/run_hardware.py submit  --cas results/feh/<run>/points/FeH_r1.600_cas.npz \
        --method skqd --backend ibm_fez --shots 100000 --dry-run
    # 2) configuration recovery + subspace diagonalisation (CPU, can run on the cluster)
    python jobs/ibm/run_hardware.py analyse --bits <file written by stage 1>

--dry-run transpiles and prints qubit / two-qubit-gate / depth counts without submitting.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.quantum.active_space import load_active_space  # noqa: E402
from src.quantum.classical import CCResult  # noqa: E402
from src.quantum.skqd import KrylovSpec, krylov_circuits  # noqa: E402
from src.quantum.sqd import build_circuit, build_ucj, circuit_cost, sqd_from_bitstrings  # noqa: E402


def load_cc(cas_path: Path) -> tuple[CCResult, float]:
    d = np.load(cas_path.with_name(cas_path.stem + "_cc.npz"))
    ccr = CCResult(float("nan"), float(d["e_ccsd_t_cas"]), (d["t1a"], d["t1b"]), (d["t2aa"], d["t2ab"], d["t2bb"]), True)
    return ccr, float(d["e_exact_cas"])


def submit(args) -> None:
    cas = Path(args.cas)
    asp = load_active_space(cas)
    ccr, e_exact = load_cc(cas)
    if args.method == "skqd":
        circuits = krylov_circuits(asp, KrylovSpec(dt=args.dt, n_states=args.krylov, trotter_steps=args.trotter_steps))
    else:
        circuits = [build_circuit(asp, build_ucj(asp, ccr, n_reps=args.n_reps, topology="heavy-hex"))]

    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    service = QiskitRuntimeService()
    backend = service.backend(args.backend)
    isa, costs = [], []
    for c in circuits:
        info = circuit_cost(c, backend=backend, optimization_level=3, seed=args.seed)
        isa.append(info.pop("isa"))
        costs.append(info)
    print(json.dumps(costs, indent=1))
    if args.dry_run:
        return
    sampler = SamplerV2(mode=backend)
    sampler.options.dynamical_decoupling.enable = True
    sampler.options.twirling.enable_gates = True
    job = sampler.run(isa, shots=args.shots)
    print("job id:", job.job_id())
    result = job.result()
    bits = np.concatenate([r.data.meas.to_bool_array() for r in result])
    out = cas.with_name(f"{cas.stem}_{args.method}_{args.backend}_{int(time.time())}_bits.npz")
    np.savez_compressed(out, bits=bits, cas=str(cas), job_id=job.job_id(), costs=json.dumps(costs),
                        e_exact=e_exact)
    print("saved", out)


def analyse(args) -> None:
    d = np.load(args.bits, allow_pickle=False)
    asp = load_active_space(Path(str(d["cas"])))
    res = sqd_from_bitstrings(asp, d["bits"], samples_per_batch=args.samples_per_batch,
                              num_batches=args.num_batches, max_iterations=args.max_iterations, seed=args.seed)
    e_exact = float(d["e_exact"])
    print(json.dumps(dict(energy=res.energy, exact=e_exact, err_mEh=1e3 * (res.energy - e_exact),
                          subspace_dim=res.subspace_dim, history=res.iterations), indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit")
    s.add_argument("--cas", required=True)
    s.add_argument("--method", choices=["skqd", "sqd"], default="skqd")
    s.add_argument("--backend", required=True)
    s.add_argument("--shots", type=int, default=100_000)
    s.add_argument("--krylov", type=int, default=8)
    s.add_argument("--dt", type=float, default=1.0)
    s.add_argument("--trotter-steps", type=int, default=1)
    s.add_argument("--n-reps", type=int, default=2)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--dry-run", action="store_true")
    a = sub.add_parser("analyse")
    a.add_argument("--bits", required=True)
    a.add_argument("--samples-per-batch", type=int, default=20_000)
    a.add_argument("--num-batches", type=int, default=5)
    a.add_argument("--max-iterations", type=int, default=10)
    a.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    submit(args) if args.cmd == "submit" else analyse(args)


if __name__ == "__main__":
    main()
