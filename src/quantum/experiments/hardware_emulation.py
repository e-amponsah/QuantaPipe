"""Predict what an IBM Heron run of SQD will give, before spending hardware credits.

The CCSD-seeded UCJ circuit for an FeH active space is transpiled to a calibrated device
model (FakeFez, 156-qubit Heron r2) and sampled with that device's noise model (gate,
readout and thermal-relaxation errors). SQD configuration recovery then has to repair the
particle-number and spin violations the noise introduces. We compare against noiseless
sampling of the same circuit and against CCSD(T) and exact diagonalisation.

The 14-qubit space (CAS(9e,7o), 245 determinants) is small enough that noise covers the
whole space, so it only validates the pipeline. The decisive test is the 24-qubit space
(CAS(9e,12o), 203,280 determinants). Noisy trajectory simulation of a ~2,500-CZ circuit on
24 qubits costs seconds per shot, so shots are split into independent chunks (one
HTCondor job each, campaign `emu24_fez`) and merged by `analyse`.

`prepare` builds the problem once and freezes it to disk (active-space Hamiltonian, CCSD
amplitudes, transpiled ISA circuit as QPY, with its SHA-256). Chunks only load the frozen
circuit, so every chunk samples exactly the same circuit regardless of the node it runs on.

Usage:
  # whole thing in one process (small spaces)
  python -m src.quantum.experiments.hardware_emulation run --name cas7 --space 7o --shots 20000
  # chunked (cluster): prepare once, then one job per chunk, then merge
  python -m src.quantum.experiments.hardware_emulation prepare --name cas12 --space 12o --r 2.4
  python -m src.quantum.experiments.hardware_emulation sample  --name cas12 --space 12o --r 2.4 --chunk 3 --shots 500
  python -m src.quantum.experiments.hardware_emulation analyse --name cas12 --space 12o --r 2.4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from ..active_space import select_active_space
from ..classical import ccsd_t_cas, exact_cas
from ..meanfield import Species, build_mol, run_mean_field
from ..resources import fci_dimension
from ..sqd import build_circuit, build_ucj, circuit_cost, sample_exact, sqd_from_bitstrings

ROOT = Path(__file__).resolve().parents[3]
SPACES = {  # AVAS labels and the minimal-basis projection used for each active space
    "7o": (("Fe 3d", "Fe 4s", "H 1s"), "minao"),
    "12o": (("Fe 3d", "Fe 4d", "Fe 4s", "H 1s"), "cc-pvtz-dk"),
}
R_EQ = 1.6
SQD_SETTINGS = {"7o": (300, 4, 10), "12o": (5000, 4, 10)}   # samples_per_batch, batches, iterations


def counts_to_bits(counts: dict) -> np.ndarray:
    return np.array([[c == "1" for c in k] for k, v in counts.items() for _ in range(v)], dtype=bool)


def point_dir(name: str, r: float) -> Path:
    return ROOT / "results" / "hardware_emulation" / name / f"r{r:.3f}"


def build_problem(r: float, space: str, basis: str, n_reps: int, seed: int):
    labels, minao = SPACES[space]
    feh = lambda x: build_mol(Species("FeH", [("Fe", (0, 0, 0)), ("H", (0, 0, x))], 3), basis)
    # Same SCF protocol as the FeH curve: lowest stable ROHF over several guesses, plus the
    # density continued from equilibrium (stretched bonds otherwise land on excited solutions).
    dm0 = run_mean_field(feh(R_EQ), "rohf").mf.make_rdm1() if r > R_EQ else None
    mfr = run_mean_field(feh(r), "rohf", dm0=dm0)
    asp = select_active_space(mfr.mf, labels, minao=minao)
    ccc = ccsd_t_cas(asp)
    ucj = build_ucj(asp, ccc, n_reps=n_reps, topology="all-to-all")
    return asp, ccc, ucj


def transpile(asp, ucj, seed: int):
    from qiskit_ibm_runtime.fake_provider import FakeFez

    cost = circuit_cost(build_circuit(asp, ucj), backend=FakeFez(), seed=seed)
    return cost.pop("isa"), cost


def sample_noisy(isa, shots: int, seed: int) -> np.ndarray:
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime.fake_provider import FakeFez

    sim = AerSimulator.from_backend(FakeFez(), method="statevector")  # never density matrix
    return counts_to_bits(sim.run(isa, shots=shots, seed_simulator=seed).result().get_counts())


def cmd_prepare(a) -> None:
    from qiskit import qpy

    d = point_dir(a.name, a.r)
    if (d / "circuit.qpy").exists():
        print("already prepared", d)
        return
    d.mkdir(parents=True, exist_ok=True)
    asp, ccc, ucj = build_problem(a.r, a.space, a.basis, a.n_reps, a.seed)
    isa, cost = transpile(asp, ucj, a.seed)
    asp.save(d / "cas.npz")
    np.savez_compressed(d / "cc.npz", t1a=ccc.t1[0], t1b=ccc.t1[1], t2aa=ccc.t2[0], t2ab=ccc.t2[1],
                        t2bb=ccc.t2[2], e_ccsd=ccc.e_ccsd, e_ccsd_t=ccc.e_ccsd_t)
    with open(d / "circuit.qpy", "wb") as f:
        qpy.dump(isa, f)
    cost["circuit_sha256"] = hashlib.sha256((d / "circuit.qpy").read_bytes()).hexdigest()
    (d / "prepared.json").write_text(json.dumps(dict(r=a.r, space=a.space, basis=a.basis, n_reps=a.n_reps,
                                                     seed=a.seed, circuit=cost), indent=2))
    print(json.dumps(cost))


def _load_prepared(d: Path):
    from qiskit import qpy

    from ..active_space import load_active_space
    from ..classical import CCResult

    meta = json.loads((d / "prepared.json").read_text())
    if hashlib.sha256((d / "circuit.qpy").read_bytes()).hexdigest() != meta["circuit"]["circuit_sha256"]:
        raise RuntimeError(f"{d / 'circuit.qpy'} does not match prepared.json")
    with open(d / "circuit.qpy", "rb") as f:
        isa = qpy.load(f)[0]
    asp = load_active_space(d / "cas.npz")
    z = np.load(d / "cc.npz")
    ccc = CCResult(float(z["e_ccsd"]), float(z["e_ccsd_t"]), (z["t1a"], z["t1b"]), (z["t2aa"], z["t2ab"], z["t2bb"]), True)
    return meta, isa, asp, ccc


def cmd_sample(a) -> None:
    d = point_dir(a.name, a.r)
    out = d / f"chunk_{a.chunk:04d}.npz"
    if out.exists():
        print("cached", out)
        return
    t0 = time.time()
    meta, isa, _, _ = _load_prepared(d)
    bits = sample_noisy(isa, a.shots, seed=meta["seed"] * 100_003 + a.chunk)
    np.savez_compressed(out, bits=np.packbits(bits, axis=1), n_bits=bits.shape[1],
                        meta=json.dumps(dict(chunk=a.chunk, shots=a.shots, seconds=time.time() - t0,
                                             circuit_sha256=meta["circuit"]["circuit_sha256"])))
    print(f"chunk {a.chunk}: {a.shots} shots in {time.time() - t0:.0f}s -> {out}")


def _load_chunks(d: Path, sha: str):
    bits, metas = [], []
    for f in sorted(d.glob("chunk_*.npz")):
        z = np.load(f)
        m = json.loads(str(z["meta"]))
        if m["circuit_sha256"] != sha:
            raise RuntimeError(f"{f.name} was sampled from a different circuit")
        bits.append(np.unpackbits(z["bits"], axis=1)[:, : int(z["n_bits"])].astype(bool))
        metas.append(m)
    if not bits:
        raise FileNotFoundError(f"no chunks in {d}")
    return np.concatenate(bits), metas


def analyse(asp, ccc, ucj, bits_noisy: np.ndarray, cost: dict, space: str, seed: int) -> dict:
    ex = exact_cas(asp).energy
    spb, nbat, nit = SQD_SETTINGS[space]
    bits_clean = sample_exact(asp, ucj, len(bits_noisy), seed)
    na, nb = asp.nelec
    # qiskit order: alpha orbitals on the right half, beta on the left half
    valid = np.mean((bits_noisy[:, asp.norb:].sum(1) == na) & (bits_noisy[:, :asp.norb].sum(1) == nb))
    noisy = sqd_from_bitstrings(asp, bits_noisy, spb, nbat, nit, seed=seed)
    clean = sqd_from_bitstrings(asp, bits_clean, spb, nbat, nit, seed=seed)
    fci_dim = fci_dimension(asp.norb, asp.nelec)
    return dict(qubits=asp.n_qubits, fci_dim=fci_dim, shots=int(len(bits_noisy)), circuit=cost,
                valid_shot_fraction=float(valid),
                err_mEh=dict(ccsd_t=1e3 * (ccc.e_ccsd_t - ex), sqd_noiseless=1e3 * (clean.energy - ex),
                             sqd_fez_noise=1e3 * (noisy.energy - ex)),
                subspace=dict(noiseless=clean.subspace_dim, fez_noise=noisy.subspace_dim,
                              noiseless_fraction=clean.subspace_dim / fci_dim,
                              fez_noise_fraction=noisy.subspace_dim / fci_dim))


def cmd_analyse(a) -> None:
    import ffsim

    d = point_dir(a.name, a.r)
    meta, _, asp, ccc = _load_prepared(d)
    bits, metas = _load_chunks(d, meta["circuit"]["circuit_sha256"])
    ucj = ffsim.UCJOpSpinUnbalanced.from_t_amplitudes(ccc.t2, t1=ccc.t1, n_reps=meta["n_reps"])
    res = dict(r=a.r, backend="fake_fez", n_reps=meta["n_reps"], basis=meta["basis"], chunks=len(metas),
               sampling_cpu_seconds=sum(m["seconds"] for m in metas),
               **analyse(asp, ccc, ucj, bits, meta["circuit"], meta["space"], meta["seed"]))
    (d / "summary.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def cmd_run(a) -> None:
    out = dict(backend="fake_fez", shots=a.shots, n_reps=a.n_reps, basis=a.basis, points=[])
    for r in a.r_list:
        t0 = time.time()
        asp, ccc, ucj = build_problem(r, a.space, a.basis, a.n_reps, a.seed)
        isa, cost = transpile(asp, ucj, a.seed)
        bits = sample_noisy(isa, a.shots, a.seed)
        pt = dict(r=r, **analyse(asp, ccc, ucj, bits, cost, a.space, a.seed), seconds=time.time() - t0)
        out["points"].append(pt)
        print(json.dumps(pt))
    dest = ROOT / "results" / "hardware_emulation"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"feh_{a.name}_fez.json").write_text(json.dumps(out, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "prepare", "sample", "analyse"):
        p = sub.add_parser(name)
        p.add_argument("--name", required=True)
        if name in ("run", "prepare"):
            p.add_argument("--space", choices=sorted(SPACES), default="7o")
            p.add_argument("--basis", default="x2c-svpall")
            p.add_argument("--n-reps", type=int, default=2)
            p.add_argument("--seed", type=int, default=5)
        if name == "run":
            p.add_argument("--r-list", type=float, nargs="+", default=[1.6, 2.4])
            p.add_argument("--shots", type=int, default=20_000)
        else:
            p.add_argument("--r", type=float, required=True)
        if name == "sample":
            p.add_argument("--chunk", type=int, required=True)
            p.add_argument("--shots", type=int, required=True)
    a = ap.parse_args()
    {"run": cmd_run, "prepare": cmd_prepare, "sample": cmd_sample, "analyse": cmd_analyse}[a.cmd](a)


if __name__ == "__main__":
    main()
