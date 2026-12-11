"""Sample-based Krylov quantum diagonalization (SKQD).

Yu et al., "Quantum-centric algorithm for sample-based Krylov diagonalization" (2025).
Krylov basis states |psi_k> = exp(-i k dt H)|ROHF> are prepared on the quantum
computer and sampled; the union of sampled determinants spans a subspace in which H is
diagonalised classically (same post-processing as SQD). Unlike CCSD-seeded SQD it needs
no classical amplitudes, so it stays well-defined exactly where CCSD fails (stretched
bonds, multi-centre d-d correlation). It converges to the ground state given non-zero
overlap of the reference with the ground state and a concentrated ground-state support.

Two state-preparation back-ends share one interface:
  * 'exact'   - exact time evolution (validation on CPUs, up to ~30 qubits locally,
                ~40 on large-memory cluster nodes)
  * 'trotter' - double-factorised Trotter circuits (what runs on IBM hardware); the
                same circuits can be statevector-simulated to quantify Trotter error.
"""
from __future__ import annotations

from dataclasses import dataclass

import ffsim
import numpy as np
from qiskit import QuantumCircuit, QuantumRegister
from scipy.sparse.linalg import expm_multiply

from .active_space import ActiveSpace
from .sqd import SQDResult, sqd_from_bitstrings


@dataclass
class KrylovSpec:
    dt: float = 1.0          # time step (a.u. of the active-space Hamiltonian)
    n_states: int = 12       # Krylov dimension (including k = 0, the reference)
    shots: int = 100_000     # shots per Krylov state
    trotter_steps: int = 1   # Trotter steps per unit dt (trotter back-end only)
    trotter_order: int = 1


def _molecular_hamiltonian(asp: ActiveSpace, with_core: bool = False):
    return ffsim.MolecularHamiltonian(asp.h1, asp.h2, asp.ecore if with_core else 0.0)


def krylov_states_exact(asp: ActiveSpace, spec: KrylovSpec):
    hop = ffsim.linear_operator(_molecular_hamiltonian(asp), asp.norb, asp.nelec)
    vec = ffsim.hartree_fock_state(asp.norb, asp.nelec).astype(complex)
    for _ in range(spec.n_states):
        yield vec
        vec = expm_multiply(-1j * spec.dt * hop, vec)


def krylov_states_trotter(asp: ActiveSpace, spec: KrylovSpec):
    df = ffsim.DoubleFactorizedHamiltonian.from_molecular_hamiltonian(_molecular_hamiltonian(asp))
    vec = ffsim.hartree_fock_state(asp.norb, asp.nelec).astype(complex)
    for _ in range(spec.n_states):
        yield vec
        vec = ffsim.simulate_trotter_double_factorized(
            vec, df, time=spec.dt, norb=asp.norb, nelec=asp.nelec,
            n_steps=spec.trotter_steps, order=spec.trotter_order)


def sample_krylov(asp: ActiveSpace, spec: KrylovSpec, backend: str = "exact", seed: int = 0) -> np.ndarray:
    gen = krylov_states_exact if backend == "exact" else krylov_states_trotter
    out = []
    for k, vec in enumerate(gen(asp, spec)):
        out.append(ffsim.sample_state_vector(vec, norb=asp.norb, nelec=asp.nelec, shots=spec.shots,
                                             bitstring_type=ffsim.BitstringType.BIT_ARRAY, seed=seed + k))
    return np.concatenate(out)


def krylov_circuits(asp: ActiveSpace, spec: KrylovSpec) -> list[QuantumCircuit]:
    """Hardware circuits: |ROHF> then k*dt of double-factorised Trotter evolution."""
    df = ffsim.DoubleFactorizedHamiltonian.from_molecular_hamiltonian(_molecular_hamiltonian(asp))
    circs = []
    for k in range(spec.n_states):
        q = QuantumRegister(2 * asp.norb, "q")
        c = QuantumCircuit(q)
        c.append(ffsim.qiskit.PrepareHartreeFockJW(asp.norb, asp.nelec), q)
        if k > 0:
            c.append(ffsim.qiskit.SimulateTrotterDoubleFactorizedJW(
                df, time=k * spec.dt, n_steps=k * spec.trotter_steps, order=spec.trotter_order), q)
        c.measure_all()
        circs.append(c)
    return circs


def skqd(asp: ActiveSpace, spec: KrylovSpec, backend: str = "exact", samples_per_batch: int = 20_000,
         num_batches: int = 3, max_iterations: int = 8, seed: int = 0) -> SQDResult:
    bits = sample_krylov(asp, spec, backend=backend, seed=seed)
    return sqd_from_bitstrings(asp, bits, samples_per_batch=samples_per_batch, num_batches=num_batches,
                               max_iterations=max_iterations, seed=seed)
