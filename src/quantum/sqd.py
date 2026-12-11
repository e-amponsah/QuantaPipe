"""Sample-based quantum diagonalization (SQD) for open-shell active spaces.

Workflow (Robledo-Moreno et al., Sci. Adv. 11, eadu9991 (2025); qiskit-addon-sqd):
  1. Prepare the ROHF determinant and apply a local unitary cluster Jastrow (LUCJ)
     ansatz whose parameters come from CCSD amplitudes of the *same* active-space
     Hamiltonian (no variational optimisation on the device).
  2. Sample bitstrings (quantum computer, or exact/noisy simulation).
  3. Self-consistent configuration recovery restores particle number / spin lost to
     noise; the sampled determinants define a subspace in which H is diagonalised
     classically. The energy is variational: it can never fall below the exact value.

Open-shell systems (N_alpha != N_beta) use the spin-unbalanced LUCJ operator, and spin
purity S(S+1) is imposed in the subspace diagonalisation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial

import ffsim
import numpy as np
from qiskit import QuantumCircuit, QuantumRegister
from qiskit_addon_sqd.fermion import diagonalize_fermionic_hamiltonian, solve_sci_batch

from .active_space import ActiveSpace
from .classical import CCResult


def lucj_interaction_pairs(norb: int, topology: str):
    """Interaction pairs. 'heavy-hex' restricts same-spin terms to nearest neighbours and
    opposite-spin terms to every 4th orbital (IBM heavy-hex connectivity)."""
    if topology == "all-to-all":
        return None
    if topology != "heavy-hex":
        raise ValueError(topology)
    same = [(p, p + 1) for p in range(norb - 1)]
    opposite = [(p, p) for p in range(0, norb, 4)]
    return (same, opposite, same)


def build_ucj(asp: ActiveSpace, ccr: CCResult, n_reps: int = 1, topology: str = "heavy-hex"):
    return ffsim.UCJOpSpinUnbalanced.from_t_amplitudes(
        ccr.t2, t1=ccr.t1, n_reps=n_reps, interaction_pairs=lucj_interaction_pairs(asp.norb, topology))


def build_circuit(asp: ActiveSpace, ucj) -> QuantumCircuit:
    q = QuantumRegister(2 * asp.norb, "q")
    circ = QuantumCircuit(q)
    circ.append(ffsim.qiskit.PrepareHartreeFockJW(asp.norb, asp.nelec), q)
    circ.append(ffsim.qiskit.UCJOpSpinUnbalancedJW(ucj), q)
    circ.measure_all()
    return circ


def sample_exact(asp: ActiveSpace, ucj, shots: int, seed: int) -> np.ndarray:
    """Noiseless sampling of the LUCJ state (statevector in the fixed-N, fixed-Sz space)."""
    vec = ffsim.hartree_fock_state(asp.norb, asp.nelec)
    vec = ffsim.apply_unitary(vec, ucj, asp.norb, asp.nelec)
    return ffsim.sample_state_vector(vec, norb=asp.norb, nelec=asp.nelec, shots=shots,
                                     bitstring_type=ffsim.BitstringType.BIT_ARRAY, seed=seed)


@dataclass
class SQDResult:
    energy: float
    subspace_dim: int
    iterations: list = field(default_factory=list)
    state: object = None    # qiskit_addon_sqd SCIState (amplitudes on ci_strs_a x ci_strs_b)


def sqd_from_bitstrings(asp: ActiveSpace, bitstrings, samples_per_batch: int, num_batches: int,
                        max_iterations: int, seed: int, spin_pure: bool = True) -> SQDResult:
    na, nb = asp.nelec
    s = (na - nb) / 2
    solver = partial(solve_sci_batch, spin_sq=s * (s + 1)) if spin_pure else None
    history = []

    def dim(r) -> int:  # determinants = (#alpha strings) x (#beta strings)
        return int(len(r.sci_state.ci_strs_a) * len(r.sci_state.ci_strs_b))

    def callback(results):
        best = min(results, key=lambda r: r.energy)
        history.append(dict(energy=float(best.energy + asp.ecore), dim=dim(best)))

    res = diagonalize_fermionic_hamiltonian(
        asp.h1, asp.h2, bitstrings, samples_per_batch=samples_per_batch, norb=asp.norb, nelec=asp.nelec,
        num_batches=num_batches, max_iterations=max_iterations, sci_solver=solver,
        symmetrize_spin=False, callback=callback, seed=seed)
    return SQDResult(float(res.energy + asp.ecore), dim(res), history, res.sci_state)


def circuit_cost(circ: QuantumCircuit, backend=None, optimization_level: int = 3, seed: int = 0) -> dict:
    """Two-qubit gate count and depth after transpilation (to a backend if given)."""
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    if backend is None:
        pm = generate_preset_pass_manager(optimization_level=optimization_level,
                                          basis_gates=["cz", "rz", "sx", "x"], seed_transpiler=seed)
    else:
        pm = generate_preset_pass_manager(optimization_level=optimization_level, backend=backend,
                                          seed_transpiler=seed)
    pm.pre_init = ffsim.qiskit.PRE_INIT
    isa = pm.run(circ)
    ops = isa.count_ops()
    twoq = sum(v for k, v in ops.items() if k in ("cz", "ecr", "cx"))
    return dict(qubits=isa.num_qubits, two_qubit_gates=int(twoq), depth=int(isa.depth()),
                two_qubit_depth=int(isa.depth(lambda i: i.operation.num_qubits == 2)), isa=isa)
