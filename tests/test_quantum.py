"""Correctness checks for the quantum layer. Run: pytest -q tests"""
import numpy as np
import pytest
from pyscf import cc

from src.quantum.active_space import select_active_space
from src.quantum.analysis import sinc_dvr_levels
from src.quantum.classical import _model_rohf, ccsd_t_cas, dmrg_cas, exact_cas
from src.quantum.meanfield import Species, build_mol, orbital_populations, run_mean_field, semicanonical_uhf
from src.quantum.sqd import build_ucj, sample_exact, sqd_from_bitstrings

BASIS = "x2c-svpall"


@pytest.fixture(scope="module")
def feh():
    mol = build_mol(Species("FeH", [("Fe", (0, 0, 0)), ("H", (0, 0, 1.6))], 3), BASIS)
    mf = run_mean_field(mol, "rohf", guesses=("minao",)).mf
    asp = select_active_space(mf, ("Fe 3d", "Fe 4s", "H 1s"))  # CAS(9e,7o)
    return mf, asp


def test_fe_atom_reaches_5D_ground_term():
    """Unconstrained ROHF lands ~2 eV too high in 3d7 4s1; the SO3 targeting must find 3d6 4s2."""
    mol = build_mol(Species("Fe", [("Fe", (0, 0, 0))], 4), BASIS)
    r = run_mean_field(mol, "rohf", guesses=("minao",))
    assert r.stable
    assert orbital_populations(r.mf)["4s"]["total"] > 1.9
    assert r.tried["Fe_5D_3d6_4s2"]["energy"] < r.tried["minao"]["energy"] - 0.05


def test_feh_is_4Delta(feh):
    mf, _ = feh
    p = orbital_populations(mf)
    assert abs(p["3d_delta"]["total"] - 3.0) < 0.05   # delta^3 -> Lambda = 2
    assert abs(p["3d_pi"]["spin"] - 2.0) < 0.05       # pi^2 high-spin


def test_active_space_reproduces_rohf(feh):
    mf, asp = feh
    assert abs(asp.reference_energy() - mf.e_tot) < 1e-8
    assert asp.nelec == (6, 3)


def test_exact_is_spin_pure_quartet(feh):
    _, asp = feh
    assert abs(exact_cas(asp).s2 - 3.75) < 1e-6


def test_amplitudes_mapped_to_rohf_basis(feh):
    """Semicanonical CC amplitudes rotated back must equal CC run directly in the ROHF basis."""
    _, asp = feh
    ccr = ccsd_t_cas(asp)
    mfu, _ = semicanonical_uhf(_model_rohf(asp))
    mfu.mo_coeff = (np.eye(asp.norb), np.eye(asp.norb))
    ref = cc.UCCSD(mfu)
    ref.conv_tol = 1e-10
    ref.kernel()
    assert abs(ref.e_tot - ccr.e_ccsd) < 1e-7
    for a, b in zip(ccr.t2, ref.t2):
        assert np.abs(a - b).max() < 1e-5


def test_sqd_full_ucj_reaches_exact(feh):
    _, asp = feh
    ex = exact_cas(asp).energy
    ucj = build_ucj(asp, ccsd_t_cas(asp), n_reps=None, topology="all-to-all")
    bits = sample_exact(asp, ucj, shots=200_000, seed=1)
    res = sqd_from_bitstrings(asp, bits, 2000, 3, 8, seed=1)
    assert res.energy >= ex - 1e-8          # variational
    assert res.energy - ex < 1.6e-3         # chemical accuracy in a 245-determinant space


def test_dmrg_matches_exact(feh):
    _, asp = feh
    assert abs(dmrg_cas(asp, bond_dims=(100, 200)).energy - exact_cas(asp).energy) < 1e-6


def test_dvr_harmonic_oscillator():
    mu, k = 1000.0, 0.5
    x = np.linspace(-1.5, 1.5, 600)
    lv = sinc_dvr_levels(x, 0.5 * k * x**2, mu, n_levels=2)
    w = np.sqrt(k / mu)
    assert abs(lv[0] - 0.5 * w) < 1e-8 and abs(lv[1] - 1.5 * w) < 1e-8


def test_nevpt2_is_spin_free_and_accepts_solver_states():
    """SC-NEVPT2 must not depend on which Ms component of a spin multiplet is used, and a
    solver wavefunction embedded in the CAS space must reproduce the solver energy."""
    from pyscf import fci, mcscf, mrpt

    from src.quantum.multireference import casci_nevpt2, sci_to_fci

    mol = build_mol(Species("O2", [("O", (0, 0, 0)), ("O", (0, 0, 1.21))], 2), "cc-pvdz")
    mf = run_mean_field(mol, "rohf", relativistic="none").mf
    asp = select_active_space(mf, ["O 2p"], minao="minao")
    ref = casci_nevpt2(mf, asp)
    assert abs(ref.s2 - 2.0) < 1e-8
    mc = mcscf.CASCI(mf, asp.norb, (4, 4))
    mc.fcisolver = fci.addons.fix_spin_(fci.direct_spin1.FCI(mol), ss=2.0, shift=0.5)
    mc.verbose = 0
    mc.kernel(asp.mo_coeff)
    nev = mrpt.NEVPT(mc)
    nev.verbose = 0
    assert abs(mc.e_tot - ref.e_cas) < 1e-8
    assert abs(nev.kernel() - ref.e_pt2) < 1e-6
    ucj = build_ucj(asp, ccsd_t_cas(asp), n_reps=None, topology="all-to-all")
    sq = sqd_from_bitstrings(asp, sample_exact(asp, ucj, 2000, 1), 50, 2, 5, seed=1)
    vec = sci_to_fci(sq.state, asp.norb, asp.nelec)
    e_vec = fci.direct_spin1.energy(asp.h1, asp.h2, vec, asp.norb, asp.nelec) + asp.ecore
    assert abs(e_vec - sq.energy) < 1e-9
    assert casci_nevpt2(mf, asp, ci=vec).e_cas == pytest.approx(sq.energy, abs=1e-9)


def test_campaign_registry_is_consistent():
    """Every campaign task has a unique id and output, and the queue line format parses."""
    from src.jobs.campaigns import campaigns

    cs = campaigns()
    assert {"feh_svp", "feh_production", "feh_spin_gap", "emu24_fez"} <= set(cs)
    for c in cs.values():
        ids = [t.id for t in c.tasks]
        outs = [p for t in c.tasks for p in t.outputs]
        assert ids and len(set(ids)) == len(ids) and len(set(outs)) == len(outs)
        assert all("," not in t.id and "," not in " ".join(t.args) for t in c.tasks)
    feh = cs["feh_svp"]
    assert {"H", "Fe", "FeH_r1.600"} <= {t.id for t in feh.tasks}
