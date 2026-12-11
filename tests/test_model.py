"""M4: ab initio Sieverts chain, trap coverage, cohesion law, risk multipliers."""
import numpy as np
import pytest

from src.model import hydrogen as h
from src.model import risk


def test_h2_rotational_partition_limits():
    # high temperature: q_rot -> T / (2 theta_rot), theta_rot(H2) ~ 87.6 K at r_e = 0.7414 A
    assert h.h2_rot_partition(3000.0) == pytest.approx(3000.0 / (2 * 87.6), rel=0.02)
    # low temperature: para ground state only, weight 1/4
    assert h.h2_rot_partition(5.0) == pytest.approx(0.25, rel=1e-6)


def test_sieverts_square_root_law_and_exponential_energy_dependence():
    T, E = 288.15, 0.296
    a, b = h.lattice_occupancy(1.0, T, E), h.lattice_occupancy(100.0, T, E)
    assert b / a == pytest.approx(10.0, rel=1e-3)                   # C ~ sqrt(p) (dilute)
    c = h.lattice_occupancy(1.0, T, E + 0.1)
    assert a / c == pytest.approx(np.exp(0.1 / (h.KB_EV * T)), rel=1e-3)
    assert h.lattice_occupancy(0.0, T, E) == 0.0


def test_coverage_and_toughness_monotonic():
    T = 288.15
    r = [h.chain(10, 400, 0.296, eb, T)["toughness_ratio"] for eb in (0.2, 0.3, 0.4, 0.5)]
    assert all(x >= y for x, y in zip(r, r[1:])) and r[0] == pytest.approx(1.0, abs=1e-3)
    assert h.toughness_ratio(0.0) == 1.0 and 0.0 <= h.toughness_ratio(1.0) < 0.2


def test_risk_multipliers():
    assert risk.M_H(1.0) == 1.0 and risk.M_H(0.5) == pytest.approx(4.0)          # q = 2: r^-2
    assert risk.M_G(100e6, 0.0) == pytest.approx(1.0)
    assert risk.M_G(100e6, 100e6) > 1.5
