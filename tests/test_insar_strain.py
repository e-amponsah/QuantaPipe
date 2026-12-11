"""Riesz-transform horizontal motion and strain against the analytic Mogi (centre of dilatation) solution."""
import numpy as np

from src.insar.strain import invert_vertical, riesz_horizontal, riesz_strain

N, DX, D = 512, 90.0, 3000.0                 # grid, pixel (m), source depth (m)


def mogi():
    c = (np.arange(N) - N / 2) * DX
    X, Yn = np.meshgrid(c, -c)                # rows run south, like the DISP-S1 grid (dy < 0)
    R3 = (X ** 2 + Yn ** 2 + D ** 2) ** 1.5
    A = -1e9                                  # compaction: subsidence and inward motion
    uz, ue, un = A * D / R3, A * X / R3, A * Yn / R3
    R5 = (X ** 2 + Yn ** 2 + D ** 2) ** 2.5
    e_ee = A * (1 / R3 - 3 * X ** 2 / R5)     # d u_e / d x
    e_nn = A * (1 / R3 - 3 * Yn ** 2 / R5)
    e_en = A * (-3 * X * Yn / R5)
    return uz, ue, un, e_ee, e_nn, e_en


def _core(a):
    q = N // 4
    return a[q:-q, q:-q]


def test_riesz_horizontal_matches_mogi():
    uz, ue, un, *_ = mogi()
    ce, cn = riesz_horizontal(uz, DX, -DX)
    scale = np.abs(ue).max()
    assert np.abs(_core(ce - ue)).max() < 0.03 * scale
    assert np.abs(_core(cn - un)).max() < 0.03 * scale
    assert np.sign(ce[N // 2, N // 2 + 20]) == np.sign(ue[N // 2, N // 2 + 20]) == -1   # moves inward (west) east of centre


def test_riesz_strain_matches_mogi():
    uz, _, _, e_ee, e_nn, e_en = mogi()
    s_ee, s_nn, s_en = riesz_strain(uz, DX, -DX)
    scale = np.abs(e_ee).max()
    for got, ref in ((s_ee, e_ee), (s_nn, e_nn), (s_en, e_en)):
        assert np.abs(_core(got - ref)).max() < 0.03 * scale
    assert s_ee[N // 2, N // 2] < 0           # compression above the compacting source


def test_invert_vertical_recovers_uz_with_varying_look():
    uz, *_ = mogi()
    c = np.linspace(-1, 1, N)
    a_e = 0.86 + 0.15 * c[None, :] * np.ones((N, 1))      # tan(incidence) varies across the swath
    a_n = -0.15 + 0.0 * a_e
    ue, un = riesz_horizontal(uz, DX, -DX)
    rec, rel = invert_vertical(uz + a_e * ue + a_n * un, a_e, a_n, DX, -DX)
    assert rel < 1e-4
    assert np.abs(rec - uz).max() < 1e-3 * np.abs(uz).max()
