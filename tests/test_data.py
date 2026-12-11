"""M3 data layer: PHMSA parsing, corridor segmentation, InSAR time-series chaining and strain features."""
from datetime import datetime, timedelta

import numpy as np
import pytest

from src.data import phmsa
from src.insar import disp


def test_grade_parsing():
    assert phmsa.grade_from_spec("API 5L X-52", None) == "X52"
    assert phmsa.grade_from_spec("API 5LX 60", None) is None or phmsa.grade_from_spec("API 5LX 60", 60000) == "X60"
    assert phmsa.grade_from_spec("API 5L GR. B", None) == "B"
    assert phmsa.grade_from_spec("UNKNOWN", 42000.0) == "X42"
    assert phmsa.grade_from_spec(float("nan"), float("nan")) is None


def test_chain_and_rate():
    """Three ministacks of a pixel subsiding at exactly -30 mm/yr: the chained series must be linear
    and the fitted rate exact, with the reference changing twice."""
    t0 = datetime(2017, 1, 1)
    dates = [t0 + timedelta(days=12 * k) for k in range(0, 91)]
    rate = -0.030  # m/yr
    disp_at = lambda d: rate * (d - t0).days / 365.25 * np.ones((2, 2))
    refs = [dates[0], dates[30], dates[60]]
    series = []
    for i, r in enumerate(refs):
        nxt = refs[i + 1] if i + 1 < len(refs) else dates[-1]
        for d in dates:
            if r < d <= nxt:
                series.append((r, d, disp_at(d) - disp_at(r)))
    got_dates, stack = disp.chain(series)
    assert got_dates[0] == t0 and got_dates[-1] == dates[-1]
    v, se = disp.linear_rate(got_dates, stack * 1000)
    assert np.allclose(v, -30.0) and np.all(se < 1e-6)
    with pytest.raises(RuntimeError):
        disp.chain([(dates[5], dates[9], np.zeros((2, 2))), (dates[20], dates[25], np.zeros((2, 2)))])


def test_chain_plan_requires_links():
    G = lambda a, b: disp.Granule(f"g{a}{b}", "u", datetime(2020, 1, a), datetime(2020, 1, b))
    plan = disp.chain_plan([G(1, 5), G(1, 9), G(9, 12), G(9, 20), G(20, 25), G(20, 28)])
    assert [(g.ref.day, g.sec.day) for g in plan] == [(1, 9), (9, 20), (20, 25), (20, 28)]
    with pytest.raises(RuntimeError):
        disp.chain_plan([G(1, 5), G(9, 12)])


def test_profile_features_bending():
    """v(s) = -a s^2 (mm/yr, s in km): dv/ds max = 2 a L, curvature = 2 a."""
    s = np.arange(0, 1001, 90.0)
    a = 5.0
    f = disp.profile_features(s, -a * (s / 1000) ** 2, diameter_m=0.762)
    assert f["curv_max"] == pytest.approx(2 * a, rel=0.05)
    assert f["grad_max"] == pytest.approx(2 * a * s[-1] / 1000, rel=0.1)
    assert f["bend_strain_rate_per_yr"] == pytest.approx(0.381 * f["curv_max"] * 1e-9)
    assert np.isnan(disp.profile_features(s[:2], np.array([1.0, 2.0]))["v_mean"])


def test_coarsen_ignores_nan():
    a = np.arange(36, dtype=float).reshape(6, 6)
    a[0, 0] = np.nan
    c = disp.coarsen(a, 3)
    assert c.shape == (2, 2) and np.isfinite(c).all()
    assert np.allclose(disp._block_mean(np.arange(7.0), 3), [1.0, 4.0])


def test_steel_classes():
    from src.data import steel
    assert steel.classify("X52", 1955) == "vintage_semikilled_CMn"
    assert steel.classify("X52", 1965) == "transition_semikilled_CMn"
    assert steel.classify("X60", 1965) == "microalloyed_HSLA" and steel.classify("B", 1990) == "microalloyed_HSLA"
    assert steel.classify(None, float("nan")) is None
    sh = steel.class_shares_from_decades({"195059": 2.0, "196069": 1.0, "199099": 1.0, "UNKWN": 5.0})
    assert sh == {"vintage_semikilled_CMn": 0.5, "transition_semikilled_CMn": 0.25, "microalloyed_HSLA": 0.25}
