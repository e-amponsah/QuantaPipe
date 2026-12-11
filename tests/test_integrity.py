"""M5: risk-capture curve of a ranking."""
import pandas as pd
import pytest

from src.integrity import rank


def test_capture_prefers_the_right_ranking():
    df = pd.DataFrame(dict(length_km=[1.0] * 4, risk_hybrid=[4.0, 3.0, 2.0, 1.0], wrong=[1.0, 2.0, 3.0, 4.0]))
    good, bad = rank.capture(df, "risk_hybrid", (1, 2, 4)), rank.capture(df, "wrong", (1, 2, 4))
    assert good[1] == pytest.approx(0.4) and good[2] == pytest.approx(0.7) and good[4] == pytest.approx(1.0)
    assert bad[1] == pytest.approx(0.1) and bad[4] == pytest.approx(1.0)


def test_hazard_tiers_follow_gnss_sigma():
    import pytest
    from src.integrity.rank import HAZARD_SIGMAS, PROC, hazard, load
    if not (PROC / "gnss_validation.json").exists():
        pytest.skip("GNSS validation not run")
    df, info = hazard(load(0.20))
    s = info["sigma_mm_yr"]
    fast, sink = df[df.hazard == "fast"], df[df.hazard == "sinking"]
    assert (fast.v_min <= -HAZARD_SIGMAS["fast"] * s).all()
    assert ((sink.v_min <= -HAZARD_SIGMAS["sinking"] * s) & (sink.v_min > -HAZARD_SIGMAS["fast"] * s)).all()
    assert df.loc[df.hazard == "no data", "v_min"].isna().all()
    assert abs(sum(info["km"].values()) - df.length_km.sum()) < 1e-6
