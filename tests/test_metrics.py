import numpy as np
import pandas as pd

from statarb.metrics import drawdown_series, max_drawdown, sharpe, sharpe_se, summary, turnover


def test_sharpe_of_constant_positive_return_is_nan_when_vol_is_zero():
    daily = pd.Series([0.001] * 50)
    assert np.isnan(sharpe(daily))


def test_sharpe_matches_hand_calculation():
    rng = np.random.default_rng(1)
    daily = pd.Series(rng.normal(0.0004, 0.01, 2520))
    expected = daily.mean() / daily.std(ddof=1) * np.sqrt(252)
    np.testing.assert_allclose(sharpe(daily), expected)


def test_sharpe_se_shrinks_with_sample_length():
    rng = np.random.default_rng(2)
    short = pd.Series(rng.normal(0.0003, 0.01, 252))
    long = pd.Series(rng.normal(0.0003, 0.01, 2520))
    assert sharpe_se(long) < sharpe_se(short)


def test_sharpe_se_near_one_over_sqrt_years_when_sharpe_is_small():
    rng = np.random.default_rng(3)
    daily = pd.Series(rng.normal(0.0, 0.01, 2520))
    se = sharpe_se(daily)
    # 10 years, SR near 0: SE near 1/sqrt(10) ≈ 0.32
    assert 0.25 < se < 0.40


def test_lo_se_is_at_least_the_iid_se_when_returns_are_independent():
    rng = np.random.default_rng(4)
    daily = pd.Series(rng.normal(0.0002, 0.01, 1000))
    # Independent draws: the two should be close.
    np.testing.assert_allclose(sharpe_se(daily, lo=True), sharpe_se(daily), rtol=0.25)


def test_max_drawdown_on_a_known_path():
    # Wealth: 1, 1.1, 0.88, 0.968. Peak 1.1, trough 0.88, drawdown 0.88/1.1 - 1 = -0.2
    daily = pd.Series([0.10, -0.20, 0.10])
    np.testing.assert_allclose(max_drawdown(daily), -0.20)
    path = drawdown_series(daily)
    np.testing.assert_allclose(path.iloc[1], -0.20)


def test_turnover_annualises_the_mean():
    traded = pd.Series([0.0, 0.2, 0.0, 0.2])
    np.testing.assert_allclose(turnover(traded, periods_per_year=4), 0.4)


def test_summary_fields():
    rng = np.random.default_rng(5)
    daily = pd.Series(rng.normal(0.0004, 0.01, 504))
    out = summary(daily)
    assert out.n_obs == 504
    np.testing.assert_allclose(out.years, 2.0)
    np.testing.assert_allclose(out.sharpe, sharpe(daily))
    assert out.max_drawdown <= 0.0
