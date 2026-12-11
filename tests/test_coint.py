import numpy as np
import pandas as pd
import pytest

from statarb.coint import engle_granger, scan_pairs
from statarb.simulate import cointegrated_pair, random_walk
from statarb.stats import adf


def test_adf_rejects_noise_and_not_a_random_walk():
    noise = np.random.default_rng(0).normal(size=500)
    walk = random_walk(500, seed=1)
    assert adf(noise).pvalue < 0.01
    assert adf(walk).pvalue > 0.05
    assert list(adf(noise).crit.index) == ["1%", "5%", "10%"]


def test_engle_granger_recovers_the_hedge_ratio():
    pair = cointegrated_pair(
        800, beta=1.5, phi=0.5, sigma=1.0, sigma_x=1.0, alpha=2.0, x0=0.0, seed=0
    )
    result = engle_granger(pd.Series(pair.y), pd.Series(pair.x))
    assert result.beta == pytest.approx(1.5, abs=0.08)
    assert result.alpha == pytest.approx(2.0, abs=1.0)
    assert result.pvalue < 0.01
    assert len(result.resid) == 800


def test_no_cointegration_when_the_spread_is_a_random_walk():
    pair = cointegrated_pair(400, beta=1.0, phi=1.0, sigma=1.0, seed=2)
    result = engle_granger(pd.Series(pair.y), pd.Series(pair.x))
    assert result.pvalue > 0.1


def test_plain_adf_on_residuals_rejects_too_often():
    """Independent random walks. Ordinary ADF p-values on the residual over-reject."""
    rng = np.random.default_rng(3)
    adf_hits = coint_hits = 0
    n_pairs = 80
    for _ in range(n_pairs):
        x = pd.Series(np.cumsum(rng.normal(size=200)))
        y = pd.Series(np.cumsum(rng.normal(size=200)))
        result = engle_granger(y, x)
        adf_hits += result.adf_pvalue < 0.05
        coint_hits += result.pvalue < 0.05
    assert adf_hits / n_pairs > 0.12
    assert coint_hits / n_pairs < adf_hits / n_pairs
    assert coint_hits / n_pairs < 0.15


def test_scan_pairs_orders_a_real_pair_ahead_of_noise():
    pair = cointegrated_pair(
        250, beta=1.2, phi=0.4, sigma=1.0, sigma_x=0.15, alpha=0.0, x0=0.0, seed=4
    )
    prices = pd.DataFrame(
        {
            "AAA": np.exp(pair.x),
            "BBB": np.exp(pair.y),
            "CCC": np.exp(random_walk(250, sigma=0.15, x0=0.0, seed=9)),
        }
    )
    scanned = scan_pairs(prices)
    top = scanned.iloc[0]
    assert {top["a"], top["b"]} == {"AAA", "BBB"}
    assert top["a"] < top["b"]
    assert scanned["pvalue"].is_monotonic_increasing


def test_scan_pairs_drops_incomplete_and_nonpositive_prices():
    prices = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [1.0, np.nan, 3.0], "C": [1.0, 0.0, 3.0]})
    assert scan_pairs(prices).empty
