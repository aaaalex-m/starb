import numpy as np
import pytest

from statarb.ou import fit_ou
from statarb.simulate import ou


def test_ou_mean_and_variance_match_the_stationary_law():
    theta, mu, sigma = 0.2, 3.0, 1.5
    paths = ou(4000, theta, mu, sigma, n_paths=40, seed=0)
    assert paths.mean() == pytest.approx(mu, abs=0.15)
    assert paths.var(ddof=1) == pytest.approx(sigma**2 / (2 * theta), rel=0.1)
    with pytest.raises(ValueError, match="theta"):
        ou(10, theta=0.0)


def test_fit_ou_recovers_parameters_in_a_long_sample():
    theta, mu, sigma = 0.1, 2.0, 0.8
    sample = ou(8000, theta, mu, sigma, seed=1)
    fit = fit_ou(sample)
    assert fit.theta == pytest.approx(theta, rel=0.1)
    assert fit.mu == pytest.approx(mu, abs=0.1)
    assert fit.sigma == pytest.approx(sigma, rel=0.1)
    assert fit.half_life == pytest.approx(np.log(2) / theta, rel=0.1)


def test_short_samples_understate_the_half_life():
    """OLS pulls the AR(1) coefficient down, so a slow spring looks stiffer than it is."""
    theta = 0.02  # half-life about 35 observations
    true = np.log(2) / theta
    rng_seed = 2
    estimates = [fit_ou(ou(80, theta, sigma=1.0, seed=rng_seed + i)).half_life for i in range(150)]
    assert np.median(estimates) < 0.8 * true


def test_no_pull_means_an_infinite_half_life():
    fit = fit_ou(np.arange(40, dtype=float))
    assert fit.phi == pytest.approx(1.0)
    assert fit.half_life == np.inf


def test_oscillating_series_has_no_ou_half_life():
    fit = fit_ou(np.array([1.0, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1.0]))
    assert fit.phi < 0
    assert np.isnan(fit.half_life)
