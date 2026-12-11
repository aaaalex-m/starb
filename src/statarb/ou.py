"""Ornstein-Uhlenbeck fit and half-life.

A stationary spread is the discrete observation of

    dX = theta (mu - X) dt + sigma dW.

The AR(1) regression ``X_t = c + phi X_{t-1} + e_t`` recovers ``phi = exp(-theta)`` on daily
data. The half-life ``ln(2) / theta`` is how long a displacement takes to decay halfway back
to ``mu``. In short samples ``phi`` is biased down, so the half-life comes out too short.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from statarb.stats import ols


@dataclass(frozen=True)
class OUFit:
    """Parameters of an Ornstein-Uhlenbeck process fitted by AR(1) regression."""

    phi: float
    """AR(1) coefficient. Stationary mean reversion needs ``0 < phi < 1``."""
    theta: float
    """Mean-reversion speed per observation. Zero when the series is not pulled back."""
    mu: float
    """Long-run level."""
    sigma: float
    """Diffusion coefficient. NaN when the AR(1) is not stationary."""
    half_life: float
    """Observations for a shock to decay halfway. Infinite when ``phi >= 1``."""
    nobs: int


def fit_ou(x: pd.Series | np.ndarray, dt: float = 1.0) -> OUFit:
    """Fit an OU process by regressing the series on its own lag.

    ``dt`` is the time between observations, in the units wanted for ``theta`` and
    ``half_life`` (1 for daily data gives a half-life in trading days). ``phi >= 1`` means
    no pull towards ``mu``: ``theta`` is 0 and the half-life is infinite. ``phi <= 0`` is
    not the OU discretisation used here, and ``theta``, ``sigma`` and the half-life are NaN.
    """
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")
    values = np.asarray(pd.Series(x).dropna(), dtype=float)
    if len(values) < 10:
        raise ValueError(f"need at least 10 observations, got {len(values)}")
    fit = ols(values[1:], values[:-1], add_constant=True)
    phi = float(fit.params["x"])
    nobs = int(fit.nobs)
    if phi <= 0 or phi >= 1:
        theta = 0.0 if phi >= 1 else np.nan
        return OUFit(
            phi=phi,
            theta=theta,
            mu=np.nan,
            sigma=np.nan,
            half_life=np.inf if phi >= 1 else np.nan,
            nobs=nobs,
        )
    theta = float(-np.log(phi) / dt)
    mu = float(fit.params["const"] / (1.0 - phi))
    # Innovation variance of the exact OU step is sigma^2 (1 - phi^2) / (2 theta).
    sigma = float(np.sqrt(fit.sigma2 * 2.0 * theta / (1.0 - phi**2)))
    return OUFit(
        phi=phi,
        theta=theta,
        mu=mu,
        sigma=sigma,
        half_life=float(np.log(2.0) / theta),
        nobs=nobs,
    )
