"""Walk-forward windows and corrections for multiple testing.

A walk-forward split fits on a formation window and trades the next window,
then rolls forward. Nothing in the trading window is used to choose the rule.
"""

from collections.abc import Iterator

import numpy as np
import pandas as pd
from scipy.stats import norm


def walk_forward(
    index: pd.Index,
    formation: int,
    trading: int,
) -> Iterator[tuple[pd.Index, pd.Index]]:
    """Yield ``(formation_index, trading_index)`` pairs along ``index``.

    The first trading window starts at position ``formation``. Windows do not
    overlap. A leftover shorter than ``trading`` at the end is dropped.
    """
    if formation < 2 or trading < 1:
        raise ValueError("formation must be at least 2 and trading at least 1")
    start = formation
    n = len(index)
    while start + trading <= n:
        yield index[start - formation : start], index[start : start + trading]
        start += trading


def bonferroni(pvalues: pd.Series | np.ndarray, alpha: float = 0.05) -> pd.Series:
    """Reject a p-value when it is below ``alpha / n``.

    Controls the chance of even one false rejection among the ``n`` tests,
    if the tests were independent. Conservative when they are not.
    """
    p = pd.Series(pvalues, dtype=float)
    n = int(p.notna().sum())
    if n == 0:
        return p.astype(bool)
    return (p < (alpha / n)).rename("bonferroni")


def benjamini_hochberg(pvalues: pd.Series | np.ndarray, alpha: float = 0.05) -> pd.Series:
    """Benjamini-Hochberg rejection flags at false-discovery rate ``alpha``.

    Sort the p-values, find the largest k with p_(k) <= (k/n) alpha, and reject
    the k smallest. Controls the expected share of false discoveries, not the
    chance of any false discovery.
    """
    p = pd.Series(pvalues, dtype=float)
    n = int(p.notna().sum())
    rejected = pd.Series(False, index=p.index, name="bh")
    if n == 0:
        return rejected
    order = p.dropna().sort_values()
    thresh = alpha * np.arange(1, n + 1) / n
    below = order.to_numpy() <= thresh
    if not below.any():
        return rejected
    k = int(np.max(np.where(below)[0])) + 1
    rejected.loc[order.index[:k]] = True
    return rejected


def deflated_sharpe(
    observed_sr: float,
    n_obs: int,
    n_trials: int,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    periods_per_year: int = 252,
) -> float:
    """Probability that the observed Sharpe beats the expected maximum of ``n_trials``.

    Bailey and López de Prado (2014). ``observed_sr`` is annualised. The null
    is that every trial has a true Sharpe of zero, so the best of ``n_trials``
    independent Sharpe ratios is still positive by luck. Returns a probability
    in [0, 1]: values near 1 mean the observed Sharpe is hard to explain as
    the best of many noise trials.
    """
    if n_obs < 3 or n_trials < 1:
        return float("nan")
    sr = observed_sr / np.sqrt(periods_per_year)
    if n_trials == 1:
        sr0 = 0.0
    else:
        # Expected maximum of n_trials standard normals, Bailey and López de Prado eq. (5).
        euler = 0.5772156649
        z = (1.0 - euler) * norm.ppf(1.0 - 1.0 / n_trials) + euler * norm.ppf(
            1.0 - 1.0 / (n_trials * np.e)
        )
        sr0 = z / np.sqrt(n_obs)
    denom = np.sqrt(1.0 - skew * sr + ((kurtosis - 1.0) / 4.0) * sr**2)
    if denom <= 0:
        return float("nan")
    stat = (sr - sr0) * np.sqrt(n_obs - 1) / denom
    return float(norm.cdf(stat))
