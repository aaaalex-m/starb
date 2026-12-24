"""Backtest metrics: Sharpe ratio and its error bar, drawdown, turnover.

The Sharpe ratio here uses a zero risk-free rate, matching the earlier modules.
Returns are daily simple returns as decimals.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from statarb.config import TRADING_DAYS


def sharpe(daily: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Annualised Sharpe ratio: mean over standard deviation, times sqrt(periods)."""
    clean = daily.dropna()
    vol = float(clean.std(ddof=1))
    if vol == 0.0 or len(clean) < 2:
        return float("nan")
    return float(clean.mean() / vol * np.sqrt(periods_per_year))


def sharpe_se(
    daily: pd.Series,
    periods_per_year: int = TRADING_DAYS,
    *,
    lo: bool = False,
) -> float:
    """Standard error of the annualised Sharpe ratio.

    The default is the independent-returns approximation

        SE ≈ sqrt( (1 + SR^2 / (2 N)) / Y )

    where SR is the annualised Sharpe, N is periods per year and Y is the
    sample length in years. ``lo=True`` uses Lo (2002): the same formula with
    the variance of the Sharpe estimator inflated by the return autocorrelations.
    """
    clean = daily.dropna()
    n = len(clean)
    if n < 3:
        return float("nan")
    sr = sharpe(clean, periods_per_year)
    if not np.isfinite(sr):
        return float("nan")
    sr_period = sr / np.sqrt(periods_per_year)
    var = (1.0 + 0.5 * sr_period**2) / n
    if lo:
        var *= _lo_inflation(clean)
    return float(np.sqrt(var) * np.sqrt(periods_per_year))


def _lo_inflation(daily: pd.Series, max_lag: int | None = None) -> float:
    """Lo (2002) inflation of the Sharpe variance from return autocorrelation."""
    x = daily.to_numpy(dtype=float)
    x = x - x.mean()
    n = len(x)
    lags = max_lag if max_lag is not None else min(n - 1, int(np.floor(4 * (n / 100) ** (2 / 9))))
    denom = np.dot(x, x)
    if denom == 0.0:
        return 1.0
    inflation = 1.0
    for k in range(1, lags + 1):
        rho = float(np.dot(x[k:], x[:-k]) / denom)
        inflation += 2.0 * (1.0 - k / n) * rho
    return max(inflation, 1e-8)


def max_drawdown(daily: pd.Series) -> float:
    """Largest peak-to-trough decline of the compounded wealth curve, as a negative number."""
    wealth = (1.0 + daily.fillna(0.0)).cumprod()
    peak = wealth.cummax()
    dd = wealth / peak - 1.0
    return float(dd.min())


def drawdown_series(daily: pd.Series) -> pd.Series:
    """Drawdown path of the compounded wealth curve."""
    wealth = (1.0 + daily.fillna(0.0)).cumprod()
    return (wealth / wealth.cummax() - 1.0).rename("drawdown")


def turnover(traded: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Average daily dollars traded, scaled to a yearly figure."""
    return float(traded.fillna(0.0).mean() * periods_per_year)


@dataclass
class MetricsSummary:
    """One-row summary of a daily return series."""

    ann_return: float
    ann_volatility: float
    sharpe: float
    sharpe_se: float
    max_drawdown: float
    n_obs: int
    years: float


def summary(
    daily: pd.Series,
    periods_per_year: int = TRADING_DAYS,
    *,
    lo: bool = False,
) -> MetricsSummary:
    """Annualised return and volatility, Sharpe, its standard error, and max drawdown."""
    clean = daily.dropna()
    n = len(clean)
    mean = float(clean.mean() * periods_per_year) if n else float("nan")
    vol = float(clean.std(ddof=1) * np.sqrt(periods_per_year)) if n > 1 else float("nan")
    return MetricsSummary(
        ann_return=mean,
        ann_volatility=vol,
        sharpe=sharpe(clean, periods_per_year),
        sharpe_se=sharpe_se(clean, periods_per_year, lo=lo),
        max_drawdown=max_drawdown(clean) if n else float("nan"),
        n_obs=n,
        years=n / periods_per_year if n else 0.0,
    )
