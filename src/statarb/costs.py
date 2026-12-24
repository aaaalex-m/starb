"""Transaction costs and borrow fees.

Costs are quoted in basis points. A linear trading cost is charged on every
dollar traded. A borrow fee is charged on the short notional, once per day,
as an annual rate divided by the number of trading days.
"""

import pandas as pd

from statarb.config import TRADING_DAYS, bps_to_decimal


def linear_costs(turnover: pd.Series, bps: float) -> pd.Series:
    """Cost of trading: ``bps`` basis points on each dollar of ``turnover``.

    ``turnover`` is the sum of absolute weight changes from :func:`statarb.backtest.run`.
    Opening a one-dollar long and a one-dollar short trades two dollars.
    """
    if bps < 0:
        raise ValueError(f"bps must be >= 0, got {bps}")
    return (turnover.fillna(0.0) * bps_to_decimal(bps)).rename("trade_cost")


def borrow_costs(
    short_exposure: pd.Series,
    bps_per_year: float,
    periods_per_year: int = TRADING_DAYS,
) -> pd.Series:
    """Daily borrow fee on the short notional.

    ``short_exposure`` is the sum of absolute short weights. A fee of 50 bp a
    year on one dollar short is 50/252 bp per day.
    """
    if bps_per_year < 0:
        raise ValueError(f"bps_per_year must be >= 0, got {bps_per_year}")
    daily = bps_to_decimal(bps_per_year) / periods_per_year
    return (short_exposure.fillna(0.0) * daily).rename("borrow_cost")


def break_even_bps(
    gross: pd.Series,
    turnover: pd.Series,
    short_exposure: pd.Series | None = None,
    borrow_bps: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
    grid: range | None = None,
) -> float:
    """Smallest whole-basis-point trading cost that drives mean net return to zero or below.

    Borrow is held fixed. Returns NaN if even a zero trading cost is already
    unprofitable, or if the mean stays positive across the search grid.
    """
    idx = gross.dropna().index
    g = gross.reindex(idx).fillna(0.0)
    t = turnover.reindex(idx).fillna(0.0)
    short = (
        short_exposure.reindex(idx).fillna(0.0)
        if short_exposure is not None
        else pd.Series(0.0, index=idx)
    )
    borrow = borrow_costs(short, borrow_bps, periods_per_year)
    search = grid if grid is not None else range(0, 201)
    last_positive = None
    for bps in search:
        net = g - linear_costs(t, float(bps)) - borrow
        if float(net.mean()) > 0:
            last_positive = float(bps)
        elif last_positive is None:
            return float("nan")
        else:
            return float(bps)
    return float("nan")
