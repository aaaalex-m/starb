"""A daily backtester with the project's timing rule.

Target weights decided with data up to the close of day t are held from day t+1.
The portfolio's simple return on day t is the sum of those held weights times
each asset's simple return on day t.

Weights are fractions of capital. A pairs book that is one dollar long and one
dollar short has gross exposure 2. Missing weights are treated as flat.
"""

from dataclasses import dataclass

import pandas as pd


@dataclass
class BacktestResult:
    """Output of :func:`run`."""

    returns: pd.Series
    """Daily portfolio simple return, after the lag."""
    held_weights: pd.DataFrame
    """Weights that actually earned that day's return."""
    turnover: pd.Series
    """Sum of absolute weight changes on that day (dollars traded per dollar of capital)."""
    short_exposure: pd.Series
    """Sum of the absolute short weights held that day."""
    gross_exposure: pd.Series
    """Sum of absolute held weights."""


def run(
    weights: pd.DataFrame,
    asset_returns: pd.DataFrame,
    lag: int = 1,
) -> BacktestResult:
    """Apply target ``weights`` to ``asset_returns`` with a lag.

    ``weights`` and ``asset_returns`` share a date index and ticker columns.
    ``lag=1`` is the project rule: a weight chosen at the close of day t earns
    the return of day t+1. ``lag=0`` trades at the same close and is look-ahead
    whenever the weight used that close.
    """
    if lag < 0:
        raise ValueError(f"lag must be >= 0, got {lag}")
    aligned_w, aligned_r = weights.align(asset_returns, join="inner")
    aligned_w = aligned_w.fillna(0.0)
    aligned_r = aligned_r.fillna(0.0)
    held = aligned_w.shift(lag).fillna(0.0)
    port = (held * aligned_r).sum(axis=1).rename("return")
    prev = held.shift(1).fillna(0.0)
    traded = (held - prev).abs().sum(axis=1).rename("turnover")
    short = held.clip(upper=0.0).abs().sum(axis=1).rename("short_exposure")
    gross = held.abs().sum(axis=1).rename("gross_exposure")
    return BacktestResult(
        returns=port,
        held_weights=held,
        turnover=traded,
        short_exposure=short,
        gross_exposure=gross,
    )


def pair_weights(
    position: pd.Series,
    a: str,
    b: str,
    hedge: float = 1.0,
    gross: float = 2.0,
) -> pd.DataFrame:
    """Dollar weights for one pair.

    ``position`` is in spread units: +1 means long ``a`` and short ``hedge``
    units of ``b``. The two legs are scaled so that the gross exposure is
    ``gross`` when the position is fully open. ``hedge=1`` and ``gross=2`` is
    the Module 3 convention of one dollar in each leg.
    """
    if hedge <= 0:
        raise ValueError(f"hedge must be positive, got {hedge}")
    if gross <= 0:
        raise ValueError(f"gross must be positive, got {gross}")
    scale = gross / (1.0 + hedge)
    pos = position.fillna(0.0).astype(float)
    return pd.DataFrame({a: pos * scale, b: -pos * hedge * scale})


def combine_pair_weights(pair_weights_list: list[pd.DataFrame]) -> pd.DataFrame:
    """Average several pair-weight frames onto one book (committed capital).

    Each pair is given an equal share of capital. A pair that is flat that day
    still occupies its share, so the book's gross exposure falls when fewer
    pairs are open.
    """
    if not pair_weights_list:
        raise ValueError("need at least one pair-weight frame")
    total = pair_weights_list[0].copy()
    for frame in pair_weights_list[1:]:
        total = total.add(frame, fill_value=0.0)
    return total / len(pair_weights_list)


def apply_costs(
    result: BacktestResult,
    trade_cost: pd.Series,
    borrow_cost: pd.Series,
) -> pd.Series:
    """Subtract trading and borrow costs from the gross daily return."""
    net = result.returns - trade_cost.reindex(result.returns.index).fillna(0.0)
    net = net - borrow_cost.reindex(result.returns.index).fillna(0.0)
    return net.rename("net_return")
