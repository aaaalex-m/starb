import numpy as np
import pandas as pd
import pytest

from statarb.backtest import combine_pair_weights, pair_weights, run
from statarb.checks import lookahead_violations


def _panel(n: int = 8) -> tuple[pd.DataFrame, pd.DataFrame]:
    index = pd.bdate_range("2020-01-01", periods=n)
    returns = pd.DataFrame(
        {"A": np.linspace(0.01, 0.08, n), "B": np.linspace(-0.02, 0.05, n)},
        index=index,
    )
    weights = pd.DataFrame({"A": 1.0, "B": 0.0}, index=index)
    return weights, returns


def test_lag_one_earns_the_next_day():
    weights, returns = _panel()
    result = run(weights, returns, lag=1)
    # Day 0 has no previous weight, so the book is flat. After that, weight 1 on A.
    assert result.returns.iloc[0] == 0.0
    np.testing.assert_allclose(result.returns.iloc[1:], returns["A"].iloc[1:])


def test_lag_zero_is_same_bar_and_disagrees_with_lag_one():
    weights, returns = _panel()
    same = run(weights, returns, lag=0)
    lagged = run(weights, returns, lag=1)
    np.testing.assert_allclose(same.returns, returns["A"])
    assert not np.allclose(same.returns, lagged.returns)


def test_accounting_identity_two_assets():
    index = pd.bdate_range("2020-01-01", periods=5)
    returns = pd.DataFrame(
        {"A": [0.01, 0.02, -0.01, 0.00, 0.03], "B": [0.00, -0.01, 0.02, 0.01, -0.02]}, index=index
    )
    weights = pd.DataFrame(
        {"A": [0.5, 0.5, 0.0, 1.0, 1.0], "B": [0.5, 0.5, 0.0, -0.5, -0.5]}, index=index
    )
    result = run(weights, returns, lag=1)
    expected = (weights.shift(1).fillna(0.0) * returns).sum(axis=1)
    np.testing.assert_allclose(result.returns, expected)


def test_turnover_and_short_exposure():
    index = pd.bdate_range("2020-01-01", periods=4)
    returns = pd.DataFrame({"A": 0.0, "B": 0.0}, index=index)
    weights = pd.DataFrame({"A": [0.0, 1.0, 1.0, 0.0], "B": [0.0, -1.0, -1.0, 0.0]}, index=index)
    result = run(weights, returns, lag=1)
    # Held weights: day0 flat; day1 the day0 target (flat); day2 the day1 target (open); ...
    np.testing.assert_allclose(result.held_weights["A"], [0.0, 0.0, 1.0, 1.0])
    np.testing.assert_allclose(result.turnover, [0.0, 0.0, 2.0, 0.0])
    np.testing.assert_allclose(result.short_exposure, [0.0, 0.0, 1.0, 1.0])


def test_pair_weights_dollar_neutral():
    pos = pd.Series([0.0, 1.0, -1.0, 0.0])
    w = pair_weights(pos, "A", "B")
    np.testing.assert_allclose(w["A"], [0.0, 1.0, -1.0, 0.0])
    np.testing.assert_allclose(w["B"], [0.0, -1.0, 1.0, 0.0])
    np.testing.assert_allclose(w.abs().sum(axis=1), [0.0, 2.0, 2.0, 0.0])


def test_pair_weights_hedge_ratio():
    pos = pd.Series([1.0])
    w = pair_weights(pos, "Y", "X", hedge=1.5, gross=2.5)
    np.testing.assert_allclose(w.iloc[0]["Y"], 1.0)
    np.testing.assert_allclose(w.iloc[0]["X"], -1.5)


def test_combine_averages_pairs():
    a = pd.DataFrame({"A": [1.0], "B": [-1.0]})
    b = pd.DataFrame({"C": [1.0], "D": [-1.0]})
    book = combine_pair_weights([a, b])
    np.testing.assert_allclose(book.loc[0, ["A", "B", "C", "D"]], [0.5, -0.5, 0.5, -0.5])


def test_weights_are_causal_under_truncation():
    rng = np.random.default_rng(0)
    index = pd.bdate_range("2020-01-01", periods=80)
    prices = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, size=(80, 2)), axis=0)),
        index=index,
        columns=["A", "B"],
    )

    def signal(px: pd.DataFrame) -> pd.DataFrame:
        # Expanding z-score of the A-B gap: uses only past and present prices.
        gap = px["A"] / px["A"].iloc[0] - px["B"] / px["B"].iloc[0]
        z = (gap - gap.expanding().mean()) / gap.expanding().std()
        pos = np.where(z > 1.0, -1.0, np.where(z < -1.0, 1.0, 0.0))
        return pair_weights(pd.Series(pos, index=px.index), "A", "B")

    assert lookahead_violations(signal, prices) == []


def test_invalid_lag_and_hedge_raise():
    weights, returns = _panel()
    with pytest.raises(ValueError, match="lag"):
        run(weights, returns, lag=-1)
    with pytest.raises(ValueError, match="hedge"):
        pair_weights(pd.Series([1.0]), "A", "B", hedge=0.0)
