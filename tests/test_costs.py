import numpy as np
import pandas as pd
import pytest

from statarb.costs import borrow_costs, break_even_bps, linear_costs


def test_linear_costs_charge_every_dollar_traded():
    turnover = pd.Series([0.0, 2.0, 0.0])
    cost = linear_costs(turnover, bps=5)
    np.testing.assert_allclose(cost, [0.0, 0.001, 0.0])


def test_borrow_is_the_annual_fee_spread_over_days():
    short = pd.Series([1.0, 1.0])
    fee = borrow_costs(short, bps_per_year=50.4, periods_per_year=252)
    np.testing.assert_allclose(fee, [0.00002, 0.00002])


def test_break_even_finds_the_first_losing_cost():
    # Gross earns 10 bp a day; turnover is 1 dollar a day, so 10 bp of cost wipes the mean.
    n = 20
    gross = pd.Series(np.full(n, 0.001))
    traded = pd.Series(np.full(n, 1.0))
    be = break_even_bps(gross, traded)
    assert be == 10.0


def test_negative_cost_raises():
    with pytest.raises(ValueError, match="bps"):
        linear_costs(pd.Series([1.0]), bps=-1)
    with pytest.raises(ValueError, match="bps_per_year"):
        borrow_costs(pd.Series([1.0]), bps_per_year=-1)
