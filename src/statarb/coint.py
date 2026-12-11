"""Engle-Granger cointegration.

Two series are cointegrated when each is a random walk but a linear combination of them is
stationary. The hedge ratio is the coefficient in that combination. Estimating it and then
testing the residual for a unit root needs different critical values from an ordinary ADF
test, because the residual was fitted to look as stationary as possible.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

from statarb.stats import adf, ols


@dataclass(frozen=True)
class EngleGrangerResult:
    """One Engle-Granger regression of ``y`` on ``x``."""

    alpha: float
    """Intercept."""
    beta: float
    """Hedge ratio: how many units of ``x`` hedge one unit of ``y``."""
    resid: pd.Series
    """The residual ``y - alpha - beta x``, dated like the inputs."""
    stat: float
    """ADF statistic of the residual."""
    pvalue: float
    """MacKinnon p-value for the cointegration null (no cointegration)."""
    adf_pvalue: float
    """Ordinary ADF p-value of the same residual. Too small: it ignores the fitted beta."""
    crit: pd.Series
    """Cointegration critical values at 1%, 5% and 10%."""


def _align(y: pd.Series, x: pd.Series) -> pd.DataFrame:
    frame = pd.concat({"y": y, "x": x}, axis=1).dropna()
    if len(frame) < 20:
        raise ValueError(f"need at least 20 overlapping observations, got {len(frame)}")
    return frame


def engle_granger(y: pd.Series, x: pd.Series) -> EngleGrangerResult:
    """Regress ``y`` on ``x`` and test the residual for a unit root.

    The regression includes a constant. ``pvalue`` uses MacKinnon's cointegration
    distribution; ``adf_pvalue`` is the ordinary ADF p-value of the residual, which rejects
    a unit root too often when ``x`` and ``y`` are independent random walks.
    """
    frame = _align(pd.Series(y), pd.Series(x))
    reg = frame["x"].rename("x")
    fit = ols(frame["y"].to_numpy(), reg)
    resid = pd.Series(fit.resid, index=frame.index, name="resid")
    adf_result = adf(resid)
    stat, pvalue, crit = coint(
        frame["y"].to_numpy(), frame["x"].to_numpy(), trend="c", autolag="aic"
    )
    return EngleGrangerResult(
        alpha=float(fit.params["const"]),
        beta=float(fit.params["x"]),
        resid=resid,
        stat=float(stat),
        pvalue=float(pvalue),
        adf_pvalue=adf_result.pvalue,
        crit=pd.Series(
            {"1%": float(crit[0]), "5%": float(crit[1]), "10%": float(crit[2])}, name="crit"
        ),
    )


def scan_pairs(prices: pd.DataFrame) -> pd.DataFrame:
    """Engle-Granger test of every unordered pair of columns, on log prices.

    Columns with a missing or non-positive price are dropped. Each pair is tested once,
    regressing the later ticker on the earlier one, so the hedge ratio has that direction.
    The test is not symmetric. Rows are sorted by the MacKinnon p-value, smallest first.
    """
    usable = prices.dropna(axis=1, how="any")
    usable = usable.loc[:, (usable > 0).all()]
    logp = np.log(usable)
    tickers = list(logp.columns)
    rows = []
    for i, a in enumerate(tickers):
        for b in tickers[i + 1 :]:
            result = engle_granger(logp[b], logp[a])
            rows.append(
                {
                    "a": a,
                    "b": b,
                    "alpha": result.alpha,
                    "beta": result.beta,
                    "stat": result.stat,
                    "pvalue": result.pvalue,
                    "adf_pvalue": result.adf_pvalue,
                }
            )
    out = pd.DataFrame(rows, columns=["a", "b", "alpha", "beta", "stat", "pvalue", "adf_pvalue"])
    return out.sort_values(["pvalue", "a", "b"], kind="stable").reset_index(drop=True)
