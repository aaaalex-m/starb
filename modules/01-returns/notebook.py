# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Module 1: Prices, returns and data pitfalls
#
# Everything later in the project works with **returns**, not prices. This notebook builds
# the data layer (`statarb.data`) and the return toolkit (`statarb.returns`), and uses them
# to look at real prices: what a daily bar contains, why adjusted prices exist, how simple
# and log returns differ, how volatility scales with time, and how far real returns are from
# Gaussian. It then covers what can go wrong with the data itself.
#
# Lecture notes, glossary and interview questions: [`lecture.md`](lecture.md).
# New code: `statarb.data`, `statarb.returns`, `statarb.universe`, `statarb.checks`.
#
# **Contents**
# 1. Download and inspect daily bars
# 2. Corporate actions: splits, dividends and the adjusted close
# 3. Simple vs log returns
# 4. Volatility, the square-root-of-time rule, and fat tails
# 5. Co-movement: correlations and beta
# 6. Universes and point-in-time S&P 500 membership
# 7. Survivorship bias
# 8. Look-ahead bias
# 9. Trading calendars, missing data and stale prices
# 10. Sanity checks: what a 50% daily move usually means
# 11. Exercises

# %%
import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from statarb import checks, data, returns, universe
from statarb.config import TRADING_DAYS

logging.getLogger("yfinance").setLevel(logging.CRITICAL)
pd.set_option("display.precision", 4)
plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3})

START, END = "2010-01-01", "2024-12-31"  # 15 calendar years

# %% [markdown]
# ## 1. Download and inspect daily bars
#
# The universe for this module, chosen to have a little of everything:
#
# | Ticker | What it is |
# |---|---|
# | SPY | ETF tracking the S&P 500 index: "the market" |
# | XLE, XLP | Sector ETFs: US energy, US consumer staples |
# | AAPL, MSFT | Large technology companies |
# | JPM | A large bank |
# | XOM, CVX | Oil majors (both in XLE) |
# | KO, PEP | Coca-Cola and PepsiCo (both in XLP), the textbook pair |
#
# `load_bars` returns one ticker's full daily bar. Let's look at Apple around its 4-for-1
# stock split on 31 August 2020.

# %%
TICKERS = ["SPY", "XLE", "XLP", "AAPL", "MSFT", "JPM", "XOM", "CVX", "KO", "PEP"]

aapl = data.load_bars("AAPL", START, END)
aapl.loc["2020-08-26":"2020-09-03"]

# %% [markdown]
# Each row is one **bar** for one trading day:
#
# - `open`, `high`, `low`, `close`: first, highest, lowest and last traded price of the day
#   (together, **OHLC**). `volume` is the number of shares traded.
# - `dividends`: cash paid per share, recorded on the **ex-dividend date** (the first day a
#   buyer no longer receives the upcoming dividend).
# - `splits`: the split ratio on the day a split takes effect (4.0 here).
# - `adj_close`: the close **adjusted** for splits and dividends, so that its day-to-day
#   ratio is the investor's true return.
#
# Note something surprising: the `close` before 31 August is about 125, not about 500. On the
# day Apple actually traded at around 500 per share. **Yahoo's `close` is already
# split-adjusted** (but not dividend-adjusted). We come back to this in Section 2.
#
# A first sanity check: by definition `low <= open, close <= high` on every bar.

# %%
ok = (aapl["low"] <= aapl[["open", "close"]].min(axis=1)) & (
    aapl[["open", "close"]].max(axis=1) <= aapl["high"]
)
print(f"bars passing the OHLC consistency check: {ok.mean():.2%} of {len(aapl)}")

# %% [markdown]
# Now the whole universe. `load_prices` returns one field (by default `adj_close`) as a wide
# table: dates down, tickers across. The second call reads the parquet cache, and the cache
# records when it was downloaded.

# %%
prices = data.load_prices(TICKERS, START, END)
print(prices.shape)
print("cache:", data.cache_info("SPY"))
prices.tail()

# %% [markdown]
# ## 2. Corporate actions: splits, dividends and the adjusted close
#
# ### 2a. A stock split
#
# In a 4-for-1 split each share becomes four shares, each worth a quarter as much. Nothing
# economic happens; the shareholder's wealth is unchanged. But the *traded* price drops by 75%
# overnight.
#
# To see the as-traded price we undo Yahoo's split adjustment with
# `data.unadjust_splits`. It needs every split up to the download date, because the provider
# adjusts all history for all splits since, so we fetch the full split record.

# %%
all_splits = data.load_bars("AAPL", START, pd.Timestamp.today().normalize())["splits"]
print("AAPL splits since 2010:\n", all_splits[all_splits > 0])

as_traded = data.unadjust_splits(aapl["close"], all_splits)
window = slice("2020-07-15", "2020-10-15")

fig, ax = plt.subplots(figsize=(9, 3.5))
as_traded[window].plot(ax=ax, label="as traded (unadjusted)")
aapl["close"][window].plot(ax=ax, label="Yahoo close (split-adjusted)")
aapl["adj_close"][window].plot(ax=ax, label="adj_close (split + dividend adjusted)", ls="--")
ax.axvline(pd.Timestamp("2020-08-31"), color="k", lw=0.8)
ax.set_title("AAPL around its 4-for-1 split on 2020-08-31")
ax.set_ylabel("USD per share")
ax.legend()
fig.tight_layout()

naive = returns.simple_returns(as_traded)["2020-08-31"]
true = returns.simple_returns(aapl["adj_close"])["2020-08-31"]
print(f"return on 2020-08-31 from as-traded prices: {naive:+.1%}")
print(f"return on 2020-08-31 from adjusted prices:  {true:+.1%}")

# %% [markdown]
# A backtest on unadjusted prices would book a three-quarters "crash" that never happened
# (or, for a short position, a fantastic fake profit). Splits are easy to spot; the subtler
# problem is dividends.
#
# ### 2b. A dividend
#
# On the ex-dividend date the price falls by roughly the dividend, because a buyer that day
# no longer receives it. The holder did not lose money: the drop is paid back in cash. The
# raw `close` sees only the drop; `adj_close` scales all earlier prices down by the factor
# $1 - D/P_{t-1}$ so that the ratio across the ex-date reflects the total return.
#
# Coca-Cola pays a dividend every quarter:

# %%
ko = data.load_bars("KO", START, END)
ex_dates = ko.index[ko["dividends"] > 0]
print(f"KO ex-dividend dates in sample: {len(ex_dates)}; last few:", list(ex_dates[-4:].date))

ex = ex_dates[ex_dates.year == 2023][0]
around = ko.loc[
    ex - pd.Timedelta(days=4) : ex + pd.Timedelta(days=2), ["close", "adj_close", "dividends"]
]
around

# %%
R_close = returns.simple_returns(ko["close"])[ex]
R_adj = returns.simple_returns(ko["adj_close"])[ex]
D_over_P = ko.loc[ex, "dividends"] / ko["close"].shift(1)[ex]
print(f"ex-date {ex.date()}: return from close {R_close:+.3%}, from adj_close {R_adj:+.3%}")
print(f"difference {R_adj - R_close:.3%}  vs  dividend / previous close {D_over_P:.3%}")

# %% [markdown]
# One dividend is a fraction of a percent, but they compound. Compare the growth over the
# full sample of the **price return** (raw `close`) with the **total return** (`adj_close`).
# The last column, $1 - \text{price return}/\text{total return}$, is the share of the total
# return that came from dividends.

# %%
close_prices = data.load_prices(TICKERS, START, END, field="close")
growth = pd.DataFrame(
    {
        "price return (close)": close_prices.iloc[-1] / close_prices.iloc[0] - 1,
        "total return (adj_close)": prices.iloc[-1] / prices.iloc[0] - 1,
    }
)
growth["dividends' share"] = 1 - growth.iloc[:, 0] / growth.iloc[:, 1]
growth.style.format("{:.0%}")

# %% [markdown]
# For high-dividend names dividends are about half (KO, PEP, XLP) to two-thirds (XOM, CVX,
# XLE) of the 15-year return. For stat arb this matters more than it looks: a long KO / short PEP
# position receives KO's dividends and *pays* PEP's (the short seller owes the lender any
# dividend). Raw closes get the P&L of every such pair wrong around every ex-date.
#
# **Rule for the rest of the project: compute returns from `adj_close`.**

# %% [markdown]
# ## 3. Simple vs log returns
#
# $$R_t = \frac{P_t}{P_{t-1}} - 1, \qquad r_t = \ln\frac{P_t}{P_{t-1}} = \ln(1 + R_t).$$
#
# Taylor-expanding, $r = R - R^2/2 + R^3/3 - \dots$, so the two agree to first order and
# $r \lt R$ always (for $R \neq 0$).

# %%
R = returns.simple_returns(prices)
r = returns.log_returns(prices)

spy = pd.DataFrame({"R": R["SPY"], "r": r["SPY"]})
spy["R - r"] = spy["R"] - spy["r"]
spy["R^2 / 2"] = spy["R"] ** 2 / 2
# one day closest to each typical move size, then the three largest moves
picks = [(spy["R"].abs() - size).abs().idxmin() for size in (0.001, 0.005, 0.01, 0.02)]
picks += list(spy["R"].abs().nlargest(3).index)
spy.loc[picks]

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
x = np.linspace(-0.12, 0.12, 200)
R_all, r_all = R.to_numpy().ravel(), r.to_numpy().ravel()
axes[0].scatter(R_all, r_all, s=2, alpha=0.3, label="daily returns, all tickers")
axes[0].plot(x, x, "k--", lw=0.8, label="r = R")
axes[0].plot(x, np.log1p(x), "C3", lw=1, label="r = ln(1 + R)")
axes[0].set_xlabel("simple return R")
axes[0].set_ylabel("log return r")
axes[0].legend(fontsize=8)
axes[1].scatter(R_all, R_all - r_all, s=2, alpha=0.3)
axes[1].plot(x, x**2 / 2, "C3", lw=1, label="R² / 2")
axes[1].set_xlabel("simple return R")
axes[1].set_ylabel("R - r")
axes[1].legend(fontsize=8)
fig.suptitle("Simple and log returns agree for small moves and diverge for large ones")
fig.tight_layout()

# %% [markdown]
# On a typical 1% day the gap is $R^2/2 = 5 \times 10^{-5}$, i.e. half a basis point. On the
# largest days of March 2020 it reaches 40–65 bp.
#
# **Which to use when.** Log returns add over *time*; simple returns add across *assets*:
#
# $$\ln\frac{P_T}{P_0} = \sum_{t=1}^{T} r_t, \qquad R_t^{\text{portfolio}} = \sum_i w_i R_{i,t}.$$
#
# Check both on the data. First, time aggregation for SPY:

# %%
print(f"sum of SPY daily log returns: {r['SPY'].sum():.6f}")
print(f"ln(P_end / P_start):          {np.log(prices['SPY'].iloc[-1] / prices['SPY'].iloc[0]):.6f}")

# %% [markdown]
# Second, portfolio aggregation. A portfolio holding half its money in KO and half in PEP
# (rebalanced daily to 50/50) earns the weighted average of the two *simple* returns. Doing
# the same with log returns is only an approximation:

# %%
w = pd.Series({"KO": 0.5, "PEP": 0.5})
port_R = R[w.index] @ w  # exact
port_r_wrong = r[w.index] @ w  # weighted log returns
error_bp = (returns.simple_to_log(port_R) - port_r_wrong) * 1e4
print("error from averaging log returns, in bp:")
print(
    f"  median {error_bp.abs().median():.3f}, max {error_bp.abs().max():.1f}, min {error_bp.min():.4f}"
)

# %% [markdown]
# Small per day, but systematic: the error is always of the same sign (Jensen's inequality,
# since $\ln$ is concave), so it accumulates.
#
# ## 4. Volatility, the square-root-of-time rule, and fat tails
#
# ### 4a. Summary statistics
#
# `returns.summary` reports annualised mean and volatility, skewness and excess kurtosis.
# (Excess kurtosis is 0 for a Gaussian.)

# %%
returns.summary(r).sort_values("ann_vol")

# %% [markdown]
# Things to notice:
#
# - Annualised volatility ranges from about 14–17% (XLP, KO, SPY, PEP) to about 28% (XLE,
#   JPM, AAPL).
# - Diversification helps only if the holdings differ: XLP is calmer than KO or PEP, but XLE
#   is *not* calmer than XOM or CVX, because all its holdings share the same oil-price risk.
# - The excess kurtosis is large for every asset (5 to 27). A Gaussian would give 0.
# - Skewness is negative for every asset: the big down days are bigger than the big up days.
#
# ### 4b. Volatility changes over time
#
# Volatility is not a constant of nature. Rolling estimates over a month (21 trading days)
# and a quarter (63) show quiet regimes and violent bursts:

# %%
fig, ax = plt.subplots(figsize=(10, 3.5))
returns.rolling_volatility(r["SPY"], 21).plot(ax=ax, lw=0.8, label="21-day")
returns.rolling_volatility(r["SPY"], 63).plot(ax=ax, lw=1.5, label="63-day")
ax.axhline(r["SPY"].std() * np.sqrt(TRADING_DAYS), color="k", ls="--", lw=0.8, label="full-sample")
ax.set_title("SPY rolling annualised volatility")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.legend()
fig.tight_layout()

# %% [markdown]
# Volatility spends long stretches near 10–15% and then jumps: May 2010 (the "flash
# crash"), August–October 2011 (US credit downgrade), August 2015, December 2018, March–April
# 2020 (COVID, above 90%) and 2022. Turbulent days cluster together. This **volatility
# clustering** returns in Module 2.
#
# ### 4c. Does volatility scale like the square root of time?
#
# If daily returns are uncorrelated, the variance of a $T$-day return is $T$ times the daily
# variance, exactly as in diffusion where $\langle x^2 \rangle = 2Dt$. Then annualising
# daily, weekly or monthly volatility should give the same number. Test it with
# non-overlapping 5-day and 21-day log returns (which are just sums of daily log returns):


# %%
def annualised_vol_from_horizon(log_ret: pd.DataFrame, horizon: int) -> pd.Series:
    blocks = np.arange(len(log_ret)) // horizon
    summed = log_ret.groupby(blocks).sum().iloc[:-1]  # drop the incomplete last block
    return summed.std() * np.sqrt(TRADING_DAYS / horizon)


scaling = pd.DataFrame({f"{h}-day": annualised_vol_from_horizon(r, h) for h in (1, 5, 21)})
scaling["ratio 21d / 1d"] = scaling["21-day"] / scaling["1-day"]
scaling

# %% [markdown]
# The $\sqrt{T}$ rule is a first approximation, not a law. The columns are the same order of
# magnitude, but for most assets the monthly-based figure is 10–25% *lower* than the
# daily-based one. If returns are correlated from day to day, the variance of a sum picks up
# covariance terms:
#
# $$\operatorname{Var}\Big(\sum_{t=1}^{T} r_t\Big) = T\sigma^2\Big(1 + 2\sum_{k=1}^{T-1}\big(1 - \tfrac{k}{T}\big)\rho_k\Big),$$
#
# where $\rho_k$ is the correlation between returns $k$ days apart. Negative $\rho_k$ (a big
# down day tends to be followed by a partial rebound) makes long-horizon variance grow
# *slower* than $T$. The lag-1 autocorrelation is indeed negative for every ticker here:

# %%
r.apply(lambda s: s.autocorr(lag=1)).to_frame("lag-1 autocorrelation").T

# %% [markdown]
# With only about 180 monthly observations each ratio has a standard error of 5% or more, so
# don't over-read a single ratio; the consistent sign across assets is the more robust
# signal. Comparing variances across horizons in this way is the **variance-ratio test**
# (Lo and MacKinlay, 1988). For stat arb, the point is that annualised volatility depends on
# the horizon you measure it at, and mean reversion is exactly what makes it fall.
#
# ### 4d. Fat tails
#
# Standardise SPY's daily log returns to zero mean and unit variance and compare their
# histogram with the standard Gaussian. The log scale on the y-axis makes the tails visible.

# %%
z = (r["SPY"] - r["SPY"].mean()) / r["SPY"].std()

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
bins = np.linspace(-12, 12, 121)
axes[0].hist(z, bins=bins, density=True, alpha=0.6, label="SPY daily, standardised")
axes[0].plot(bins, stats.norm.pdf(bins), "C3", label="N(0, 1)")
axes[0].set_yscale("log")
axes[0].set_ylim(1e-5, 1)
axes[0].set_xlabel("z (standard deviations)")
axes[0].set_ylabel("density (log scale)")
axes[0].legend()
axes[0].set_title("Histogram vs Gaussian")

stats.probplot(z, dist="norm", plot=axes[1])
axes[1].get_lines()[0].set_markersize(2)
axes[1].set_title("QQ-plot vs Gaussian")
axes[1].set_xlabel("Gaussian quantile")
axes[1].set_ylabel("SPY quantile")
fig.tight_layout()

# %% [markdown]
# **Reading a QQ-plot.** Each point pairs a quantile of the data with the same quantile of
# the Gaussian. A Gaussian sample lies on the straight line. Here the ends bend away: the
# data's extreme quantiles are much further out than the Gaussian's. That is what **fat
# tails** (excess kurtosis) look like. The histogram says the same thing: the centre is more
# peaked and the tails far heavier than the red curve.
#
# Why it matters for stat arb: a long/short book is hedged against *typical* market moves,
# but on a 6- or 10-sigma day correlations change, hedges break, and losses that a Gaussian
# model calls "once in the age of the universe" happen every few years.
#
# ## 5. Co-movement: correlations and beta
#
# Stat arb exploits assets that move together. The correlation matrix of daily returns is a
# first look:

# %%
corr = R.corr()

fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(corr, vmin=0, vmax=1, cmap="viridis")
ax.set_xticks(range(len(corr)), corr.columns, rotation=45)
ax.set_yticks(range(len(corr)), corr.index)
ax.grid(False)
for i in range(len(corr)):
    for j in range(len(corr)):
        value = corr.iloc[i, j]
        colour = "k" if value > 0.7 else "w"
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7, color=colour)
fig.colorbar(im, ax=ax, shrink=0.8)
ax.set_title("Correlation of daily returns, 2010-2024")
fig.tight_layout()

# %% [markdown]
# - Every correlation is positive: all stocks share a common **market** component.
# - Blocks appear by sector: XOM, CVX and XLE correlate around 0.8–0.9; KO, PEP and XLP form
#   another block. Those blocks are where pairs come from.
#
# **Beta** measures each asset's sensitivity to the market: the slope of a regression of its
# return on SPY's return, $\beta_i = \operatorname{Cov}(R_i, R_m) / \operatorname{Var}(R_m)$.

# %%
beta = R.cov()["SPY"] / R["SPY"].var()
beta.drop("SPY").sort_values().to_frame("beta vs SPY").T

# %% [markdown]
# A long position of one dollar in XOM and a short position of one dollar in KO is
# **dollar-neutral** (net dollars zero), but its market exposure is $\beta_{XOM} - \beta_{KO}$,
# not zero. Being **beta-neutral** requires sizing the legs by their betas. Stat arb
# usually aims for (approximately) both, so that the P&L comes from the *relative* move of
# the legs and not from the market's direction.

# %%
print(f"net beta of +1 XOM / -1 KO: {beta['XOM'] - beta['KO']:+.2f}")
print(f"short KO needed per 1 of XOM for beta-neutrality: {beta['XOM'] / beta['KO']:.2f}")

# %% [markdown]
# ## 6. Universes and point-in-time S&P 500 membership
#
# The rest of this notebook uses a ten-year window, 2016-2025.
#
# A **universe** is the set of assets a strategy is allowed to trade. Choosing it is the
# first place bias creeps in: "the S&P 500" today is not the S&P 500 of 2016.
#
# We rebuild historical membership from two Wikipedia pages, pinned to fixed revisions so the
# result is reproducible: today's constituent list and the table of historical changes.

# %%
START, END = "2016-01-01", "2025-12-31"  # ten years
current, changes = universe.load_sp500_tables()
print(f"current members: {len(current)}   recorded changes: {len(changes)}")
print(f"changes table covers {changes['date'].min().date()} to {changes['date'].max().date()}")
changes.head(8)

# %% [markdown]
# Each change row adds a ticker, removes one, or both. To get the members on a past date,
# `universe.members_asof` starts from today's list and *undoes* every later change (drop what
# was added, restore what was removed).
#
# The index has about 500 companies (503 tickers today, since some companies have two share
# classes). If the changes table were complete, the reconstructed count would stay near 503
# all the way back. It doesn't:

# %%
years = pd.date_range("1990-01-01", "2026-01-01", freq="YS")
counts = pd.Series(
    [len(universe.sp500_members_asof(d, current, changes)) for d in years], index=years
)
per_year = changes.groupby(changes["date"].dt.year).size().reindex(range(1990, 2027), fill_value=0)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
counts.plot(ax=axes[0], marker=".")
axes[0].axhline(503, color="k", ls="--", lw=0.8, label="today: 503")
axes[0].set_title("Reconstructed number of members")
axes[0].legend()
axes[1].bar(per_year.index, per_year.to_numpy(), width=0.8)
axes[1].set_title("Recorded changes per year")
fig.tight_layout()

# %% [markdown]
# The count drifts upwards going back (to about 516 before 2007), and the table records only
# a handful of changes a year before about 2008, when the true turnover was 20–30 names a
# year. Some removals were recorded without the matching addition. The reconstruction is good for the
# last decade (within about 1%) and increasingly unreliable before that. **Free data limits
# how far back point-in-time work can go**; that is why professional point-in-time databases
# are expensive.
#
# How different is the index today from ten years ago?

# %%
today = pd.Timestamp("2026-11-12")
then = set(universe.sp500_members_asof(today - pd.DateOffset(years=10), current, changes))
now = set(current["ticker"])
print(f"members today that were not members ten years ago: {len(now - then)}")
print(f"members ten years ago that are gone today:          {len(then - now)}")


def reason_type(text: str) -> str:
    text = str(text).lower()
    if "acqui" in text or "merg" in text:
        return "acquired / merged"
    if "spin" in text:
        return "spin-off"
    if "market cap" in text:
        return "market cap change"
    return "other"


recent = changes[changes["date"] >= today - pd.DateOffset(years=10)]
recent["reason"].map(reason_type).value_counts().to_frame("changes in last 10 years")

# %% [markdown]
# About 30% of today's index wasn't in it ten years ago. Companies leave because they are
# acquired, shrink (market cap falls below the threshold) or go bankrupt; they join because
# they have grown. Any study that starts from today's list silently selects the winners.
#
# The project's three universes (defined in `statarb.universe`):

# %%
print("U1, ETFs and classic pairs:", universe.U1)
print("U2, LARGE_CAP_100 (first 12):", universe.LARGE_CAP_100[:12], "...")
print("U3, current S&P 500:", len(current), "tickers, optionally filtered point-in-time")

# %% [markdown]
# ## 7. Survivorship bias
#
# ### 7a. Simulation: a selection effect with a known answer
#
# Simulate 2,000 stocks for ten years as driftless geometric random walks: each stock's
# *expected* price at any future date equals today's price, so the true expected return is
# zero. A stock that falls below 20% of its starting price is **delisted** (think bankruptcy)
# and its price is frozen there. Then compare the average return of all stocks with the
# average over the survivors, which is what a database of "stocks that exist today" contains.

# %%
rng = np.random.default_rng(7)
n_stocks, n_days, vol = 2000, 10 * TRADING_DAYS, 0.35
sigma = vol / np.sqrt(TRADING_DAYS)
log_paths = np.cumsum(rng.normal(-(sigma**2) / 2, sigma, (n_days, n_stocks)), axis=0)
paths = np.exp(log_paths)

below = paths < 0.2
delist_day = np.where(below.any(axis=0), below.argmax(axis=0), n_days)
for j in np.flatnonzero(delist_day < n_days):
    paths[delist_day[j] :, j] = paths[delist_day[j], j]
survived = delist_day == n_days

final = pd.Series(paths[-1])
sim = pd.DataFrame(
    {
        "stocks": [n_stocks, survived.sum()],
        "mean final value (start = 1)": [final.mean(), final[survived].mean()],
        "annualised return": [final.mean() ** 0.1 - 1, final[survived].mean() ** 0.1 - 1],
    },
    index=["all stocks", "survivors only"],
)
print(f"delisted: {1 - survived.mean():.0%} of stocks")
sim

# %% [markdown]
# The truth is about 0% a year. The survivors show about +3% a year, purely because the
# losers were removed from the sample.
#
# *Physics analogy:* Malmquist bias. A flux-limited survey of stars sees only those bright
# enough to detect, so the average luminosity of the sample overstates the population's.
# A detector that only counts particles that reach it is biased the same way.
#
# ### 7b. Real data: today's members vs point-in-time members
#
# Now the S&P 500 over 2016–2025. Download every ticker that was a member at any month-start in
# the window, plus today's members.

# %%
months = pd.date_range(START, END, freq="MS")
monthly = universe.membership_matrix(months, current["ticker"], changes)
tickers = sorted(set(monthly.columns) | now)

bars, failed = {}, []
for t in tickers:
    try:
        bars[t] = data.load_bars(t, START, END)
    except ValueError:
        failed.append(t)

print(f"{len(tickers)} tickers needed, {len(bars)} downloaded, {len(failed)} returned no data")
print("examples of missing tickers:", failed[:15])

# %% [markdown]
# A sixth of the tickers return nothing: mostly companies that were acquired (ATVI, AET,
# ALXN) or went bust (BBBY). Yahoo, like most free sources, drops delisted securities. That
# gap *is* the survivorship problem in the data itself. (The three current members with no
# data, FDXF, HONA and VYLR, are 2026 spin-offs with no history in our window.)
#
# Build two equal-weight portfolios, both rebalanced daily, from the adjusted closes:
#
# - **Today's members:** the 503 current tickers, held over the whole decade.
# - **Point-in-time:** on each day, the tickers that were members at the *previous* close
#   (the t+1 rule) and have data.
#
# As a reality check, add RSP, the actual S&P 500 equal-weight ETF. It held the real
# point-in-time members, including the ones that later collapsed, and charges a 0.2% fee.

# %%
adj = data.clean_prices(pd.DataFrame({t: b["adj_close"] for t, b in bars.items()}))
R = returns.simple_returns(adj)

daily_members = universe.membership_matrix(adj.index, current["ticker"], changes)
held = daily_members.shift(1, fill_value=False).reindex(
    index=R.index, columns=R.columns, fill_value=False
)
rsp = returns.simple_returns(data.load_prices("RSP", START, END)["RSP"])

portfolios = pd.DataFrame(
    {
        "today's members": R[[t for t in current["ticker"] if t in R]].mean(axis=1),
        "point-in-time": R.where(held).mean(axis=1),
        "RSP (real ETF)": rsp,
    }
).dropna()

growth = (1 + portfolios).cumprod()
cagr = growth.iloc[-1] ** (TRADING_DAYS / len(growth)) - 1
coverage = (held & R.notna()).sum(axis=1) / daily_members.shift(1).sum(axis=1).loc[R.index]

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
growth.plot(ax=axes[0], logy=True)
for axis in (axes[0].yaxis.set_major_formatter, axes[0].yaxis.set_minor_formatter):
    axis(plt.FuncFormatter(lambda v, _: f"{v:g}"))
axes[0].set_title("Growth of 1, equal-weight S&P 500 portfolios (log scale)")
coverage.astype(float).plot(ax=axes[1])
axes[1].set_title("Share of point-in-time members with Yahoo data")
axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
fig.tight_layout()
cagr.to_frame("annualised (compound) return").style.format("{:.1%}")

# %% [markdown]
# The ordering is the lesson:
#
# - **Today's members** beat the real index by about 6 percentage points a year. Nobody could
#   have bought this portfolio in 2016: it is chosen with knowledge of 2026.
# - **Point-in-time** membership removes most of the gap, but not all. Early in the window
#   only about 80% of the members have data. The missing fifth are exactly the companies that
#   later disappeared, often after falling a long way.
# - **RSP** is the honest number (minus a small fee and differences in rebalancing).
#
# Survivorship bias is a form of look-ahead: the universe was chosen using information from
# the future.
#
# ### 7c. Recycled tickers
#
# Exchanges reuse tickers. Asking Yahoo for an old ticker can silently return a *different
# company*. A simple check: did a ticker's price history start only after its S&P 500
# membership ended?

# %%
report = data.sanity_report(adj)
# end of the last month in which the ticker was a member
last_member_month = monthly.iloc[::-1].idxmax() + pd.offsets.MonthEnd(1)
recycled = [
    t
    for t in monthly.columns
    if t in report.index
    and not monthly[t].iloc[-1]
    and report.loc[t, "first_date"] > last_member_month[t]
]
report.loc[recycled, ["first_date", "last_date", "max_abs_return"]].assign(
    member_until=last_member_month[recycled].dt.date
)

# %% [markdown]
# None of these price histories overlaps the time the ticker spent in the index: they
# belong to later securities that reuse the symbol. STI was SunTrust Banks (merged into
# Truist in 2019); today's STI is an unrelated small stock with daily moves of +290%. SE was
# Spectra Energy; on Yahoo it is now Sea Ltd. ADT was ADT Corp, taken private in 2016; the
# ADT on Yahoo is ADT Inc, which listed in 2018. Our point-in-time portfolio is
# safe only because it holds a ticker *while it is a member*, and these histories start after
# that. A careless "download all tickers ever in the index" study would mix them in.
#
# ## 8. Look-ahead bias
#
# **Look-ahead bias** means a decision uses information that wasn't available when it was
# made. The project rule: a signal computed with data up to day $t$ is traded at day $t+1$.
#
# ### 8a. The blatant version: trading at the price you used to decide
#
# Rule: go long SPY after an up day and short after a down day. The signal uses day $t$'s
# close. Trading it at day $t$'s close (earning day $t$'s return) is impossible; the honest
# version earns day $t+1$'s return.

# %%
spy = returns.simple_returns(data.load_prices("SPY", START, END)["SPY"])
signal = np.sign(spy)


def sharpe(pnl: pd.Series) -> float:
    return pnl.mean() / pnl.std() * np.sqrt(TRADING_DAYS)


print(f"same-day (look-ahead): Sharpe {sharpe(signal * spy):6.2f}")
print(f"next-day (honest):     Sharpe {sharpe(signal.shift(1) * spy):6.2f}")

# %% [markdown]
# The look-ahead version earns $|R_t|$ every day, a Sharpe ratio no real strategy has ever
# had. Real bugs are rarely this obvious.
#
# ### 8b. The subtle version: normalising with the full sample
#
# A common pattern: standardise a price series, $z_t = (x_t - \bar x)/s_x$, and bet on
# reversion (short when $z_t \gt 0$, long when $z_t \lt 0$). If $\bar x$ and $s_x$ come from the
# *whole sample*, $z_t$ knows where the series will spend its future.
#
# Test it on pure random walks, which are unpredictable by construction. Both versions below
# trade with the correct one-day lag; the only difference is the normalisation.

# %%
walks = pd.DataFrame(np.cumsum(rng.normal(0, 1, (1000, 1000)), axis=0))
next_change = walks.diff().shift(-1)  # x_{t+1} - x_t, earned by the position held at t

leaky = -(walks - walks.mean()) / walks.std()
causal = -(walks - walks.expanding(20).mean()) / walks.expanding(20).std()

sr = pd.DataFrame(
    {
        "full-sample z (leaky)": (leaky * next_change).mean() / (leaky * next_change).std(),
        "expanding z (causal)": (causal * next_change).mean() / (causal * next_change).std(),
    }
) * np.sqrt(TRADING_DAYS)

fig, ax = plt.subplots(figsize=(8, 3.5))
sr.plot.hist(bins=50, alpha=0.6, ax=ax)
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("annualised Sharpe ratio on a random walk")
ax.set_title("Mean-reversion 'strategy' on 1,000 random walks")
fig.tight_layout()
sr.agg(["mean", lambda s: (s > 0).mean()]).set_axis(["mean Sharpe", "share > 0"])

# %% [markdown]
# The leaky version "works" on 96% of pure random walks. Nothing about the strategy is
# wrong except that $\bar x$ was computed with future data. The same leak happens with
# hedge ratios or thresholds fitted on the whole sample, the very thing pairs trading does.
#
# ### 8c. Catching look-ahead automatically
#
# `checks.lookahead_violations` runs the **truncation test**: compute the signal on the full
# history and on the history cut at day $t$. For a causal signal, values up to $t$ must be
# identical. It is cheap, generic, and will be run on every signal in this project.

# %%
path = walks[0].set_axis(pd.bdate_range(START, periods=len(walks)))
for name, fn in {
    "full-sample z-score": lambda x: (x - x.mean()) / x.std(),
    "expanding z-score": lambda x: (x - x.expanding(20).mean()) / x.expanding(20).std(),
    "rolling 20-day mean": lambda x: x.rolling(20).mean(),
    "centred rolling mean": lambda x: x.rolling(21, center=True).mean(),
}.items():
    found = checks.lookahead_violations(fn, path)
    print(f"{name:22s} {'LOOK-AHEAD' if found else 'ok'}")

# %% [markdown]
# A real example from writing this module: the first version of `data.clean_prices` only
# forward-filled gaps *between* two prices (pandas' `limit_area="inside"`). The truncation test
# failed. Deciding whether a gap is "between two prices" requires knowing a later price
# exists, and on the day a price goes missing you can't know whether the stock will trade
# again. The fix is a plain forward-fill with a limit.
#
# ## 9. Trading calendars, missing data and stale prices
#
# ### 9a. Different calendars
#
# Exchanges have different holidays. Put the S&P 500 (via SPY), Japan's Nikkei 225 and the
# UK's FTSE 100 on one date index:

# %%
world = data.load_prices(["SPY", "^N225", "^FTSE"], START, END)
print("missing values per column (raw):")
print(world.isna().sum().to_string())
world[world.isna().any(axis=1)].head(6)

# %% [markdown]
# Martin Luther King Day (third Monday in January) closes New York but not Tokyo or London;
# Good Friday closes London and New York but not Tokyo. `data.clean_prices` drops dates when
# nothing traded and forward-fills short gaps (at most 3 days by default):

# %%
world_clean = data.clean_prices(world, max_ffill=3)
print(world_clean.isna().sum().to_string())

# %% [markdown]
# Japan's Golden Week holidays can exceed three trading days, so a few Nikkei gaps stay
# missing. That's deliberate: a long forward-fill invents a flat price, i.e. a run of fake
# zero returns, which lowers measured volatility and can fake mean reversion.
#
# ### 9b. Same date is not same time
#
# Tokyo closes about 14 hours before New York. A "daily return" dated $t$ covers different
# hours in each market, so information that hits New York on day $t$ reaches Tokyo's price on
# day $t+1$:

# %%
wr = returns.log_returns(world_clean)
lagged = pd.DataFrame(
    {
        "same date": [wr["SPY"].corr(wr[c]) for c in ("^N225", "^FTSE")],
        "SPY day t vs index day t+1": [wr["SPY"].corr(wr[c].shift(-1)) for c in ("^N225", "^FTSE")],
    },
    index=["Nikkei 225", "FTSE 100"],
)
lagged

# %% [markdown]
# Measured on the same date, the Nikkei looks only weakly related to the US market; with a
# one-day offset the correlation more than doubles. This is **nonsynchronous trading**. It
# makes "SPY today predicts the Nikkei tomorrow" look like a trading signal, but by Tokyo's
# next open the information is already in the price, so you cannot trade at the stale close.
# London overlaps New York for a few hours, so its same-date correlation is high.
#
# ### 9c. Stale prices
#
# A **stale price** is one that didn't come from a trade that day. A run of identical prices
# with zero volume is the signature. `sanity_report` counts both. Amcor (AMCR) joined the US
# market in 2019; Yahoo shows an earlier history built from a thinly traded listing:

# %%
volume = pd.DataFrame({t: b["volume"] for t, b in bars.items()})
amcr = data.sanity_report(adj[["AMCR", "KO"]], volume=volume)
display_cols = ["first_date", "n_prices", "longest_flat_run", "zero_volume_days"]
print(amcr[display_cols].to_string())

fig, ax = plt.subplots(figsize=(9, 3))
adj.loc[:"2019-12-31", "AMCR"].plot(ax=ax, drawstyle="steps-post")
ax.set_title("AMCR adjusted close before its 2019 US listing: long flat stretches")
fig.tight_layout()

# %% [markdown]
# ## 10. Sanity checks: what does a 50% daily move mean?
#
# Run the report over the whole S&P 500 download and list every daily move beyond ±50%:

# %%
full_report = data.sanity_report(adj, volume=volume)
flags = data.flag_returns(adj, threshold=0.5)
print(
    f"tickers checked: {len(full_report)};  moves beyond 50%: {len(flags)} in {flags['ticker'].nunique()} tickers"
)
flags.head(15)

# %% [markdown]
# Each flag needs an explanation before the data is trusted. Typical causes, all present
# here:
#
# - **Real events:** GameStop's January 2021 short squeeze (GME), PG&E's 2019 bankruptcy
#   filing (PCG), and, further down the list, the oil crash of 9 March 2020 (APA, OXY, TRGP).
# - **A different company under a recycled ticker:** STI (Section 7c).
# - **A bad corporate-action adjustment:** DHR, below.
#
# Danaher spun off Fortive on 1 July 2016. Yahoo recorded the spin-off as *both* a 24.56
# "dividend" and a 1.319 "split" on the same day, adjusting twice:

# %%
bars["DHR"].loc["2016-06-29":"2016-07-07", ["close", "adj_close", "dividends", "splits"]]

# %%
print(
    f"DHR return on 2016-07-05 from close:     {bars['DHR']['close'].pct_change()['2016-07-05']:+.1%}"
)
print(
    f"DHR return on 2016-07-05 from adj_close: {bars['DHR']['adj_close'].pct_change()['2016-07-05']:+.1%}"
)

# %% [markdown]
# The raw close rose 3.6% that day; the adjusted close shows +61%. Every DHR price before
# July 2016 in `adj_close` is wrong by a factor of about 1.5, and any backtest holding DHR
# through that date books a fake 61% gain. Spin-offs, mergers paid in shares, and special
# dividends are where vendor adjustments most often break.
#
# **Yahoo quirks to remember** (also in the lecture notes): history is revised without
# notice; delisted tickers vanish; tickers are recycled; spin-offs are often mis-adjusted;
# pre-listing histories can be stale; occasional bad ticks. Hence: cache with a download date,
# run `sanity_report` and `flag_returns` on every new universe, and explain every flag.
#

# %% [markdown]
# ## 11. Exercises
#
# Do these in the empty cells below, then write the answers in your own words in the
# interview section of the lecture notes.
#
# 1. **Volatility drag.** Show numerically that the sum of SPY's daily log returns equals the
#    log of total growth, and that the average *simple* return overstates the growth rate.
#    Compare the gap with $\sigma^2/2$ (arithmetic mean minus geometric mean).
# 2. **Counting tail events.** Estimate the excess kurtosis of SPY's daily returns. How many
#    days beyond 4 standard deviations would a Gaussian predict over these 15 years, and how
#    many occurred? (Hint: `scipy.stats.norm.sf`.)
# 3. **A first spread.** Build a portfolio that is one dollar long KO and one dollar short
#    PEP (rebalanced daily) and plot its cumulative P&L next to each leg. How do the
#    volatility and the market beta of the spread compare with each leg's?
# 4. **No-look-ahead test.** Read `statarb/checks.py` and `tests/test_checks.py`. Write a
#    signal with a subtle leak of your own (for example, a z-score using a rolling window
#    with `center=True`, or prices cleaned with `bfill`) and confirm the truncation test
#    catches it. Explain in one paragraph why "shifting or changing future data must not change
#    past signals" is equivalent to the truncation test.
# 5. **A ticker change and a delisting.** Find one ticker change (e.g. FB to META) and one
#    delisting in U2's history. For each, describe exactly how it would corrupt a naive
#    backtest.
# 6. **Short histories.** Quantify the missing data for XLRE and XLC (launched 2015 and
#    2018). Decide, and write down, how the project handles assets with short histories.

# %%
# Exercise 1


# %%
# Exercise 2


# %%
# Exercise 3


# %%
# Exercise 4


# %%
# Exercise 5


# %%
# Exercise 6
