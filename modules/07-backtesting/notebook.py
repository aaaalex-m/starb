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
# # Module 6: Honest backtesting
#
# This notebook is Module 6, the conclusion of the course. The folder is `07-backtesting`
# because Module 1 spans two folders, so folder numbers run one ahead of module numbers
# from Module 2 on.
#
# The earlier modules built three pair-trading rules and reported them before costs. This
# module builds a backtester that obeys the timing rule, measures a result with an error
# bar, subtracts trading costs and the fee to borrow the short leg, and then re-runs the
# three rules walk-forward. The last step is to say what those numbers mean.
#
# - **Step 1.** A backtester with the t to t+1 timing rule
# - **Step 2.** Sharpe ratio, its standard error, drawdown, turnover
# - **Step 3.** Transaction costs and borrow on the short leg
# - **Step 4.** Walk-forward against a fit on the whole sample
# - **Step 5.** Multiple testing
# - **Step 6.** The three earlier strategies, walk-forward and after costs
# - **Step 7.** Exercises
#
# Lecture notes: [`lecture.md`](lecture.md). New code: `statarb.backtest`, `statarb.metrics`,
# `statarb.costs`, `statarb.validation`.

# %%
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

from statarb import data, returns, universe
from statarb.backtest import apply_costs, combine_pair_weights, pair_weights, run
from statarb.coint import engle_granger
from statarb.costs import borrow_costs, break_even_bps, linear_costs
from statarb.metrics import drawdown_series, summary, turnover
from statarb.ou import fit_ou
from statarb.pairs import distance
from statarb.selection import candidate_pairs, kmeans_clusters, pca_features
from statarb.signals import threshold_positions
from statarb.simulate import cointegrated_pair
from statarb.validation import benjamini_hochberg, bonferroni, deflated_sharpe, walk_forward

logging.getLogger("yfinance").setLevel(logging.CRITICAL)
pd.set_option("display.precision", 3)
pd.set_option("display.max_rows", 30)
plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3})

FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

TRADE_BPS = 5.0
BORROW_BPS = 50.0


def save(fig, name: str) -> None:
    fig.savefig(FIG_DIR / name, dpi=150, bbox_inches="tight")


def report(daily: pd.Series) -> pd.Series:
    out = summary(daily)
    return pd.Series(
        {
            "ann. return": out.ann_return,
            "ann. volatility": out.ann_volatility,
            "Sharpe": out.sharpe,
            "Sharpe SE": out.sharpe_se,
            "max drawdown": out.max_drawdown,
            "years": out.years,
        }
    )


def net_returns(
    weights: pd.DataFrame, prices: pd.DataFrame, trade_bps=TRADE_BPS, borrow_bps=BORROW_BPS
):
    asset_returns = returns.simple_returns(prices).reindex(weights.index).fillna(0.0)
    result = run(weights.fillna(0.0), asset_returns, lag=1)
    trade = linear_costs(result.turnover, trade_bps)
    borrow = borrow_costs(result.short_exposure, borrow_bps)
    net = apply_costs(result, trade, borrow)
    return result, net


# %% [markdown]
# ## Step 1. Hold yesterday's weights, earn today's return
#
# A **backtest** is a simulation of a trading rule on historical data. The project rule is
# that a weight chosen with data up to the close of day $t$ is held from day $t+1$. The
# backtester takes a table of target weights and a table of simple returns, shifts the
# weights by one day, and adds up weight times return.
#
# The check is a simulated pair whose gap is pulled back, so the rule has something real
# to trade. `lag=1` is the project rule. `lag=0` fills at the same close that produced the
# signal.

# %%
pair = cointegrated_pair(800, beta=1.0, phi=0.85, sigma=0.8, sigma_x=1.0, alpha=0.0, x0=40, seed=11)
prices_sim = pd.DataFrame(
    {"Y": pair.y, "X": pair.x},
    index=pd.bdate_range("2018-01-01", periods=800),
)
# Prices from the simulator can be negative; shift both legs into positive territory.
prices_sim = prices_sim - prices_sim.min().min() + 10.0
spread = prices_sim["Y"] - prices_sim["X"]
z = (spread - spread.expanding(60).mean()) / spread.expanding(60).std()
position = threshold_positions(z, entry=2.0, exit=0.0)
weights = pair_weights(position, "Y", "X")
asset_returns = returns.simple_returns(prices_sim)

honest = run(weights, asset_returns, lag=1)
cheat = run(weights, asset_returns, lag=0)
print("lag=1 (project rule)")
print(report(honest.returns).to_string())
print("lag=0 (same close as the signal)")
print(report(cheat.returns).to_string())
print("first five held weights, lag=1:")
print(honest.held_weights.head().to_string())
print(
    "accounting identity, max abs gap",
    float((honest.returns - (honest.held_weights * asset_returns).sum(axis=1)).abs().max()),
)

# %%
fig, ax = plt.subplots(figsize=(8.5, 3.6))
(1 + honest.returns).cumprod().plot(ax=ax, color="C0", lw=1.2, label="lag=1, project rule")
(1 + cheat.returns).cumprod().plot(ax=ax, color="C3", lw=1.2, label="lag=0, same close")
ax.set_ylabel("growth of one dollar")
ax.set_title("Simulated pair: timing changes the backtest")
ax.legend(fontsize=8)
fig.tight_layout()
save(fig, "timing-rule.png")

# %% [markdown]
# **What it means:** the two curves are not the same experiment. `lag=0` uses today's close
# both to decide and to fill, so the position is credited with the move that produced the
# signal. For a mean-reversion rule that move is the divergence itself, which is why the
# same-close curve can look worse rather than better. The project rule waits for the next
# day's return. The accounting identity holds to numerical noise: portfolio return equals
# held weights times asset returns.

# %% [markdown]
# ## Step 2. Read the Sharpe ratio with its error bar
#
# The **Sharpe ratio** is the average return divided by its standard deviation, annualised.
# Earlier modules quoted it as a rough signal-to-noise number. A Sharpe ratio estimated
# from a finite sample has an error bar. Over $Y$ years, if daily returns were independent,
# that error bar is about $1/\sqrt{Y}$ when the Sharpe ratio itself is near zero.
#
# **Drawdown** is the decline from a peak of the wealth curve to a later trough.
# **Turnover** is how many dollars the book trades, per dollar of capital.

# %%
print(report(honest.returns).to_string())
print(f"annual turnover {turnover(honest.turnover):.1f}")
print(f"mean gross exposure {honest.gross_exposure.mean():.2f}")

# %%
fig, axes = plt.subplots(2, 1, figsize=(8.5, 5.2), sharex=True)
wealth = (1 + honest.returns).cumprod()
wealth.plot(ax=axes[0], color="C0", lw=1.2)
axes[0].set_ylabel("wealth")
axes[0].set_title("Simulated pair, lag=1, before costs")
drawdown_series(honest.returns).plot(ax=axes[1], color="C3", lw=1.0)
axes[1].set_ylabel("drawdown")
fig.tight_layout()
save(fig, "metrics-drawdown.png")

# %% [markdown]
# **What it means:** the Sharpe ratio of this simulated book is large because the gap was
# planted to mean-revert. The standard error is the width of the noise around that
# estimate. Drawdown is the worst peak-to-trough loss a holder would have sat through.
# Turnover is the raw material of the cost calculation in the next step.

# %% [markdown]
# ## Step 3. Subtract trading costs and the borrow fee
#
# A **transaction cost** is what you pay to trade: the bid-ask gap, commission, and the
# rest. Here it is a linear charge in **basis points** on every dollar traded. Opening one
# dollar long and one dollar short trades two dollars.
#
# A **borrow fee** is what the lender charges to keep a short position open. It is an
# annual rate on the short notional, taken once per trading day.
#
# The **break-even cost** is the trading cost, in basis points, that drives the average
# net return to zero, with the borrow fee held fixed.

# %%
rows = []
for bps in [0, 2, 5, 10, 20, 40]:
    trade = linear_costs(honest.turnover, bps)
    borrow = borrow_costs(honest.short_exposure, BORROW_BPS)
    net = apply_costs(honest, trade, borrow)
    rows.append({"trade bp": bps, **report(net).to_dict()})
cost_table = pd.DataFrame(rows)
print(cost_table.to_string(index=False))
print(
    "break-even trade cost, borrow held at 50 bp/year:",
    break_even_bps(
        honest.returns,
        honest.turnover,
        honest.short_exposure,
        borrow_bps=BORROW_BPS,
        grid=range(0, 501),
    ),
)

# %%
fig, ax = plt.subplots(figsize=(6.2, 3.6))
ax.plot(cost_table["trade bp"], cost_table["Sharpe"], marker="o", color="C0")
ax.axhline(0, color="0.4", lw=0.8)
ax.set_xlabel("trading cost (bp per dollar traded)")
ax.set_ylabel("Sharpe ratio after costs")
ax.set_title("Simulated pair: Sharpe ratio against trading cost")
fig.tight_layout()
save(fig, "cost-sweep.png")

# %% [markdown]
# **What it means:** costs come out of the mean and barely change the volatility, so the
# Sharpe ratio falls as the cost rises. A rule that looks acceptable before costs can
# cross zero at a cost a real desk would actually pay. The rest of this notebook uses
# 5 bp per dollar traded and 50 bp a year to borrow the short leg. Those are teaching
# assumptions for liquid US names, not measurements.

# %% [markdown]
# ## Step 4. Fit on the past, trade the next window
#
# **Walk-forward** evaluation splits the sample into a formation window and a later
# trading window, then rolls forward. Pair choice, hedge ratios and thresholds are frozen
# on the formation window. The trading window is not used to choose them.
#
# The contrast is an **in-sample** fit: choose the pairs and the spread scale on the whole
# sample, then trade that same sample. That uses the future.

# %%
rng = np.random.default_rng(4)
n_days, n_names = 1200, 8
shocks = rng.normal(0.0, 0.01, size=(n_days, n_names))
# Four genuine pairs: shared trend plus a mean-reverting gap. Names 0-1, 2-3, 4-5, 6-7.
log_px = np.zeros((n_days, n_names))
for g in range(4):
    trend = np.cumsum(rng.normal(0.0002, 0.012, n_days))
    gap = np.zeros(n_days)
    for t in range(1, n_days):
        gap[t] = 0.9 * gap[t - 1] + rng.normal(0.0, 0.008)
    log_px[:, 2 * g] = trend + gap / 2
    log_px[:, 2 * g + 1] = trend - gap / 2
# Mix in a little independent noise so the pairs are not identical.
log_px += shocks * 0.15
sim_universe = pd.DataFrame(
    50 * np.exp(log_px),
    index=pd.bdate_range("2016-01-01", periods=n_days),
    columns=[f"S{i}" for i in range(n_names)],
)


def distance_book(prices: pd.DataFrame, formation: int, trading: int, n_pairs: int) -> pd.DataFrame:
    book = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    for form_idx, trade_idx in walk_forward(prices.index, formation, trading):
        form = prices.loc[form_idx]
        trade = prices.loc[trade_idx]
        selected = distance.select_pairs(form, n_pairs)
        frames = []
        for a, b, _ssd in selected.itertuples(index=False):
            sigma = float(distance.spread(form, a, b).std(ddof=1))
            z_win = distance.spread(trade, a, b) / sigma
            position = threshold_positions(z_win, 2.0, 0.0)
            frames.append(pair_weights(position, a, b))
        if frames:
            combined = combine_pair_weights(frames)
            book.loc[combined.index, combined.columns] = combined
    return book


def insample_distance_book(prices: pd.DataFrame, n_pairs: int) -> pd.DataFrame:
    selected = distance.select_pairs(prices, n_pairs)
    frames = []
    for a, b, _ssd in selected.itertuples(index=False):
        sigma = float(distance.spread(prices, a, b).std(ddof=1))
        z_win = distance.spread(prices, a, b) / sigma
        position = threshold_positions(z_win, 2.0, 0.0)
        frames.append(pair_weights(position, a, b))
    return combine_pair_weights(frames)


wf_w = distance_book(sim_universe, formation=252, trading=126, n_pairs=4)
is_w = insample_distance_book(sim_universe, n_pairs=4)
wf_res, wf_net = net_returns(wf_w, sim_universe)
is_res, is_net = net_returns(is_w, sim_universe)
print("walk-forward, after costs")
print(report(wf_net.loc[wf_net.index[252:]]).to_string())
print("in-sample, after costs")
print(report(is_net).to_string())

# %%
fig, ax = plt.subplots(figsize=(8.5, 3.6))
(1 + wf_net.loc[wf_net.index[252:]]).cumprod().plot(ax=ax, color="C0", lw=1.2, label="walk-forward")
(1 + is_net).cumprod().plot(ax=ax, color="C3", lw=1.2, label="in-sample, whole-sample fit")
ax.set_ylabel("growth of one dollar")
ax.set_title("Simulated universe: walk-forward against an in-sample fit")
ax.legend(fontsize=8)
fig.tight_layout()
save(fig, "walk-forward-vs-insample.png")

# %% [markdown]
# **What it means:** the in-sample curve is allowed to pick the pairs that happened to
# stay close over the whole sample, including the years it then trades. Walk-forward
# chooses on the past two years and trades the next six months. One split of the sample
# into "train" and "test" is not enough either: a single lucky test window can still
# flatter the rule. Rolling the split is what makes the later years a sequence of
# out-of-sample checks.

# %% [markdown]
# ## Step 5. Count the tests before trusting a pass
#
# A 5% test on pure noise rejects about 5% of the time. Run it 66 times, the number of
# pairs in a sector of 12 names, and a handful of passes is the expected noise count.
# **Multiple testing** is the fact that the best of many tries looks better than one try.
#
# **Bonferroni** rejects only when the p-value is below $0.05/n$. It controls the chance
# of even one false pass. **Benjamini-Hochberg** controls the expected share of false
# passes among the reported discoveries. Both need the number of trials written down
# before the scan, not after the pretty p-values have been picked out.

# %%
rng = np.random.default_rng(0)
n_scan = 66
null_p = pd.Series(rng.uniform(size=n_scan), name="pvalue")
print(f"{n_scan} noise tests")
print("raw p < 0.05:", int((null_p < 0.05).sum()))
print("Bonferroni:", int(bonferroni(null_p).sum()))
print("Benjamini-Hochberg:", int(benjamini_hochberg(null_p).sum()))

# Six planted effects with tiny p-values, sixty noise tests.
mixed = pd.Series(np.concatenate([rng.uniform(0.0, 0.0004, 6), rng.uniform(size=60)]))
print("mixed scan, 6 planted effects")
print("raw p < 0.05:", int((mixed < 0.05).sum()))
print("Bonferroni:", int(bonferroni(mixed).sum()))
print("Benjamini-Hochberg:", int(benjamini_hochberg(mixed).sum()))

# %%
fig, ax = plt.subplots(figsize=(6.2, 3.6))
ax.hist(null_p, bins=12, range=(0, 1), color="C0", edgecolor="white")
ax.axvline(0.05, color="C3", ls="--", lw=1, label="raw 5%")
ax.axvline(0.05 / n_scan, color="0.2", ls=":", lw=1.2, label="Bonferroni")
ax.set_xlabel("p-value")
ax.set_ylabel("count")
ax.set_title("Sixty-six tests on pure noise")
ax.legend(fontsize=8)
fig.tight_layout()
save(fig, "multiple-testing.png")

# %% [markdown]
# **What it means:** the noise scan produces a few raw passes and, with these seeds, no
# Bonferroni or Benjamini-Hochberg passes. The mixed scan is allowed to keep the planted
# effects if their p-values are small enough to survive the correction. A pair scan that
# reports every raw 5% pass is reporting the noise rate as well as any real pairs.
# Counting trials also applies to Sharpe ratios: the best of many backtests is higher
# than a single backtest of noise. That correction is in the optional notes.

# %% [markdown]
# ## Step 6. Re-run the three earlier strategies after costs
#
# The three rules already built:
#
# - **Distance pairs** (Module 3): 12-month formation, 6-month trading, 20 closest pairs,
#   enter at 2 formation standard deviations, exit at the crossing. Universe: U1 plus the
#   twelve financials of U2, 2005-2025.
# - **Clustered pairs** (Module 4): same windows and the same threshold rule, pairs chosen
#   as the most correlated name inside each k-means cluster. Universe: U2, 2017-2025.
#   Distance pairs on that same universe and those same windows are the comparison.
# - **Cointegration** (Module 5): six classic pairs, two-year formation, one-year trading,
#   trade only a window that passed the cointegration test with a half-life between 5 and
#   60 days, with a stop and a time stop.
#
# Each rule is run through the Module 6 backtester, then charged 5 bp per dollar traded
# and 50 bp a year on the short leg.


# %%
def ggr_weights(prices: pd.DataFrame, formation=252, trading=126, n_pairs=20) -> pd.DataFrame:
    """Module 3 weights: re-normalise at the last formation close, close at period end."""
    book = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    for start in range(formation, len(prices) - 1, trading):
        form = prices.iloc[start - formation : start]
        window = prices.iloc[start - 1 : start + trading]
        days = window.index[1:]
        selected = distance.select_pairs(form, n_pairs)
        frames = []
        for a, b, _ssd in selected.itertuples(index=False):
            sigma = distance.spread(form, a, b).std()
            z_win = distance.spread(window, a, b) / sigma
            position = threshold_positions(z_win, 2.0, 0.0)
            position.iloc[-1] = 0.0
            frames.append(pair_weights(position, a, b).reindex(days).fillna(0.0))
        if frames:
            combined = combine_pair_weights(frames)
            book.loc[days, combined.columns] = combined
    return book.iloc[formation:]


def module4_weights(prices: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Module 4 weights on U2. ``kind`` is 'clustered' or 'ssd'."""
    book = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    start = 252
    while start + 126 <= len(prices.index):
        form_px = prices.iloc[start - 252 : start]
        trade_px = prices.iloc[start : start + 126]
        form_ret = returns.simple_returns(form_px).iloc[1:]
        space = pca_features(form_ret, n_components=10).embeddings.loc[:, "PC2":"PC10"]
        scores = {
            k: silhouette_score(space.to_numpy(), kmeans_clusters(space, k, seed=0))
            for k in range(4, 13)
        }
        k = max(scores, key=scores.get)
        labels = kmeans_clusters(space, k, seed=0)
        clustered = candidate_pairs(labels, form_ret, n_per_cluster=1, min_obs=100)
        chosen = (
            clustered if kind == "clustered" else distance.select_pairs(form_px, n=len(clustered))
        )
        frames = []
        for a, b in zip(chosen["a"], chosen["b"], strict=True):
            sigma = float(distance.spread(form_px, a, b).std(ddof=1))
            z_win = distance.spread(trade_px, a, b) / sigma
            position = threshold_positions(z_win, 2.0, 0.0)
            frames.append(pair_weights(position, a, b))
        combined = combine_pair_weights(frames)
        book.loc[combined.index, combined.columns] = combined
        start += 126
    return book


def coint_weights(prices: pd.DataFrame) -> pd.DataFrame:
    """Module 5 weights. Skip a pair-year with a non-positive hedge ratio."""
    logp = np.log(prices.where(prices > 0))
    book = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    n_eligible = 0
    n_tested = 0
    for year in range(2009, 2026):
        form = logp.loc[f"{year - 2}-01-01" : f"{year - 1}-12-31"]
        trade_idx = prices.loc[f"{year}-01-01" : f"{year}-12-31"].index
        frames = []
        for left, right in universe.CLASSIC_PAIRS:
            n_tested += 1
            x_name, y_name = sorted((left, right))
            aligned = pd.concat({"y": form[y_name], "x": form[x_name]}, axis=1).dropna()
            if len(aligned) < 200:
                continue
            eg = engle_granger(aligned["y"], aligned["x"])
            fit = fit_ou(eg.resid)
            if eg.pvalue >= 0.05 or not (5 <= fit.half_life <= 60) or eg.beta <= 0:
                continue
            trade = (
                pd.concat({"y": logp[y_name], "x": logp[x_name]}, axis=1).loc[trade_idx].dropna()
            )
            if len(trade) < 50:
                continue
            sigma_inf = fit.sigma / np.sqrt(2 * fit.theta)
            z_win = (trade["y"] - eg.alpha - eg.beta * trade["x"] - fit.mu) / sigma_inf
            position = threshold_positions(
                z_win, entry=2.0, exit=0.0, stop=4.0, max_hold=max(1, round(2 * fit.half_life))
            )
            pos = position.reindex(trade.index).fillna(0.0)
            frames.append(pd.DataFrame({y_name: pos, x_name: -pos * eg.beta}))
            n_eligible += 1
        if frames:
            combined = combine_pair_weights(frames)
            book.loc[combined.index, combined.columns] = combined.fillna(0.0)
    print(f"cointegration eligible pair-years: {n_eligible} of {n_tested}")
    return book.loc["2009":]


def summarise_book(name: str, weights: pd.DataFrame, prices: pd.DataFrame) -> dict:
    result, net = net_returns(weights, prices)
    # Drop leading flat formation days if the book starts with a long stretch of zeros.
    active = result.gross_exposure.ne(0) | result.turnover.ne(0)
    if active.any():
        start = active.idxmax()
        gross = result.returns.loc[start:]
        net = net.loc[start:]
        traded = result.turnover.loc[start:]
        short = result.short_exposure.loc[start:]
    else:
        gross, traded, short = result.returns, result.turnover, result.short_exposure
    g, n = summary(gross), summary(net)
    be = break_even_bps(gross, traded, short, borrow_bps=BORROW_BPS, grid=range(0, 501))
    print(f"\n{name}")
    print("before costs")
    print(report(gross).to_string())
    print("after costs")
    print(report(net).to_string())
    print(f"annual turnover {turnover(traded):.1f}")
    print(f"break-even trade cost (bp) {be}")
    print(f"deflated Sharpe, 20 trials, before costs {deflated_sharpe(g.sharpe, g.n_obs, 20):.3f}")
    return {
        "name": name,
        "gross": gross,
        "net": net,
        "gross_sum": g,
        "net_sum": n,
        "turnover": turnover(traded),
        "break_even": be,
        "traded": traded,
        "short": short,
    }


# %%
tickers_m3 = list(dict.fromkeys(universe.U1 + universe.LARGE_CAP_100_BY_SECTOR["Financials"]))
prices_m3 = data.clean_prices(data.load_prices(tickers_m3, "2004-01-01", "2025-12-31"))
print("distance universe", prices_m3.shape, prices_m3.index[0].date(), prices_m3.index[-1].date())
books = {}
books["distance"] = summarise_book(
    "distance pairs, Module 3 universe", ggr_weights(prices_m3), prices_m3
)

# In-sample contrast on the same universe: pairs and sigma from the whole 2005-2025 sample.
insample_w = insample_distance_book(prices_m3.loc["2005":].dropna(axis=1, how="any"), n_pairs=20)
books["distance in-sample"] = summarise_book(
    "distance pairs, in-sample fit on 2005-2025", insample_w, prices_m3.loc["2005":]
)

# %%
prices_u2 = data.clean_prices(data.load_prices(universe.LARGE_CAP_100, "2016-01-01", "2025-12-31"))
print("U2", prices_u2.shape, prices_u2.index[0].date(), prices_u2.index[-1].date())
w_cluster = module4_weights(prices_u2, "clustered")
w_ssd_u2 = module4_weights(prices_u2, "ssd")
# Match Module 4's reported calendar.
books["clustered"] = summarise_book(
    "clustered pairs, U2",
    w_cluster.loc["2017-01-03":"2025-07-11"],
    prices_u2,
)
books["SSD on U2"] = summarise_book(
    "distance pairs, U2, same windows as clustering",
    w_ssd_u2.loc["2017-01-03":"2025-07-11"],
    prices_u2,
)

# %%
classic = sorted({t for pair in universe.CLASSIC_PAIRS for t in pair})
prices_coint = data.clean_prices(data.load_prices(classic, "2007-01-01", "2025-12-31"))
books["cointegration"] = summarise_book(
    "cointegration book, classic pairs", coint_weights(prices_coint), prices_coint
)

# %%
rows = []
for key in ["distance", "SSD on U2", "clustered", "cointegration"]:
    b = books[key]
    rows.append(
        {
            "book": key,
            "gross Sharpe": b["gross_sum"].sharpe,
            "net Sharpe": b["net_sum"].sharpe,
            "net SE": b["net_sum"].sharpe_se,
            "net return": b["net_sum"].ann_return,
            "net drawdown": b["net_sum"].max_drawdown,
            "turnover": b["turnover"],
            "break-even bp": b["break_even"],
        }
    )
closing = pd.DataFrame(rows)
print(closing.to_string(index=False))

print("\nlater window 2023-2025, after costs")
for key in ["distance", "SSD on U2", "clustered", "cointegration"]:
    sub = books[key]["net"].loc["2023":"2025"]
    if len(sub) > 50:
        s = summary(sub)
        print(f"{key}: Sharpe {s.sharpe:.2f} ± {s.sharpe_se:.2f}, return {s.ann_return:.2%}")

# %%
fig, ax = plt.subplots(figsize=(8.5, 3.8))
for key, colour in [
    ("distance", "C0"),
    ("SSD on U2", "C1"),
    ("clustered", "C2"),
    ("cointegration", "C3"),
]:
    (1 + books[key]["net"]).cumprod().plot(ax=ax, lw=1.2, color=colour, label=key)
ax.set_ylabel("growth of one dollar")
ax.set_title("Walk-forward books after 5 bp trading cost and 50 bp borrow")
ax.legend(fontsize=8)
fig.tight_layout()
save(fig, "closing-books.png")

# %%
fig, ax = plt.subplots(figsize=(8.5, 3.6))
(1 + books["distance"]["gross"]).cumprod().plot(
    ax=ax, color="C0", lw=1.2, label="walk-forward, before costs"
)
(1 + books["distance"]["net"]).cumprod().plot(
    ax=ax, color="C0", lw=1.2, ls="--", label="walk-forward, after costs"
)
(1 + books["distance in-sample"]["gross"]).cumprod().plot(
    ax=ax, color="C3", lw=1.2, label="in-sample fit, before costs"
)
ax.set_ylabel("growth of one dollar")
ax.set_title("Distance pairs: walk-forward against a whole-sample fit")
ax.legend(fontsize=8)
fig.tight_layout()
save(fig, "distance-insample-vs-walkforward.png")

# %% [markdown]
# **What it means:** the walk-forward distance book matches the Module 3 result before
# costs, a Sharpe ratio near zero, and costs push it below zero. The in-sample fit on the
# same universe looks like a different strategy, because the pairs and the scale were
# chosen with the whole sample. Clustered pairs on U2 keep a higher Sharpe ratio than
# distance pairs on the same windows, before and after these costs, and the difference is
# still comparable to the error bar. The cointegration book stays near zero before costs
# and loses money after them. None of the four books is a clear after-cost discovery.
# The later window 2023-2025 is reported as a later slice, not as a virgin hold-out: the
# earlier modules already used prices through 2025.

# %% [markdown]
# ## Step 7. Exercises
#
# 1. **Cost assumption.** Re-run the clustered book at 10 bp and at 20 bp per dollar
#    traded, with the borrow fee unchanged. At which of those two costs does the after-cost
#    Sharpe ratio fall inside one standard error of zero?
# 2. **A second lag.** Re-run the distance book with `lag=2`, which waits an extra day
#    after the signal. How does the after-cost Sharpe ratio change, and why might a
#    slower fill hurt a short-lived gap?
# 3. **Count your trials.** Write down every threshold, window length and universe you
#    would have been willing to change in Modules 3 to 5. How many backtests is that, and
#    what does Bonferroni do to a 5% test once that count is the number of trials?

# %%
# Exercise 1


# %%
# Exercise 2


# %%
# Exercise 3
