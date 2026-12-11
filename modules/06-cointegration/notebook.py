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
# # Module 5: Cointegration and the Ornstein–Uhlenbeck half-life
#
# This notebook is Module 5. The folder is `06-cointegration` because Module 1 spans two
# folders, so folder numbers run one ahead of module numbers from Module 2 on.
#
# Correlation says two prices moved together. Cointegration says a combination of them is
# pulled back to a fixed level. This module estimates that combination (the hedge ratio),
# tests it with the right critical values, and reads a half-life off the residual so the
# trading rule knows how long to wait.
#
# - **Step 1.** Simulate a cointegrated pair and recover the hedge ratio
# - **Step 2.** The critical-value trap: ordinary ADF on a fitted residual
# - **Step 3.** Classic pairs across sub-periods, and a sector scan
# - **Step 4.** Fit an Ornstein–Uhlenbeck process and its half-life
# - **Step 5.** Trade the spread with a z-score, a stop and a time stop
# - **Step 6.** Exercises
#
# Lecture notes: [`lecture.md`](lecture.md). New code: `statarb.coint`, `statarb.ou`.

# %%
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from statarb import data, returns, universe
from statarb.coint import engle_granger, scan_pairs
from statarb.config import TRADING_DAYS
from statarb.ou import fit_ou
from statarb.signals import rolling_zscore, threshold_positions
from statarb.simulate import cointegrated_pair, ou, random_walk
from statarb.stats import adf

warnings.filterwarnings("ignore", message=".*rank-deficient.*")
warnings.filterwarnings("ignore", message=".*perfectly colinear.*")
pd.set_option("display.precision", 3)
pd.set_option("display.max_rows", 30)
plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3})

FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)


def save(fig, name: str) -> None:
    fig.savefig(FIG_DIR / name, dpi=150, bbox_inches="tight")


def performance(daily: pd.Series) -> pd.Series:
    """Annualised mean, volatility and their ratio (a Sharpe ratio without the risk-free rate)."""
    mean, vol = daily.mean() * TRADING_DAYS, daily.std() * np.sqrt(TRADING_DAYS)
    return pd.Series({"ann. return": mean, "ann. volatility": vol, "Sharpe": mean / vol})


# %% [markdown]
# ## Step 1. Simulate a cointegrated pair
#
# $x$ is a random walk. The spread $u$ is a stationary AR(1). $y = \alpha + \beta x + u$, so
# $y - \beta x$ is stationary even though neither price is. An impostor shares the trend of $x$
# but its gap to $x$ is another random walk: the prices stay close for a while and then
# wander off, and no hedge ratio can fix that.

# %%
pair = cointegrated_pair(500, beta=1.4, phi=0.7, sigma=1.0, sigma_x=1.0, alpha=2.0, x0=40, seed=7)
impostor_gap = random_walk(500, sigma=1.0, x0=0.0, seed=8)
impostor = pair.x + impostor_gap

fitted = engle_granger(pd.Series(pair.y), pd.Series(pair.x))
spread_adf = adf(pair.spread)
print(
    f"true beta 1.40, estimated {fitted.beta:.3f}; "
    f"MacKinnon p {fitted.pvalue:.2e}; ADF p of the true spread {spread_adf.pvalue:.2e}"
)
print(f"impostor MacKinnon p {engle_granger(pd.Series(impostor), pd.Series(pair.x)).pvalue:.3f}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
t = np.arange(500)
axes[0].plot(t, pair.x, color="0.45", lw=1, label="x (random walk)")
axes[0].plot(t, pair.y, color="C0", lw=1, label="y (cointegrated)")
axes[0].plot(t, impostor, color="C3", lw=1, label="impostor")
axes[0].set_title("Prices")
axes[0].legend(fontsize=8)
axes[1].plot(
    t, pair.y - fitted.alpha - fitted.beta * pair.x, color="C0", lw=1, label="fitted spread"
)
axes[1].plot(t, impostor_gap, color="C3", lw=1, label="impostor gap")
axes[1].axhline(0, color="0.4", lw=0.8)
axes[1].set_title("The combination being tested")
axes[1].legend(fontsize=8)
fig.tight_layout()
save(fig, "cointegrated-spread.png")

# %% [markdown]
# **What it means:** the blue residual stays in a band. The red gap does not, so the impostor
# fails the test (MacKinnon p = 0.58) even though its price tracked $x$ for long stretches.
# The hedge ratio comes back as 1.39 against the 1.40 that was planted, and the true spread
# is rejected as a unit root easily.

# %% [markdown]
# ## Step 2. The critical-value trap
#
# Estimate $\beta$ by regression, then test the residual for a unit root. Ordinary ADF
# critical values are for a series you observed. A fitted residual was chosen to look as
# stationary as possible, so those p-values reject a unit root too often. Engle–Granger uses
# MacKinnon's cointegration critical values instead. On independent random walks the 5%
# false-positive rate should stay near 5% for MacKinnon and sit well above it for plain ADF.

# %%
rng = np.random.default_rng(0)
n_pairs, n_obs = 400, 250
adf_hit = coint_hit = 0
example_crit = None
for _ in range(n_pairs):
    x = pd.Series(np.cumsum(rng.normal(size=n_obs)))
    y = pd.Series(np.cumsum(rng.normal(size=n_obs)))
    result = engle_granger(y, x)
    adf_hit += result.adf_pvalue < 0.05
    coint_hit += result.pvalue < 0.05
    example_crit = result.crit
adf_rate, coint_rate = adf_hit / n_pairs, coint_hit / n_pairs
print(f"{n_pairs} independent random-walk pairs, T={n_obs}")
print(f"reject at 5%: plain ADF {adf_rate:.1%}, MacKinnon {coint_rate:.1%}")
print("one draw of the cointegration critical values:")
print(example_crit.to_string())

# %%
fig, ax = plt.subplots(figsize=(5.2, 3.4))
bars = ax.bar(["plain ADF", "MacKinnon"], [adf_rate, coint_rate], color=["C3", "C0"], width=0.6)
ax.axhline(0.05, color="0.3", ls="--", lw=1, label="nominal 5%")
ax.set_ylim(0, max(adf_rate, coint_rate) * 1.25)
ax.set_ylabel("fraction rejected at 5%")
ax.set_title(f"Independent random walks, {n_pairs} pairs, T={n_obs}")
ax.legend(fontsize=8)
for bar, rate in zip(bars, (adf_rate, coint_rate), strict=True):
    ax.text(bar.get_x() + bar.get_width() / 2, rate + 0.008, f"{rate:.1%}", ha="center", fontsize=9)
fig.tight_layout()
save(fig, "critical-value-trap.png")

# %% [markdown]
# **What it means:** plain ADF on the residual rejects 18.5% of these pairs at a nominal 5%.
# MacKinnon rejects 7.5%. The cointegration 5% critical value on one of these samples is
# -3.36, stricter than an ordinary ADF table. Read the MacKinnon p-value. It is still only
# a test of this sample: a pair can pass it in one window and fail in the next.

# %% [markdown]
# ## Step 3. Classic pairs, then a whole sector
#
# The regression is $y$ on $x$ with $x$ the alphabetically earlier ticker, on log prices, so
# $\beta$ is an elasticity: a 1% move in $x$ is hedged with $\beta$ percent of $y$. Engle–Granger
# is not symmetric, so the other direction is a different test. Sub-periods are five years
# except the last, which runs to the end of 2025. GDX starts in 2006, so the sample starts
# in 2007.

# %%
START, END = "2007-01-01", "2025-12-31"
classic = sorted({t for pair in universe.CLASSIC_PAIRS for t in pair})
financials = universe.LARGE_CAP_100_BY_SECTOR["Financials"]
prices = data.clean_prices(data.load_prices(sorted(set(classic) | set(financials)), START, END))
logp = np.log(prices.where(prices > 0))

SUBS = [
    ("2007-2011", "2007", "2011"),
    ("2012-2016", "2012", "2016"),
    ("2017-2021", "2017", "2021"),
    ("2022-2025", "2022", "2025"),
]


def pair_row(label, y_name, x_name, start, end) -> dict:
    aligned = pd.concat({"y": logp[y_name], "x": logp[x_name]}, axis=1).loc[start:end].dropna()
    result = engle_granger(aligned["y"], aligned["x"])
    fit = fit_ou(result.resid)
    return {
        "pair": label,
        "window": f"{start[:4]}-{end[:4]}",
        "n": len(aligned),
        "beta": result.beta,
        "pvalue": result.pvalue,
        "adf_pvalue": result.adf_pvalue,
        "half_life": fit.half_life,
    }


rows = []
for left, right in universe.CLASSIC_PAIRS:
    x_name, y_name = sorted((left, right))
    for _label, start, end in SUBS:
        rows.append(pair_row(f"{y_name}/{x_name}", y_name, x_name, start, end))
classic_table = pd.DataFrame(rows)
print(classic_table.to_string(index=False))
sig = classic_table["pvalue"] < 0.05
print(f"MacKinnon p < 0.05 in {sig.sum()} of {len(classic_table)} pair-windows")

# %%
scan_windows = [("2016-2020", "2016", "2020"), ("2021-2025", "2021", "2025")]
for label, start, end in scan_windows:
    block = prices[financials].loc[start:end].dropna(axis=1, how="any")
    scanned = scan_pairs(block)
    hits = int((scanned["pvalue"] < 0.05).sum())
    adf_hits = int((scanned["adf_pvalue"] < 0.05).sum())
    print(
        f"Financials {label}: {scanned.shape[0]} pairs, "
        f"MacKinnon {hits} ({hits / len(scanned):.0%}), "
        f"plain ADF {adf_hits} ({adf_hits / len(scanned):.0%}), "
        f"expected false positives at 5% = {0.05 * len(scanned):.1f}"
    )
    print(scanned.head(5).to_string(index=False))

# %% [markdown]
# **What it means:** five of the 24 pair-windows reject at 5%: PEP/KO in 2012–2016
# (beta 1.78) and again in 2022–2025 (beta -0.31, so the hedge flipped sign), GLD/GDX in
# 2017–2021, and V/MA in both windows from 2017 on. EWA/EWC sits just above the line in
# 2007–2016 (p = 0.054 and 0.055) and nowhere near it afterwards. XOM/CVX never rejects.
# Among the twelve financials, 2016–2020 has 4 significant pairs out of 66, against 3.3
# expected from noise. 2021–2025 has 12 (18%), and plain ADF finds 21. V/MA is at the top
# of both scans. A passing p-value is a property of the window, not of the pair.

# %% [markdown]
# ## Step 4. The half-life of an Ornstein–Uhlenbeck spread
#
# The stationary spread is the discrete observation of
# $dX = \theta(\mu - X) dt + \sigma dW$. This is the overdamped Langevin equation of a
# particle in a harmonic trap: $\theta$ is the spring stiffness over the friction, and the
# **half-life** $\ln 2 / \theta$ is how long a displacement takes to decay halfway back to
# $\mu$. On daily data the AR(1) regression $X_t = c + \phi X_{t-1} + e_t$ has
# $\phi = e^{-\theta}$, so $\theta = -\ln\phi$ and the half-life is in trading days.
# In a short sample $\phi$ is biased downward, and the half-life comes out too short.

# %%
theta, mu, sigma = 0.05, 1.0, 0.8
long = ou(5000, theta, mu, sigma, seed=1)
long_fit = fit_ou(long)
print(
    f"T=5000: theta {long_fit.theta:.4f} (true {theta}), mu {long_fit.mu:.3f} (true {mu}), "
    f"sigma {long_fit.sigma:.3f} (true {sigma}), half-life {long_fit.half_life:.2f} "
    f"(true {np.log(2) / theta:.2f})"
)

slow = 0.02
true_half = np.log(2) / slow
short_all = np.array([fit_ou(ou(80, slow, sigma=1.0, seed=i)).half_life for i in range(300)])
short = short_all[np.isfinite(short_all)]
print(
    f"T=80, true half-life {true_half:.1f} days: "
    f"median estimate {np.median(short):.1f}, "
    f"share of finite estimates below the truth {(short < true_half).mean():.0%}, "
    f"{len(short_all) - len(short)} of {len(short_all)} samples had no pull (phi >= 1)"
)

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
paths = ou(120, theta=0.08, mu=0.0, sigma=0.4, x0=6.0, n_paths=12, seed=3)
for column in range(paths.shape[1]):
    axes[0].plot(paths[:, column], color="C0", lw=0.8, alpha=0.7)
axes[0].axhline(0, color="0.3", lw=0.8)
axes[0].set_title(r"Pulled back to $\mu$ ($\theta = 0.08$)")
axes[0].set_xlabel("trading days")
capped = short[short <= 100]
print(f"{int((short > 100).sum())} finite estimates above 100 days are left off the histogram")
axes[1].hist(capped, bins=20, range=(0, 100), color="C0", edgecolor="white")
axes[1].axvline(true_half, color="C3", lw=1.5, label=f"true {true_half:.0f}d")
axes[1].axvline(
    np.median(short), color="0.2", ls="--", lw=1, label=f"median {np.median(short):.0f}d"
)
axes[1].set_xlim(0, 100)
axes[1].set_title(r"Half-life estimates, $T = 80$, $\theta = 0.02$")
axes[1].set_xlabel("estimated half-life (days)")
axes[1].legend(fontsize=8)
fig.tight_layout()
save(fig, "ou-half-life.png")

# %% [markdown]
# **What it means:** over 5,000 days, $\theta$ comes back as 0.0496 against 0.05, $\sigma$ as
# 0.801 against 0.80, and the half-life as 14.0 days against 13.9. The level is the noisy one
# (0.77 against 1). Over 80 days the true half-life is 35 days and the median estimate is 9;
# 94% of the finite estimates are too short, and 4 of 300 samples find no pull at all.
# A half-life from one short formation window is a lower bound, not a measurement.

# %% [markdown]
# ## Step 5. Trade only a pair that passed, and only for a couple of half-lives
#
# Formation is two calendar years. The hedge ratio, the OU level and the equilibrium
# standard deviation $\sigma_\infty = \sigma / \sqrt{2\theta}$ are estimated there and then
# frozen. The next calendar year is traded with
# $z_t = (s_t - \hat\mu) / \hat\sigma_\infty$, entry at $\pm 2$, exit at 0, a stop at
# $\pm 4$, and a time stop at twice the formation half-life. A pair-year is eligible only
# when the MacKinnon p-value is below 5% and the half-life is between 5 and 60 trading days.
# The position decided on day $t$ earns $R_{t+1}^{y} - \hat\beta R_{t+1}^{x}$. Flat days of an
# eligible pair count as zero: this is a return on committed capital, before costs.


# %%
def eligible(y_name: str, x_name: str, start: str, end: str):
    aligned = pd.concat({"y": logp[y_name], "x": logp[x_name]}, axis=1).loc[start:end].dropna()
    if len(aligned) < 200:
        return None
    result = engle_granger(aligned["y"], aligned["x"])
    fit = fit_ou(result.resid)
    if result.pvalue >= 0.05 or not 5 <= fit.half_life <= 60:
        return None
    return result, fit


books = []
chosen = []
example = None
for year in range(2009, 2026):
    form_start, form_end = f"{year - 2}-01-01", f"{year - 1}-12-31"
    trade_start, trade_end = f"{year}-01-01", f"{year}-12-31"
    for left, right in universe.CLASSIC_PAIRS:
        x_name, y_name = sorted((left, right))
        found = eligible(y_name, x_name, form_start, form_end)
        if found is None:
            continue
        result, fit = found
        trade = (
            pd.concat(
                {"y": logp[y_name], "x": logp[x_name], "Py": prices[y_name], "Px": prices[x_name]},
                axis=1,
            )
            .loc[trade_start:trade_end]
            .dropna()
        )
        if len(trade) < 50:
            continue
        sigma_inf = fit.sigma / np.sqrt(2 * fit.theta)
        z = (trade["y"] - result.alpha - result.beta * trade["x"] - fit.mu) / sigma_inf
        position = threshold_positions(
            z, entry=2.0, exit=0.0, stop=4.0, max_hold=round(2 * fit.half_life)
        )
        ry = returns.simple_returns(trade["Py"])
        rx = returns.simple_returns(trade["Px"])
        daily = position.shift(1).reindex(ry.index).fillna(0.0) * (ry - result.beta * rx)
        books.append(daily.rename(f"{y_name}/{x_name}"))
        chosen.append(
            {
                "pair": f"{y_name}/{x_name}",
                "year": year,
                "pvalue": result.pvalue,
                "beta": result.beta,
                "half_life": fit.half_life,
                "year_return": daily.sum(),
            }
        )
        if example is None:
            example = {
                "label": f"{y_name}/{x_name}",
                "year": year,
                "beta": result.beta,
                "half_life": fit.half_life,
                "pvalue": result.pvalue,
                "z": z,
                "position": position,
                "daily": daily,
            }

book = pd.concat(books, axis=1)
calendar = prices.loc["2009":"2025"].index
# Mean across the pairs eligible that day. Years in which nothing qualified earn zero.
committed = book.reindex(calendar).mean(axis=1).fillna(0.0)
n_tested = 6 * (2026 - 2009)
active_years = book.dropna(how="all").index.year.nunique()
print(pd.DataFrame(chosen).to_string(index=False))
print(f"eligible pair-years: {book.shape[1]} of {n_tested}, across {active_years} calendar years")
print(performance(committed).to_string())
print("return by year:")
print(committed.groupby(committed.index.year).sum().map(lambda r: f"{r:.1%}").to_string())
print(
    f"example {example['label']} trading {example['year']}: "
    f"formation p {example['pvalue']:.3f}, beta {example['beta']:.2f}, "
    f"half-life {example['half_life']:.1f}d, "
    f"year return {example['daily'].sum():.1%}, "
    f"days in the market {(example['position'].shift(1).fillna(0) != 0).mean():.0%}"
)
roll = rolling_zscore(example["z"].dropna(), window=max(20, round(example["half_life"])))
both = pd.concat({"ou": example["z"], "rolling": roll}, axis=1).dropna()
print(f"correlation of OU z with a trailing z of the same length: {both.corr().iloc[0, 1]:.2f}")

# %%
fig, ax = plt.subplots(figsize=(9, 3.6))
z = example["z"]
z.plot(ax=ax, color="C0", lw=1, label="z")
ax.axhline(2, color="C3", ls="--", lw=0.8)
ax.axhline(-2, color="C3", ls="--", lw=0.8, label="entry")
ax.axhline(0, color="0.4", lw=0.8)
ax.axhline(4, color="C1", ls=":", lw=0.9, label="stop")
ax.axhline(-4, color="C1", ls=":", lw=0.9)
lo, hi = min(-5.0, float(z.min()) - 0.4), max(5.0, float(z.max()) + 0.4)
held = example["position"] != 0
ax.fill_between(z.index, lo, hi, where=held.reindex(z.index).fillna(False), color="C0", alpha=0.12)
ax.set_ylim(lo, hi)
ax.set_ylabel("formation z-score")
ax.set_title(
    f"{example['label']} in {example['year']}, half-life {example['half_life']:.0f} trading days"
)
ax.legend(fontsize=8, loc="upper right")
fig.tight_layout()
save(fig, "trading-rule.png")

# %% [markdown]
# **What it means:** 13 of 102 pair-years qualify, spread over 11 of the 17 years. Before
# costs the book returns 0.1% a year with volatility 6.9% (Sharpe 0.02). The standard error
# of that Sharpe over 17 years is about 0.24. 2020 was +15% and 2009 was -19%, so single
# years dominate the average. LOW/HD in 2009, the year in the figure, lost 19% with a
# formation half-life of 8 days and a position open on 64% of days; the shading breaks in
# March, where the spread is past the stop and the rule stays flat. There are no costs.
# This is the rule working as specified, not a strategy.

# %% [markdown]
# ## Step 6. Exercises
#
# 1. **The other regression.** Repeat Engle–Granger for KO and PEP with the hedge ratio the
#    other way round. How does $\beta$ change, and does the MacKinnon p-value agree?
# 2. **A shorter formation window.** Recompute the half-life of one classic pair on a
#    60-day window and on the surrounding two years. Which estimate is closer to the
#    two-year figure, and what does the short-sample bias predict?
# 3. **No time stop.** Rerun the trading year in the figure with `max_hold=None` and compare
#    the number of days in the market. What is the time stop doing that the z-score exit is not?

# %%
# Exercise 1


# %%
# Exercise 2


# %%
# Exercise 3
