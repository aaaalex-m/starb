# Module 1: Prices, returns and data pitfalls

Every later model in this project works with **returns** (percentage changes), not prices. This module loads real prices, sees what a price series actually contains, turns prices into returns, and measures the facts about returns that every interviewer assumes you know: how they add up, how volatility scales with time, and how fat the tails are. It then covers what can go wrong with the data itself: survivorship, look-ahead, calendars, stale prices and bad adjustments.

Notebook: [`notebook.ipynb`](notebook.ipynb). Code: [`statarb/data.py`](../../src/statarb/data.py), [`statarb/returns.py`](../../src/statarb/returns.py), [`statarb/universe.py`](../../src/statarb/universe.py), [`statarb/checks.py`](../../src/statarb/checks.py).

> [!TIP]
> **How to read these notes.** The numbered steps are the main path. Boxes are optional: notes and warnings are short asides; collapsed sections hold derivations and interview-level detail.

## Step 1. Look at one day of prices

```python
aapl = data.load_bars("AAPL", "2010-01-01", "2024-12-31")
aapl.loc["2020-08-26":"2020-09-01"]
```

| date | open | high | low | close | adj_close | volume | dividends | splits |
|---|---|---|---|---|---|---|---|---|
| 2020-08-28 | 126.01 | 126.44 | 124.58 | 124.81 | 120.96 | 1.9e8 | 0 | 0 |
| 2020-08-31 | 127.58 | 131.00 | 126.00 | 129.04 | 125.06 | 2.3e8 | 0 | 4 |
| 2020-09-01 | 132.76 | 134.80 | 130.53 | 134.18 | 130.04 | 1.5e8 | 0 | 0 |

Each row is a daily **bar** for one **stock** (a share of ownership in a company), identified by its **ticker** (AAPL is Apple). Open, high, low and close are the first, highest, lowest and last traded prices of the day; with **volume** (shares traded) the bar is called **OHLCV**.

**What it means:** this is the raw material for everything else. Two columns hint at complications: `splits` says something happened on 31 August, and `adj_close` differs from `close`. Steps 3 and 4 explain both.

> [!NOTE]
> Every trade crosses a **bid** (the best price a buyer will pay) or an **ask** (the best price a seller will accept). Their gap, the **spread**, is a cost on every trade; for large stocks it is well under 1 basis point.

## Step 2. Load a whole universe as one table

```python
TICKERS = ["SPY", "XLE", "XLP", "AAPL", "MSFT", "JPM", "XOM", "CVX", "KO", "PEP"]
prices = data.load_prices(TICKERS, "2010-01-01", "2024-12-31")  # 3774 days x 10 tickers
```

`load_prices` returns one column per ticker of adjusted closing prices, cached on disk after the first download.

**What it means:** a **universe** is the set of assets you study. **SPY** is an **ETF** (exchange-traded fund: a basket of stocks that trades like a single stock) that tracks the **S&P 500 index** (about 500 large US companies). **XLE** and **XLP** are ETFs of US energy and consumer-staples stocks. The rest are single stocks, including two textbook pairs: Exxon/Chevron (XOM, CVX) and Coca-Cola/PepsiCo (KO, PEP).

## Step 3. See a stock split in raw and adjusted prices

Apple split **4-for-1** on 31 August 2020: each share became four shares worth a quarter as much. Nothing economic happened, but the traded price fell from about 500 to about 125 overnight.

```
return on 2020-08-31 from as-traded prices: -74.2%
return on 2020-08-31 from adjusted prices:  +3.4%
```

**What it means:** a split is a **corporate action**, an event that changes the price but not the holders' wealth. An **adjusted close** rewrites history so that day-to-day ratios are the investor's true return: on each split date every earlier price is divided by the split ratio $k$.

> [!WARNING]
> A backtest on unadjusted prices books the split as a −74% crash, or as a fantastic fake profit if it was short. Yahoo's `close` column is *already* split-adjusted; the notebook rebuilds the as-traded price with `data.unadjust_splits` to show the jump.

## Step 4. See a dividend in raw and adjusted prices

Coca-Cola pays a cash **dividend** $D$ per share every quarter. On the **ex-dividend date** (the first day a buyer no longer receives it) the price falls by roughly $D$. On 16 March 2023 ($D = 0.46$):

```
return from close     -0.215%
return from adj_close +0.550%
difference             0.765%   vs   dividend / previous close  0.761%
```

**What it means:** the holder didn't lose money; the drop was paid in cash. The adjusted close multiplies all earlier prices by $1 - D/P_{t-1}$, so its return includes the dividend. The **price return** (from `close`) ignores dividends; the **total return** (from `adj_close`) includes them. Over 2010–2024 dividends were about half (KO, PEP, XLP) to two-thirds (XOM, CVX, XLE) of the total return.

**Rule for the rest of the project: compute returns from `adj_close`.**

<details>
<summary>Why adjusted prices change after every download</summary>

On each event date the adjustment factor ($1/k$ for a split, $1 - D/P_{t-1}$ for a dividend) is applied to all *earlier* prices, so the whole adjusted history is rewritten after every new dividend or split. The same download done next year gives different price *levels*, though the same returns; that is why the cache records its download date.

For a long/short pair (Module 3), dividends count twice: the long leg receives its dividends, and the short leg must *pay* the dividends on the shares it borrowed.

</details>

## Step 5. Turn prices into returns

```math
R_t = \frac{P_t}{P_{t-1}} - 1 \quad\text{(simple return)}, \qquad r_t = \ln\frac{P_t}{P_{t-1}} = \ln(1+R_t) \quad\text{(log return)}.
```

```python
R = returns.simple_returns(prices)
r = returns.log_returns(prices)
```

On a typical 1% day the two differ by about $R^2/2 = 5 \times 10^{-5}$ (half a basis point); on the largest days of March 2020 (about ±10%) they differ by 40–65 bp.

**What it means:** expanding the logarithm, $r = R - R^2/2 + \dots$, so the two agree for small moves and $r \lt R$ always. Both are used, because each adds up correctly in a different direction (the next two steps).

## Step 6. Add log returns over time

The total growth telescopes:

```math
\ln\frac{P_T}{P_0} = \sum_{t=1}^{T} r_t .
```

On SPY, the sum of 3,773 daily log returns and $\ln(P_{\text{end}}/P_{\text{start}})$ agree to six decimals (both 1.918802).

**What it means:** log returns are the natural unit for anything over time: multi-day returns, statistics, and models of price dynamics.

## Step 7. Add simple returns across assets

A portfolio with dollar weights $w_i$ (fractions of its value) earns

```math
R^{\text{port}}_t = \sum_i w_i R_{i,t} .
```

Averaging *log* returns instead is only approximate: for a 50/50 KO/PEP portfolio the error is tiny on a typical day (0.02 bp) but always of the same sign, up to 8 bp.

**What it means:** portfolio P&L, backtests and weights use simple returns.

<details>
<summary>Derivation, Jensen's inequality, and volatility drag</summary>

With $n_i$ shares, value $V_t = \sum_i n_i P_{i,t}$ and weights $w_i = n_i P_{i,t-1}/V_{t-1}$:

$$R_t^{\text{port}} = \frac{V_t}{V_{t-1}} - 1 = \sum_i \frac{n_i P_{i,t-1}}{V_{t-1}}\Big(\frac{P_{i,t}}{P_{i,t-1}} - 1\Big) = \sum_i w_i R_{i,t}.$$

The same fails for log returns because $\ln$ of a weighted average is not the weighted average of $\ln$. Since $\ln$ is concave, the weighted log return is always the smaller (**Jensen's inequality**), which is why the error has one sign.

**Volatility drag.** Taking expectations of $r = R - R^2/2 + \dots$ for returns with mean $\mu$ and variance $\sigma^2$ gives $\mathbb E[r] \approx \mu - \sigma^2/2$: the average simple return overstates the compound growth rate. Example: +50% then −50% averages 0% but loses 25%. Exercise 1 checks this on SPY.

</details>

## Step 8. Measure volatility and annualise it

**Volatility** $\sigma$ is the standard deviation of returns. Statistics are quoted per year:

```math
\mu_{\text{ann}} = 252\,\mu_{\text{daily}}, \qquad \sigma_{\text{ann}} = \sqrt{252}\,\sigma_{\text{daily}} .
```

```python
returns.summary(r)  # annualised mean and volatility, skewness, excess kurtosis
```

Annualised volatility ranges from about 14–17% (XLP, KO, SPY, PEP) to about 28% (XLE, JPM, AAPL).

**What it means:** the square root comes from diffusion. If daily returns are uncorrelated, their variances add, so the variance of a $T$-day return is $T$ times the daily one and its standard deviation grows like $\sqrt T$, just as $\langle x^2\rangle = 2Dt$ for a diffusing particle.

> [!NOTE]
> Volatility is not constant: a rolling 21-day estimate for SPY sits near 10–15% for long stretches, then jumps (above 90% in March 2020). Turbulent days come in bunches; this is **volatility clustering** (Module 2).

<details>
<summary>When the square-root-of-time rule fails: autocorrelated returns</summary>

With $\rho_k$ the correlation between returns $k$ days apart,

$$\operatorname{Var}\Big(\sum_{t=1}^{T} r_t\Big) = T\sigma^2\Big(1 + 2\sum_{k=1}^{T-1}\big(1-\tfrac{k}{T}\big)\rho_k\Big).$$

So the $\sqrt{252}$ rule assumes no autocorrelation (returns need not be Gaussian, only uncorrelated) and constant variance. In the notebook, volatility measured from monthly returns is 10–25% *lower* than from daily returns for most assets, because daily returns are slightly negatively autocorrelated. For a mean-reverting spread, the thing stat arb trades, the variance stops growing altogether (Module 5).

</details>

## Step 9. Check how fat the tails are

Standardise SPY's daily returns and compare them with a Gaussian. Two numbers summarise the shape:

```math
\text{skewness} = \frac{\mathbb E[(x-\mu)^3]}{\sigma^3}, \qquad \text{excess kurtosis} = \frac{\mathbb E[(x-\mu)^4]}{\sigma^4} - 3 .
```

Both are 0 for a Gaussian. For our ten assets the skewness is negative (big down days are bigger than big up days) and the excess kurtosis ranges from 5 (AAPL) to 27 (CVX).

**What it means:** returns have **fat tails**: extreme days are far more common than a Gaussian predicts. A Gaussian puts a 5σ day at probability $5.7 \times 10^{-7}$, about once in 7,000 years of trading; SPY had nine of them in 2010–2024.

> [!WARNING]
> A long/short book is hedged against *typical* co-movement. On extreme days correlations change and hedges break, so positions that are individually small can lose together.

## Step 10. Go long, go short, and stay market-neutral

Being **long** means owning an asset (you profit if it rises); being **short** means borrowing it and selling it, to buy it back later (you profit if it falls). Stat arb holds both. Measure each asset's sensitivity to the market, its **beta** (the slope of its daily return regressed on SPY's):

```python
beta = R.cov()["SPY"] / R["SPY"].var()
```

KO and PEP have betas near 0.6, XOM 0.88, JPM about 1.2. One dollar long XOM and one dollar short KO has equal dollar sizes, but a net beta of $0.88 - 0.60 = +0.28$: it still gains when the market rises.

**What it means:** with $w_i$ the dollar weight of each position (negative for shorts), a book is **dollar-neutral** if $\sum_i w_i = 0$ and **beta-neutral** (market-neutral) if $\sum_i w_i \beta_i = 0$. They are not the same: to be beta-neutral here you would short about 1.47 dollars of KO per dollar of XOM. Stat arb aims for both, so that profit comes from the *relative* move of the legs.

> [!NOTE]
> *Physics analogy:* a differential measurement. Subtracting two signals with a large common-mode component (the market) leaves the small relative signal. The analogy is imperfect because beta, the "common-mode gain", is estimated with error and drifts.

> [!NOTE]
> Shorting has costs and risks of its own: you pay the lender a **borrow fee** and any dividends, your loss is unbounded if the price rises, and the lender can recall the shares (Module 6).

## Step 11. Rebuild the S&P 500 on any past date

```python
current, changes = universe.load_sp500_tables()  # 503 members today, 415 recorded changes
universe.sp500_members_asof("2016-01-04", current, changes)
```

The index's membership changes over time: companies are added when they grow and removed when they shrink, are acquired or fail (**index reconstitution**, about 20–30 changes a year). `members_asof` starts from today's list and undoes every later change.

**What it means:** this gives **point-in-time** membership, the index exactly as it was known on each date. As a check, the reconstructed count should stay near 503. It does to within about 1% for the last decade, then drifts up to about 516 before 2007, where Wikipedia's changes table is incomplete.

<details>
<summary>The reconstruction formula, and why point-in-time data is expensive</summary>

Let $M_t$ be the member set on date $t$, and let each change $c$, effective on date $d_c$, add a ticker $a_c$ and remove a ticker $r_c$. Undoing the changes in reverse date order gives

$$M_t = \Big(M_{\text{today}} \setminus \lbrace a_c : d_c \gt t\rbrace\Big) \cup \lbrace r_c : d_c \gt t\rbrace .$$

Both Wikipedia pages are pinned to fixed revisions, so the result is reproducible.

**Point-in-time data** in general means everything as it was known on each date: membership, prices including companies that later disappeared, and company accounts as first reported. It is expensive because someone had to record it at the time, every day, and keep the losers (commercial sources: CRSP, Compustat Point-in-Time).

</details>

## Step 12. Count how much the index changed

```
members today that were not members ten years ago: 145
members ten years ago that are gone today:          150
```

**What it means:** about 30% of today's index wasn't in it ten years ago, and companies join *because* they did well. Any study that starts from today's list silently selects the winners.

## Step 13. Simulate survivorship bias, where the truth is known

Simulate 2,000 stocks for ten years as random walks with **zero expected return**. A stock that falls below 20% of its starting price is **delisted** (removed from the exchange) and frozen there.

| | stocks | annualised return |
|---|---|---|
| all stocks | 2000 | ≈ 0.1% |
| survivors only | 1418 | ≈ 3.0% |

**What it means:** 29% of stocks were delisted, and the survivors show +3% a year purely because the losers were removed. This is **survivorship bias**: studying only assets that still exist today drops the ones that failed, and survival is correlated with past returns.

> [!NOTE]
> *Physics analogy:* Malmquist bias. A flux-limited survey only sees stars bright enough to detect, so the sample's mean luminosity overstates the population's.

## Step 14. Measure survivorship bias in real data

Download every ticker that was an S&P 500 member at any month-start in 2016–2025 (724 tickers) and build three **equal-weight** portfolios (the same amount in every stock, rebalanced daily):

| Portfolio, 2016–2025 | Annualised return |
|---|---|
| today's 503 members, held for the whole decade | 18.1% |
| point-in-time members (as of the previous close) that have Yahoo data | 13.0% |
| RSP, the real S&P 500 equal-weight ETF | 11.6% |

**What it means:** today's members beat the real, investable index by about 6 percentage points a year, but nobody could have bought that portfolio in 2016. Point-in-time membership removes most of the gap. The rest remains because 123 of the 724 tickers return no data at all: about 20% of the 2016 members are missing, and they are exactly the companies that later disappeared.

> [!WARNING]
> Survivorship bias is a form of look-ahead: the universe was chosen with information from the future. The honest benchmark is always something investable at the time, here RSP or SPY.

## Step 15. Check for recycled tickers

Exchanges reuse ticker symbols. The notebook asks: did a ticker's Yahoo price history start only *after* its S&P 500 membership ended?

```
STI  member until 2019-12   Yahoo history starts 2022-05   max daily move +294%
SE   member until 2017-02   Yahoo history starts 2017-10
ADT  member until 2016-05   Yahoo history starts 2018-01
```

**What it means:** these are **recycled tickers**: an old symbol now belongs to a different company. STI was SunTrust Banks (merged into Truist in 2019); today's STI is an unrelated small stock. A careless "download every ticker ever in the index" study would mix them in.

> [!NOTE]
> The opposite problem is a **ticker change**: the same company under a new symbol (FB became META in 2022). A naive join by ticker splits one company into two, or loses its history.

## Step 16. Fake a profit by trading at the price you decided on

Rule: go long SPY after an up day, short after a down day. The signal uses day $t$'s close.

```
same-day (look-ahead): Sharpe  13.41
next-day (honest):     Sharpe  -0.35
```

**What it means:** trading at the same close you used to decide earns the day's absolute return every day, a Sharpe ratio no real strategy has ever had. This is **look-ahead bias**: using information that wasn't available when the decision was made. The project rule, signal at $t$ and trade at $t+1$, prevents this blatant form.

> [!NOTE]
> The **Sharpe ratio** is the average return divided by its standard deviation, annualised with $\sqrt{252}$: return per unit of risk. Module 6 covers it properly.

## Step 17. Fake a profit with a subtle leak

A common pattern: standardise a series, $z_t = (x_t - \bar x)/s_x$, and bet on reversion (short when $z_t \gt 0$, long when $z_t \lt 0$). Run it on 1,000 *pure random walks*, which are unpredictable by construction, trading correctly at $t+1$ in both versions:

| Normalisation | mean Sharpe | share of paths with Sharpe above 0 |
|---|---|---|
| full-sample mean and standard deviation (leaky) | 0.77 | 96% |
| expanding window, past data only (causal) | 0.02 | 51% |

**What it means:** the only difference is that $\bar x$ and $s_x$ were computed with the whole sample. The full-sample mean is a level the path is guaranteed to come back to, because it was computed from where the path went. Fitting hedge ratios or thresholds on all the data, as naive pairs trading does, leaks in the same way.

<details>
<summary>Look-ahead bias formally, and its common forms</summary>

The position decided at time $t$ may depend only on the data observed up to $t$. With $x_s$ the data of day $s$ and $\Pi$ the profit and loss (P&L):

$$w_t = f(x_1, x_2, \dots, x_t), \qquad \Pi_{t+1} = w_t R_{t+1}.$$

*Physics analogy:* causality; a realisable filter's response kernel vanishes for future times.

Common forms, from blatant to subtle: same-bar execution (Step 16); full-sample statistics such as normalisation, hedge ratios or thresholds (Step 17); centred windows, back-filling and interpolation; hindsight universes (Steps 13–14); revised vendor data; and timing details such as index changes announced days before they take effect, or earnings released after the close.

</details>

## Step 18. Catch look-ahead automatically

`checks.lookahead_violations` runs the **truncation test**: compute the signal on the full history and on the history cut at day $t$. For a causal signal the values up to $t$ must be identical:

```math
f(x_{1:T})_{1:t} = f(x_{1:t}) \quad \text{for all } t \le T.
```

```
full-sample z-score    LOOK-AHEAD
expanding z-score      ok
rolling 20-day mean    ok
centred rolling mean   LOOK-AHEAD
```

**What it means:** equivalently, changing future data must not change past signals. The test is cheap and generic, so every signal in this project gets it. Passing is evidence, not proof: it can't detect revised vendor data or a hindsight universe.

> [!TIP]
> It caught a real bug while this module was being written. The first `data.clean_prices` only forward-filled gaps *between* two prices (pandas' `limit_area="inside"`). On the day a price goes missing you can't know whether another will ever arrive, so that choice uses the future.

## Step 19. Align trading calendars and fill short gaps

Put SPY, Japan's Nikkei 225 and the UK's FTSE 100 on one date index. Exchanges have different holidays (a **trading calendar** is the set of days an exchange is open):

| | SPY | Nikkei 225 | FTSE 100 |
|---|---|---|---|
| missing days, raw | 86 | 156 | 75 |
| after `data.clean_prices(max_ffill=3)` | 0 | 3 | 0 |

`clean_prices` drops dates on which nothing traded, then **forward-fills** gaps of up to three days (carries the last price forward).

**What it means:** forward-filling is causal, because it only uses the past. Every filled day is a zero return, so long gaps are deliberately left missing rather than filled with an invented flat price.

> [!WARNING]
> Never back-fill or interpolate prices in a backtest: both use later prices to fill earlier gaps, which is look-ahead.

## Step 20. Remember that the same date is not the same time

Tokyo closes about 14 hours before New York, so a "daily" return dated $t$ covers different hours in each market:

```
              same date   SPY day t vs index day t+1
Nikkei 225     0.17          0.42
FTSE 100       0.49          0.15
```

**What it means:** this is **nonsynchronous trading**: prices recorded at different times. It creates lead–lag relations that look like predictability but can't be traded, because by Tokyo's next open the news is already in the price.

## Step 21. Spot stale prices

Amcor (AMCR) joined the US market in 2019, but Yahoo shows an earlier history with 669 zero-volume days and a 66-day run of identical prices.

**What it means:** a **stale price** is one that didn't come from a trade that day. Stale prices lower measured volatility and create fake autocorrelation, which can look like mean reversion. `data.sanity_report` counts flat runs and zero-volume days for every ticker.

## Step 22. Explain every big move

```python
flags = data.flag_returns(adj, threshold=0.5)  # 46 daily moves beyond ±50%, in 25 tickers
```

Each flag needs an explanation before the data is trusted. In our download there are three kinds:

- **real events:** GameStop's January 2021 short squeeze, PG&E's 2019 bankruptcy filing, the oil crash of 9 March 2020;
- **a different company under a recycled ticker:** STI (Step 15);
- **a bad adjustment:** Danaher's 2016 **spin-off** of Fortive (a company distributing shares of a subsidiary to its shareholders) was recorded by Yahoo as both a dividend and a split. The raw close rose 3.6% that day; the adjusted close shows +61%.

**What it means:** a 50% daily move in a large company is far more often a data error, a recycled ticker or a takeover than a trading opportunity. Any backtest holding DHR through July 2016 books a fake 61% gain.

> [!TIP]
> The project's defences: cache every download with its download date; run `data.sanity_report` and `data.flag_returns` on every new universe; explain every flag before trusting the data.

## Step 23. Choose the project's universes

| Universe | Contents | Known biases | Used in |
|---|---|---|---|
| **U1** | SPY, 11 sector ETFs, classic pairs (KO/PEP, XOM/CVX, EWA/EWC, GLD/GDX, V/MA, HD/LOW) | Low survivorship risk; XLRE and XLC have short histories | Modules 3 and 5 |
| **U2** | `LARGE_CAP_100`: 100 large S&P 500 members as of November 2026 | Survivorship-biased by construction: chosen because they are large today | Modules 3, 4, 5 and 6 |
| **U3** | Current S&P 500 plus sector ETFs, optionally filtered by point-in-time membership | Delisted members largely missing; reconstruction unreliable before about 2008 | Module 1 (this survivorship study) |

**What it means:** every result on U2 and U3 must be reported with these biases stated. U1 is mostly ETFs and long-lived large companies, so it is the safest place to start trading pairs (Module 3).

## Step 24. Exercises

Do these in the empty cells at the end of the notebook. Your answers aren't written here.

1. **Volatility drag.** Show numerically that the sum of SPY's daily log returns equals the log of total growth, and that the average simple return overstates the growth rate. Compare the gap with $\sigma^2/2$.
2. **Counting tail events.** Estimate the excess kurtosis of SPY's daily returns. How many days beyond 4 standard deviations would a Gaussian predict over these 15 years, and how many occurred?
3. **A first spread.** Build a portfolio one dollar long KO and one dollar short PEP (rebalanced daily) and plot its cumulative P&L next to each leg. How do the volatility and the market beta of the spread compare with each leg's?

4. **No-look-ahead test.** Read `statarb/checks.py` and `tests/test_checks.py`. Write a signal with a subtle leak of your own (for example a z-score using `rolling(..., center=True)`, or prices cleaned with `bfill`) and confirm the truncation test catches it. Explain in a paragraph why "changing future data must not change past signals" is equivalent to the truncation test.
5. **A ticker change and a delisting.** Find one ticker change (e.g. FB to META) and one delisting in U2's history. For each, describe exactly how it would corrupt a naive backtest.
6. **Short histories.** Quantify the missing data for XLRE and XLC (launched 2015 and 2018). Decide, and write down, how the project handles assets with short histories.

**Done when:** `load_prices` caches correctly, the README has a "Known data limitations" section, the no-look-ahead test exists (`tests/test_checks.py`), and you can explain every column of a price bar and every term in the glossary below without notes.

<details>
<summary>Interview questions (10), with key points</summary>

Write your own answer first, then open the key points.


**1. Why use log returns for time aggregation but simple returns for portfolio aggregation?**

<details>
<summary>Key points</summary>

Log returns telescope: $\sum_t r_t = \ln(P_T/P_0)$. Simple returns are linear in prices, so a portfolio's simple return is the weighted sum of its assets' simple returns. Neither property holds for the other kind. For small daily moves the two agree to $O(R^2)$, but the gap is systematic.

</details>

**2. What is an adjusted close, and what goes wrong if you backtest on unadjusted prices?**

<details>
<summary>Key points</summary>

Close back-adjusted for splits (÷k) and dividends (×(1 − D/P)) so that ratios are total returns. Unadjusted: fake crashes on split dates, a missing dividend yield (a large share of long-run return), wrong P&L on long/short pairs where one leg pays dividends. Yahoo's `Close` is already split-adjusted, and adjusted history changes after each new event, so record the download date.

</details>

**3. How do you annualise volatility, and what assumption does $\sqrt{252}$ rely on?**

<details>
<summary>Key points</summary>

Multiply daily σ by $\sqrt{252}$, because variances of uncorrelated returns add (diffusion). It assumes zero autocorrelation and constant variance, not Gaussianity. Autocorrelation adds covariance terms (negative autocorrelation means less long-horizon variance); volatility clustering means the daily σ itself varies.

</details>

**4. What does "market-neutral" mean, and is dollar-neutral the same as beta-neutral?**

<details>
<summary>Key points</summary>

Market-neutral: P&L insensitive to the market's direction, i.e. net beta ≈ 0. Dollar-neutral only equalises long and short dollars; if the legs have different betas the book still has market exposure (long 1 XOM / short 1 KO has net β ≈ +0.28). Beta-neutral sizes legs by beta. Betas are estimates and drift, so neutrality is approximate.

</details>

**5. Why are fat tails important for a strategy that holds offsetting long and short positions?**

<details>
<summary>Key points</summary>

Hedges are calibrated on typical days, and extreme days are far more common than Gaussian models predict (SPY: nine 5σ days in 15 years against one expected per ~7,000 years). In crises correlations shift and hedges break, so both legs can lose together, and leverage amplifies the loss.

</details>


**6. Define survivorship bias and look-ahead bias, and give a concrete example of each from your project.**

<details>
<summary>Key points</summary>

Survivorship: conditioning on survival inflates returns. Example: an equal-weight portfolio of today's S&P 500 members earned 18.1% a year over 2016–2025, against 11.6% for the real equal-weight ETF; even with point-in-time membership, about 20% of 2016 members have no free data. Look-ahead: a decision uses information from after the decision time. Example: a full-sample z-score mean-reversion rule earns a Sharpe ratio of about 0.8 on pure random walks. Survivorship is itself a form of look-ahead (a hindsight universe).

</details>

**7. What is point-in-time data, and why is it expensive?**

<details>
<summary>Key points</summary>

Data as it was known on each date: membership, prices including dead securities, fundamentals as first reported (not restated). It must be recorded at the time and kept forever, losers included. It can't be fully reconstructed after the fact, as our Wikipedia reconstruction shows (good for about a decade, then it drifts).

</details>

**8. Your backtest has a Sharpe ratio of 4. What data problems do you check first?**

<details>
<summary>Key points</summary>

Timing: is the signal from day $t$ traded at $t+1$? Run a truncation test. Full-sample fitting or normalisation. Universe: chosen with hindsight? Delisted names included? Prices: adjusted for splits and dividends, and are the adjustments right (spin-offs)? Outliers: any 50% days, recycled tickers, stale prices creating fake mean reversion? Then costs and capacity (Module 6). Only after all that consider that it might be real.

</details>

**9. How did you handle missing prices and different trading calendars?**

<details>
<summary>Key points</summary>

Align on the union of dates; drop dates when nothing traded; forward-fill at most 3 days (causal, unlike back-fill or interpolation); leave longer gaps missing so no fake flat prices are invented. Watch for nonsynchronous closes across time zones (Nikkei vs SPY correlation 0.17 same day, 0.42 lagged), and for assets with short histories, which need an explicit rule.

</details>

**10. How would you test automatically that a strategy has no look-ahead?**

<details>
<summary>Key points</summary>

Truncation test: compute signals on the full data and on data cut at many dates $t$; values up to $t$ must match. Equivalently, perturbing future data must not change past signals. It catches full-sample statistics, centred windows, `shift(-1)`, back-filling, and subtle cases such as filling only "inside" gaps. Passing is evidence, not proof (it can't detect revised vendor data or a hindsight universe).

</details>

</details>

<details>
<summary>Glossary of terms in this module</summary>

| Term | Meaning |
|---|---|
| Stock / share; ticker | A unit of ownership in a company; its trading symbol (KO, SPY) |
| Bar, OHLCV | One period's open, high, low, close prices and volume |
| Bid / ask / spread | Best price to sell at / to buy at / their gap |
| ETF; index | A basket that trades like a single stock; a rule-based benchmark basket (S&P 500) |
| Universe | The set of assets studied or traded |
| Corporate action; stock split | Event that changes the price but not holders' wealth; $k$ shares at $1/k$ of the price |
| Dividend / ex-dividend date | Cash paid per share / first day a buyer no longer receives it |
| Adjusted close | Close back-adjusted for splits and dividends so its ratios are total returns |
| Price return / total return | Return from price changes only / including dividends |
| Simple return $R$ / log return $r$ | $P_t/P_{t-1} - 1$, adds across assets / $\ln(P_t/P_{t-1})$, adds over time |
| Volatility; annualise | Standard deviation of returns; mean × 252, volatility × $\sqrt{252}$ |
| Volatility drag | Compound growth falls short of the average simple return by about $\sigma^2/2$ |
| Volatility clustering | Large moves tend to follow large moves |
| Skewness / excess kurtosis | Third standardised moment / fourth minus 3 |
| Fat tails | Extreme moves far more frequent than a Gaussian predicts |
| Long / short; borrow fee | Own the asset / borrow and sell it; the cost of borrowing shares |
| Beta | Sensitivity of an asset's return to the market's |
| Dollar-neutral / beta-neutral | Long and short dollars equal / net market sensitivity zero |
| Basis point (bp) | 0.01%, i.e. $10^{-4}$ |
| Index reconstitution | Periodic changes to an index's membership |
| Point-in-time data | Data exactly as known on each historical date |
| Survivorship bias | Testing only on assets that still exist today, dropping those that failed or disappeared |
| Delisting | Removal from an exchange (bankruptcy, merger, takeover) |
| Equal-weight portfolio | The same dollar amount in every asset, rebalanced back to equal weights |
| Recycled ticker / ticker change | A different company under an old symbol / the same company under a new symbol |
| Look-ahead bias | Using information not available at decision time |
| Sharpe ratio | Average return over its standard deviation, annualised (Module 6) |
| Truncation test | A causal signal's past values don't change when the future is removed |
| Trading calendar | The days an exchange is open, including holidays |
| Forward fill | Carrying the last known price forward over a gap (causal) |
| Nonsynchronous trading | Prices of different assets or markets recorded at different times |
| Stale price | A price that didn't come from a trade that day |
| Spin-off | A company distributing shares of a subsidiary to its own shareholders |

</details>

<details>
<summary>References and further reading</summary>

- Harris, *Trading and Exchanges* (2003), Chapters 1–4 (skim): market structure, orders, spreads.
- Tsay, *Analysis of Financial Time Series* (3rd ed., 2010), Chapter 1: returns and their distributional properties.
- Bouchaud & Potters, *Theory of Financial Risk and Derivative Pricing* (2nd ed., 2003), Chapter 1: fat tails.
- Brown, Goetzmann, Ibbotson & Ross, "Survivorship bias in performance studies", *Review of Financial Studies* 5(4) (1992).
- Lo & MacKinlay, "An econometric analysis of nonsynchronous trading", *Journal of Econometrics* 45 (1990).
- López de Prado, *Advances in Financial Machine Learning* (2018), Chapter 2, and his "seven sins of quantitative investing".

</details>
