# Module 5 — Cointegration and the Ornstein–Uhlenbeck half-life

This is Module 5. The folder is `modules/06-cointegration` because Module 1 fills two folders, so from Module 2 on the folder number is one ahead of the module number.

**The question.** Module 3 paired stocks whose prices had stayed close for a year. Two prices can shadow each other and then drift apart for good. Closeness describes the past. It is not a force. This module asks a sharper question: is there a mix of the two prices that is pulled back toward a fixed level, how fast is that pull, and what happens if you bet on it?

**What happens below.** Six moves, in this order.

1. Build a fake pair where the pull is known, and check that the method recovers it.
2. Show that the ordinary stationarity test over-rejects once the mix has been fitted, and switch to the corrected test.
3. Run that test on six well-known pairs in four successive windows.
4. Count every pair in one sector and compare the number of passes with pure noise.
5. Measure the speed of the pull, and how biased that measurement is in a short sample.
6. Trade only the windows that pass, with the speed used as a clock, and read the profit and loss.

A **stock** is a share in a company. Its short name, the **ticker**, is what the tables use: KO is Coca-Cola, PEP is Pepsi. A **pair** is two stocks held against each other, one bought and one sold, so the bet is on the gap rather than on the market going up. Prices here are **adjusted closes**: the published close, rewritten so that a split or a dividend does not look like a crash. We use the **log price**, the natural logarithm of that close, because a change in the log price is a percentage change. A **trading day** is a day the exchange is open, about 252 a year.

Notebook: [`notebook.ipynb`](notebook.ipynb). Code: [`statarb/coint.py`](../../src/statarb/coint.py), [`statarb/ou.py`](../../src/statarb/ou.py), [`statarb/stats.py`](../../src/statarb/stats.py), [`statarb/signals.py`](../../src/statarb/signals.py).

> [!TIP]
> **How to read these notes.** The numbered steps are the main path. Boxes are optional: notes and warnings are short asides; collapsed sections (click to expand) hold derivations, extra jargon and interview-level detail.

## Step 1. Plant a pair whose pull you know

Market data comes later. The first check is a pair we simulated, so the right answer is known. If the method cannot find a pull we put there, it is not ready for Coca-Cola.

A **random walk** adds an independent shock every day. The shocks accumulate, and the spread of possible values grows like the square root of time: a particle doing free diffusion. A series is **stationary** when its mean and its spread stay put as time goes on: a particle in a trap. Module 2 built both processes.

Let $x$ be a random walk. Let $u$ be a stationary series that forgets its past (an AR(1) with coefficient $\phi$ below 1). Build

```math
y_t = \alpha + \beta x_t + u_t .
```

Then $y$ is a random walk too, because it inherits $x$. The mix $y - \beta x$ equals $u$, which stays in a band. Two non-stationary series with a stationary mix are **cointegrated**. The weight $\beta$ is the **hedge ratio**: how many units of $x$ you hold against one unit of $y$ so the shared wandering cancels. In the simulation $\beta$ is planted at 1.40, the intercept $\alpha$ at 2, and $x$ starts near 40. The run is 500 days.

The estimate is an **Engle–Granger** regression. Regress $y$ on $x$ with an intercept, by ordinary least squares. The **residual** is the part of $y$ the line does not explain, $y - \hat\alpha - \hat\beta x$. Then test whether that residual is stationary. The test used here is the corrected one from Step 2. Its **p-value** is the fraction of pure-noise experiments that would look at least this extreme. A tiny p-value means "no pull" is a poor description of this sample.

An **impostor** gets the same $x$ plus a second random walk instead of $u$. Its price tracks $x$ for long stretches. Nothing pulls the gap back, so no hedge ratio can make the gap stationary.

```python
pair = cointegrated_pair(500, beta=1.4, phi=0.7, alpha=2.0, x0=40, seed=7)
engle_granger(pair.y, pair.x)
```

![A cointegrated pair, an impostor sharing the same trend, and the two gaps](figures/cointegrated-spread.png)

**Figure 1.** Left: $x$ (grey), the cointegrated $y$ (blue) and the impostor (red) over 500 days. Right: the fitted residual of $y$ on $x$, which stays in a band, and the impostor's gap, which wanders off.

**What came out.** The fitted hedge ratio is 1.39 against the planted 1.40. The p-value on the blue residual is $2 \times 10^{-12}$. The impostor's p-value is 0.58.

**What it means.** The regression finds the spring that was planted, and it does not declare a spring when the gap is free diffusion. Tracking, which is what the left-hand panel shows for both the blue and the red line, is the wrong thing to be impressed by. The right-hand panel is the test.

> [!NOTE]
> **Cointegration and correlation answer different questions.** Correlation says the two series moved together. The impostor moves with $x$ and its p-value is 0.58. Cointegration says a mix of them is pulled back. High correlation with a wandering gap is the usual trap.

## Step 2. Use the critical values that belong to a fitted residual

Step 1 trusted a p-value. The ordinary stationarity test would have been the wrong table, and this step measures how wrong.

The **Augmented Dickey–Fuller (ADF)** test is the stationarity test for a series you simply observed. The null is a **unit root**: the series is a random walk, with no pull. `stats.adf` reports that ordinary p-value. Dickey and Fuller tabulated it in 1979.

Engle–Granger does something extra before the test. It chooses $\hat\beta$ to make the residual as calm as possible. The ADF table was not built for a series that has been fitted, so it rejects "no pull" too often. James MacKinnon tabulated the distribution of the ADF statistic on an estimated residual. That is the p-value `engle_granger` returns as `pvalue`. The field `adf_pvalue` is the ordinary one, kept so the mistake is visible.

The check is 400 pairs of independent random walks, 250 days each. No pair has a spring. A test with a 5% threshold should flag about 20 of them if the critical values are right.

```python
engle_granger(y, x)  # pvalue is MacKinnon; adf_pvalue is the ordinary ADF p-value
```

| Test on the residual | Rejected at 5% |
|---|---|
| Ordinary ADF | 18.5% (74 pairs) |
| Engle–Granger, MacKinnon | 7.5% (30 pairs) |

One draw of the cointegration critical values is -3.94 at 1%, -3.36 at 5% and -3.06 at 10%. The statistic has to be more negative than the critical value to reject. An ordinary ADF 5% critical value, for a long series with an intercept and no fitted hedge ratio, sits near -2.9. The bar moves.

![Rejection rates of ordinary ADF and MacKinnon tests on independent random walks](figures/critical-value-trap.png)

**Figure 2.** How often a 5% test flags a pair of independent random walks. The dashed line is 5%. Four hundred pairs, 250 days each.

**What it means.** Read `pvalue`, the MacKinnon number. Ordinary ADF flags 18.5% of pairs that were built with no relationship. MacKinnon flags 7.5%. That is closer to 5%, and still a bit high: with 400 draws the standard error on 7.5% is about 1.3 percentage points. A pass is a statement about one sample. The next step asks whether the same pairs pass again in a later sample.

<details>
<summary>Why a fitted residual needs its own table</summary>

Under the null, $x$ and $y$ are independent random walks, and there is no true hedge ratio. Ordinary least squares still returns some $\hat\beta$. Subtracting $\hat\beta x$ removes part of the slow wandering, so the residual looks calmer than a raw random walk and the ADF statistic moves toward rejection. MacKinnon (2010) tabulates that shifted statistic. `statsmodels.tsa.stattools.coint` uses his table. Dickey and Fuller (1979) tabulated the statistic for a series that was not a residual. Figure 2 is what happens when the second table is used on the first problem.

</details>

## Step 3. Ask six famous pairs, four times each

A test that flags 7.5% of noise will flag some real pairs by luck. If two businesses really share a spring, the same pair should pass in window after window. This step runs the test on a fixed list and refuses to treat one window as a property of the companies.

The list is six textbook pairs. The tickers in the table are alphabetical, later name over earlier name, which is the direction of the regression:

| Pair in the table | What the two legs are |
|---|---|
| PEP/KO | Pepsi against Coca-Cola |
| XOM/CVX | ExxonMobil against Chevron |
| EWC/EWA | a Canada stock-market fund against an Australia fund |
| GLD/GDX | a gold-bullion fund against a gold-miners fund |
| V/MA | Visa against Mastercard |
| LOW/HD | Lowe's against Home Depot |

Each pair is tested on log prices in four windows: 2007–2011, 2012–2016, 2017–2021 and 2022–2025. The sample starts in 2007 because the gold-miners fund, GDX, starts in 2006. On log prices the hedge ratio is an elasticity. $\beta = 1.8$ means a 1% move in the earlier ticker is offset with about 1.8% of the later one. Engle–Granger is not symmetric: regressing Coca-Cola on Pepsi is a different experiment from regressing Pepsi on Coca-Cola. Every number below uses the same direction, later ticker on earlier ticker.

The cells are MacKinnon p-values. Bold marks a pass at 5%.

| Pair | 2007–2011 | 2012–2016 | 2017–2021 | 2022–2025 |
|---|---|---|---|---|
| PEP/KO | 0.39 | **0.015** | 0.18 | **0.040** |
| XOM/CVX | 0.70 | 0.11 | 0.67 | 0.62 |
| EWC/EWA | 0.054 | 0.055 | 0.21 | 0.86 |
| GLD/GDX | 0.79 | 0.22 | **0.007** | 0.40 |
| V/MA | 0.23 | 0.23 | **0.010** | **0.007** |
| LOW/HD | 0.23 | 0.52 | 0.090 | 0.18 |

**What came out.** Five of the 24 windows pass. Pepsi/Coca-Cola passes twice. In 2012–2016 the hedge ratio is 1.78, which is the competitor hedge a person would expect. In 2022–2025 it is -0.31. A negative hedge ratio means the fitted mix buys both legs or sells both. The residual can look stationary around a combination that is not "long one soft-drink company, short the other." Australia/Canada, the textbook country pair, sits just above the line in the first two windows (0.054 and 0.055) and then fails, with p = 0.86 by 2022–2025. Exxon/Chevron never passes. Visa/Mastercard passes in both windows from 2017 on. Visa's history starts in 2008, so the 2007–2011 window has 956 days rather than about 1,260. Lowe's/Home Depot's closest call is 0.090.

**What it means.** A passing test is a property of the window. Five passes out of 24, scattered across different pairs and different decades, is what an unstable relationship looks like. One of the five passes has a hedge ratio of the wrong sign. The p-value does not check the sign.

> [!WARNING]
> A p-value below 5% with a nonsense hedge is still a pass of the statistical test. Read $\beta$ before treating the pair as a trade. Pepsi/Coca-Cola in 2022–2025 is the example: p = 0.040 and $\beta = -0.31$.

## Step 4. Count a whole sector against the false-positive rate

The six pairs were chosen because textbooks already like them. That choice can flatter the method. This step takes every pair inside one sector, with no hand-picking, and compares the number of passes with the noise rate from Step 2.

The sector is the twelve large financial companies in the project's large-cap list (banks, the two card networks, Berkshire Hathaway, and so on), using the names that were large in late 2025. Every unordered pair is tested once. Twelve names give $12 \times 11 / 2 = 66$ pairs. The test is the same log-price Engle–Granger regression. Two windows: 2016–2020 and 2021–2025.

If every pair were pure noise, a 5% test would pass about $0.05 \times 66 = 3.3$ times per window.

```python
scan_pairs(prices[financials])  # 12 names, 66 pairs, log prices
```

| Window | MacKinnon p < 0.05 | Ordinary ADF p < 0.05 |
|---|---|---|
| 2016–2020 | 4 of 66 (6%) | 4 of 66 (6%) |
| 2021–2025 | 12 of 66 (18%) | 21 of 66 (32%) |

Visa/Mastercard has the smallest p-value in 2016–2020 and the second smallest in 2021–2025. The other names at the top of the list are Berkshire Hathaway (BRK-B), JPMorgan (JPM), American Express (AXP) and Wells Fargo (WFC).

**What it means.** The 2016–2020 count, 4 against 3.3 expected, looks like the noise calculation from Step 2 plus a pair or two. The 2021–2025 count does not: 12 MacKinnon passes against about 3 expected, and 21 if the ordinary ADF p-value is used instead. Step 2 said the ordinary p-value would be worse, and it is. These firms share a sector, so some of the extra passes can be a real common exposure. The test was also run 66 times, and a scan reports the smallest p-values by construction. Either reading leads to the same next step. A ranked list of p-values is not a speed, and a trade needs the speed.

## Step 5. Read the half-life off the trap

"The residual is stationary" can mean a snap-back in a week or a crawl back over years. The trading rule needs the time, so this step fits it, first on data where the time is known.

Picture a particle in a **harmonic trap**, with strong friction and random kicks from the surroundings. The position crawls toward the bottom of the well and never quite settles, because the kicks keep arriving. With the friction strong enough that velocity drops out, the position obeys the **Ornstein–Uhlenbeck** equation

```math
dX = \theta(\mu - X)\,dt + \sigma\,dW, \qquad \theta \gt 0.
```

$\mu$ is the bottom of the trap. $\theta$ is the spring stiffness divided by the friction, in units of one over a trading day: a stiffer spring, or less friction, pulls harder. $\sigma$ is the strength of the kicks. The **half-life** $\ln 2 / \theta$ is how long a displacement takes to decay halfway back to $\mu$. At $\theta = 0$ the spring is gone and the particle diffuses, which is the random walk from Module 2.

Watched once a day, the same process is an AR(1). The coefficient is $\phi = e^{-\theta}$. A regression of the series on its own previous value, $X_t = c + \phi X_{t-1} + e_t$, recovers

```math
\theta = -\ln\phi, \qquad \mu = c / (1 - \phi), \qquad \tau_{1/2} = \ln 2 / \theta .
```

The equilibrium width of the cloud is $\sigma / \sqrt{2\theta}$. Step 6 uses that width as the unit of the trading signal. `fit_ou` is this regression.

```python
fit_ou(ou(5000, theta=0.05, mu=1.0, sigma=0.8, seed=1))
```

One path of 5,000 days, against the values that were planted:

| | $\theta$ | $\mu$ | $\sigma$ | half-life (days) |
|---|---|---|---|---|
| Planted | 0.050 | 1.00 | 0.80 | 13.9 |
| T = 5,000 | 0.0496 | 0.77 | 0.801 | 14.0 |

The spring constant, the kick strength and the half-life come back. The level is the noisy one. The particle only visits the bottom of the trap on the scale of the half-life, so 5,000 days are fewer independent looks at $\mu$ than the length suggests.

The short-sample check uses a slower spring, $\theta = 0.02$, whose true half-life is 35 trading days. Three hundred independent paths, each 80 days long, are fitted the same way.

![OU paths pulled back to the mean, and half-life estimates from short samples](figures/ou-half-life.png)

**Figure 3.** Left: twelve paths released from $X_0 = 6$ with a faster spring, $\theta = 0.08$, so the fall into the trap is visible inside the plot. Right: half-life estimates from the slow spring, samples of 80 days. The red line is the true half-life, 35 days. The dashed line is the median estimate, 9 days. The axis stops at 100 days so the pile-up is visible. Two of the finite estimates run longer and are left off.

**What it means.** Of the estimates that come out finite, 94% are below the truth. Four of the 300 samples find no pull at all ($\phi \ge 1$), so the half-life is undefined there. Eighty days is about two of the true half-lives, which is the sort of window a trading rule would like to use, and it is not long enough. A half-life quoted from a short formation window is a lower bound. The fit makes the spring look stiffer than it is.

<details>
<summary>The same equation as a Brownian particle</summary>

Uhlenbeck and Ornstein (1930) wrote this process down for the velocity of a Brownian particle. With strong friction the velocity drops out and the position itself obeys the equation above: an overdamped particle in a quadratic potential, kicked by thermal noise. The equilibrium variance $\sigma^2 / (2\theta)$ is the equipartition result for this trap. A stiffer spring holds the particle in a narrower band. The trading rule uses that width as a unit. It does not use the physics beyond the shape of the equation.

</details>

<details>
<summary>Why short samples make the spring look stiffer</summary>

Ordinary least squares pulls an AR(1) coefficient down. Kendall's approximation for the bias is $\mathbb{E}(\hat\phi) - \phi \approx -(1 + 3\phi)/T$. For a slow spread $\phi$ is near 1, so the bias is about $-4/T$. A window of 80 days knocks about 0.05 off $\phi$. The half-life is $-\ln 2 / \ln\phi$, and $\phi$ close to 1 turns that small knock into a large cut in the half-life. Figure 3 is this approximation in the simulator. A longer window is the cure. Failing that, refuse a half-life that was estimated from a couple of its own lengths.

</details>

## Step 6. Trade only a window that passed, and only for a couple of half-lives

The test says whether a mix was pulled back in the past. The half-life says how fast. A trading rule that uses both still has to be forbidden from seeing the year it trades. This step freezes every parameter on a formation window and applies them to the next year.

The book is the same six pairs. For each year from 2009 through 2025 the **formation window** is the two calendar years before, and the **trading window** is the year itself. On the formation window we estimate the hedge ratio, the level $\hat\mu$ and the equilibrium width $\hat\sigma_\infty = \hat\sigma / \sqrt{2\hat\theta}$, and then freeze them. The pair is eligible for that year only when the MacKinnon p-value is below 5% and the half-life is between 5 and 60 trading days. Otherwise that pair-year earns zero. A year in which no pair qualifies earns zero too.

The signal is a **z-score** in units of the frozen width,

```math
z_t = (s_t - \hat\mu) / \hat\sigma_\infty ,
```

where $s_t$ is the log-price residual $y_t - \hat\alpha - \hat\beta x_t$ on the trading window, using the frozen $\hat\alpha$ and $\hat\beta$. Enter when $z$ crosses $\pm 2$: buy the mix when it is far below the formation level, sell it when it is far above. Exit when $z$ crosses 0, back at the formation level. A **stop** closes the trade when $\lvert z\rvert$ crosses 4, and the rule stays flat while the residual is still past that line, so a blown-out spread is not re-entered the next day. A **time stop** closes the trade after twice the formation half-life. The position chosen on day $t$ earns the next day's simple return $R_{t+1}^{y} - \hat\beta R_{t+1}^{x}$. Flat days count as zero. This is a return on the money set aside for the book, before any trading cost.

That is 6 pairs times 17 years, so 102 pair-years. Thirteen qualify, spread over 11 of the 17 years. Visa/Mastercard is 6 of the 13.

| Trading year | Pair | Formation p | $\beta$ | Half-life (days) | Year's return |
|---|---|---|---|---|---|
| 2009 | LOW/HD | 0.001 | 0.85 | 8 | -19.3% |
| 2011 | LOW/HD | 0.021 | 0.70 | 17 | -7.4% |
| 2014 | GLD/GDX | 0.025 | 0.38 | 12 | +5.2% |
| 2015 | PEP/KO | 0.033 | 1.49 | 15 | -0.4% |
| 2016 | V/MA | 0.0002 | 1.31 | 8 | -2.5% |
| 2017 | EWC/EWA | 0.004 | 1.05 | 11 | +0.7% |
| 2019 | V/MA | 0.030 | 0.76 | 13 | +6.2% |
| 2020 | EWC/EWA | 0.036 | 0.88 | 12 | +13.8% |
| 2020 | V/MA | 0.017 | 0.80 | 9 | +16.7% |
| 2021 | XOM/CVX | 0.016 | 1.53 | 10 | -1.1% |
| 2021 | V/MA | 0.010 | 0.80 | 7 | +3.7% |
| 2024 | V/MA | 0.026 | 0.93 | 13 | +7.0% |
| 2025 | V/MA | 0.037 | 0.86 | 18 | -3.6% |

The book's daily return is the average of whichever pairs were eligible that day. Before costs, over 2009–2025:

| | Annual return | Annual volatility | Sharpe |
|---|---|---|---|
| Six pairs, money set aside the whole time | 0.1% | 6.9% | 0.02 |

The **Sharpe ratio** is the annualised average return divided by the annualised volatility. Over 17 years the standard error of a Sharpe ratio this small is about 0.24, and 0.02 sits inside it.

Six years earn exactly zero because the formation test let nothing through: 2010, 2012, 2013, 2018, 2022 and 2023. The best year is 2020, at +15.2%, the average of Australia/Canada (+13.8%) and Visa/Mastercard (+16.7%). The worst is 2009, at -19.3%, which is Lowe's/Home Depot on its own.

![Lowe's against Home Depot in 2009, with entry, stop and the days a position was open](figures/trading-rule.png)

**Figure 4.** Lowe's/Home Depot during 2009. The z-score uses the 2007–2008 fit: p = 0.001, $\beta$ = 0.85, half-life 8 trading days. Dashed red lines are the entry at $\pm 2$. Dotted lines are the stop at $\pm 4$. Shading is an open position. In March the z-score goes through -4 and the shading stops: the rule stays flat while the spread is past the stop. The year lost 19.3% before costs, with a position open on 64% of days.

**What it means.** The time stop on this fit is 16 trading days, and the spread keeps crossing $\pm 2$, so the rule is in the market most of the year even though each trade is on a short clock. The stop removes the days when the spread has blown out. The year is still a loss. A trailing z-score of about the same length, rebuilt every day from past prices only (`rolling_zscore`), correlates 0.49 with this frozen z-score. The two series move together. They are not the same object: the frozen one cannot see the trading year's average level.

The 0.1% a year is the whole answer to the money question. It is the average of a -19.3% year, a +15.2% year, six years of exact zeros, and the quieter years in the table.

> [!WARNING]
> Nothing here pays the bid–ask spread or the fee to borrow shares for the short leg. The classic pairs are the usual textbook names, a milder version of the survivorship problem in Module 1, and still a chosen list. Module 6 is where costs and a proper backtest belong.

<details>
<summary>Why a mean-reversion rule needs a stop</summary>

The exit at 0 only fires when the spread comes back to the formation level. If the relationship breaks, $z$ walks away and the position becomes a growing bet on the wrong hedge. The stop closes it when $\lvert z\rvert \gt 4$, and it does not reopen while the spread is still past the stop. The time stop covers the quieter failure: after two half-lives a displacement of a harmonic trap should be down to a quarter, so a trade still open has not done what the formation fit said it would. On Lowe's/Home Depot in 2009 the stop took the position off in March, and the year still lost 19.3%. Both stops are in `threshold_positions`. Neither uses a price from after the bar it acts on.

</details>

## Step 7. Exercises

Do these in the empty cells at the end of the notebook.

1. **The other regression.** Repeat Engle–Granger for Coca-Cola and Pepsi with the hedge ratio the other way round. How does $\beta$ change, and does the MacKinnon p-value agree?
2. **A shorter formation window.** Recompute the half-life of one classic pair on a 60-day window and on the surrounding two years. Which estimate is closer to the two-year figure, and what does the short-sample bias predict?
3. **No time stop.** Rerun the 2009 Lowe's/Home Depot year in Figure 4 with `max_hold=None` and compare the number of days in the market. What is the time stop doing that the z-score exit is not?

**Done when:** you can say, without the notebook open, why 5 of 24 windows passed, why one of those passes has a negative hedge ratio, why the 2021–2025 sector scan is above the false-positive count, and why 0.1% a year is the result rather than the Sharpe on its own.

<details>
<summary>Interview questions (4), with key points</summary>

Write your own answer first, then open the key points.

**1. Define cointegration. How is it different from correlation?**

<details>
<summary>Key points</summary>

Two series are cointegrated when each is non-stationary and some linear combination of them is stationary. The coefficient in that combination is the hedge ratio: how much of one you hold against the other so the shared random walk cancels. Correlation says they moved together. The impostor in Figure 1 tracks $x$ and fails the cointegration test (p = 0.58). A high correlation with a wandering gap has no restoring force.

</details>

**2. Why does Engle–Granger need different critical values from a plain ADF?**

<details>
<summary>Key points</summary>

ADF critical values are for a series you observed. The null is a unit root, a random walk. Engle–Granger tests a residual whose hedge ratio was estimated, and estimation removes some of the wandering, so the ADF statistic rejects too often. On 400 independent random-walk pairs of 250 days, ordinary ADF rejected 18.5% at a nominal 5% and MacKinnon's cointegration critical values rejected 7.5%. The 5% cointegration critical value was about -3.36, against about -2.9 for an ordinary ADF with an intercept.

</details>

**3. Write the OU process. How do you estimate the half-life, and how reliable is it?**

<details>
<summary>Key points</summary>

$dX = \theta(\mu - X) dt + \sigma dW$ with $\theta \gt 0$. It is the overdamped motion of a particle in a harmonic trap: $\theta$ is stiffness over friction, $\mu$ is the bottom of the well, and the half-life $\ln 2 / \theta$ is the time to halve a displacement. On daily data it is an AR(1) with $\phi = e^{-\theta}$, so $\theta = -\ln\phi$. Fit $\phi$ by regressing the spread on its lag. A long sample recovers it: at T = 5,000, $\theta$ came back as 0.0496 against 0.05. A short sample biases $\phi$ down (Kendall's approximation is about $-(1+3\phi)/T$), so the half-life comes out too short: median 9 days against a truth of 35, in samples of 80. Treat a formation half-life as a lower bound.

</details>

**4. Why does a mean-reversion strategy need a stop-loss?**

<details>
<summary>Key points</summary>

The exit closes the trade only when the spread returns to the formation level. If the relationship breaks, that return never happens and the loss grows with the spread. A stop at a wider z-score (here $\pm 4$, against entry at $\pm 2$) closes the trade and does not reopen it while it is still past the stop. A time stop at two half-lives caps the case where the spread never comes back on the schedule the fit promised. On Lowe's/Home Depot in 2009 the half-life was 8 days and the rule was in the market 64% of days. The stop flattened it in March, and the year still lost 19.3%.

</details>

</details>

<details>
<summary>Glossary of terms in this module</summary>

| Term | Meaning |
|---|---|
| Cointegration | Each series is non-stationary, but a linear combination of them is stationary |
| Hedge ratio | The coefficient $\beta$ in that combination, $y - \beta x$ |
| Engle–Granger test | Regress $y$ on $x$, then test the residual with MacKinnon's cointegration critical values |
| ADF test | Unit-root test for an observed series. The null is that the series is a random walk |
| Ornstein–Uhlenbeck process | $dX = \theta(\mu - X) dt + \sigma dW$, an overdamped particle in a harmonic trap |
| Half-life | Trading days for a displacement to decay halfway, $\ln 2 / \theta$ |
| z-score | The residual minus its formation level, divided by the formation equilibrium width |

</details>

<details>
<summary>References and further reading</summary>

- Engle and Granger, "Co-integration and error correction: representation, estimation, and testing", *Econometrica* 55(2) (1987).
- Dickey and Fuller, "Distribution of the estimators for autoregressive time series with a unit root", *Journal of the American Statistical Association* 74 (1979): the ordinary ADF table.
- MacKinnon, "Critical values for cointegration tests", Queen's Economics Department Working Paper 1227 (2010): the table Engle–Granger needs, and the one statsmodels uses.
- Uhlenbeck and Ornstein, "On the theory of the Brownian motion", *Physical Review* 36 (1930).
- Kendall, "Note on bias in the estimation of autocorrelation", *Biometrika* 41 (1954): the downward bias in $\hat\phi$.
- Gatev, Goetzmann and Rouwenhorst, "Pairs trading: performance of a relative-value arbitrage rule", *Review of Financial Studies* 19(3) (2006): the distance-method benchmark from Module 3, which this module asks a harder question of.

</details>
