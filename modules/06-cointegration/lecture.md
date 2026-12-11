# Module 5 — Cointegration and the Ornstein–Uhlenbeck half-life

The distance method in Module 3 pairs stocks whose prices stayed close. Closeness is not a restoring force: two random walks can shadow each other for a year and then drift apart for good. Cointegration is the restoring force. Two prices can each be a random walk, and a weighted difference of them can still be stationary. The weight is the hedge ratio. This module estimates it, tests it with the critical values that estimation requires, reads a half-life off the residual, and only then writes a trading rule. On the classic pairs the test passes in a minority of windows, and the rule earns little before costs.

Notebook: [`notebook.ipynb`](notebook.ipynb). Code: [`statarb/coint.py`](../../src/statarb/coint.py), [`statarb/ou.py`](../../src/statarb/ou.py), [`statarb/stats.py`](../../src/statarb/stats.py), [`statarb/signals.py`](../../src/statarb/signals.py).

> [!TIP]
> **How to read these notes.** The numbered steps are the main path. Boxes are optional: notes and warnings are short asides; collapsed sections (click to expand) hold derivations, extra jargon and interview-level detail.

## Step 1. Recover a hedge ratio you planted

```python
pair = cointegrated_pair(500, beta=1.4, phi=0.7, alpha=2.0, x0=40, seed=7)
engle_granger(pd.Series(pair.y), pd.Series(pair.x))
```

Build $y$ from a random walk $x$ plus a stationary spread:

```math
y_t = \alpha + \beta x_t + u_t, \qquad u_t = \phi u_{t-1} + \varepsilon_t, \quad |\phi| \lt 1.
```

$x$ and $y$ are both non-stationary. The combination $y - \beta x$ is stationary, so $x$ and $y$ are **cointegrated** and $\beta$ is the **hedge ratio**: how many units of $x$ hedge one unit of $y$. An impostor is given the same $x$ plus a second random walk instead of $u$. Its prices track $x$ for long stretches. Nothing pulls the gap back.

![A cointegrated pair, an impostor sharing the same trend, and the two gaps](figures/cointegrated-spread.png)

**Figure 1.** Left: $x$ (grey), the cointegrated $y$ (blue) and an impostor (red) over 500 days. Right: the fitted residual of $y$ on $x$, which stays in a band, and the impostor's gap, which wanders off.

**What it means:** the regression recovers $\beta$ as 1.39 against the planted 1.40. The MacKinnon p-value on the blue residual is $2 \times 10^{-12}$. The impostor's is 0.58. Tracking is not cointegration.

> [!NOTE]
> **Cointegration is not correlation.** Two stocks can be highly correlated because they share today's market move, and still not be cointegrated: the gap between them can be a random walk. The impostor is that case.

## Step 2. Use cointegration critical values, not ordinary ADF ones

```python
engle_granger(y, x)  # pvalue is MacKinnon; adf_pvalue is the ordinary ADF p-value
```

**Engle–Granger** regresses $y$ on $x$ with a constant, then tests the residual for a unit root. The **Augmented Dickey–Fuller (ADF)** test does that job for a series you simply observed: its null is a unit root, and `stats.adf` reports that ordinary p-value. A fitted residual is not an observed series. $\beta$ was chosen to make the residual as stationary as possible, so the ordinary critical values reject a unit root too often.

On 400 pairs of independent random walks, 250 days each, a 5% test should reject about 20 pairs if the critical values are right:

| Test on the residual | Rejected at 5% |
|---|---|
| Ordinary ADF | 18.5% (74 pairs) |
| Engle–Granger, MacKinnon | 7.5% (30 pairs) |

One draw of the cointegration critical values is -3.94 (1%), -3.36 (5%) and -3.06 (10%). An ordinary ADF 5% critical value for a long sample with a constant sits near -2.9, so the bar really does move.

![Rejection rates of ordinary ADF and MacKinnon tests on independent random walks](figures/critical-value-trap.png)

**Figure 2.** False-positive rate at a nominal 5% when both series are random walks. The dashed line is 5%.

**What it means:** read `pvalue`, not `adf_pvalue`. MacKinnon is closer to the nominal rate and still a bit high in this sample (the standard error on 7.5% with 400 draws is about 1.3 percentage points). Passing the test in one window says nothing about the next window. That is the next step.

<details>
<summary>Why a fitted residual needs its own table</summary>

Under the null, $x$ and $y$ are independent random walks, and the population $\beta$ can be anything: there is no true hedge. OLS still returns some $\hat\beta$, and the residual $y - \hat\alpha - \hat\beta x$ has had its low-frequency piece partly regressed out. The ADF statistic is shifted toward rejection. MacKinnon (2010) tabulates the distribution of that statistic, which is what `statsmodels.tsa.stattools.coint` uses. Dickey and Fuller (1979) tabulate the statistic for a series that was not a residual. The two tables answer different questions, and using the second one on the first problem is the trap in Figure 2.

</details>

## Step 3. Ask the same pairs again, five years later

```python
engle_granger(log_price[y], log_price[x])  # x is the alphabetically earlier ticker
```

The regression is on log prices, so $\beta$ is an elasticity: a 1% move in $x$ is hedged with $\beta$ percent of $y$. The direction matters. Engle–Granger is not symmetric, and every test below regresses the later ticker on the earlier one. The sample starts in 2007 because GDX starts in 2006. MacKinnon p-values:

| Pair | 2007–2011 | 2012–2016 | 2017–2021 | 2022–2025 |
|---|---|---|---|---|
| PEP/KO | 0.39 | **0.015** | 0.18 | **0.040** |
| XOM/CVX | 0.70 | 0.11 | 0.67 | 0.62 |
| EWC/EWA | 0.054 | 0.055 | 0.21 | 0.86 |
| GLD/GDX | 0.79 | 0.22 | **0.007** | 0.40 |
| V/MA | 0.23 | 0.23 | **0.010** | **0.007** |
| LOW/HD | 0.23 | 0.52 | 0.090 | 0.18 |

**What it means:** 5 of the 24 windows reject at 5%. PEP/KO passes twice, and the second time $\beta$ is -0.31: the residual is stationary around a hedge that shorts both legs, which is not the soft-drink spread anyone had in mind. EWA/EWC, the textbook country pair, sits just above the line in the first two windows and fails clearly after that. XOM/CVX never rejects. V/MA is the pair that keeps its relationship in the recent windows (Visa's history starts in 2008, so the first window has 956 days rather than about 1,260). A passing test is a property of the window.

> [!WARNING]
> A p-value below 5% with a nonsense hedge is still a pass of the statistical test. Look at $\beta$ before you trade it. The 2022–2025 PEP/KO result is the example.

## Step 4. Count a whole sector against the false-positive rate

```python
scan_pairs(prices[financials])  # 12 names, 66 unordered pairs, on log prices
```

The twelve current large-cap financials, every unordered pair once. At a true 5% false-positive rate, noise alone produces about 3.3 significant pairs.

| Window | MacKinnon p < 0.05 | Ordinary ADF p < 0.05 |
|---|---|---|
| 2016–2020 | 4 of 66 (6%) | 4 of 66 (6%) |
| 2021–2025 | 12 of 66 (18%) | 21 of 66 (32%) |

V/MA is the smallest p-value in 2016–2020 and the second smallest in 2021–2025. The same names (BRK-B, JPM, AXP, WFC) fill the rest of the top of the list.

**What it means:** 2016–2020 looks like the noise calculation from Step 2. 2021–2025 does not: 12 pairs against 3 expected, and ordinary ADF is worse, as the simulation said it would be. These firms share a sector, so some of the extra rejections can be real common exposure. The test was also run 66 times. Either way, a scan that just ranks p-values will hand you a list of pairs. Step 5 asks how fast those residuals actually come back.

## Step 5. Read the half-life off the spring

A stationary spread is what you see if you sample an **Ornstein–Uhlenbeck** process once a day:

```math
dX = \theta(\mu - X)\,dt + \sigma\,dW, \qquad \theta \gt 0.
```

$\theta$ is the pull toward the level $\mu$, per trading day. The **half-life** $\ln 2 / \theta$ is the time a displacement takes to decay halfway back to $\mu$. The exact one-day step is an AR(1) with coefficient $\phi = e^{-\theta}$, so a regression of the spread on its own lag recovers

```math
\theta = -\ln\phi, \qquad \mu = c / (1 - \phi), \qquad \tau_{1/2} = \ln 2 / \theta,
```

where $c$ is the intercept of that regression. The equilibrium standard deviation, used as the unit of the z-score in Step 6, is $\sigma / \sqrt{2\theta}$.

```python
fit_ou(ou(5000, theta=0.05, mu=1.0, sigma=0.8, seed=1))
```

One long draw against the planted values:

| | $\theta$ | $\mu$ | $\sigma$ | half-life (days) |
|---|---|---|---|---|
| Planted | 0.050 | 1.00 | 0.80 | 13.9 |
| T = 5,000 | 0.0496 | 0.77 | 0.801 | 14.0 |

The speed, the noise and the half-life come back. The level is the noisy one: the process only visits its mean on the scale of the half-life, so 5,000 days is fewer independent looks at $\mu$ than the length suggests.

![OU paths pulled back to the mean, and half-life estimates from short samples](figures/ou-half-life.png)

**Figure 3.** Left: twelve paths released from $X_0 = 6$ with $\theta = 0.08$, the harmonic trap seen in a time series. Right: half-life estimates from samples of 80 days, planted half-life 35 days (red) and median 9 days (dashed). The axis stops at 100 days so the pile-up below the truth is visible; two estimates run longer and are left off.

**What it means:** 94% of the finite short-sample estimates are below the truth, and 4 of the 300 samples find no pull at all ($\phi \ge 1$, half-life undefined). Eighty days is about two of the true half-lives, which is the length of window a trading rule would like to use, and it is not enough. A half-life quoted from a short formation window is a lower bound.

<details>
<summary>The same equation as a particle in a harmonic trap</summary>

Uhlenbeck and Ornstein (1930) wrote this process down for the velocity of a Brownian particle. With strong friction the velocity drops out and the position itself obeys the equation above: an overdamped particle in a quadratic potential, kicked by thermal noise. $\theta$ is the spring stiffness divided by the friction. A stiffer spring, or less friction, means a shorter half-life. $\sigma$ is the strength of the kicks. The equilibrium variance $\sigma^2 / (2\theta)$ is the equipartition result for this trap: a stiffer spring holds the particle in a narrower band. Nothing in the trading rule uses that picture, but it is why $\theta \gt 0$ is the whole game. At $\theta = 0$ the spring is gone and the particle diffuses, which is the random walk of Module 2.

</details>

<details>
<summary>Why short samples make the spring look stiffer</summary>

OLS pulls an AR(1) coefficient down. Kendall's approximation for the bias is $\mathbb{E}(\hat\phi) - \phi \approx -(1 + 3\phi)/T$. For a slow spread $\phi$ is near 1, so the bias is about $-4/T$: a window of 80 days knocks about 0.05 off $\phi$. Because the half-life is $-\ln 2 / \ln\phi$ and $\phi$ is close to 1, that small knock lands as a large cut in the half-life. Figure 3 is this approximation seen in the simulator. The cure is a longer window, or at least a refusal to trust a half-life estimated from a couple of its own lengths.

</details>

## Step 6. Trade with a stop and a clock

Formation is two calendar years. The hedge ratio, $\hat\mu$ and $\hat\sigma_\infty = \hat\sigma / \sqrt{2\hat\theta}$ are estimated there and frozen. The next calendar year is traded only if the MacKinnon p-value is below 5% and the half-life is between 5 and 60 trading days. The z-score uses those frozen numbers,

```math
z_t = (s_t - \hat\mu) / \hat\sigma_\infty,
```

with $s_t$ the log-price residual. Entry is at $\pm 2$, exit at 0, a stop at $\pm 4$, and a time stop at twice the formation half-life. The position decided on day $t$ earns the next day's simple return $R_{t+1}^{y} - \hat\beta R_{t+1}^{x}$. Days with no open position still count as zero, and so do years in which none of the six pairs qualified. This is a return on committed capital, before any cost.

Of 102 pair-years (6 pairs, 2009–2025), 13 qualify, in 11 of the 17 years. V/MA is 6 of the 13. Before costs:

| | Annual return | Annual volatility | Sharpe |
|---|---|---|---|
| Six classic pairs, 2009–2025 | 0.1% | 6.9% | 0.02 |

Six years earn exactly zero because the formation test let nothing through. The best year is 2020, at +15%, the average of EWA/EWC (+14%) and V/MA (+17%). The worst is 2009, at -19%, which is LOW/HD on its own. The standard error of a Sharpe ratio over 17 years is about 0.24 here, and 0.02 sits inside it.

![LOW/HD in 2009 with entry, stop and the days a position was open](figures/trading-rule.png)

**Figure 4.** LOW/HD during 2009. The z-score uses the 2007–2008 fit (p = 0.001, $\beta$ = 0.85, half-life 8 trading days). Dashed red lines are the entry at $\pm 2$, dotted lines the stop at $\pm 4$, and the shading is an open position. In March the z-score goes through -4 and the shading stops: the rule stays flat while the spread is past the stop. The year lost 19% before costs, with a position open on 64% of days.

**What it means:** the time stop is 16 trading days, and the spread keeps crossing $\pm 2$, so the rule is in the market most of the year even though each trade is on a short clock. The stop removes the blown-out days. It does not turn the year into a profit. A trailing z-score of the same length, built with `rolling_zscore` from past data only, correlates 0.49 with this frozen z-score: related, and not the same object. The frozen one cannot see the trading year's mean.

> [!WARNING]
> Nothing here pays the bid–ask spread or a borrow fee. The 0.1% a year is an average of a -19% year and a +15% year, among others. The classic pairs are the usual textbook names (U1, not a hindsight stock-picking universe), which is a milder version of the survivorship problem in Module 1, not a free pass. Module 6 is where costs and a proper backtest belong.

<details>
<summary>Why a mean-reversion rule needs a stop</summary>

The exit at 0 only fires when the spread comes back. If the cointegrating relationship breaks, $z$ walks away and the position becomes a growing bet on the wrong hedge. The stop closes it when $\lvert z\rvert \gt 4$, and it does not reopen while the spread is still past the stop. The time stop covers the quieter failure: after two half-lives a displacement should be down to a quarter, so a trade still open has not done what the formation fit said it would. On LOW/HD in 2009 the stop took the position off in March, and the year still lost 19%. Both stops are in `threshold_positions`; neither uses data from after the bar it acts on.

</details>

## Step 7. Exercises

Do these in the empty cells at the end of the notebook.

1. **The other regression.** Repeat Engle–Granger for KO and PEP with the hedge ratio the other way round. How does $\beta$ change, and does the MacKinnon p-value agree?
2. **A shorter formation window.** Recompute the half-life of one classic pair on a 60-day window and on the surrounding two years. Which estimate is closer to the two-year figure, and what does the short-sample bias predict?
3. **No time stop.** Rerun the trading year in the figure with `max_hold=None` and compare the number of days in the market. What is the time stop doing that the z-score exit is not?

**Done when:** the false-positive comparison and the OU recovery are in the notebook, and you can say what happened to the classic pairs without quoting the Sharpe on its own.

<details>
<summary>Interview questions (4), with key points</summary>

Write your own answer first, then open the key points.

**1. Define cointegration. How is it different from correlation?**

<details>
<summary>Key points</summary>

Two series are cointegrated when each is non-stationary and some linear combination of them is stationary. The coefficient in that combination is the hedge ratio. Correlation is about co-movement of returns (or of the series themselves) and says nothing about whether the gap comes back. The impostor in Figure 1 tracks $x$ and fails the cointegration test (p = 0.58). A high correlation with a random-walk spread is the usual trap.

</details>

**2. Why does Engle–Granger need different critical values from a plain ADF?**

<details>
<summary>Key points</summary>

ADF critical values are for a series you observed. Engle–Granger tests a residual whose hedge ratio was estimated, and estimation removes some of the random-walk piece, so the ADF statistic rejects too often. On 400 independent random-walk pairs of 250 days, ordinary ADF rejected 18.5% at a nominal 5% and MacKinnon's cointegration critical values rejected 7.5%. The 5% cointegration critical value was about -3.36, against about -2.9 for an ordinary ADF with a constant.

</details>

**3. Write the OU process. How do you estimate the half-life, and how reliable is it?**

<details>
<summary>Key points</summary>

$dX = \theta(\mu - X) dt + \sigma dW$ with $\theta \gt 0$. On daily data it is an AR(1) with $\phi = e^{-\theta}$, so $\theta = -\ln\phi$ and the half-life is $\ln 2 / \theta$ trading days. Fit $\phi$ by regressing the spread on its lag. A long sample recovers it: at T = 5,000, $\theta$ came back as 0.0496 against 0.05. A short sample biases $\phi$ down (Kendall's approximation is about $-(1+3\phi)/T$), so the half-life comes out too short: median 9 days against a truth of 35, in samples of 80. Treat a formation half-life as a lower bound.

</details>

**4. Why does a mean-reversion strategy need a stop-loss?**

<details>
<summary>Key points</summary>

The exit closes the trade only when the spread returns to its mean. If the relationship breaks, that never happens and the loss grows with the spread. A stop at a wider z-score (here $\pm 4$, against entry at $\pm 2$) closes the trade and does not reopen it while it is still past the stop. A time stop at two half-lives caps the case where the spread simply never comes back on schedule. On LOW/HD in 2009 the half-life was 8 days and the rule was in the market 64% of days; the stop flattened it in March, and the year still lost 19%.

</details>

</details>

<details>
<summary>Glossary of terms in this module</summary>

| Term | Meaning |
|---|---|
| Cointegration | Each series is non-stationary, but a linear combination of them is stationary |
| Hedge ratio | The coefficient $\beta$ in that combination, $y - \beta x$ |
| Engle–Granger test | Regress $y$ on $x$, then test the residual with cointegration critical values |
| ADF test | Unit-root test for an observed series. The null is that the series is not stationary |
| Ornstein–Uhlenbeck process | $dX = \theta(\mu - X) dt + \sigma dW$, a random walk pulled toward $\mu$ |
| Half-life | Trading days for a displacement to decay halfway, $\ln 2 / \theta$ |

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
