# Module 6: Honest backtesting

This is Module 6, the conclusion of the course. The folder is `modules/07-backtesting` because Module 1 fills two folders, so from Module 2 on the folder number is one ahead of the module number.

**The question.** Modules 3, 4 and 5 each built a pairs rule and reported a profit and loss before costs. A number like that can still be a leak, a missing cost, or the best of many tries. This module asks what those rules earn once the timing is honest, the costs are paid, and the fit is not allowed to see the years it trades.

**What happens below.** Six moves, in this order.

1. Build a backtester that holds yesterday's weights and earns today's return.
2. Read the Sharpe ratio with its error bar, plus drawdown and turnover.
3. Subtract a trading cost and a borrow fee, and find the cost that wipes out the mean.
4. Fit on the past and trade the next window, against a fit on the whole sample.
5. Count the tests before trusting a pass.
6. Re-run the three earlier strategies under those rules, and say what the numbers mean.

A **pair** is two assets held against each other, one bought and one sold. A **simple return** is the percentage change from one close to the next; portfolio profit and loss uses simple returns, because they add across assets. A **trading day** is a day the exchange is open, about 252 a year. A **basis point** is one hundredth of a percent.

Notebook: [`notebook.ipynb`](notebook.ipynb). Code: [`statarb/backtest.py`](../../src/statarb/backtest.py), [`statarb/metrics.py`](../../src/statarb/metrics.py), [`statarb/costs.py`](../../src/statarb/costs.py), [`statarb/validation.py`](../../src/statarb/validation.py).

> [!TIP]
> **How to read these notes.** The numbered steps are the main path. Boxes are optional: notes and warnings are short asides; collapsed sections (click to expand) hold derivations, extra jargon and interview-level detail.

## Step 1. Hold yesterday's weights, earn today's return

A **backtest** is a simulation of a trading rule on historical data. The project rule, from Module 0, is that a decision made with data up to the close of day $t$ is acted on at day $t+1$. The backtester is that rule written as a table.

The input is a table of **target weights**: on each day, the fraction of capital the rule wants in each asset. A pairs book that is one dollar long and one dollar short has weights $+1$ and $-1$. The backtester shifts those weights forward by one day, multiplies by that day's simple returns, and adds across assets.

```python
run(weights, asset_returns, lag=1)
```

The check is a simulated pair whose gap is pulled back, so the rule has a real spring to trade. `lag=1` is the project rule. `lag=0` fills at the same close that produced the signal.

![Growth of one dollar on a simulated pair, lag 1 against lag 0](figures/timing-rule.png)

**Figure 1.** The same simulated pair and the same threshold rule, filled two ways. The project rule waits one day. The same-close fill uses the close that produced the signal.

**What came out.** With `lag=1` the simulated book returns 59% a year with volatility 24% (Sharpe 2.45). With `lag=0` it returns 25% a year (Sharpe 0.98). The accounting identity holds: portfolio return equals held weights times asset returns, to numerical noise.

**What it means.** The two curves are not the same experiment. A mean-reversion signal fires after the gap has already opened. Filling at that same close books the opening of the gap, which is the wrong direction for the trade. The project rule earns the next day's return, after the decision. Same-close trading is look-ahead: the fill uses a price the decision had already seen. For this rule the leak happens to hurt. For the momentum rule in Module 1 it faked a Sharpe ratio of 13. Either way, the timing is wrong.

> [!WARNING]
> Look-ahead is not always a fake profit. It is always a different experiment from the one you could have traded. Check the timing before you interpret the sign of the bias.

## Step 2. Read the Sharpe ratio with its error bar

The **Sharpe ratio** is the average return divided by its standard deviation, annualised. Modules 3 to 5 quoted it as a rough signal-to-noise number. A Sharpe ratio estimated from a finite sample has an error bar.

Over $Y$ years, if daily returns were independent, the standard error of a Sharpe ratio near zero is about $1/\sqrt{Y}$. Ten years of data give an error bar of about 0.3. A Sharpe ratio of 0.2 from ten years is not distinguishable from zero.

**Drawdown** is the decline from a peak of the wealth curve to a later trough. **Turnover** is how many dollars the book trades, per dollar of capital. Step 3 charges costs on that turnover.

```python
metrics.summary(daily_returns)
metrics.turnover(result.turnover)
```

On the simulated pair from Step 1, `lag=1`, before costs: Sharpe 2.45 with standard error 0.57, maximum drawdown -12%, annual turnover 15.

![Wealth and drawdown of the simulated pair](figures/metrics-drawdown.png)

**Figure 2.** Top: growth of one dollar on the simulated pair, project timing, before costs. Bottom: the drawdown path, the decline from the previous peak.

**What it means.** The Sharpe ratio is large because the gap was planted to come back. The standard error says how wide the noise is around that estimate. Drawdown is the worst loss a holder would have sat through, which a Sharpe ratio does not show. Turnover is the raw material of the cost calculation.

<details>
<summary>The standard error of the Sharpe ratio</summary>

If daily returns are independent, with per-period Sharpe ratio $\mathrm{SR}$, the variance of the estimated Sharpe ratio is about $(1 + \mathrm{SR}^2/2)/T$ for $T$ observations. Annualising multiplies the Sharpe ratio by $\sqrt{252}$, and the standard error with it. When the annualised Sharpe ratio is near zero this is about $1/\sqrt{Y}$.

Lo (2002) inflates that variance when returns are autocorrelated. `metrics.sharpe_se(..., lo=True)` is that version. The lecture uses the independent-returns formula, which is enough to see whether two Sharpe ratios differ by more than noise.

</details>

## Step 3. Subtract trading costs and the borrow fee

A **transaction cost** is what you pay to trade: the bid-ask gap, commission, and the rest. Here it is a linear charge in basis points on every dollar traded. Opening one dollar long and one dollar short trades two dollars.

A **borrow fee** is what the lender charges to keep a short position open. Module 1 named it. It is an annual rate on the short notional, taken once per trading day.

The **break-even cost** is the trading cost, in basis points, that drives the average net return to zero, with the borrow fee held fixed.

```python
costs.linear_costs(result.turnover, bps=5)
costs.borrow_costs(result.short_exposure, bps_per_year=50)
```

On the simulated pair, with borrow held at 50 bp a year:

| Trade cost | Sharpe after costs |
|---|---|
| 0 bp | 2.44 |
| 5 bp | 2.41 |
| 20 bp | 2.32 |
| 40 bp | 2.20 |

The break-even trade cost on this planted pair is 389 bp.

![Sharpe ratio of the simulated pair against trading cost](figures/cost-sweep.png)

**Figure 3.** Sharpe ratio of the simulated pair after a 50 bp borrow fee, as the trading cost rises. The planted edge is large, so the curve falls slowly.

**What it means.** Costs come out of the mean and barely change the volatility, so the Sharpe ratio falls as the cost rises. A planted pair with a huge edge can survive costs that would kill a thin real edge. The rest of this module uses 5 bp per dollar traded and 50 bp a year to borrow the short leg. Those are teaching assumptions for liquid US names, not measurements. Step 6 is where they meet the real books.

> [!NOTE]
> Five basis points per dollar traded is a conservative all-in figure for large, liquid US stocks and ETFs, whose quoted spreads are often smaller. The point of the assumption is to stop treating a before-cost number as a result.

## Step 4. Fit on the past, trade the next window

**Walk-forward** evaluation splits the sample into a **formation window** and a later **trading window**, then rolls forward. Pair choice, scales and thresholds are frozen on the formation window. The trading window is not used to choose them. Module 3 already rolled 12-month formation and 6-month trading windows. This step makes that split the evaluation rule, and contrasts it with a fit on the whole sample.

The contrast is an **in-sample** fit: choose the pairs and the spread scale on the whole sample, then trade that same sample. That uses the future. Module 1 called a related leak look-ahead.

The check is a simulated universe of eight names in four planted pairs. Walk-forward uses 252 formation days and 126 trading days. The in-sample fit sees every day.

![Walk-forward against an in-sample fit on the simulated universe](figures/walk-forward-vs-insample.png)

**Figure 4.** After costs, on the simulated universe. Walk-forward chooses pairs on the past year and trades the next six months. The in-sample fit chooses pairs and the spread scale on the whole sample.

**What came out.** After costs, walk-forward Sharpe 2.81 with standard error 0.52. In-sample Sharpe 3.83 with standard error 0.47.

**What it means.** The in-sample curve is allowed to pick the pairs that happened to stay close over the whole sample, including the years it then trades. Walk-forward is the honest number. One split of the sample into train and test is not enough either: a single lucky test window can still flatter the rule. Rolling the split is what makes the later years a sequence of out-of-sample checks.

## Step 5. Count the tests before trusting a pass

A 5% test on pure noise rejects about 5% of the time. Module 2 defined the p-value and the false-positive rate. Run the test 66 times, the number of pairs in a sector of 12 names, and a handful of passes is the expected noise count. Module 5 already saw this on the financials scan.

**Multiple testing** is the fact that the best of many tries looks better than one try. Two corrections are enough for this course.

**Bonferroni** rejects only when the p-value is below $0.05/n$. It controls the chance of even one false pass. **Benjamini-Hochberg** controls the expected share of false passes among the reported discoveries. Both need the number of trials written down before the scan, not after the pretty p-values have been picked out.

```python
validation.bonferroni(pvalues)
validation.benjamini_hochberg(pvalues)
```

| Scan of 66 tests | raw p < 0.05 | Bonferroni | Benjamini-Hochberg |
|---|---|---|---|
| pure noise | 5 | 0 | 0 |
| 6 planted effects, 60 noise tests | 10 | 6 | 6 |

![Histogram of p-values from 66 noise tests](figures/multiple-testing.png)

**Figure 5.** P-values from 66 tests on pure noise. The dashed line is a raw 5% cut. The dotted line is the Bonferroni cut, $0.05/66$.

**What it means.** The noise scan produces five raw passes, which is what a 5% test promises, and no corrected passes. The mixed scan keeps the six planted effects after either correction, because those p-values were small enough to survive. A pair scan that reports every raw 5% pass is reporting the noise rate as well as any real pairs. Counting trials also applies to Sharpe ratios: the best of many backtests is higher than a single backtest of noise.

<details>
<summary>The deflated Sharpe ratio</summary>

Bailey and López de Prado (2014) ask whether an observed Sharpe ratio is larger than the Sharpe ratio you would expect as the best of $n$ trials of noise. `validation.deflated_sharpe` returns a probability: values near 1 mean the observed Sharpe ratio is hard to explain as the winner of many noise trials. It needs the trial count. A trial count invented after the fact is not a correction.

</details>

## Step 6. Re-run the three earlier strategies after costs

The three rules already built are re-run through this backtester, then charged 5 bp per dollar traded and 50 bp a year on the short leg.

- **Distance pairs** (Module 3): 12-month formation, 6-month trading, 20 closest pairs, enter at 2 formation standard deviations, exit at the crossing. Universe: U1 plus the twelve financials of U2, 2005-2025. U1 is SPY, the sector ETFs and the classic pairs. U2 is 100 large US stocks.
- **Clustered pairs** (Module 4): same windows and the same threshold rule, pairs chosen as the most correlated name inside each k-means cluster. Universe: U2, 2017-2025. Distance pairs on that same universe and those same windows are the comparison.
- **Cointegration** (Module 5): six classic pairs, two-year formation, one-year trading, trade only a window that passed the cointegration test with a half-life between 5 and 60 days, with a stop and a time stop. A pair-year with a non-positive hedge ratio is skipped.

| Book | Sharpe before costs | Sharpe after costs | Error bar | After-cost return | After-cost drawdown | Turnover / year | Break-even |
|---|---|---|---|---|---|---|---|
| Distance, Module 3 universe | -0.04 | -0.17 | 0.22 | -0.8% | -29% | 7.7 | already negative |
| Distance, U2, Module 4 windows | 0.47 | 0.35 | 0.34 | +2.4% | -10% | 10.3 | 28 bp |
| Clustered, U2 | 0.65 | 0.54 | 0.35 | +2.2% | -5% | 5.5 | 44 bp |
| Cointegration, classic pairs | 0.03 | -0.13 | 0.24 | -0.9% | -36% | 18.9 | 1 bp |

The before-cost distance Sharpe ratio, -0.04, matches Module 3. The before-cost clustered and U2 distance Sharpe ratios, 0.65 and 0.47, match Module 4. The before-cost cointegration Sharpe ratio, 0.03, matches Module 5. The new numbers are the after-cost column.

![Walk-forward books after costs](figures/closing-books.png)

**Figure 6.** Growth of one dollar on the four walk-forward books, after 5 bp trading cost and 50 bp borrow. The calendars differ: distance pairs on the Module 3 universe start in 2005, cointegration in 2009, the U2 books in 2017.

The in-sample contrast on the Module 3 universe is the leak from Step 4, now on real prices. Pairs and the spread scale chosen on the whole 2005-2025 sample produce a before-cost Sharpe ratio of 1.02. The walk-forward book on the same universe produces -0.04.

![Distance pairs: walk-forward against a whole-sample fit](figures/distance-insample-vs-walkforward.png)

**Figure 7.** Distance pairs on the Module 3 universe. The in-sample fit, before costs, climbs. The walk-forward book, before and after costs, does not.

**What came out.** After costs, the Module 3 distance book loses 0.8% a year (Sharpe -0.17). The cointegration book loses 0.9% a year (Sharpe -0.13). On U2, clustered pairs keep Sharpe 0.54 and distance pairs keep Sharpe 0.35, both with an error bar of about 0.34. Clustered pairs break even at 44 bp; distance pairs on the same windows break even at 28 bp. The later window 2023-2025, after costs, has Sharpe 0.47 on the Module 3 distance book, 0.03 on clustered pairs, and 0.06 on cointegration, each with an error bar near 0.6.

**What it means.** The in-sample distance Sharpe ratio of 1.02 is what a whole-sample fit can manufacture on a rule that walk-forward scores at zero. That is the leak, not a discovery.

The Module 3 distance book and the cointegration book do not survive these costs. Both were already near zero before costs. Costs and a high turnover finish the job. A break-even of 1 bp on the cointegration book means almost any real trading cost is enough.

On U2 the clustered book is smoother and cheaper to trade than the distance book on the same windows: turnover 5.5 against 10.3, drawdown -5% against -10%, after-cost Sharpe 0.54 against 0.35. The Sharpe difference is still smaller than the error bar. Clustering changed which pairs were traded. It did not produce a Sharpe ratio that these eight years can distinguish from the distance book, or from zero at the usual 2-standard-error reading: 0.54 is about 1.6 error bars above zero.

The later window 2023-2025 is a later slice, not a virgin hold-out. The earlier modules already used prices through 2025. A true hold-out would have been locked before Module 3. None of the later-window Sharpe ratios is distinguishable from zero.

The course conclusion is the one the opening of the plan asked for. Simple pairs rules on liquid US stocks, run walk-forward and after these costs, do not show a reliable profit. A careful negative result that you can explain is the result.

> [!WARNING]
> U2 is today's large caps, so the sample is survivorship-biased (Module 1). The 5 bp and 50 bp figures are assumptions. A lower cost would raise every after-cost Sharpe ratio. It would not turn the Module 3 distance book, already negative before costs, into a discovery.

> [!NOTE]
> **Interview checkpoint 2.** You should now be able to give a 2-minute and a 10-minute explanation of the project: data and its pitfalls (Module 1), stationarity (Module 2), the three pair-selection rules (Modules 3 to 5), and this honest accounting of the results.

## Step 7. Exercises

Do these in the empty cells at the end of the notebook.

1. **Cost assumption.** Re-run the clustered book at 10 bp and at 20 bp per dollar traded, with the borrow fee unchanged. At which of those two costs does the after-cost Sharpe ratio fall inside one standard error of zero?
2. **A second lag.** Re-run the distance book with `lag=2`, which waits an extra day after the signal. How does the after-cost Sharpe ratio change, and why might a slower fill hurt a short-lived gap?
3. **Count your trials.** Write down every threshold, window length and universe you would have been willing to change in Modules 3 to 5. How many backtests is that, and what does Bonferroni do to a 5% test once that count is the number of trials?

**Done when:** every strategy so far is reported walk-forward and after costs, and you can say, without the notebook open, why the in-sample distance Sharpe ratio is not a result, and why none of the after-cost books is a clear discovery.

<details>
<summary>Interview questions (4), with key points</summary>

Write your own answer first, then open the key points.

**1. How is the Sharpe ratio annualised, and what is its standard error?**

<details>
<summary>Key points</summary>

Daily mean over daily standard deviation, times $\sqrt{252}$, with a zero risk-free rate in this project. Over $Y$ years the standard error is about $1/\sqrt{Y}$ when the Sharpe ratio is near zero, if daily returns are independent. Ten years give an error bar of about 0.3. Lo (2002) widens it when returns are autocorrelated. A Sharpe ratio smaller than its error bar is not a result.

</details>

**2. How did you model costs, and what is the break-even cost?**

<details>
<summary>Key points</summary>

A linear charge in basis points on every dollar traded, plus an annual borrow fee on the short notional, taken daily. Opening a one-dollar long and a one-dollar short trades two dollars. The break-even cost is the trading cost that drives the average net return to zero, with borrow held fixed. On the clustered U2 book that figure is 44 bp; on the cointegration book it is 1 bp.

</details>

**3. In-sample versus out-of-sample versus walk-forward: why isn't one split enough?**

<details>
<summary>Key points</summary>

In-sample fits and trades the same data, so the rule can use the future. One train-test split can still be a lucky test window. Walk-forward refits on a rolling past window and trades the next window, so every later period is out of sample relative to its own fit. On the Module 3 universe, an in-sample distance fit scores Sharpe 1.02; the walk-forward book scores -0.04 before costs.

</details>

**4. You tried 200 parameter combinations: how do you correct for that?**

<details>
<summary>Key points</summary>

Write the trial count down first. Bonferroni tests each p-value against $0.05/n$. Benjamini-Hochberg controls the share of false discoveries. For Sharpe ratios, the deflated Sharpe ratio asks whether the observed value beats the expected best of $n$ noise trials. Reporting only the best variant, with no count, is data snooping.

</details>

</details>

<details>
<summary>Glossary of terms in this module</summary>

| Term | Meaning |
|---|---|
| Backtest | A simulation of a trading rule on historical data |
| Target weight | The fraction of capital the rule wants in an asset on a given day |
| Sharpe ratio | Average return divided by its standard deviation, annualised |
| Standard error of the Sharpe ratio | The error bar on that estimate; about $1/\sqrt{Y}$ over $Y$ years when the Sharpe ratio is near zero |
| Drawdown | Decline from a peak of the wealth curve to a later trough |
| Turnover | Dollars traded per dollar of capital |
| Transaction cost | The bid-ask gap, commission and similar costs of trading |
| Borrow fee | The annual charge to keep a short position open |
| Break-even cost | The trading cost that drives average net return to zero |
| Walk-forward | Fit on a past window, trade the next window, roll forward |
| In-sample | Fit and evaluate on the same data |
| Multiple testing | The best of many tries looks better than one try |
| Bonferroni | Reject when the p-value is below $0.05/n$ |
| Benjamini-Hochberg | A correction that controls the share of false discoveries |
| Hold-out | A sample locked away and touched once, at the end |

</details>

<details>
<summary>References and further reading</summary>

- Lo, "The statistics of Sharpe ratios", *Financial Analysts Journal* 58(4) (2002).
- Bailey and López de Prado, "The deflated Sharpe ratio", *Journal of Portfolio Management* 40(5) (2014).
- Benjamini and Hochberg, "Controlling the false discovery rate", *Journal of the Royal Statistical Society B* 57(1) (1995).
- López de Prado, *Advances in Financial Machine Learning* (2018), Chapters 7 and 11-14: walk-forward evaluation and backtest overfitting.
- Gatev, Goetzmann and Rouwenhorst, "Pairs trading: Performance of a relative-value arbitrage rule", *Review of Financial Studies* 19(3) (2006): the distance-method rule re-run in Step 6.
- Do and Faff, "Does simple pairs trading still work?", *Financial Analysts Journal* 66(4) (2010).

</details>
