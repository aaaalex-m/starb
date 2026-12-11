# Module 4 — Choosing pairs by clustering

This is Module 4. The folder is `modules/05-clustering` because Module 1 fills two folders, so from Module 2 on the folder number is one ahead of the module number.

**The question.** Module 3 pairs stocks whose prices stayed close. Two awkward things follow. Stocks that move together but have drifted apart never get picked, and low-volatility stocks that simply never separate get picked even when they share no business. This module asks whether grouping stocks by how their returns move, and then pairing inside those groups, finds the pairs the distance method misses.

**What happens below.** Plant three groups whose membership is known, and check that the method recovers them. Then run the same idea on 100 large US stocks: principal components, k-means, and a tree. Then trade the clustered pairs and the distance-method pairs with the same rule. Clustering finds different pairs. On this data it does not, by itself, make a better backtest.

This is the only machine learning on the main path, and it is unsupervised. The groups are found from the returns. Sector labels are used afterwards, as a check, and are not given to the fit.

A **stock** is a share in a company, named in the tables by its **ticker** (WFC is Wells Fargo). A **return** is the percentage change in the price from one close to the next. A **pair** is one stock bought and another sold, so the bet is on the gap between them.

Notebook: [`notebook.ipynb`](notebook.ipynb). Code: [`statarb/selection.py`](../../src/statarb/selection.py).

> [!TIP]
> **How to read these notes.** The numbered steps are the main path. Boxes are optional: notes and warnings are short asides; collapsed sections (click to expand) hold derivations, extra jargon and interview-level detail.

## Step 1. Recover groups you planted

Market data comes later. The first check plants the groups, so the right answer is known. If the method cannot find groups we put there, it is not ready for real stocks.

**The shape of the returns.** Three groups of four stocks, observed for 400 trading days. The returns are one table of shape $400 \times 12$. Each row is a day, an observation. Each column is a stock, a variable. The columns are named `g0s0` through `g2s3`: group 0 is `g0s0`, `g0s1`, `g0s2` and `g0s3`, and the other two groups are named the same way.

Each group has one shared daily shock, a planted factor, drawn independently of the other groups. A stock's return is its group's factor plus a little noise of its own. Returns are highly correlated inside a group and uncorrelated across groups, because the factors do not move together.

The second half of each group also gets a constant drift of 0.15 percentage points a day. In group 0 that is `g0s2` and `g0s3`. `g0s0` and `g0s1` have no drift. The drifted stocks still share the factor, so their day-to-day returns stay correlated with the others. Their prices walk away, because a constant extra return compounds. Price distance and return correlation are about to disagree, and that disagreement is the point.

**Why three components, when a group has four stocks.** A **principal component** is a direction through the 12 stock-columns that captures as much variance as possible, and is orthogonal to the components already taken. There are three planted factors, one per group. The four stocks in a group are noisy copies of that one factor, so they do not each need a component. Before the components are computed, each column is **standardised**: subtract that stock's mean return and divide by its standard deviation. A constant drift is part of the mean, so standardising takes it out of the covariance. The drift does not become a fourth factor. What remains after the three factors is leftover idiosyncratic noise, and that is what a fourth component would pick up. On this draw the first three components hold 95.5% of the variance.

```python
pca_features(returns, n_components=3)  # src/statarb/selection.py
```

**Embeddings are not the scores.** `pca_features` returns both, and they have different shapes.

- The **embeddings** are the loadings: each stock's coordinates on the three components. The table is $12 \times 3$, stocks by components. k-means clusters these rows. Two stocks with similar loadings move with the same factors, so they fall in the same cluster.
- The **scores** are the factor time series: the value of each component on each day. The table is $400 \times 3$, days by components.

Write $Z$ for the $400 \times 12$ table of standardised returns, $S$ for the scores and $E$ for the embeddings. Then

```math
Z \approx S E^{\top},
```

which is $(400 \times 3)$ times $(3 \times 12)$. The product is approximate because the components after the third, the noise, were left out. The sign of a component is arbitrary: flipping a column of $E$ and the matching column of $S$ leaves $Z$ unchanged. k-means never sees $S$. It clusters the rows of $E$.

```python
kmeans_clusters(embeddings, k=3)
hierarchical_clusters(returns, n_clusters=3)
```

Both recover the three planted groups exactly. The **adjusted Rand index** is 1 when two groupings match and 0 when they match no better than chance.

Inside group 0, `g0s0` and `g0s1` (no drift) have return correlation 0.94 and a price distance of 2.0. The distance is the **SSD**, the sum of squared gaps between the two normalised price series (each price divided by its first price, so both start at 1). `g0s0` and `g0s2` (one of them drifted) have the same correlation, 0.94, and an SSD of 23. The distance method's `select_pairs` returns a no-drift pair. `candidate_pairs` keeps a drifted pair too, because it only looks inside the cluster and ranks by correlation.

**Why the group 0 plot has three lines.** The group has four stocks. `g0s0` and `g0s1` have no drift. `g0s2` and `g0s3` have the drift. The figure draws `g0s0`, `g0s1` and `g0s2` only. `g0s3` is in the $400 \times 12$ table, in the principal components, and in the clustering. It is left out of the picture so the drifted price and the two prices that stay together can be compared without a fourth line on top of `g0s2`.

![Simulated group: two stocks stay together while a third shares their returns but drifts away](figures/synthetic-groups.png)

**Figure 1.** Left: normalised prices for three of the four stocks in group 0. `g0s0` and `g0s1` (blue; one dashed) have no drift and stay together. `g0s2` (red) shares their factor and drifts away. `g0s3` has the same drift as `g0s2` and is omitted from the picture. Right: daily returns of `g0s0` against `g0s2`, correlation 0.94.

**What it means:** SSD measures whether prices stayed close. Correlation measures whether returns moved together. A drift breaks the first and not the second, so the two methods disagree. The returns are what carry the group, which is why the clustering is done on them.

## Step 2. PCA on a real universe

The simulation had three factors because we planted three. Real returns do not come labelled with the number of factors. This step runs the same principal components on a real universe and reads what the first ones are.

U2 is the 100 large caps, adjusted closes from 2016-01-04 to 2025-12-31. Standardise each stock's returns, then take principal components. As in the simulation, dates are the observations and stocks are the variables: the embeddings are stocks by components, and the scores are days by components. A stock's coordinates on the components are its **loadings**. Column by column, standardising is

```math
z_{t,i} = \frac{r_{t,i} - \bar{r_i}}{s_i} .
```

The share of variance by component:

| PC1 | PC2 | PC3 | PC4 | PC5 | PC6 |
|---|---|---|---|---|---|
| 37% | 7.2% | 5.3% | 2.6% | 2.2% | 1.7% |

Every one of the 100 loadings on PC1 is positive. Average loadings on the next two, by sector:

| | PC2 | PC3 |
|---|---|---|
| Utilities | +0.20 | −0.09 |
| Consumer staples | +0.13 | −0.02 |
| Financials | −0.09 | −0.02 |
| Information technology | −0.03 | +0.14 |
| Energy | −0.13 | −0.17 |

![Scree plot of U2 returns, and PC2 against PC3 coloured by sector](figures/pca-scree-loadings.png)

**Figure 2.** Left: the first ten components; bars are the variance of each, the line is the cumulative share. Right: each stock's loading on PC2 and PC3, coloured by GICS sector.

**What it means:** PC1 is the market. It moves everyone the same way, and because the loadings sit in a narrow band (0.04 to 0.14) it barely separates one stock from another. The sectors show up in the later components: utilities and staples against energy and financials on PC2, technology against energy on PC3. The sign of a component is arbitrary; flipping it flips the picture and changes nothing.

> [!NOTE]
> k-means below is run on PC2 to PC10, leaving PC1 out, so the clusters are built from the sector components rather than from the market. Including PC1 gives the same groups here, precisely because those loadings are so alike.

## Step 3. k-means, a tree, and the sectors

Components are not yet groups of stocks. This step turns the loadings into clusters, and compares the clusters with the sector labels. The labels are a check. They are not an input.

**k-means** splits the stocks into $k$ groups by putting each stock nearer to its own group's centre than to the others. It needs $k$ in advance. The **silhouette** of a stock is how much closer it is to its own cluster than to the next nearest one; the average over stocks is the score used to pick $k$.

| $k$ | 2 | 4 | 6 | 8 | 10 | 13 |
|---|---|---|---|---|---|---|
| silhouette | 0.17 | 0.20 | 0.26 | 0.35 | 0.38 | 0.39 |

The score rises quickly up to about $k = 8$ and then only from 0.35 to 0.39, so the maximum ($k = 13$) is barely better than its neighbours. The picture below uses $k = 10$, on that plateau.

**Hierarchical clustering** needs no $k$. The distance between two stocks is the correlation distance

```math
d_{ij} = 1 - \mathrm{corr}(r_i, r_j),
```

average linkage merges the closest groups first, and the dendrogram is the record of those merges. A flat cut of the tree into 11 clusters is what gets compared with k-means.

![Dendrogram of U2 from correlation distance, labels coloured by sector](figures/dendrogram.png)

**Figure 3.** Average-linkage dendrogram of U2 on correlation distance. The label colour is the GICS sector. Energy, the banks, health care, utilities and staples each form a block of leaves.

![Counts of stocks by GICS sector and k-means cluster](figures/clusters-vs-sectors.png)

**Figure 4.** How many stocks of each sector fell in each k-means cluster, at $k = 10$. Energy, utilities, health care and staples each land in a single cluster; most of the banks do too.

At $k = 10$, 72% of stocks sit in a cluster whose majority sector is their own, and the adjusted Rand index against GICS is 0.54. The flat cut of the dendrogram agrees less well (adjusted Rand 0.21, 48% majority-sector). The leaves are still the right blocks: what the flat cut gets wrong is mostly sectors that the tree splits across more than one branch.

**What it means:** returns really do cluster by business. GICS was not an input, so the agreement is a check that the clusters mean something, not a target to optimise.

<details>
<summary>The market factor and the flat cut</summary>

Raw correlations are all positive, because every stock loads on PC1. Average linkage therefore spends its first merges on "how market-like is this stock", and a single cut into 11 groups does not land on the sector boundaries. k-means on PC2 to PC10 has had that market component removed, which is why its groups line up with sectors more cleanly. The dendrogram is still the right picture when you want the hierarchy rather than one cut: the industry blocks are there, near the leaves.

</details>

## Step 4. Pairs the distance method never ranks

A cluster is not yet a pair. This step takes the decade of U2 prices and asks which pairs each method would actually propose. Over the whole decade there are 4,950 pairs. The closest in normalised price, and two that clustering cares about:

| rank by SSD | pair | correlation | what they are |
|---|---|---|---|
| 1 | DUK, AEP | 0.83 | both utilities |
| 2 | VZ, D | 0.44 | a telecom and a utility |
| 3,608 | WFC, MS | 0.76 | both banks, same k-means cluster |

![Normalised prices of the closest SSD pair and of two banks the distance method ranks far down](figures/missed-pair.png)

**Figure 5.** Left: Duke Energy and American Electric Power, the closest pair of the decade. Right: Wells Fargo and Morgan Stanley. Morgan Stanley finished near 7.5 times its starting price, Wells Fargo near 2.3, so the price gap is large even though the returns stay correlated.

**What it means:** SSD's second pair is close in price with a correlation of only 0.44. Low-volatility stocks can stay on top of each other for years without sharing a business. WFC and MS are the opposite: an obvious pair by returns and by cluster, ranked 3,608th out of 4,950 by price distance, because one of them grew much faster. The distance method never looks at them.

> [!WARNING]
> Being in the same cluster means the returns moved together. It does not mean the gap between the prices will close. WFC and MS co-moved and still drifted apart for ten years. Clustering proposes candidates; it is not a test for mean reversion. That test is Module 5.

## Step 5. Same windows, same rule

Every six months, on the previous 252 trading days:

- the distance list is the closest pairs by SSD;
- the cluster list is the most correlated pair inside each k-means cluster, with $k$ that window's own silhouette maximum over $k = 4$ to $12$.

Both lists have the same length. They are traded over the next 126 days with the Module 3 rule: enter at $\pm 2$ formation standard deviations of the normalised-price spread, exit when it crosses zero, one-day lag, average across the pairs. Seventeen windows, from 2017-01-03 to 2025-07-11. The median $k$ is 11. No costs.

One window, formation year 2022, $k = 11$. The distance list, in order:

| pair | SSD | sectors |
|---|---|---|
| MA, V | 0.23 | both financials |
| DHR, TMO | 0.24 | both health care |
| MA, PG | 0.28 | financials, staples |
| JNJ, KO | 0.34 | health care, staples |
| BLK, HD | 0.35 | financials, discretionary |
| ABT, MSFT | 0.37 | health care, technology |

and five more, three of them also across sectors. The cluster list for the same year:

| pair | correlation | sectors |
|---|---|---|
| MA, V | 0.93 | both financials |
| COP, EOG | 0.90 | both energy |
| HD, LOW | 0.90 | both discretionary |
| DHR, TMO | 0.90 | both health care |
| KO, PEP | 0.84 | both staples |
| GOOGL, MSFT | 0.85 | communications, technology |

Ten of the eleven are one sector. MA/V and DHR/TMO are on both lists; COP/EOG, HD/LOW and KO/PEP are not on the distance list at all, because a utility pair and several cross-sector pairs happened to stay closer in price that year.

Across the 17 windows the two lists share only 9% of their pairs. 96% of the clustered pairs are same-sector, against 46% of the SSD pairs.

| Before costs | annual return | annual volatility | Sharpe ratio | same sector |
|---|---|---|---|---|
| SSD pairs | 3.1% | 6.8% | 0.45 | 46% |
| clustered pairs | 2.5% | 3.9% | 0.64 | 96% |

![Growth of one dollar on the SSD book and the clustered book](figures/clustered-vs-ssd.png)

**Figure 6.** Growth of one dollar on committed capital, before costs. The two books share the 2020 jump and then move sideways; the clustered book is the smoother of the two.

**What it means:** clustering does the job it was given. It proposes pairs the distance method ignores, and those pairs are economically recognisable (the oils, the home-improvement retailers, the soft drinks) rather than whichever low-volatility names happened to stay close. It does not, on this universe, produce a reliably higher return. The Sharpe ratios differ by less than their standard error of about 0.4, and the clustered book's advantage is lower volatility, not a higher mean.

> [!WARNING]
> Two caveats before anyone quotes the 0.64. U2 is today's large caps, so the sample is survivorship-biased (Module 1), and there are no transaction costs or borrow fees (Module 6). A Sharpe difference smaller than its error bar is not a result.

<details>
<summary>The error bar on the Sharpe ratio</summary>

For a strategy observed over $Y$ years, a rough standard error of the annualised Sharpe ratio is $\sqrt{(1 + \mathrm{SR}^2 / 2) / Y}$. Here $Y$ is about 8.5, so the error bar is about 0.4 either way. Lo (2002) gives the version that accounts for autocorrelation; this is enough to see that 0.45 and 0.64 are not distinguishable.

</details>

## Step 6. Exercises

Do these in the empty cells at the end of the notebook.

1. **Include the market component.** Rerun k-means on PC1 to PC10 instead of PC2 to PC10 and compare the adjusted Rand index. Why might it barely change?
2. **One pair the distance method ranks last.** Take the clustered pair with the worst SSD rank in a formation window and plot its spread over the following trading window. Does the threshold rule have anything to trade?
3. **A coarser tree.** Cut the dendrogram at a smaller number of clusters and rebuild the candidate pairs. What happens to the same-sector rate, and why?

**Done when:** the clustered-versus-SSD comparison is in the notebook, and you can say what clustering changed and what it did not.

<details>
<summary>Interview questions (4), with key points</summary>

Write your own answer first, then open the key points.

**1. Why cluster before testing pairs? What statistical problem does it reduce?**

<details>
<summary>Key points</summary>

There are 4,950 pairs in a universe of 100 stocks, and testing all of them for mean reversion guarantees false positives (Module 6 makes this precise). Clustering keeps only pairs whose returns actually moved together, which on U2 meant about 11 pairs per window instead of thousands, 96% of them in the same sector. It reduces the search. It does not replace a test: co-movement is not mean reversion.

</details>

**2. What does the first principal component of stock returns represent?**

<details>
<summary>Key points</summary>

The market. On U2 over 2016–2025 it explains 37% of the variance of standardised returns, and every stock loads on it positively. Later components separate sectors (utilities and staples against energy on PC2, technology against energy on PC3). The sign of a component is arbitrary.

</details>

**3. k-means versus hierarchical clustering: when would you pick each?**

<details>
<summary>Key points</summary>

k-means gives a flat partition and needs $k$, chosen here by the silhouette; on the sector components it matched GICS reasonably well (adjusted Rand 0.54 at $k = 10$). Hierarchical clustering on correlation distance gives a tree, so you can cut it at any level and see which groups merge first; use it when the structure is nested. A single flat cut of that tree matched sectors worse (adjusted Rand 0.21), because raw correlations are dominated by the market factor. The industry blocks are still visible at the leaves.

</details>

**4. Did clustering improve your pairs out of sample? Why or why not?**

<details>
<summary>Key points</summary>

It changed which pairs were traded: 9% overlap with the SSD list, 96% same-sector against 46%. Traded with the same threshold rule over 2017–2025, the clustered book returned 2.5% a year with volatility 3.9% (Sharpe 0.64) and the SSD book 3.1% with volatility 6.8% (Sharpe 0.45). The Sharpe difference is smaller than the standard error of about 0.4, there are no costs, and the universe is survivorship-biased. So clustering found more sensible pairs and a smoother book, and it did not demonstrate a higher return.

</details>

</details>

<details>
<summary>Glossary of terms in this module</summary>

| Term | Meaning |
|---|---|
| Principal component | A direction in the data that captures as much variance as possible, orthogonal to the earlier ones |
| Loading | A stock's coordinate on a principal component |
| Embeddings | The loadings arranged as stocks by components. k-means clusters the rows |
| Scores | The component time series, days by components. Standardised returns are approximately scores times embeddings transposed |
| Scree plot | Variance explained, component by component |
| k-means | Partition into $k$ clusters, each point nearer its own centre than the others |
| Silhouette | How much closer a point is to its own cluster than to the next; used to choose $k$ |
| Hierarchical clustering | Build a tree by successively merging the closest groups |
| Correlation distance | $1 - \mathrm{corr}$ between two return series |
| Dendrogram | The picture of that tree |
| Adjusted Rand index | Agreement between two groupings: 1 when they match, 0 at chance |
| Candidate pair | The most correlated pair inside a cluster |

</details>

<details>
<summary>References and further reading</summary>

- Mantegna, "Hierarchical structure in financial markets", *European Physical Journal B* 11 (1999): correlation distance and a dendrogram of stocks.
- Rousseeuw, "Silhouettes: a graphical aid to the interpretation and validation of cluster analysis", *Journal of Computational and Applied Mathematics* 20 (1987).
- Gatev, Goetzmann & Rouwenhorst, "Pairs trading: Performance of a relative-value arbitrage rule", *Review of Financial Studies* 19(3) (2006): the distance-method benchmark from Module 3.
- Lo, "The statistics of Sharpe ratios", *Financial Analysts Journal* 58(4) (2002): the standard error used in Step 5.

</details>
