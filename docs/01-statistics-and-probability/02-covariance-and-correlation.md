# Covariance and Correlation

Covariance and correlation quantify how two variables move together. Covariance gives the **direction** of the relationship but not its strength; correlation standardizes it into a clean $-1$ to $+1$ scale. This note covers covariance, the covariance matrix (and its PCA link), and the three correlation coefficients you'll actually reach for: Pearson, Spearman, and Kendall.

---

## 1. Covariance

### 1.1 Direction and Formula

Covariance measures whether two variables tend to move in the same or opposite direction.

- **Sample covariance:**

$$
\text{Cov}(X, Y) = \frac{1}{n-1}\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})
$$

- **Population version** uses $\frac{1}{n}$ and the true means.
- **Computational shortcut:** $\text{Cov}(X, Y) = E[XY] - E[X]\,E[Y]$.

**Interpreting the sign:**

- **Positive:** when $X$ is above its mean, $Y$ tends to be above its mean too (both deviate in the same direction).
- **Negative:** deviations go in opposite directions.
- **Near zero:** no consistent linear co-movement.

> Covariance tells you the **sign** of a relationship, but its **magnitude is meaningless on its own** because it depends on the units of $X$ and $Y$.

### 1.2 The Units/Scale Problem (and Why Standardization Solves It)

Covariance inherits the units of the product $X \cdot Y$:

- If you measure height in meters and weight in kg, covariance is in $\text{m} \cdot \text{kg}$.
- Switch height to centimeters (×100) and the covariance changes by ×100 — the underlying relationship hasn't changed, but the number has.

This makes covariances **incomparable across different variable pairs**, which is exactly what correlation fixes by dividing by the two standard deviations:

$$
r = \frac{\text{Cov}(X, Y)}{\sigma_X \sigma_Y}
$$

- **Why it works:** dividing by $\sigma_X \sigma_Y$ rescales both variables to "standard deviation units," so the result is a **unitless** number bounded in $[-1, 1]$.
- **Interview takeaway:** covariance = scale-dependent measure of direction; correlation = standardized, comparable measure of both direction and linear strength.

---

## 2. Covariance Matrix and the PCA Connection

### 2.1 The Covariance Matrix $\Sigma$

For a $p$-dimensional random vector, the covariance matrix collects all pairwise covariances (and variances on the diagonal):

$$
\Sigma = \begin{bmatrix}
\text{Var}(X_1) & \text{Cov}(X_1, X_2) & \cdots & \text{Cov}(X_1, X_p) \\
\text{Cov}(X_2, X_1) & \text{Var}(X_2) & \cdots & \text{Cov}(X_2, X_p) \\
\vdots & \vdots & \ddots & \vdots \\
\text{Cov}(X_p, X_1) & \text{Cov}(X_p, X_2) & \cdots & \text{Var}(X_p)
\end{bmatrix}
$$

- **Square and symmetric:** $\Sigma = \Sigma^\top$, because $\text{Cov}(X_i, X_j) = \text{Cov}(X_j, X_i)$.
- **Positive semi-definite:** its eigenvalues are all $\ge 0$, which is what makes it a valid variance structure.

### 2.2 PCA Connection

Principal Component Analysis is, at its core, an **eigendecomposition of the covariance matrix** (equivalently, the correlation matrix after standardizing):

- **Eigenvectors** of $\Sigma$ are the **principal components** — the directions of maximum variance in the data.
- **Eigenvalues** are the **variances along those directions**, so the largest eigenvalue corresponds to the first principal component (the direction with the most spread).
- **Why it matters:** PCA finds a rotated coordinate system where features become uncorrelated, which is used for dimensionality reduction, denoising, and removing multicollinearity before regression.

> Corollary: standardizing variables first (using the correlation matrix) makes PCA scale-invariant — otherwise a feature with larger raw variance dominates the first component purely due to its units.

---

## 3. Correlation Coefficients

### 3.1 Pearson's $r$

Pearson's correlation measures the strength of a **linear** relationship.

$$
r = \frac{\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{n}(x_i - \bar{x})^2}\sqrt{\sum_{i=1}^{n}(y_i - \bar{y})^2}}
$$

- **Range:** $-1 \le r \le 1$. $r = +1$ perfect positive linear, $r = -1$ perfect negative linear, $r = 0$ no *linear* relationship.
- **Assumptions:** continuous (or binned) data, roughly linear relationship, no gross outliers, and (for significance testing) bivariate normality.
- **Symmetric:** $r(X, Y) = r(Y, X)$.

### 3.2 Spearman's $\rho$

Spearman's rank correlation is Pearson's $r$ computed on the **ranks** of the data rather than the raw values.

$$
\rho = 1 - \frac{6\sum_{i=1}^{n} d_i^2}{n(n^2 - 1)}
$$

where $d_i$ is the difference between the ranks of the $i$-th pair. (This simplified formula holds when there are no tied ranks.)

- **Measures monotonic** (not just linear) relationships: as long as $Y$ consistently increases (or decreases) with $X$, $\rho = \pm 1$, regardless of curvature.
- **Robust to outliers**, because ranks are insensitive to the size of extreme values.
- **Use when:** data is ordinal, the relationship is monotonic-but-not-linear, or outliers are present.

### 3.3 Kendall's $\tau$

Kendall's tau measures agreement based on **concordant vs. discordant pairs**.

$$
\tau = \frac{C - D}{\binom{n}{2}} = \frac{C - D}{\tfrac{1}{2}n(n-1)}
$$

- **Concordant pair:** two observations $(x_i, y_i)$ and $(x_j, y_j)$ where $x$ and $y$ move in the same direction.
- **Discordant pair:** they move in opposite directions.
- **Range:** $-1 \le \tau \le 1$, with a direct interpretation: $\tau$ is the probability of concordance minus the probability of discordance.
- **Use when:** sample size is small, there are many **ties**, or you want a more robust (and more interpretable) ordinal measure than Spearman.

### 3.4 Uncorrelated $\neq$ Independent

This is a favorite interview trap. **Zero correlation only means no linear relationship.**

- Independence $\Rightarrow$ zero correlation, but zero correlation $\not\Rightarrow$ independence.
- **Classic counterexample:** let $X \sim \text{Uniform}(-1, 1)$ and $Y = X^2$. They are perfectly related (deterministically) yet $\text{Cov}(X, Y) = 0$ because the relationship is symmetric around zero and nonlinear.

> Lesson: correlation captures *linear* association only. Always plot the data — non-linear structure (quadratic, sinusoidal, circular) can hide behind $r \approx 0$.

### 3.5 Outlier Distortion on Pearson

Pearson is **not robust**: a single extreme point can drastically change $r$ (see [5.2 Pearson vs. Spearman with a Single Outlier](#52-pearson-vs-spearman-with-a-single-outlier)).

- One far-off point can pull $r$ toward 0 (masking a real relationship) or toward $\pm 1$ (creating a spurious one), depending on where it lies.
- **Fix:** use Spearman (rank-based, robust), or remove/flag outliers first. This is why summary statistics often report both.

### 3.6 Simpson's Paradox

A trend that appears in several groups can **reverse** when the groups are combined.

- **Example:** in each department, treatment A outperforms B, yet overall B looks better because A was applied disproportionately to harder cases (a lurking/confounding variable — here, case severity).
- **Mechanism:** combining groups with different sizes and different base rates lets the confounder dominate the aggregate.
- **ML relevance:** always check for confounding and disaggregate before concluding a relationship is real — especially in A/B tests and observational data (see [Hypothesis Testing and A/B Tests](09-hypothesis-testing-and-ab-tests.md)).

> "Correlation does not imply causation" + "always check subgroups" are the two correlation lessons interviewers expect you to volunteer.

---

## 4. Choosing the Right Coefficient

```mermaid
flowchart TD
    A["Is the relationship approximately linear?"]
    A -->|"yes"| B["Outliers or non-normal data?"]
    B -->|"no"| C["Pearson r"]
    B -->|"yes"| D["Spearman rho"]
    A -->|"no"| E["Is it monotonic?"]
    E -->|"yes"| F["Spearman rho (Kendall if many ties or small n)"]
    E -->|"no"| G["Kendall tau or other non-parametric measure"]
```

- **Linear + clean data → Pearson.**
- **Monotonic-but-curved, ordinal, or outliers → Spearman.**
- **Small $n$, many ties, or need a robust/interpretable ordinal measure → Kendall's $\tau$.**

---

## 5. Worked Examples

### 5.1 Computing Covariance (Step by Step)

Data pairs: $X = \{1, 2, 3, 4, 5\}$, $Y = \{2, 4, 5, 4, 5\}$.

1. **Means:** $\bar{x} = 3$, $\bar{y} = 4$.
2. **Deviations:** $x - \bar{x} = \{-2, -1, 0, 1, 2\}$; $y - \bar{y} = \{-2, 0, 1, 0, 1\}$.
3. **Products:** $\{4, 0, 0, 0, 2\}$, sum $= 6$.
4. **Sample covariance:** $\text{Cov}(X, Y) = \frac{6}{5 - 1} = 1.5$.

> Positive covariance ($+1.5$) means $X$ and $Y$ tend to move together, but the magnitude alone doesn't tell us *how strongly* — that's Pearson's job.

**Corresponding covariance matrix** (variances on the diagonal):

- $\text{Var}(X) = \frac{4+1+0+1+4}{4} = 2.5$
- $\text{Var}(Y) = \frac{4+0+1+0+1}{4} = 1.5$

$$
\Sigma = \begin{bmatrix} 2.5 & 1.5 \\ 1.5 & 1.5 \end{bmatrix}
$$

### 5.2 Pearson vs. Spearman with a Single Outlier

Data: $X = \{1, 2, \dots, 10\}$, $Y$ follows $Y = 2X$ except the last point is inflated: $Y = \{2, 4, 6, 8, 10, 12, 14, 16, 18, 100\}$.

- **Pearson $r$:** the outlier at $(10, 100)$ drags the linear correlation down from a perfect $1.0$ to about **$r \approx 0.67$**.
- **Spearman $\rho$:** ranks are unaffected — $Y$ is still strictly increasing, so the ranks match exactly and **$\rho = 1.0$**.

> One extreme point halved the "strength" measured by Pearson while Spearman still correctly reports a perfect monotonic relationship. This is why you report rank correlation when outliers are present.

### 5.3 Monotonic Exponential Curve ($Y = e^X$)

Data: $X = \{1, 2, 3, 4, 5\}$, $Y = \{e, e^2, e^3, e^4, e^5\}$.

- The relationship is **strictly increasing but curved** (exponential, not linear).
- **Spearman $\rho = 1.0$** — perfectly monotonic.
- **Pearson $r \approx 0.89$** — high, but less than 1 because Pearson only sees the *linear* component of a curve.

> Whenever $Y$ is a monotone but nonlinear function of $X$ (exponential, logarithmic, cubic), Pearson understates the true strength while Spearman/Kendall capture it exactly.

---

## 6. Quick Reference Summary

### 6.1 Core formulas

| Quantity | Formula |
|---|---|
| Sample covariance | $\frac{1}{n-1}\sum (x_i - \bar{x})(y_i - \bar{y})$ |
| Covariance shortcut | $E[XY] - E[X]E[Y]$ |
| Pearson $r$ | $\frac{\text{Cov}(X,Y)}{\sigma_X \sigma_Y}$ |
| Spearman $\rho$ | $1 - \frac{6\sum d_i^2}{n(n^2-1)}$ |
| Kendall $\tau$ | $\frac{C - D}{\binom{n}{2}}$ |

### 6.2 Pearson vs. Spearman vs. Kendall

| | Pearson $r$ | Spearman $\rho$ | Kendall $\tau$ |
|---|---|---|---|
| Measures | Linear | Monotonic (rank) | Monotonic (pairwise concordance) |
| Data type | Continuous | Ordinal or continuous | Ordinal or continuous |
| Robust to outliers? | No | Yes | Yes |
| Handles ties well? | n/a | Moderate | Best |
| Interpretation | Linear strength | Rank monotonicity | Prob. of concordance minus discordance |
| Best for small $n$? | No (needs normality) | OK | Yes |

### 6.3 Interview traps to remember

- **Covariance's units problem** → why we standardize to get correlation.
- **Uncorrelated $\neq$ independent** → $Y = X^2$ has $\text{Cov} = 0$.
- **Pearson is outlier-sensitive** → a single point can collapse or fabricate $r$.
- **Pearson measures linear only** → monotone curves need Spearman/Kendall.
- **Covariance matrix eigen-decomposition = PCA.**
- **Simpson's paradox** → check subgroups before trusting an aggregate correlation.

---

## Related Notes

- [Central Tendency and Spread](01-central-tendency-and-spread.md) — variance/SD and standardization, the building blocks of correlation.
- [Random Variables and Moments](05-random-variables-and-moments.md) — expectation and the $E[XY] - E[X]E[Y]$ shortcut.
- [Continuous Distributions](07-continuous-distributions.md) — bivariate normal and why it underlies Pearson's significance test.
- [Sampling, CLT, and Estimation](08-sampling-clt-and-estimation.md) — sampling distributions of the sample correlation.
- [Hypothesis Testing and A/B Tests](09-hypothesis-testing-and-ab-tests.md) — testing $H_0: \rho = 0$ and Simpson's paradox in A/B tests.
