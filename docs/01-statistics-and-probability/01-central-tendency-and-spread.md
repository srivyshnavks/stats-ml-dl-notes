# Central Tendency and Spread

Summarizing a dataset in one or two numbers is the first thing you do in any analysis — and the first thing an interviewer probes. This note covers the measures of **center** (means, median, mode), **spread** (variance, standard deviation, IQR), **standardization** (Z-scores, the 68-95-99.7 rule), and **shape** (skewness, kurtosis), plus the "why" behind the conventions that interviews love to ask about.

---

## 1. Measures of Central Tendency

A measure of central tendency collapses a distribution into a single "typical" value. Which one is correct depends on the data's shape and what you are trying to estimate.

### 1.1 Arithmetic Mean

The arithmetic mean is the ordinary average — the balance point of the data.

- **Formula:**

$$
\bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i
$$

- **Best for:** symmetric distributions without extreme outliers, and when you need a value that is *efficient* (minimum-variance) for estimating the population mean under normality.
- **Key property:** the mean is the value that minimizes the sum of **squared** deviations (see [2.4 Why standard deviation is built around the mean (not the median)](#24-why-standard-deviation-is-built-around-the-mean-not-the-median)).

> The mean is pulled hard by extreme values: a single huge salary can drag it far from where "most" of the data sits.

### 1.2 Weighted Mean

When observations carry different importance or frequencies, weight each value before averaging.

- **Formula:**

$$
\bar{x}_w = \frac{\sum_{i=1}^{n} w_i x_i}{\sum_{i=1}^{n} w_i}
$$

- **Best for:** portfolio returns weighted by capital, grades weighted by credit hours, survey results weighted by sample size, or a frequency table where $w_i$ is the count.
- **Special case:** the arithmetic mean is a weighted mean with all $w_i = 1$.

### 1.3 Geometric Mean

The geometric mean is the $n$-th root of the product of the values — the correct average for **multiplicative** or **compounding** quantities.

- **Formula:**

$$
GM = \left(\prod_{i=1}^{n} x_i\right)^{1/n} = \sqrt[n]{x_1 x_2 \cdots x_n}
$$

- **Best for:** growth rates, compound interest, and ratios. Only defined for **positive** values.
- **Why it works:** averaging returns is multiplicative. A portfolio that returns $+10\%$ then $-20\%$ is not "$-5\%$" on average; the geometric mean $\sqrt{1.10 \times 0.80} \approx 0.938$, i.e. about $-6.2\%$ per period, correctly reflects ending value.

> For rates and ratios, use the geometric mean; the arithmetic mean **overstates** the true average rate.

### 1.4 Harmonic Mean

The harmonic mean is the reciprocal of the average of reciprocals — the correct average for **rates expressed as "per unit"**.

- **Formula:**

$$
HM = \frac{n}{\sum_{i=1}^{n} \frac{1}{x_i}}
$$

- **Best for:** rates like speed (distance per time), throughput, or the F1-score, which is the harmonic mean of precision and recall:

$$
F_1 = \frac{2}{\frac{1}{P} + \frac{1}{R}} = \frac{2PR}{P + R}
$$

- **Why F1 uses it:** the harmonic mean punishes imbalance. If precision $= 0.9$ and recall $= 0.1$, the arithmetic mean is $0.5$ (misleadingly "okay") but F1 is $\frac{2 \times 0.9 \times 0.1}{0.9 + 0.1} = 0.18$, correctly flagging the poor trade-off.

> For any positive dataset: $\text{harmonic} \le \text{geometric} \le \text{arithmetic}$ mean, with equality only when all values are equal.

### 1.5 Median

The median is the middle value (or the average of the two middle values) of the sorted data — the 50th percentile.

- **Best for:** skewed distributions and data with outliers, because it is **robust**: moving an extreme value changes its position but not the median itself.
- **Property:** the median minimizes the sum of **absolute** deviations (see [2.4 Why standard deviation is built around the mean (not the median)](#24-why-standard-deviation-is-built-around-the-mean-not-the-median)).

### 1.6 Mode

The mode is the most frequent value.

- **Best for:** categorical data (the only sensible "center" for categories), and to identify the most common value in discrete data.
- **Caveat:** a dataset can have no mode, one mode, or several modes (multimodal); it is unstable for continuous data unless values are binned.

### 1.7 Skewness Relationship (mean vs. median vs. mode)

The relative positions of mean, median, and mode reveal the skew of the distribution:

- **Symmetric:** $\text{mean} \approx \text{median} \approx \text{mode}$.
- **Right-skewed (positive skew, long right tail):** $\text{mode} < \text{median} < \text{mean}$.
- **Left-skewed (negative skew, long left tail):** $\text{mean} < \text{median} < \text{mode}$.

> A quick, robust skewness check: compare the mean and median. If they diverge a lot, the data is skewed and the median is usually the more honest "typical" value.

### Summary — Choosing a measure of center

| Measure | Formula | Robust to outliers? | Best for |
|---|---|---|---|
| Arithmetic mean | $\bar{x} = \frac{1}{n}\sum x_i$ | No | Symmetric data, estimating population mean |
| Weighted mean | $\frac{\sum w_i x_i}{\sum w_i}$ | No | Unequal importance / frequencies |
| Geometric mean | $\sqrt[n]{\prod x_i}$ | Somewhat | Growth rates, ratios, compounding |
| Harmonic mean | $\frac{n}{\sum 1/x_i}$ | Somewhat | Rates (speed, F1-score) |
| Median | middle value | Yes | Skewed data, outliers |
| Mode | most frequent | Yes | Categorical data |

---

## 2. Measures of Spread

Central tendency alone is misleading: "average temperature 25°C" means very different things in a desert (range 0–50) versus a coast (range 20–30). Spread measures how much the data varies around the center.

### 2.1 Variance

Variance is the average squared deviation from the mean.

- **Population variance** (whole population, true mean $\mu$ known):

$$
\sigma^2 = \frac{1}{n}\sum_{i=1}^{n}(x_i - \mu)^2
$$

- **Sample variance** (estimating $\sigma^2$ from a sample):

$$
s^2 = \frac{1}{n-1}\sum_{i=1}^{n}(x_i - \bar{x})^2
$$

- **Units:** variance is in squared units (e.g. $\text{dollars}^2$), which is why we usually report its square root.

### 2.2 Standard Deviation

The standard deviation is the square root of the variance, putting spread back in the original units.

$$
s = \sqrt{\frac{1}{n-1}\sum_{i=1}^{n}(x_i - \bar{x})^2}
$$

- **Interpretation:** roughly, the "typical" distance of a point from the mean. It has the same units as the data and is the natural spread companion to the mean.

> SD pairs with the **mean**; IQR pairs with the **median**. Don't mix the two families casually.

### 2.3 IQR and Tukey Fences

The interquartile range (IQR) is the spread of the middle 50% of the data.

$$
IQR = Q_3 - Q_1
$$

where $Q_1$ is the 25th percentile and $Q_3$ is the 75th percentile.

- **Robust:** IQR ignores the extremes entirely, so it is insensitive to outliers — the right spread measure for skewed data.

**Tukey fences** flag outliers using the IQR:

$$
\text{Lower fence} = Q_1 - 1.5 \times IQR
$$

$$
\text{Upper fence} = Q_3 + 1.5 \times IQR
$$

- Any point **below the lower fence** or **above the upper fence** is flagged as a potential outlier.
- **Why 1.5?** It is an empirical convention (John Tukey's choice) that, for a normal distribution, marks roughly the outer $\sim 0.7\%$ of points on each tail as "unusual" while rarely flagging legitimate data.

### 2.4 Why standard deviation is built around the mean (not the median)

Interviewers often ask why we square deviations and center on the mean rather than use absolute deviations from the median. There are several reinforcing reasons:

- **$L_2$ vs. $L_1$ minimization:** the mean uniquely minimizes $\sum (x_i - c)^2$; the median uniquely minimizes $\sum |x_i - c|$. Squaring is a *differentiable* function, so we can set derivatives to zero and get closed-form solutions, gradients, and optimization. The absolute value is non-differentiable at zero, which complicates calculus and gradient descent.
- **Additivity of variance:** for **independent** variables, variances add: $\text{Var}(X + Y) = \text{Var}(X) + \text{Var}(Y)$. Mean absolute deviation has no such clean composition law, which makes variance indispensable in [Sampling, CLT, and Estimation](08-sampling-clt-and-estimation.md) and [Random Variables and Moments](05-random-variables-and-moments.md).
- **Estimator efficiency:** under a normal model, the sample mean is the **minimum-variance unbiased estimator** of the population mean — it is more efficient (lower sampling variance) than the median. Variance/SD plug into the Central Limit Theorem and classical inference.
- **Pythagorean/norm geometry:** squared deviation is a squared distance in Euclidean space, giving variance its geometric interpretation and making $\sigma^2 = E[X^2] - \mu^2$ and the variance decomposition work cleanly.

> Trade-off to remember: the median + IQR are **robust** (resistant to outliers), while the mean + SD are **efficient** (best under normality) but **sensitive** to outliers. Pick based on the data's shape.

### 2.5 Z-scores and the 68-95-99.7 Rule

A Z-score standardizes a value by expressing it in units of standard deviation from the mean:

$$
z = \frac{x - \mu}{\sigma}
$$

- $z = 0$: the value equals the mean.
- $z = +1.5$: the value is 1.5 SDs above the mean.
- Z-scores are **dimensionless** and comparable across variables with different units/scales — the basis of feature standardization.

**The empirical (68-95-99.7) rule** applies to approximately **normal** distributions:

- $\approx 68\%$ of data falls within $\mu \pm 1\sigma$.
- $\approx 95\%$ of data falls within $\mu \pm 2\sigma$.
- $\approx 99.7\%$ of data falls within $\mu \pm 3\sigma$.

> Useful critical values for two-tailed inference: $\pm 1.96\sigma$ captures 95%, $\pm 2.58\sigma$ captures 99%. These reappear in [Hypothesis Testing and A/B Tests](09-hypothesis-testing-and-ab-tests.md) as confidence-interval multipliers.

### Summary — Choosing a measure of spread

| Measure | Formula | Robust? | Pairs with | Best for |
|---|---|---|---|---|
| Variance | $\frac{1}{n-1}\sum (x_i - \bar{x})^2$ | No | Mean | Math, additivity, inference |
| Standard deviation | $\sqrt{\text{variance}}$ | No | Mean | Symmetric data, original units |
| IQR | $Q_3 - Q_1$ | Yes | Median | Skewed data, outliers |

---

## 3. Shape: Skewness and Kurtosis

![Skewness and kurtosis — asymmetry and tail heaviness](../images/skewness-and-kurtosis.png)

### 3.1 Skewness

Skewness measures the **asymmetry** of a distribution.

- **Zero:** symmetric (e.g. normal).
- **Positive (right skew):** long tail to the right; $\text{mean} > \text{median}$. Examples: income, house prices, latency.
- **Negative (left skew):** long tail to the left; $\text{mean} < \text{median}$. Example: exam scores with an easy ceiling.

**Pearson's moment coefficient** (approximation):

$$
\text{Skewness} \approx \frac{3(\bar{x} - \text{median})}{s}
$$

- The exact moment-based version uses the standardized third moment $\frac{\mu_3}{\sigma^3}$; Pearson's is a convenient rule of thumb.

### 3.2 Kurtosis

Kurtosis measures the **tailedness** (and peakedness) of a distribution relative to the normal.

- **Excess kurtosis** is usually reported, normalized so the normal has kurtosis 0:

$$
\text{Excess kurtosis} = \frac{\mu_4}{\sigma^4} - 3
$$

- **Mesokurtic (0):** normal-like tails.
- **Leptokurtic (>0):** heavier tails and a sharper peak — more extreme events than a normal. Example: financial returns (fat tails).
- **Platykurtic (<0):** lighter tails, flatter peak. Example: uniform distribution.

> ML relevance: heavy tails (high kurtosis) mean rare, extreme events happen more often than a normal model predicts — a core reason naive normal assumptions underprice risk and why robust scaling / clipping matters.

---

## 4. Choosing the Right Measure

The flowchart summarizes the decision logic for center, spread, and outlier detection.

```mermaid
flowchart TD
    A["Is the distribution roughly symmetric?"]
    A -->|"yes"| B["Center = mean"]
    A -->|"no"| C["Center = median"]
    B --> D["Any outliers?"]
    C --> D
    D -->|"no"| E["Spread = SD; detect outliers with Z-score"]
    D -->|"yes"| F["Spread = IQR; detect outliers with Tukey fences"]
```

- **Symmetric, no outliers:** mean + SD; use Z-scores (assumes near-normality).
- **Skewed or outliers present:** median + IQR; use Tukey fences (no normality assumption).

---

## 5. Worked Examples

### 5.1 Mean vs. Median on Skewed Salary Data

Ten employees (salaries in \$k):

$$
\{40, 45, 48, 50, 52, 55, 58, 60, 62, 400\}
$$

- **Mean:** $\bar{x} = \frac{40+45+48+50+52+55+58+60+62+400}{10} = \frac{870}{10} = 87.0$.
- **Median:** sorted middle two are $52$ and $55$, so median $= \frac{52+55}{2} = 53.5$.

> The one \$400k earner drags the mean to \$87k, while nine of ten people earn around \$50k. Reporting "average salary \$87k" is technically true but misleading — the median (\$53.5k) is the honest "typical" salary. This is the classic **mean-vs-median interview trap**.

### 5.2 Mean vs. Median on Latency Data

Ten API response times (ms):

$$
\{10, 12, 13, 15, 16, 18, 20, 25, 30, 900\}
$$

- **Mean:** $\frac{1059}{10} = 105.9$ ms.
- **Median:** $\frac{16+18}{2} = 17$ ms.

> A single 900 ms stall (one slow request) inflates the mean ~6× beyond the median. For latency SLOs, report **p50 (median) and p95/p99**, not the mean — another common interview point.

### 5.3 Tukey Fence Outlier Detection (Step by Step)

Dataset (sorted): $\{12, 15, 18, 20, 21, 22, 23, 24, 25, 26, 50\}$, $n = 11$.

1. **Median ($Q_2$):** the 6th value $= 22$.
2. **$Q_1$:** median of the lower half $\{12,15,18,20,21\}$ $= 18$.
3. **$Q_3$:** median of the upper half $\{23,24,25,26,50\}$ $= 25$.
4. **IQR:** $Q_3 - Q_1 = 25 - 18 = 7$.
5. **Fences:**
   - Lower fence $= 18 - 1.5 \times 7 = 18 - 10.5 = 7.5$.
   - Upper fence $= 25 + 1.5 \times 7 = 25 + 10.5 = 35.5$.
6. **Flag:** only $50$ exceeds $35.5$, so $50$ is a **potential outlier**; no values fall below $7.5$.

### 5.4 Z-score Standardization (Step by Step)

Scores on a test with $\mu = 70$, $\sigma = 10$.

1. Convert a raw score to a Z-score: $z = \frac{x - 70}{10}$.
2. **$x = 85$:** $z = \frac{85-70}{10} = 1.5$ — 1.5 SDs above the mean.
3. **$x = 55$:** $z = \frac{55-70}{10} = -1.5$ — 1.5 SDs below the mean.
4. **Interpretation (normal):** $x=85$ is at roughly the 93rd percentile (about $6.7\%$ score higher); $x=55$ is at roughly the 7th percentile.

> Standardization also powers feature scaling in ML: after Z-scoring, each feature has mean 0 and variance 1, so gradient-based and distance-based models (logistic regression, SVM, KNN, PCA) treat all features fairly.

---

## 6. Quick Reference Summary

### 6.1 Core formulas

| Quantity | Formula |
|---|---|
| Arithmetic mean | $\bar{x} = \frac{1}{n}\sum x_i$ |
| Weighted mean | $\bar{x}_w = \frac{\sum w_i x_i}{\sum w_i}$ |
| Geometric mean | $\sqrt[n]{x_1 x_2 \cdots x_n}$ |
| Harmonic mean | $\frac{n}{\sum 1/x_i}$ |
| Sample variance | $s^2 = \frac{1}{n-1}\sum (x_i - \bar{x})^2$ |
| Standard deviation | $s = \sqrt{s^2}$ |
| IQR | $Q_3 - Q_1$ |
| Tukey fences | $Q_1 - 1.5\,\text{IQR},\; Q_3 + 1.5\,\text{IQR}$ |
| Z-score | $z = \frac{x - \mu}{\sigma}$ |
| Excess kurtosis | $\frac{\mu_4}{\sigma^4} - 3$ |

### 6.2 "Which method to pick when"

| Scenario | Center | Spread | Outlier detection |
|---|---|---|---|
| Symmetric, no outliers | Mean | SD | Z-score |
| Skewed | Median | IQR | Tukey fences |
| Outliers present | Median | IQR | Tukey fences |
| Rates / compounding | Geometric mean | — | — |
| Per-unit rates / F1 | Harmonic mean | — | — |
| Categorical | Mode | — | — |

### 6.3 Interview traps to remember

- **Mean vs. median** on skewed data (salaries, latency, income) — always report the median.
- **Why $(n-1)$** in sample variance — Bessel's correction. Using $\bar{x}$ instead of the unknown true mean $\mu$ shrinks the deviations, because $\bar{x}$ is the very point that minimizes squared distance to the data — so $\sum (x_i - \bar{x})^2$ understates the true spread. Dividing by $n-1$ (not $n$) restores the one degree of freedom spent estimating the mean and makes $s^2$ an unbiased estimator of $\sigma^2$.
- **Why squared deviations** — differentiability, additivity, efficiency ($L_2$ over $L_1$). Squaring gives a smooth, everywhere-differentiable loss, so minimizing $\sum (x_i - c)^2$ has a unique closed-form answer (the mean); $|x|$ has a kink at zero, so its minimizer (the median) can be non-unique and needs sorting. More fundamentally, variances of independent variables add cleanly — $\text{Var}(X+Y)=\text{Var}(X)+\text{Var}(Y)$ — the composition law the CLT and inference rely on, and (under normality) the mean/SD are the most efficient estimators.
- **$1.5 \times$ IQR** — a convention that flags ~0.7% per tail under normality.
- **IQR vs. Z-score** — Z-score assumes near-normality; Tukey fences do not.
- **Mean > median ⇒ right skew** — a one-line skewness diagnostic.

---

## Related Notes

- [Random Variables and Moments](05-random-variables-and-moments.md) — expectation, variance, and the moment framework behind skewness/kurtosis.
- [Continuous Distributions](07-continuous-distributions.md) — the normal distribution that motivates the 68-95-99.7 rule.
- [Sampling, CLT, and Estimation](08-sampling-clt-and-estimation.md) — why the sample mean/SD are efficient and how the CLT uses them.
- [Hypothesis Testing and A/B Tests](09-hypothesis-testing-and-ab-tests.md) — Z-scores and critical values in inference.
