# Sampling, CLT, and Estimation

This note bridges "I have a sample" to "what can I conclude about the population?" It covers how to collect data (and how collection goes wrong), the Central Limit Theorem, the standard error, confidence intervals, the bootstrap, and the two dominant estimators — MLE and MAP — including why MAP is secretly regularization.

---

## 1. Sampling Methods and Selection Bias

### 1.1 Common Sampling Methods

- **Simple random sampling (SRS):** every member has an equal chance of selection. The gold standard for unbiased inference.
- **Stratified sampling:** split into homogeneous groups (strata) and sample within each. Ensures minority groups are represented and often *reduces variance*.
- **Cluster sampling:** sample whole groups (clusters) rather than individuals. Cheaper when members are naturally grouped (e.g. by geography), but less precise per observation.
- **Systematic sampling:** pick every $k$-th element. Simple, but risky if the data has a hidden period matching $k$.

### 1.2 Selection Bias

Selection bias is when the sample systematically differs from the population — the single biggest threat to real-world ML.

- **Survivorship bias:** analyzing only "survivors" (e.g. successful startups, returned customers) hides the failures.
- **Self-selection bias:** respondents opt in, so they differ from non-respondents.
- **Convenience sampling:** collecting the easiest data (e.g. only daytime traffic) skews conclusions.
- **Sample Ratio Mismatch (SRM):** in A/B tests, an imbalance in assignment indicates a bug or bias (see [Hypothesis Testing and A/B Tests](09-hypothesis-testing-and-ab-tests.md)).

> A biased sample is worse than a small sample: more data cannot fix systematic bias, but it *can* shrink random error.

---

## 2. Central Limit Theorem (CLT)

For **independent and identically distributed** random variables $X_1, \dots, X_n$ with mean $\mu$ and variance $\sigma^2$ (finite), the sample mean becomes normal as $n$ grows:

$$
\sqrt{n}\,\frac{\bar{X}_n - \mu}{\sigma} \xrightarrow{d} \mathcal{N}(0, 1)
$$

equivalently,

$$
\bar{X}_n \approx \mathcal{N}\!\left(\mu, \frac{\sigma^2}{n}\right)
$$

- **The population can be anything** (skewed, bimodal, discrete) — the *distribution of the sample mean* is what becomes normal.
- **Rule of thumb:** $n \ge 30$ is usually enough; highly skewed populations need larger $n$.
- **Why it matters:** it licenses the $Z$ and $t$ machinery — confidence intervals and hypothesis tests — even when we know nothing about the population's shape.

> The LLN ([Random Variables and Moments](05-random-variables-and-moments.md)) says $\bar X_n \to \mu$; the CLT says *how* it fluctuates around $\mu$, with variance $\sigma^2/n$.

---

## 3. Standard Error vs. Standard Deviation

These are different quantities, and confusing them is a classic interview error.

- **Standard deviation ($s$):** the spread of **individual data points** around the sample mean. It describes the *data*.
- **Standard error (SE):** the spread of the **sample mean's sampling distribution**. It describes the *precision of your estimate*:

$$
\text{SE} = \frac{\sigma}{\sqrt{n}} \approx \frac{s}{\sqrt{n}}
$$

- **Key difference:** the SD does **not** shrink as $n$ grows (the data stays just as spread out); the SE **shrinks** like $1/\sqrt{n}$.

### 3.1 Diminishing Returns of More Data

Because $\text{SE} \propto \frac{1}{\sqrt{n}}$, cutting the error in half requires **$4\times$ the data**:

- $n$ → SE is $\frac{\sigma}{\sqrt{n}}$.
- $4n$ → SE is $\frac{\sigma}{2\sqrt{n}}$, i.e. **half**.
- $100n$ → SE is $\frac{\sigma}{10\sqrt{n}}$, i.e. one-tenth.

> This is why accuracy gains decelerate with dataset size, and why collecting "just a bit more data" past a point yields little precision per dollar.

---

## 4. Confidence Intervals ($Z$ vs. $t$)

A confidence interval is a range that estimates a population parameter with a stated confidence level.

- **Mean, $\sigma$ known** (or large $n$): use $Z$:

$$
\bar{x} \pm z^* \frac{\sigma}{\sqrt{n}}
$$

- **Mean, $\sigma$ unknown, small $n$:** use the $t$ distribution with $n-1$ degrees of freedom:

$$
\bar{x} \pm t^*_{n-1} \frac{s}{\sqrt{n}}
$$

- **Proportion:**

$$
\hat{p} \pm z^* \sqrt{\frac{\hat{p}(1 - \hat{p})}{n}}
$$

- **Common $z^*$ values:** $1.96$ for 95%, $2.58$ for 99%. As $n$ grows, $t^*$ approaches $z^*$.

### 4.1 The 95% Confidence Interval Interpretation Trap

This is the most famous trap in all of inference.

- **Wrong:** "There is a 95% probability the true parameter lies in this interval."
- **Right:** "If I repeated the experiment many times and built a 95% CI each time, **95% of those intervals** would contain the true parameter."

- **Why the distinction matters:** in the frequentist view, the parameter is a *fixed constant* (it either is or isn't in the interval — there's no probability attached), while the *interval is random*. The 95% is a property of the *procedure*, not of any single interval.
- **The Bayesian fix:** a **credible interval** *does* let you say "the parameter has 95% probability of being in this range," because it treats the parameter as a random variable with a posterior distribution.

> One-line distinction: **confidence interval** = frequency of the method; **credible interval** = probability of the parameter.

---

## 5. Non-parametric Bootstrap

When you don't trust the CLT's assumptions (small $n$, skewed data, no closed-form SE), the bootstrap estimates the sampling distribution **from the data itself**.

- **Procedure:**
  1. Draw $B$ samples of size $n$ **with replacement** from the observed data.
  2. Compute the statistic (mean, median, accuracy) on each resample.
  3. Use the distribution of those $B$ statistics to get a SE or CI (e.g. the 2.5th–97.5th percentiles).
- **Why it works:** resampling approximates the process of drawing new samples from the population.
- **No distributional assumptions** — it works for medians, quantiles, and other statistics with no simple formula.

> Bootstrap = "simulate new datasets from your one dataset." It's a non-parametric, always-available fallback when parametric formulas fail.

---

## 6. Point Estimation: MLE and MAP

### 6.1 Maximum Likelihood Estimation (MLE)

Choose the parameter that makes the observed data most probable:

$$
\hat{\theta}_{\text{MLE}} = \arg\max_{\theta} \; L(\theta) = \arg\max_{\theta} \sum_{i=1}^{n} \log p(x_i \mid \theta)
$$

- **Uses only the data** (likelihood); no prior.
- **Properties:** asymptotically consistent and efficient, but can overfit or collapse on small samples (e.g. zero-count → estimate of exactly 0).

### 6.2 Maximum A Posteriori (MAP)

Add a **prior** and maximize the posterior:

$$
\hat{\theta}_{\text{MAP}} = \arg\max_{\theta} \big[ \log L(\theta) + \log p(\theta) \big]
$$

- The prior $p(\theta)$ regularizes: it shrinks estimates toward prior belief when data is scarce, and gets out of the way as data grows.

### 6.3 MAP Is Secretly Regularization

The prior term $\log p(\theta)$ is a **penalty**, and its shape maps directly to the classic regularizers:

- **Gaussian prior** $p(\theta) = \mathcal{N}(0, \tau^2)$ → penalty $\propto \frac{1}{2\tau^2}\sum \theta_j^2$, which is **L2 / Ridge** regularization.
- **Laplace prior** $p(\theta) \propto e^{-\lambda |\theta|}$ → penalty $\propto \lambda\sum |\theta_j|$, which is **L1 / Lasso** regularization.

| Prior | Penalty | Equivalent regularizer |
|---|---|---|
| Gaussian $\mathcal{N}(0,\tau^2)$ | $\frac{1}{2\tau^2}\sum \theta_j^2$ | L2 (Ridge) |
| Laplace$(0, b)$ | $\frac{1}{b}\sum \lvert \theta_j \rvert$ | L1 (Lasso) |

> So "MAP with a Gaussian prior" and "Ridge regression" are the same optimization. This is the cleanest bridge between Bayesian and frequentist ML, and a favorite interview connection.

---

## 7. Diagram: From Population to Inference

```mermaid
flowchart TD
    A["Non-normal population (any shape, finite variance)"]
    A -->|"draw many samples of size n >= 30"| B["Distribution of sample means"]
    B -->|"CLT"| C["Approximately Normal(mu, sigma^2 / n)"]
    C -->|"SE = sigma / sqrt(n)"| D["Confidence Intervals"]
    C -->|"standardize to Z / t"| E["Hypothesis Tests"]
```

---

## 8. Worked Examples

### 8.1 95% Confidence Interval for Model Accuracy

**Setup:** a model achieves accuracy $\hat{p} = 0.92$ on $n = 400$ test examples. Build a 95% CI.

1. **Standard error of the proportion:**

$$
\text{SE} = \sqrt{\frac{\hat{p}(1 - \hat{p})}{n}} = \sqrt{\frac{0.92 \times 0.08}{400}} = \sqrt{0.000184} \approx 0.0136
$$

2. **95% CI** ($z^* = 1.96$):

$$
0.92 \pm 1.96 \times 0.0136 = 0.92 \pm 0.0266 = [0.8934,\ 0.9466]
$$

> We estimate the true accuracy is between **89.3% and 94.7%**. The width ($\pm 2.7\%$) reflects only the *random* sampling error from 400 examples — not model bias or data leakage, which the CI cannot capture.

### 8.2 MLE vs. MAP with Zero Observed Clicks

**Setup:** a new ad shows $c = 0$ clicks in $n = 5$ impressions. Estimate the CTR $p$.

1. **MLE:** $\hat{p}_{\text{MLE}} = \frac{c}{n} = \frac{0}{5} = 0$.

   This says "the probability of a click is exactly zero" — clearly overconfident, and it makes every future impression predicted as non-click (the zero-frequency problem from [Bayes' Theorem and Naive Bayes](04-bayes-theorem-and-naive-bayes.md)).

2. **MAP with a $\text{Beta}(2, 2)$ prior** (mean 0.5, a mild prior): the posterior is $\text{Beta}(2 + 0,\ 2 + 5) = \text{Beta}(2, 7)$.

   - **MAP estimate (posterior mode):**

$$
\hat{p}_{\text{MAP}} = \frac{\alpha + c - 1}{\alpha + \beta + n - 2} = \frac{2 - 1}{2 + 7 - 2} = \frac{1}{7} \approx 0.143
$$

   - **Posterior mean** (alternative point estimate): $\frac{\alpha + c}{\alpha + \beta + n} = \frac{2}{9} \approx 0.222$.

> The prior prevents the estimate from collapsing to 0: MLE says "0%, full stop," while MAP says "around 14–22%, but we're very uncertain with only 5 impressions." As impressions accumulate, both converge to the true rate.

---

## 9. Quick Reference Summary

### 9.1 Core formulas

| Concept | Formula |
|---|---|
| Sample mean | $\bar{x} = \frac{1}{n}\sum x_i$ |
| Sample SD | $s = \sqrt{\frac{1}{n-1}\sum (x_i - \bar{x})^2}$ |
| Standard error | $\text{SE} = \frac{\sigma}{\sqrt{n}}$ |
| CLT | $\bar{X}_n \approx \mathcal{N}(\mu, \sigma^2/n)$ |
| CI (mean, $Z$) | $\bar{x} \pm z^* \frac{\sigma}{\sqrt{n}}$ |
| CI (mean, $t$) | $\bar{x} \pm t^*_{n-1} \frac{s}{\sqrt{n}}$ |
| CI (proportion) | $\hat{p} \pm z^* \sqrt{\frac{\hat{p}(1-\hat{p})}{n}}$ |
| MLE | $\arg\max_\theta \log L(\theta)$ |
| MAP | $\arg\max_\theta \big[\log L(\theta) + \log p(\theta)\big]$ |

### 9.2 SD vs. SE

| | Standard deviation | Standard error |
|---|---|---|
| Describes | Spread of data points | Precision of the mean |
| Formula | $s$ | $s / \sqrt{n}$ |
| Changes with $n$? | No | Yes (shrinks as $1/\sqrt{n}$) |

### 9.3 Z vs. t

| | Use $Z$ | Use $t$ |
|---|---|---|
| $\sigma$ known | ✓ | — |
| $\sigma$ unknown, $n$ small | — | ✓ (df = $n-1$) |
| $\sigma$ unknown, $n$ large | ✓ (approx) | ✓ |

### 9.4 Interview traps to remember

- **CI interpretation** — 95% is about the *procedure's* long-run coverage, not a probability on the fixed parameter.
- **SE vs. SD** — SE shrinks with $n$; SD does not.
- **Diminishing returns** — halving the SE needs $4\times$ data ($1/\sqrt{n}$).
- **$Z$ vs. $t$** — unknown $\sigma$ + small $n$ ⇒ $t$; $t \to Z$ as $n$ grows.
- **MLE on zero-count** — collapses to 0; MAP/Bayes with a prior avoids it.
- **MAP = regularization** — Gaussian prior ↔ L2/Ridge, Laplace prior ↔ L1/Lasso.
- **Selection bias** — no amount of data fixes a biased sample.

---

## Related Notes

- [Random Variables and Moments](05-random-variables-and-moments.md) — the LLN, the limit the CLT refines.
- [Discrete Distributions](06-discrete-distributions.md) — the Binomial behind the proportion CI.
- [Continuous Distributions](07-continuous-distributions.md) — the Normal, $t$, and $\chi^2$ used here.
- [Hypothesis Testing and A/B Tests](09-hypothesis-testing-and-ab-tests.md) — the hypothesis tests the CLT licenses.
