# Continuous Distributions

Continuous distributions model **magnitudes** — latency, height, time-to-event, probabilities. This note covers the nine you'll actually use: Uniform, Normal, Standard Normal, Log-Normal, Exponential, Gamma, Beta, Student's $t$, and Chi-Square, plus the relationships that connect them (and that interviewers love to probe).

---

## 1. Uniform

Every value in $[a, b]$ is equally likely.

- **PDF:** $f(x) = \frac{1}{b-a}$ for $a \le x \le b$, else $0$.
- **Mean & variance:** $\mathbb{E}[X] = \frac{a+b}{2}$, $\text{Var}(X) = \frac{(b-a)^2}{12}$.
- **Use:** modeling "no information" ranges, random number generation, non-informative priors.

---

## 2. Normal (Gaussian)

The bell curve — the limit of sums of independent random variables (the CLT).

- **Notation:** $X \sim \mathcal{N}(\mu, \sigma^2)$.
- **PDF:**

$$
f(x) = \frac{1}{\sigma\sqrt{2\pi}} \exp\!\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)
$$

- **Mean & variance:** $\mathbb{E}[X] = \mu$, $\text{Var}(X) = \sigma^2$.
- **Properties:** symmetric, unimodal; $\mu$ and $\sigma^2$ fully specify it; linear combinations of independent normals are normal.
- **Use:** measurement error, the CLT approximation, regression residuals, latent variables.

### 2.1 Standard Normal ($Z$)

The Normal standardized to $\mu = 0$, $\sigma = 1$: $Z = \frac{X - \mu}{\sigma}$.

- **PDF:** $\phi(z) = \frac{1}{\sqrt{2\pi}} e^{-z^2/2}$; **CDF:** $\Phi(z) = P(Z \le z)$.
- Any normal probability reduces to a $Z$-score look-up (see [Central Tendency and Spread](01-central-tendency-and-spread.md) for the 68-95-99.7 rule).

---

## 3. Log-Normal

A variable whose **logarithm** is normal. $Y = e^X$ where $X \sim \mathcal{N}(\mu, \sigma^2)$.

- **Shape:** right-skewed, supported on $(0, \infty)$ — ideal for quantities that can't be negative and have long right tails (latency, income, file sizes, stock prices).
- **Mean & variance:**

$$
\mathbb{E}[Y] = e^{\mu + \sigma^2/2}, \qquad \text{Var}(Y) = (e^{\sigma^2} - 1)\, e^{2\mu + \sigma^2}
$$

- **Median:** $e^{\mu}$. Note the mean is *larger* than the median ($e^{\mu+\sigma^2/2} > e^\mu$) — a signature of right skew.

> If your data is positive and skewed, try modeling $\log(Y)$ as normal rather than forcing $Y$ to be normal.

---

## 4. Exponential

The waiting time until the **first** event of a Poisson process with rate $\lambda$.

- **PDF:** $f(x) = \lambda e^{-\lambda x}$ for $x \ge 0$.
- **CDF:** $F(x) = 1 - e^{-\lambda x}$.
- **Mean & variance:** $\mathbb{E}[X] = \frac{1}{\lambda}$, $\text{Var}(X) = \frac{1}{\lambda^2}$.

### 4.1 The Memoryless Property

The Exponential is the **only continuous distribution** with no memory:

$$
P(X > s + t \mid X > s) = P(X > t)
$$

- **Meaning:** however long you've already waited, the remaining wait has the *same* distribution as if you'd just started. A server that has run 100 hours is no more likely to fail in the next hour than a brand-new one.
- **Why real hardware uses Weibull instead:** physical components **wear out** — their failure rate *increases* with age. The Exponential assumes a constant hazard rate (memoryless). The **Weibull** generalizes it with a shape parameter $k$: $k = 1$ recovers the Exponential, $k > 1$ models wear-out (increasing failure rate), $k < 1$ models "infant mortality" (decreasing failure rate).

### 4.2 The Poisson–Exponential Duality

Counting events and waiting between them are two views of the same process:

- If events occur at rate $\lambda$, the **number of events in time $t$** is $\text{Poisson}(\lambda t)$.
- The **time until the next event** is $\text{Exponential}(\lambda)$.

> "How many requests in the next second?" is Poisson; "how long until the next request?" is Exponential. Same rate $\lambda$, two questions. See [Discrete Distributions](06-discrete-distributions.md).

---

## 5. Gamma

The waiting time until the **$k$-th** event of a Poisson process — the sum of $k$ independent Exponentials.

- **PDF:** $f(x) = \frac{x^{k-1} e^{-x/\theta}}{\theta^k \Gamma(k)}$ for $x \ge 0$ (shape $k$, scale $\theta$).
- **Mean & variance:** $\mathbb{E}[X] = k\theta$, $\text{Var}(X) = k\theta^2$.
- **Key link:** $\text{Exponential}(\lambda) = \text{Gamma}(k{=}1, \theta{=}1/\lambda)$, and the sum of $n$ iid $\text{Exponential}(\lambda)$ is $\text{Gamma}(n, 1/\lambda)$.
- **Use:** total time to $k$ events, Bayesian priors on precision, flexible positive-valued noise.

---

## 6. Beta

A distribution on the **unit interval $[0, 1]$** — the natural model for probabilities and proportions.

- **PDF:** $f(x) = \frac{x^{\alpha-1}(1-x)^{\beta-1}}{B(\alpha, \beta)}$ for $0 \le x \le 1$.
- **Mean & variance:**

$$
\mathbb{E}[X] = \frac{\alpha}{\alpha + \beta}, \qquad \text{Var}(X) = \frac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)}
$$

- **Why bounded on $[0,1]$:** its support is exactly the interval, so it can represent a click-through rate, conversion probability, or any quantity that must lie between 0 and 1.

### 6.1 Beta as the Conjugate Prior for CTR/Conversion

The Beta is the **conjugate prior** for the Bernoulli/Binomial likelihood — a Beta prior stays Beta after you observe data.

- **Setup:** prior $\text{Beta}(\alpha, \beta)$; observe $c$ successes (clicks) in $n$ trials (impressions).
- **Posterior:** $\text{Beta}(\alpha + c,\; \beta + n - c)$.
- **Posterior mean (the smoothed estimate):**

$$
\mathbb{E}[p \mid \text{data}] = \frac{\alpha + c}{\alpha + \beta + n}
$$

- **Intuition:** $\alpha$ and $\beta$ act as "pseudo-counts." A prior $\text{Beta}(10, 90)$ is like having already seen 10 successes and 90 failures — it encodes prior belief and shrinks noisy small-sample estimates toward that belief.

> This is the foundation of Bayesian A/B testing and online CTR smoothing: when you have few impressions, the Beta prior dominates; as $n$ grows, the data takes over. See [10.3 Bayesian CTR Smoothing (Beta-Binomial)](#103-bayesian-ctr-smoothing-beta-binomial).

---

## 7. Student's $t$

Like the Normal but with **heavier tails**, arising when the mean is estimated from a sample with *unknown* variance.

- **Notation:** $t_\nu$, with $\nu$ degrees of freedom.
- **Mean & variance:** $\mathbb{E}[X] = 0$ (for $\nu > 1$), $\text{Var}(X) = \frac{\nu}{\nu - 2}$ (for $\nu > 2$).
- **As $\nu \to \infty$**, the $t$ converges to the Standard Normal.
- **Use:** confidence intervals and hypothesis tests for means when $\sigma$ is unknown and $n$ is small (see [Sampling, CLT, and Estimation](08-sampling-clt-and-estimation.md)).

> Rule of thumb: $n$ large or $\sigma$ known → use $Z$; $n$ small and $\sigma$ estimated → use $t$. The heavy tails account for the extra uncertainty in estimating $\sigma$.

---

## 8. Chi-Square ($\chi^2$)

The distribution of the sum of $\nu$ **squared standard normals**:

$$
\chi^2_\nu = Z_1^2 + Z_2^2 + \cdots + Z_\nu^2
$$

- **Mean & variance:** $\mathbb{E}[X] = \nu$, $\text{Var}(X) = 2\nu$.
- **Key links:** $Z^2 \sim \chi^2_1$; $\chi^2_\nu = \text{Gamma}(\frac{\nu}{2}, 2)$; the sample variance (scaled) follows a $\chi^2_{n-1}$.
- **Use:** variance inference, goodness-of-fit tests, and the denominator of the $t$ and $F$ statistics.

---

## 9. Diagram: How the Distributions Relate

```mermaid
flowchart TD
    N["Normal"] -->|"standardize"| Z["Standard Normal Z"]
    Z -->|"sum of nu squares"| CH["Chi-Square(nu)"]
    CH -->|"= Gamma(nu/2, 2)"| G["Gamma"]
    Z -->|"Z / sqrt(Chi2_nu / nu)"| T["Student's t"]
    T -->|"nu to infinity"| Z
    PO["Poisson(lambda t)"] -->|"time between events"| E["Exponential(lambda)"]
    E -->|"sum of n"| G
```

- Normal → Standard Normal → ($Z^2$ sum) → Chi-Square → Gamma.
- Normal + Chi-Square → Student's $t$; $t$ → Normal as $\nu \to \infty$.
- Poisson (counts) ↔ Exponential (waiting) → Gamma (waiting to the $k$-th event).

---

## 10. Worked Examples

### 10.1 Server Time-Between-Failures (Exponential)

**Setup:** a server fails at rate $\lambda = 0.5$ per hour, so time between failures $T \sim \text{Exponential}(0.5)$. Mean time between failures is $\frac{1}{\lambda} = 2$ hours.

1. **Probability of a failure within the first hour:**

$$
P(T \le 1) = 1 - e^{-0.5 \times 1} = 1 - 0.6065 = 0.3935
$$

2. **Memoryless property in action:** if the server has already survived 2 hours, what's the chance it survives *one more* hour?

$$
P(T > 3 \mid T > 2) = P(T > 1) = e^{-0.5} = 0.6065
$$

> The conditional probability equals the unconditional one — the server "forgets" it already ran for 2 hours. If failures instead became more likely with age, this model would be wrong and you'd switch to a Weibull with shape $k > 1$.

### 10.2 Modeling Skewed API Latency (Log-Normal)

**Setup:** API latency is positive and right-skewed. Suppose $\log(\text{latency}) \sim \mathcal{N}(\mu = 3,\ \sigma = 0.5)$, i.e. latency $\sim \text{LogNormal}(3, 0.5)$.

1. **Median latency:** $e^\mu = e^3 \approx 20.1$ ms.
2. **Mean latency:** $e^{\mu + \sigma^2/2} = e^{3 + 0.125} \approx 22.8$ ms.

> The mean ($22.8$ ms) exceeds the median ($20.1$ ms) because the log-normal's long right tail drags the mean up — exactly why reporting the *median* (p50) is more robust for latency SLOs than the mean. This mirrors the salary example in [Central Tendency and Spread](01-central-tendency-and-spread.md).

### 10.3 Bayesian CTR Smoothing (Beta-Binomial)

**Setup:** from historical data, a button's CTR is believed to be around 10%, encoded as a strong prior $\text{Beta}(10, 90)$ (10 successes, 90 failures, mean $0.1$). A new campaign shows $c = 3$ clicks in $n = 10$ impressions (empirical CTR $0.3$).

1. **Posterior:** $\text{Beta}(10 + 3,\; 90 + 7) = \text{Beta}(13, 97)$.
2. **Smoothed CTR estimate:**

$$
\mathbb{E}[p \mid \text{data}] = \frac{13}{13 + 97} = \frac{13}{110} \approx 0.118
$$

> The empirical $0.3$ is pulled down to $0.118$ because the strong prior (100 pseudo-observations) dominates 10 new impressions. As the campaign accumulates data, the estimate moves toward the observed rate — the Beta's $\alpha, \beta$ encode "how many prior impressions we trust."

---

## 11. Quick Reference Summary

### 11.1 Distribution cheat sheet

| Distribution | Mean | Variance | Use when |
|---|---|---|---|
| Uniform$(a,b)$ | $\frac{a+b}{2}$ | $\frac{(b-a)^2}{12}$ | Equal likelihood over a range |
| Normal$(\mu,\sigma^2)$ | $\mu$ | $\sigma^2$ | Sums, CLT, errors |
| LogNormal$(\mu,\sigma^2)$ | $e^{\mu+\sigma^2/2}$ | $(e^{\sigma^2}-1)e^{2\mu+\sigma^2}$ | Positive, right-skewed (latency) |
| Exponential$(\lambda)$ | $\frac{1}{\lambda}$ | $\frac{1}{\lambda^2}$ | Time to first event, memoryless |
| Gamma$(k,\theta)$ | $k\theta$ | $k\theta^2$ | Time to $k$-th event |
| Beta$(\alpha,\beta)$ | $\frac{\alpha}{\alpha+\beta}$ | $\frac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)}$ | Probabilities on $[0,1]$, conjugate prior |
| Student's $t_\nu$ | $0$ ($\nu>1$) | $\frac{\nu}{\nu-2}$ ($\nu>2$) | Mean inference, small $n$, unknown $\sigma$ |
| Chi-Square$_\nu$ | $\nu$ | $2\nu$ | Variance inference, goodness of fit |

### 11.2 Relationship map (memorize these)

| Relationship | Statement |
|---|---|
| Normal → Standard Normal | $Z = \frac{X-\mu}{\sigma} \sim \mathcal{N}(0,1)$ |
| Standard Normal → Chi-Square | $\sum_{i=1}^\nu Z_i^2 \sim \chi^2_\nu$ |
| Chi-Square → Gamma | $\chi^2_\nu = \text{Gamma}(\frac{\nu}{2}, 2)$ |
| Normal + Chi-Square → $t$ | $t = \frac{Z}{\sqrt{\chi^2_\nu / \nu}}$ |
| Poisson ↔ Exponential | count in $t$ is Poisson$(\lambda t)$; time between is Exp$(\lambda)$ |
| Exponential → Gamma | sum of $n$ Exp$(\lambda)$ = Gamma$(n, 1/\lambda)$ |
| LogNormal ↔ Normal | $Y = e^X$ with $X$ normal |

### 11.3 Interview traps to remember

- **Memoryless property** — Exponential is the *only* continuous distribution with it; hardware wear-out needs Weibull.
- **Poisson vs. Exponential** — "how many?" vs. "how long until?"; same rate, different question.
- **$Z$ vs. $t$** — use $t$ when $\sigma$ is unknown and $n$ is small; $t \to Z$ as $\nu \to \infty$.
- **Beta support is $[0,1]$** — it's the conjugate prior for Bernoulli/Binomial; $\alpha,\beta$ are pseudo-counts.
- **Log-normal is for positives** — model $\log(Y)$, not $Y$, when data is positive and skewed.
- **Chi-Square needs $\nu > 2$** for a finite variance; $t$ needs $\nu > 1$ for a finite mean.

---

## Related Notes

- [Central Tendency and Spread](01-central-tendency-and-spread.md) — the Z-score and 68-95-99.7 rule for the Normal.
- [Random Variables and Moments](05-random-variables-and-moments.md) — PDF/CDF and the moment framework.
- [Discrete Distributions](06-discrete-distributions.md) — the Poisson, the counting side of the Poisson–Exponential duality.
- [Sampling, CLT, and Estimation](08-sampling-clt-and-estimation.md) — the CLT, and where $Z$ vs. $t$ and $\chi^2$ appear in inference.
