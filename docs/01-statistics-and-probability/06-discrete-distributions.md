# Discrete Distributions

Discrete distributions model **counts** — clicks, conversions, failures, arrivals. Each one answers a slightly different question, and choosing the right one is a classic interview test. This note covers the five workhorses: Bernoulli, Binomial, Geometric, Negative Binomial, and Poisson, plus the two "gotcha" concepts (the Poisson limit and overdispersion).

---

## 1. Bernoulli

A **single** trial with two outcomes (success/failure), e.g. one coin flip, one user click, one binary label.

- **Notation:** $X \sim \text{Bernoulli}(p)$, where $p = P(\text{success})$.
- **PMF:**

$$
P(X = x) = p^{x}(1 - p)^{1-x}, \qquad x \in \{0, 1\}
$$

- **Mean & variance:** $\mathbb{E}[X] = p$, $\text{Var}(X) = p(1-p)$.

> It is the atomic building block: every distribution below is built from Bernoulli trials.

---

## 2. Binomial

The number of **successes in $n$ independent** Bernoulli trials, each with probability $p$.

- **Notation:** $X \sim \text{Binomial}(n, p)$.
- **PMF:**

$$
P(X = k) = \binom{n}{k} p^k (1 - p)^{n-k}, \qquad k = 0, 1, \dots, n
$$

- **Mean & variance:** $\mathbb{E}[X] = np$, $\text{Var}(X) = np(1-p)$.
- **ML use:** click/conversion counts, number of correct classifications in a fixed-size sample, A/B test outcomes.
- **Assumptions:** fixed $n$, independent trials, constant $p$ across trials.

---

## 3. Geometric

The number of **trials until the first success**.

- **Notation:** $X \sim \text{Geometric}(p)$.
- **PMF** (support $k = 1, 2, 3, \dots$):

$$
P(X = k) = (1 - p)^{k-1} p
$$

- **Mean & variance:** $\mathbb{E}[X] = \frac{1}{p}$, $\text{Var}(X) = \frac{1-p}{p^2}$.
- **Memoryless property:** past failures don't change the remaining waiting time — $P(X > s + t \mid X > s) = P(X > t)$.

> **Convention warning (interview trap):** some sources define the Geometric as the number of *failures before* the first success (support $k = 0, 1, 2, \dots$), giving $\mathbb{E}[X] = \frac{1-p}{p}$. Always state which convention you're using.

---

## 4. Negative Binomial

The number of **trials until the $r$-th success**.

- **Notation:** $X \sim \text{NegativeBinomial}(r, p)$.
- **PMF** (support $k = r, r+1, \dots$):

$$
P(X = k) = \binom{k-1}{r-1} p^r (1 - p)^{k-r}
$$

- **Mean & variance:** $\mathbb{E}[X] = \frac{r}{p}$, $\text{Var}(X) = \frac{r(1-p)}{p^2}$.
- **Special case:** $r = 1$ is the Geometric distribution.
- **ML use:** counts with **overdispersion** (see [7. Overdispersion (When Poisson Isn't Enough)](#7-overdispersion-when-poisson-isnt-enough)) — e.g. insurance claims, hospital readmissions, website purchases where some users are "super-buyers."

> The Binomial has a *fixed* number of trials and counts successes; the Negative Binomial has a *fixed* number of successes and counts trials. They're complementary.

---

## 5. Poisson

The number of **events in a fixed interval** (time, area, volume) when events occur independently at a constant average rate $\lambda$.

- **Notation:** $X \sim \text{Poisson}(\lambda)$, where $\lambda$ is the expected count.
- **PMF:**

$$
P(X = k) = \frac{e^{-\lambda} \lambda^k}{k!}, \qquad k = 0, 1, 2, \dots
$$

- **Mean & variance:** $\mathbb{E}[X] = \lambda$, $\text{Var}(X) = \lambda$.
- **ML use:** server requests per second, defects per unit, website visits per day, rare-event counts.

> The Poisson's signature property is **equidispersion**: mean = variance = $\lambda$. When data violates this, see overdispersion below.

---

## 6. The Poisson Limit Theorem (Binomial → Poisson)

When the Binomial has **large $n$ and small $p$**, it is well approximated by a Poisson with $\lambda = np$.

- **Rule of thumb:** $n \ge 20$ and $p \le 0.05$ (with $\lambda = np$ moderate).
- **Why:** a rare event spread over many independent opportunities behaves like a Poisson process:

$$
\text{Binomial}(n, p) \;\approx\; \text{Poisson}(\lambda = np) \quad \text{when } n \to \infty, \; p \to 0, \; np = \lambda
$$

- **Practical benefit:** for large $n$, computing $\binom{n}{k}p^k(1-p)^{n-k}$ is numerically painful (huge binomials, tiny powers); the Poisson formula is a one-liner.
- **ML relevance:** modeling rare classes (fraud, churn, click-through on low-probability ads) is exactly this regime.

---

## 7. Overdispersion (When Poisson Isn't Enough)

**Overdispersion** means the variance exceeds the mean: $\text{Var}(X) > \mathbb{E}[X]$. The Poisson *cannot* model this because it forces $\text{Var}(X) = \mathbb{E}[X] = \lambda$.

- **Cause:** unobserved heterogeneity — different individuals have different underlying rates (some users are high-activity, some are not). This inflates the variance above the mean.
- **Fix:** switch to the **Negative Binomial**, which adds a dispersion parameter $r$ so that the variance can exceed the mean:

$$
\mathbb{E}[X] = \mu, \qquad \text{Var}(X) = \mu + \frac{\mu^2}{r} > \mu
$$

- **How to detect:** in real count data, compare the sample variance to the sample mean. If variance $\gg$ mean, the Poisson will under-report tail events and misfit — use Negative Binomial (or a hurdle/zero-inflated model).

> Decision rule: **mean ≈ variance → Poisson; variance > mean → Negative Binomial.** This is a very common ML/stats interview question about count models.

---

## 8. Diagram: Choosing the Right Distribution

```mermaid
flowchart TD
    A["What kind of experiment?"]
    A -->|"single trial (success/failure)"| B["Bernoulli(p)"]
    A -->|"fixed n trials, count successes"| C["Binomial(n, p)"]
    A -->|"trials until 1st success"| D["Geometric(p)"]
    A -->|"trials until r-th success"| E["Negative Binomial(r, p)"]
    A -->|"count events in fixed interval (rare, rate)"| F["Poisson(lambda)"]
```

---

## 9. Worked Examples

### 9.1 Conversion Count (Binomial)

**Setup:** send $n = 10$ marketing emails; each has an independent open probability $p = 0.3$.

1. **Probability exactly 4 open:**

$$
P(X = 4) = \binom{10}{4}(0.3)^4(0.7)^6 = 210 \times 0.0081 \times 0.117649 \approx 0.200
$$

2. **Probability at least one opens:**

$$
P(X \ge 1) = 1 - P(X = 0) = 1 - (0.7)^{10} \approx 1 - 0.0282 = 0.972
$$

3. **Expected count and spread:** $\mathbb{E}[X] = 10 \times 0.3 = 3$ opens, $\text{Var}(X) = 10 \times 0.3 \times 0.7 = 2.1$.

### 9.2 API Request Spikes (Poisson, and the Binomial Approximation)

**Setup:** a server averages $\lambda = 5$ requests per second. Model $X \sim \text{Poisson}(5)$.

1. **Probability of exactly 3 requests in a second:**

$$
P(X = 3) = \frac{e^{-5} 5^3}{3!} = \frac{0.00674 \times 125}{6} \approx 0.1404
$$

2. **Poisson vs. Binomial approximation:** split the second into $n = 1000$ tiny slots, each with request probability $p = \frac{5}{1000} = 0.005$. Then $\text{Binomial}(1000, 0.005)$ with $\lambda = np = 5$:

$$
P(X = 3) = \binom{1000}{3}(0.005)^3(0.995)^{997} \approx 0.1403
$$

> Nearly identical ($0.1404$ vs. $0.1403$) — the Poisson limit theorem in action. The Poisson is far easier to compute and is the natural model for arrivals.

### 9.3 Time Until First Conversion (Geometric)

**Setup:** a user has a $p = 0.1$ chance of converting each visit. What is the expected number of visits until the first conversion?

- $\mathbb{E}[X] = \frac{1}{p} = \frac{1}{0.1} = 10$ visits.
- $P(\text{convert on exactly the 3rd visit}) = (0.9)^2 (0.1) = 0.081$.

---

## 10. Quick Reference Summary

### 10.1 Distribution cheat sheet

| Distribution | PMF | Mean | Variance | Use when |
|---|---|---|---|---|
| Bernoulli$(p)$ | $p^k(1-p)^{1-k}$ | $p$ | $p(1-p)$ | One binary trial |
| Binomial$(n,p)$ | $\binom{n}{k}p^k(1-p)^{n-k}$ | $np$ | $np(1-p)$ | Successes in $n$ fixed trials |
| Geometric$(p)$ | $(1-p)^{k-1}p$ | $\frac{1}{p}$ | $\frac{1-p}{p^2}$ | Trials until 1st success |
| Neg. Binomial$(r,p)$ | $\binom{k-1}{r-1}p^r(1-p)^{k-r}$ | $\frac{r}{p}$ | $\frac{r(1-p)}{p^2}$ | Trials until $r$-th success; overdispersion |
| Poisson$(\lambda)$ | $\frac{e^{-\lambda}\lambda^k}{k!}$ | $\lambda$ | $\lambda$ | Count of rare events in an interval |

### 10.2 Poisson vs. Negative Binomial

| | Poisson | Negative Binomial |
|---|---|---|
| Mean = variance? | Yes (equidispersed) | No (overdispersed, $\text{Var} = \mu + \mu^2/r$) |
| Parameters | $\lambda$ only | $r$ (dispersion) + $p$ (or $\mu$) |
| Models heterogeneity? | No | Yes |
| Use when | Variance $\approx$ mean | Variance $\gg$ mean |

### 10.3 Interview traps to remember

- **Geometric convention** — "trials until success" (mean $1/p$) vs. "failures before success" (mean $(1-p)/p$); state which you mean.
- **Binomial vs. Negative Binomial** — fixed $n$ count successes vs. fixed $r$ count trials; don't mix them up.
- **Poisson limit** — $n \ge 20$, $p \le 0.05$, $\lambda = np$ turns Binomial into Poisson.
- **Overdispersion** — Poisson forces mean = variance; if variance > mean, use Negative Binomial.
- **"At least one" shortcut** — $P(X \ge 1) = 1 - (1-p)^n$ is faster than summing the PMF.
- **Variance of Binomial** — $np(1-p)$, not $np$; it's maximized at $p = 0.5$.

---

## Related Notes

- [Counting and Probability Basics](03-counting-and-probability-basics.md) — the binomial coefficient $\binom{n}{k}$ and Bernoulli-trial foundations.
- [Random Variables and Moments](05-random-variables-and-moments.md) — expectation, variance, and the moment framework used throughout.
- [Continuous Distributions](07-continuous-distributions.md) — the Poisson–Exponential duality (waiting *time* between Poisson events is Exponential).
