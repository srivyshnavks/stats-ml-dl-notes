# Random Variables and Moments

A random variable maps outcomes to numbers, letting us talk about probabilities, averages, and variability quantitatively. This note covers the discrete/continuous split, the PMF/PDF/CDF triad, expectation and variance (and their linearity), and the two "laws of total" that power uncertainty decomposition in modern ML.

---

## 1. Random Variables and Their Distributions

### 1.1 Discrete vs. Continuous

- **Discrete random variable:** takes a countable set of values (e.g. number of clicks, dice rolls, number of heads). Described by a **PMF**.
- **Continuous random variable:** takes values on an interval of the real line (e.g. latency, height, temperature). Described by a **PDF**.

### 1.2 PMF, PDF, and CDF

- **PMF (probability mass function)** — for discrete $X$:

$$
p_X(x) = P(X = x)
$$

  Valid PMF: $p_X(x) \ge 0$ and $\sum_x p_X(x) = 1$.

- **PDF (probability density function)** — for continuous $X$, the density $f_X(x)$ gives probability via **area**:

$$
P(a \le X \le b) = \int_a^b f_X(x)\, dx
$$

  Valid PDF: $f_X(x) \ge 0$ and $\int_{-\infty}^{\infty} f_X(x)\, dx = 1$.

- **CDF (cumulative distribution function)** — for both cases:

$$
F_X(x) = P(X \le x)
$$

  - From PMF: $F_X(x) = \sum_{t \le x} p_X(t)$.
  - From PDF: $F_X(x) = \int_{-\infty}^{x} f_X(t)\, dt$.
  - The CDF is **always non-decreasing** and goes from $0$ to $1$; it is the one object that unifies discrete and continuous variables.

### 1.3 Why $P(X = x) = 0$ for a Continuous Variable

This trips people up: the PDF $f_X(x)$ can be large, yet the probability of any *single* point is zero.

- Probability is **area under the curve**, and a single point has zero width:

$$
P(X = x) = \int_x^x f_X(t)\, dt = 0
$$

- Only **intervals** have positive probability. For $X \sim \text{Uniform}(0, 1)$: $P(X = 0.5) = 0$, but $P(0.49 \le X \le 0.51) = 0.02$.

> Therefore $f_X(x)$ is a *density*, not a probability — it can exceed 1 (a narrow, tall spike), unlike a PMF, whose values are actual probabilities capped at 1. A useful interview rule: for continuous variables, replace "$=$" with "near/in an interval" when reasoning about probability.

---

## 2. Expectation and Variance

### 2.1 Expected Value $\mathbb{E}[X]$

The long-run average (center of mass) of the distribution:

- **Discrete:** $\mathbb{E}[X] = \sum_x x\, p_X(x)$.
- **Continuous:** $\mathbb{E}[X] = \int_{-\infty}^{\infty} x\, f_X(x)\, dx$.

### 2.2 Variance $\text{Var}(X)$

The average squared deviation from the mean:

$$
\text{Var}(X) = \mathbb{E}\!\left[(X - \mu)^2\right] = \mathbb{E}[X^2] - \mathbb{E}[X]^2
$$

- **Standard deviation** is $\sigma = \sqrt{\text{Var}(X)}$.
- The shortcut $\mathbb{E}[X^2] - \mathbb{E}[X]^2$ is almost always the fastest way to compute variance by hand.

**Useful properties** (for constants $a, b$):

$$
\mathbb{E}[aX + b] = a\,\mathbb{E}[X] + b
$$

$$
\text{Var}(aX + b) = a^2\,\text{Var}(X)
$$

> Adding a constant shifts the mean but does **not** change the variance; multiplying by $a$ scales the variance by $a^2$.

### 2.3 Linearity of Expectation (Works Even for Dependent Variables)

For **any** random variables $X_1, \dots, X_n$ (independent *or not*):

$$
\mathbb{E}[X_1 + X_2 + \cdots + X_n] = \mathbb{E}[X_1] + \mathbb{E}[X_2] + \cdots + \mathbb{E}[X_n]
$$

- **This requires no independence.** It is the most powerful shortcut in probability interviews.
- It does **not** extend to variance: $\text{Var}(X + Y) = \text{Var}(X) + \text{Var}(Y) + 2\,\text{Cov}(X, Y)$. The covariance term vanishes only under independence (or zero correlation).

### 2.4 The Indicator-Variable Trick

The cleanest use of linearity: break a hard counting problem into a sum of indicators $I_k \in \{0, 1\}$, then sum their expectations.

- For any event $A$, the indicator $I_A$ has $\mathbb{E}[I_A] = P(A)$.
- Even when the indicators are heavily dependent, linearity still applies. (See [5.2 Linearity of Expectation with Dependent Variables](#52-linearity-of-expectation-with-dependent-variables).)

### 2.5 Law of Large Numbers (LLN)

The sample mean of i.i.d. draws converges to the true mean as the sample grows. If $X_1, \dots, X_n$ are i.i.d. with mean $\mu$, then

$$
\bar{X}_n = \frac{1}{n}\sum_{i=1}^{n} X_i
$$

converges to $\mu$ in two flavors:

- **Weak LLN:** $\bar{X}_n \xrightarrow{P} \mu$ (convergence in probability).
- **Strong LLN:** $\bar{X}_n \xrightarrow{a.s.} \mu$ (almost sure convergence).

- **Intuition:** individual observations fluctuate, but their average settles down to $\mu$ as random noise averages out.
- **Requirement:** the mean $\mu$ must be **finite**. Distributions without a finite mean (e.g. the Cauchy distribution) do *not* satisfy the LLN — their sample mean never settles down.
- **Why it powers ML:**
  - Test error on a large holdout set converges to the true risk.
  - Monte Carlo estimation: $\mathbb{E}[f(X)] \approx \frac{1}{n}\sum_{i=1}^{n} f(X_i)$.
  - A/B tests and casino/insurance economics: more samples ⇒ the empirical average tracks the true rate.
- **Relationship to the CLT:** the LLN says *where* the sample mean goes ($\to \mu$); the Central Limit Theorem says *how* its fluctuations are distributed, $\sqrt{n}(\bar{X}_n - \mu) \to \mathcal{N}(0, \sigma^2)$. See [Sampling, CLT, and Estimation](08-sampling-clt-and-estimation.md).

### 2.6 Expectation of a Product: $\mathbb{E}[XY]$

The expectation of a product is defined over the **joint** distribution, not the marginals:

- **Discrete:** $\mathbb{E}[XY] = \sum_x \sum_y x\,y\, P(X = x, Y = y)$
- **Continuous:** $\mathbb{E}[XY] = \iint x\,y\, f(x, y)\, dx\, dy$

- **Independence factors it:** if $X$ and $Y$ are independent, then $\mathbb{E}[XY] = \mathbb{E}[X]\,\mathbb{E}[Y]$.
- **The covariance bridge:** $\text{Cov}(X, Y) = \mathbb{E}[XY] - \mathbb{E}[X]\,\mathbb{E}[Y]$, the fastest route to covariance (see [Covariance and Correlation](02-covariance-and-correlation.md)).
- **The trap:** linearity is for **sums** — $\mathbb{E}[X + Y] = \mathbb{E}[X] + \mathbb{E}[Y]$ *always* — but the **product** factors *only* under independence (or zero covariance). In general $\mathbb{E}[XY] \neq \mathbb{E}[X]\,\mathbb{E}[Y]$.

> $\mathbb{E}[XY] = \mathbb{E}[X]\mathbb{E}[Y]$ is the *definition of "uncorrelated,"* not a universal rule. Independence ⇒ uncorrelated, but uncorrelated ⇏ independent.

---

## 3. Conditioning: Total Expectation and Total Variance

### 3.1 Law of Total Expectation (a.k.a. Tower Rule)

Average the conditional expectation over all values of the conditioning variable:

$$
\mathbb{E}[X] = \mathbb{E}\!\big[\mathbb{E}[X \mid Y]\big]
$$

- It's the expectation analogue of the Law of Total Probability.

### 3.2 Law of Total Variance

Variance splits into the mean of the conditional variances plus the variance of the conditional means:

$$
\text{Var}(X) = \mathbb{E}\!\big[\text{Var}(X \mid Y)\big] + \text{Var}\!\big(\mathbb{E}[X \mid Y]\big)
$$

- **First term:** average "within-group" variability (noise you can't explain with $Y$).
- **Second term:** "between-group" variability (how much the group means differ).

### 3.3 Aleatoric vs. Epistemic Uncertainty

This exact decomposition is how ML practitioners separate the two kinds of predictive uncertainty. Let $Y$ be the target and $\theta$ the model (its parameters, learned from finite data):

$$
\text{Var}(Y) = \underbrace{\mathbb{E}\!\big[\text{Var}(Y \mid \theta)\big]}_{\text{aleatoric}} + \underbrace{\text{Var}\!\big(\mathbb{E}[Y \mid \theta]\big)}_{\text{epistemic}}
$$

- **Aleatoric (data/irreducible):** the noise inherent in the data-generating process — the spread of $Y$ around the true function even with a perfect model. More data does **not** reduce it. Example: label noise, measurement error.
- **Epistemic (model/reducible):** uncertainty from not knowing the model parameters well enough. It **shrinks as you collect more data** (the posterior over $\theta$ tightens). Example: a model unsure because it hasn't seen that region of input space.

> Practical takeaway: to *reduce* aleatoric uncertainty you need better features or a different task; to reduce epistemic uncertainty you need more data (or better priors/regularization). This is why Bayesian models report both, and why out-of-distribution detection leans on high epistemic uncertainty.

---

## 4. Diagram: Discrete vs. Continuous and the CDF Unifier

```mermaid
flowchart TD
    A["Is the variable discrete or continuous?"]
    A -->|"discrete"| B["PMF: p(x) = P(X = x)"]
    A -->|"continuous"| C["PDF: f(x); P(a ≤ X ≤ b) = integral of f"]
    B --> D["E[X] = sum of x p(x)"]
    C --> E["E[X] = integral of x f(x) dx"]
    D --> F["CDF: F(x) = P(X ≤ x)"]
    E --> F
    F --> G["Unifies both: non-decreasing, 0 to 1"]
```

---

## 5. Worked Examples

### 5.1 Expected Value and Variance of a Discrete Game

**Game:** flip a fair coin. Heads → win $\$3$; tails → lose $\$1$. Let $X$ be the net payoff.

| Outcome | $x$ | $P(X = x)$ |
|---|---|---|
| Heads | $+3$ | $\frac{1}{2}$ |
| Tails | $-1$ | $\frac{1}{2}$ |

1. **Expected value:**

$$
\mathbb{E}[X] = 3 \cdot \tfrac{1}{2} + (-1) \cdot \tfrac{1}{2} = 1.5 - 0.5 = 1
$$

   You win $\$1$ per flip on average (a favorable game).

2. **Variance (via the shortcut):**

$$
\mathbb{E}[X^2] = 9 \cdot \tfrac{1}{2} + 1 \cdot \tfrac{1}{2} = 5
$$

$$
\text{Var}(X) = \mathbb{E}[X^2] - \mathbb{E}[X]^2 = 5 - 1 = 4, \qquad \sigma = 2
$$

> Interpretation: $\mathbb{E}[X]=1$ is the center of the payoff distribution; $\sigma = 2$ measures how much a single play's result varies around that $+\$1$ average. A game with the same $\mathbb{E}[X]$ but higher variance is riskier.

### 5.2 Linearity of Expectation with Dependent Variables

**Example A — perfect dependence ($Y = X^2$).** Roll a fair die; let $X$ be the top face and $Y = X^2$. These are completely dependent, yet linearity still holds:

$$
\mathbb{E}[X] = \frac{1+2+3+4+5+6}{6} = 3.5
$$

$$
\mathbb{E}[Y] = \mathbb{E}[X^2] = \frac{1+4+9+16+25+36}{6} = \frac{91}{6} \approx 15.167
$$

$$
\mathbb{E}[X + Y] = \mathbb{E}[X] + \mathbb{E}[Y] = 3.5 + 15.167 = 18.667
$$

   No independence assumption needed. (But note $\text{Var}(X + Y) \neq \text{Var}(X) + \text{Var}(Y)$ here — the covariance term is non-zero.)

**Example B — indicator trick (aces in a hand).** Deal 5 cards; let $X$ = number of aces. Define $I_k = 1$ if the $k$-th card is an ace. The cards are **dependent** (drawn without replacement), but each has the same probability of being an ace:

$$
\mathbb{E}[I_k] = P(\text{card } k \text{ is an ace}) = \frac{4}{52} = \frac{1}{13}
$$

$$
\mathbb{E}[X] = \mathbb{E}[I_1 + \cdots + I_5] = 5 \cdot \frac{1}{13} \approx 0.385
$$

> A hard combinatorial problem collapses to multiplication — the whole point of the indicator trick.

### 5.3 Law of Large Numbers in Action (Coin Flips)

Flip a fair coin $n$ times; let $X_i = 1$ for heads ($P(X_i = 1) = 0.5$) and track the fraction of heads $\hat{p} = \frac{1}{n}\sum X_i$.

- **Unbiased:** $\mathbb{E}[\hat{p}] = 0.5$ for any $n$ — the fraction of heads is correct *on average* no matter the sample size.
- **Concentration (why more data helps):** the variance of the fraction shrinks as $n$ grows:

$$
\text{Var}(\hat{p}) = \frac{p(1-p)}{n} = \frac{0.25}{n}
\quad\Rightarrow\quad
\text{SD}(\hat{p}) = \frac{0.5}{\sqrt{n}}
$$

  - $n = 100$: $\text{SD} = 0.05$ → fraction of heads within $\approx 0.45$–$0.55$.
  - $n = 10{,}000$: $\text{SD} = 0.005$ → fraction within $\approx 0.495$–$0.505$.

> This is the LLN at work: $\hat{p} \to 0.5$ as $n \to \infty$, and the *rate* of concentration ($\sigma/\sqrt{n}$) is exactly what the CLT formalizes. It's also why "the house always wins" and why Monte Carlo estimates become reliable with enough samples.

### 5.4 Expectation of a Product (Independent vs. Dependent)

**Independent case — two dice.** Let $X$ and $Y$ be the outcomes of two independent fair dice.

- Since independent, $\mathbb{E}[XY] = \mathbb{E}[X]\,\mathbb{E}[Y] = 3.5 \times 3.5 = 12.25$.
- Check via the joint sum: $\mathbb{E}[XY] = \frac{(1 + \cdots + 6)(1 + \cdots + 6)}{36} = \frac{21 \times 21}{36} = 12.25$. ✓

**Dependent case — $Y = X^2$.** Roll one die; $X$ = face, $Y = X^2$.

- $\mathbb{E}[XY] = \mathbb{E}[X^3] = \frac{1^3 + 2^3 + \cdots + 6^3}{6} = \frac{441}{6} = 73.5$.
- But $\mathbb{E}[X]\,\mathbb{E}[Y] = 3.5 \times \frac{91}{6} \approx 53.08 \neq 73.5$.
- The gap is exactly the covariance: $\text{Cov}(X, Y) = 73.5 - 53.08 \approx 20.42 > 0$.

> Identical marginals, but $\mathbb{E}[XY] \neq \mathbb{E}[X]\mathbb{E}[Y]$ because $X$ and $X^2$ are dependent (positively correlated). The product factors only under independence.

---

## 6. Quick Reference Summary

### 6.1 Discrete vs. continuous

| | Discrete | Continuous |
|---|---|---|
| Described by | PMF $p(x)$ | PDF $f(x)$ |
| $P(X = x)$ | $p(x)$ (can be > 0) | $0$ always |
| Probability of a set | $\sum p(x)$ | $\int f(x)\, dx$ |
| $\mathbb{E}[X]$ | $\sum x\, p(x)$ | $\int x\, f(x)\, dx$ |
| CDF | $\sum_{t \le x} p(t)$ | $\int_{-\infty}^x f(t)\, dt$ |

### 6.2 Core formulas

| Concept | Formula |
|---|---|
| Expectation | $\mathbb{E}[X] = \sum_x x\, p(x)$ or $\int x\, f(x)\, dx$ |
| Variance | $\text{Var}(X) = \mathbb{E}[X^2] - \mathbb{E}[X]^2$ |
| Affine transform | $\mathbb{E}[aX+b] = a\mathbb{E}[X]+b$, $\text{Var}(aX+b) = a^2\text{Var}(X)$ |
| Linearity | $\mathbb{E}[\sum X_i] = \sum \mathbb{E}[X_i]$ (no independence needed) |
| Variance of sum | $\text{Var}(X+Y) = \text{Var}(X)+\text{Var}(Y)+2\text{Cov}(X,Y)$ |
| Total expectation | $\mathbb{E}[X] = \mathbb{E}[\mathbb{E}[X \mid Y]]$ |
| Total variance | $\text{Var}(X) = \mathbb{E}[\text{Var}(X \mid Y)] + \text{Var}(\mathbb{E}[X \mid Y])$ |
| Law of Large Numbers | $\bar{X}_n \to \mu$ as $n \to \infty$ (needs finite $\mu$) |
| Product expectation | $\mathbb{E}[XY] = \mathbb{E}[X]\mathbb{E}[Y]$ iff independent/uncorrelated |

### 6.3 Interview traps to remember

- **$P(X = x) = 0$ for continuous** — density is not probability; only intervals have positive probability.
- **Linearity needs no independence** — but variance of a sum *does* need the covariance term.
- **Adding a constant doesn't change variance** — $\text{Var}(X + b) = \text{Var}(X)$; scaling changes it by $a^2$.
- **Use $\mathbb{E}[X^2] - \mathbb{E}[X]^2$** — the fastest variance route by hand.
- **Indicator trick** — $\mathbb{E}[I_A] = P(A)$ turns messy counting into a sum.
- **Total variance = aleatoric + epistemic** — know which kind more data can reduce.
- **LLN needs a finite mean** — the Cauchy distribution's sample mean never converges; the CLT's $\sigma/\sqrt{n}$ is the LLN's convergence rate.
- **$\mathbb{E}[XY]$ factors only under independence** — sums are linear always, but products factor only when variables are uncorrelated/independent.

---

## Related Notes

- [Central Tendency and Spread](01-central-tendency-and-spread.md) — sample mean/variance, the empirical versions of these moments.
- [Counting and Probability Basics](03-counting-and-probability-basics.md) — the probability rules that define these distributions.
- [Discrete Distributions](06-discrete-distributions.md) — Bernoulli/Binomial/Geometric/Poisson, concrete examples of discrete RVs.
- [Continuous Distributions](07-continuous-distributions.md) — Uniform/Normal/Exponential, concrete examples of continuous RVs.
- [Sampling, CLT, and Estimation](08-sampling-clt-and-estimation.md) — the CLT, the distribution-level upgrade of the LLN.
