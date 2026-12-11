# Hypothesis Testing and A/B Tests

Hypothesis testing is how we decide whether an observed effect is real or just noise, and A/B testing is its application to production systems. This note covers the null/alternative framework, how to pick the right test, the p-value (with a very intuitive reading), error types and power, multiple-testing corrections, and the practical pitfalls of running A/B tests.

---

## 1. Null vs. Alternative Hypotheses

- **Null hypothesis ($H_0$):** the "no effect / status quo" claim. E.g. "the new model's CTR equals the old model's CTR."
- **Alternative hypothesis ($H_1$):** the claim we're trying to find evidence for. E.g. "the new model's CTR is different."

- We never "prove" $H_1$; we gather evidence *against* $H_0$ and decide whether to **reject** or **fail to reject** it.
- **Direction:** two-sided ($\neq$), or one-sided ($>$ / $<$) when you have a strong directional prior.

---

## 2. The Test-Selection Flow

### 2.1 Z-Test

For means when the population variance $\sigma^2$ is known (or $n$ is large), or for **proportions**:

$$
z = \frac{\bar{x} - \mu_0}{\sigma / \sqrt{n}}
$$

### 2.2 t-Tests

For means when $\sigma$ is unknown and estimated from the sample.

- **One-sample $t$-test:** compare a sample mean to a fixed value, $t = \frac{\bar{x} - \mu_0}{s/\sqrt{n}}$, df $= n - 1$.
- **Independent two-sample $t$-test (Welch):** compare two independent groups' means, $t = \frac{\bar{x}_1 - \bar{x}_2}{\sqrt{s_1^2/n_1 + s_2^2/n_2}}$.
- **Paired $t$-test:** same subjects measured twice (before/after), run a one-sample test on the differences $d_i$.

### 2.3 ANOVA and Tukey's HSD

- **One-way ANOVA:** compare the means of **3+ groups**. It tests whether *any* group differs, using the $F$ statistic (between-group variance ÷ within-group variance).
- **Two-way ANOVA:** adds a second factor and its **interaction**.
- **Tukey's HSD:** a *post-hoc* test run after a significant ANOVA to find *which specific pairs* of groups differ.

### 2.4 Chi-Square Tests

For **categorical** data:

- **Goodness-of-fit:** does an observed distribution match an expected one?
- **Test of independence:** are two categorical variables associated (contingency table)?

---

## 3. The p-Value, Intuitively

### 3.1 What a p-Value Actually Is

A p-value answers one question:

> **"If the null hypothesis were true — i.e., if there really were NO effect — how surprising would my observed result be?"**

Precisely, it is the probability of getting a result **at least as extreme** as the one you observed, **assuming $H_0$ is true**:

$$
p = P(\text{data at least as extreme as observed} \mid H_0 \text{ is true})
$$

- **Small p** → "This result would be very unlikely if nothing were going on → I have strong evidence against $H_0$."
- **Large p** → "This result is totally plausible under pure chance → I don't have enough evidence to reject $H_0$."

The phrase "**at least as extreme**" is crucial: it counts your observed result *plus* every result even more extreme, because the question is "how surprising is it to end up *here or further out*?"

### 3.2 An Intuitive Example (The Suspicious Coin)

You're given a coin and suspect it's biased toward heads. Set up:

- $H_0$: the coin is fair ($p_{\text{heads}} = 0.5$).
- You flip it **10 times** and observe **9 heads**.

Now compute the p-value: "If the coin were truly fair, what's the chance of seeing 9 or 10 heads?"

$$
p = P(9 \text{ heads}) + P(10 \text{ heads}) = \frac{\binom{10}{9} + \binom{10}{10}}{2^{10}} = \frac{10 + 1}{1024} = \frac{11}{1024} \approx 0.011
$$

**Reading:** "If this coin were actually fair, I'd only get 9-or-more heads about **1.1%** of the time. That's pretty surprising — I don't trust that it's fair."

Contrast with a boring result — **6 heads** in 10 flips:

$$
p = P(X \ge 6 \mid \text{fair}) = \frac{210 + 120 + 45 + 10 + 1}{1024} = \frac{386}{1024} \approx 0.377
$$

**Reading:** "Getting 6 or more heads happens about **38%** of the time with a fair coin — completely normal. Nothing to see here."

> The p-value is a *surprise meter* calibrated to "nothing is going on." A low p-value means the data would be rare under the null; a high p-value means it's ordinary.

### 3.3 p-Value vs. $\alpha$

- **$\alpha$ (significance level):** the *threshold you choose before the experiment* — the maximum false-positive rate you'll tolerate (commonly $0.05$).
- **Decision rule:** reject $H_0$ if $p \le \alpha$.
- $\alpha = 0.05$ means: "I'll accept a 5% chance of wrongly declaring an effect when there is none."

### 3.4 What a p-Value Is *Not* (the Traps)

- ❌ It is **not** "the probability the null is true."
- ❌ It is **not** "the probability my result was due to chance."
- ❌ It is **not** "the probability the alternative is true."
- ✅ It **is**: $P(\text{data this extreme} \mid H_0)$. It conditions on the null, not on the data.

> Two more practical traps: (1) a **tiny p-value ≠ large effect** — with a huge sample, trivial differences become "significant"; (2) $p > \alpha$ means "insufficient evidence," **not** "proof of no effect."

---

## 4. Type I, Type II, and Power

| | $H_0$ is true | $H_0$ is false |
|---|---|---|
| **Reject $H_0$** | Type I error (false positive), prob. $\alpha$ | ✅ Correct, prob. **Power** $= 1 - \beta$ |
| **Fail to reject $H_0$** | ✅ Correct | Type II error (false negative), prob. $\beta$ |

- **Type I error ($\alpha$):** false positive — claiming an effect when there is none.
- **Type II error ($\beta$):** false negative — missing a real effect.
- **Power ($1 - \beta$):** the probability of detecting an effect *if it truly exists*.
- **Trade-off:** lowering $\alpha$ reduces false positives but raises $\beta$ (and lowers power). Increasing $n$ improves power *without* changing $\alpha$.

> In ML, a Type I error is a false alarm (blocking a good model); a Type II error is a missed improvement (shipping nothing when the new model is actually better). A/B tests usually target $\alpha = 0.05$ and power $= 80\%$.

---

## 5. Multiple Testing (Why Bonferroni, ANOVA, and FDR Exist)

If you run $m$ independent tests each at $\alpha = 0.05$, the chance of **at least one** false positive grows:

$$
\text{FWER} = 1 - (1 - \alpha)^m
$$

For $m = 20$ tests, FWER $\approx 1 - 0.95^{20} \approx 64\%$ — a better-than-even chance of at least one spurious "significant" result.

- **Bonferroni correction:** control the FWER by testing each at $\frac{\alpha}{m}$. Simple but conservative (kills power).
- **ANOVA:** instead of many pairwise $t$-tests, one omnibus test first, then Tukey's HSD — this keeps the overall false-positive rate controlled.
- **Benjamini–Hochberg (FDR):** control the *False Discovery Rate* (expected fraction of false positives among rejections), which is less strict and preferred for large-scale screening (e.g. feature selection, genomics).

> Rule of thumb: comparing **3+ groups → ANOVA + Tukey**, not a pile of pairwise $t$-tests. Screening many hypotheses → FDR; needing certainty on any single claim → Bonferroni.

---

## 6. A/B Testing Workflow and Pitfalls

### 6.1 The Workflow

1. **Define the metric** (e.g. click-through rate) and the practical significance threshold.
2. **Set $\alpha$ and power**, and **pre-register** the sample size needed.
3. **Randomly assign** users to control vs. treatment.
4. **Run to the planned duration** — no early stopping.
5. **Analyze:** compute the test statistic, p-value, and confidence interval.
6. **Decide** and record, then roll out or iterate.

### 6.2 Production Pitfalls

- **Peeking / optional stopping:** checking results repeatedly and stopping early inflates the false-positive rate dramatically. Every peek is a hidden multiple comparison. → Decide the sample size *up front* and don't stop early (or use sequential testing with corrected thresholds).
- **Sample Ratio Mismatch (SRM):** if the observed control:treatment ratio deviates from the planned 50:50, there's a bug (broken randomization, bot traffic, instrumentation). → Check SRM *before* trusting results.
- **Novelty effect:** users react to *any* change simply because it's new; the effect decays. → Run long enough for the novelty to wear off.
- **Variance reduction (CUPED):** use pre-experiment data (a covariate) to explain away noise and reduce variance, increasing power without more samples. → CUPED intuition: subtract out the part of the metric you could have predicted from baseline behavior.

---

## 7. Diagram: Choosing the Right Test

```mermaid
flowchart TD
    A["Data type?"]
    A -->|"Numerical"| B["Number of groups?"]
    A -->|"Categorical"| CH["Chi-Square: goodness-of-fit or independence"]
    B -->|"1"| D["One-sample t-test (Z if sigma known)"]
    B -->|"2"| E["Paired or independent?"]
    E -->|"paired"| F["Paired t-test"]
    E -->|"independent"| G["Two-sample t-test (Welch)"]
    B -->|"3+"| H["ANOVA (one-way or two-way)"]
    H -->|"significant"| I["Tukey HSD post-hoc"]
```

---

## 8. Worked Example: A/B Test on Click-Through Rate

**Setup:** you test a new model. Control and treatment each get $n = 1000$ users.

- Control: $100$ clicks → $\hat{p}_1 = 0.10$.
- Treatment: $120$ clicks → $\hat{p}_2 = 0.12$.
- Observed lift: $+0.02$ (a 20% relative lift).

1. **Pooled proportion and standard error:**

$$
\hat{p} = \frac{100 + 120}{2000} = 0.11, \qquad
\text{SE} = \sqrt{\hat{p}(1-\hat{p})\left(\tfrac{1}{1000} + \tfrac{1}{1000}\right)} = \sqrt{0.0979 \times 0.002} \approx 0.0140
$$

2. **Test statistic:**

$$
z = \frac{\hat{p}_2 - \hat{p}_1}{\text{SE}} = \frac{0.02}{0.0140} \approx 1.43
$$

3. **p-value (two-sided):**

$$
p = 2\, P(Z > 1.43) \approx 2 \times 0.0764 = 0.153
$$

4. **Decision:** $p = 0.153 > 0.05$, so we **fail to reject $H_0$** — a 2-point lift with 1000 users per group is **not statistically significant**.

5. **CI-to-p duality:** the 95% CI for the difference is $0.02 \pm 1.96 \times 0.0140 = [-0.007,\ 0.047]$, which **contains 0** — equivalent to $p > 0.05$. A CI excluding 0 is the same evidence as $p < 0.05$.

6. **How much data do we actually need?** To detect a 2-point lift with 80% power at $\alpha = 0.05$:

$$
n \approx \frac{(z_{\alpha/2} + z_\beta)^2 \left[p_1(1-p_1) + p_2(1-p_2)\right]}{(p_1 - p_2)^2} = \frac{(1.96 + 0.84)^2 (0.09 + 0.1056)}{(0.02)^2} \approx 3834
$$

> You'd need roughly **3800 users per group**, not 1000, to reliably detect a 2-point CTR lift. This is the power/sample-size trade-off in action: the effect was real-ish but too small to detect with the sample you ran.

---

## 9. Quick Reference Summary

### 9.1 Core formulas

| Concept | Formula |
|---|---|
| One-sample $Z$ | $\frac{\bar{x} - \mu_0}{\sigma/\sqrt{n}}$ |
| One-sample $t$ | $\frac{\bar{x} - \mu_0}{s/\sqrt{n}}$ |
| Two-sample $t$ (Welch) | $\frac{\bar{x}_1 - \bar{x}_2}{\sqrt{s_1^2/n_1 + s_2^2/n_2}}$ |
| Two-proportion $Z$ | $\frac{\hat{p}_1 - \hat{p}_2}{\sqrt{\hat{p}(1-\hat{p})(1/n_1 + 1/n_2)}}$ |
| FWER | $1 - (1-\alpha)^m$ |
| Bonferroni | test at $\alpha/m$ |
| Power | $1 - \beta$ |

### 9.2 Test selection cheat sheet

| Scenario | Test |
|---|---|
| Mean vs. fixed value, $\sigma$ known / large $n$ | $Z$-test |
| Mean vs. fixed value, $\sigma$ unknown | One-sample $t$-test |
| Two independent group means | Independent $t$-test (Welch) |
| Same subjects before/after | Paired $t$-test |
| 3+ group means | One-way ANOVA + Tukey HSD |
| Categorical data | Chi-Square |

### 9.3 Interview traps to remember

- **p-value meaning** — "probability of data this extreme *given $H_0$*," not "probability $H_0$ is true."
- **Type I vs. Type II** — false positive vs. false negative; power is $1-\beta$.
- **Peeking** — early stopping inflates the false-positive rate; fix the sample size first.
- **Multiple testing** — pairwise $t$-tests inflate FWER; use ANOVA/Bonferroni/FDR.
- **SRM** — check the control:treatment ratio before believing any A/B result.
- **CI↔p duality** — CI containing 0 ⟺ $p > 0.05$ (for a two-sided test).
- **Small p ≠ big effect** — huge samples make tiny effects "significant."

---

## Related Notes

- [Central Tendency and Spread](01-central-tendency-and-spread.md) — Z-scores and the critical values ($1.96$) used here.
- [Continuous Distributions](07-continuous-distributions.md) — the Normal, $t$, and $\chi^2$ behind these tests.
- [Sampling, CLT, and Estimation](08-sampling-clt-and-estimation.md) — the CLT, confidence intervals, and SE that testing builds on.
