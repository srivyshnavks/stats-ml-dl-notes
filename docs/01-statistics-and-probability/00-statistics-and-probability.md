# Statistics & Probability — Roadmap & File Skeletons

```text
01-stats-and-probability/
├── 00-statistics-and-probability.md         # Topic map, wikilink hub & master Mermaid study flow
├── 01-central-tendency-and-spread.md        # Means, median, mode, variance/SD, IQR, Z-scores, skewness & kurtosis
├── 02-covariance-and-correlation.md         # Covariance, cov matrix/PCA, Pearson, Spearman, Kendall & correlation traps
├── 03-counting-and-probability-basics.md    # AP/GP, permutations/combinations, probability axioms, conditional probability
├── 04-bayes-theorem-and-naive-bayes.md      # Law of Total Probability, Bayes' Theorem, base-rate fallacy, Naive Bayes & smoothing
├── 05-random-variables-and-moments.md       # Discrete vs continuous RVs, PMF/PDF/CDF, expectation, variance, total expectation/variance
├── 06-discrete-distributions.md             # Bernoulli, Binomial, Geometric, Negative Binomial, Poisson & distribution links
├── 07-continuous-distributions.md           # Uniform, Normal, Log-Normal, Exponential, Gamma, Beta, Student-t, Chi-square
├── 08-sampling-clt-and-estimation.md        # Sampling, CLT, SE vs SD, confidence intervals, bootstrap, MLE vs MAP
├── 09-hypothesis-testing-and-ab-tests.md    # H0/H1, Z/t/ANOVA/Chi-square, p-values, power, multiple testing, A/B testing & traps
└── 10-time-series-foundations.md            # Decomposition, stationarity/ADF, ACF/PACF, ARIMA/SARIMA/ARIMAX, AIC & Ljung-Box
```

---

## 01-central-tendency-and-spread.md

- **Core Sections:** Arithmetic, weighted, geometric, and harmonic means; median & mode; skewness relationships; variance & standard deviation; IQR & Tukey fences ($1.5 \times \text{IQR}$); Z-scores & the 68-95-99.7 empirical rule; skewness & kurtosis.
- **Proactive Corollary Subsections:**
  - Why sample variance divides by $(n - 1)$ instead of $n$ (Bessel's correction & degrees of freedom)
  - Why standard deviation is built around the mean rather than the median ($L_2$ vs. $L_1$ minimization, differentiability, additivity, estimator efficiency)
  - When to choose IQR vs. Z-score for outlier detection, and why geometric/harmonic means matter for rates and F1-score
- **Mermaid Diagram:** Flowchart for choosing the right measure of center, spread, and outlier detection based on distribution symmetry and outlier presence.
- **Worked Examples:** Comparing mean vs. median on skewed salary/latency data; step-by-step Tukey fence outlier detection and Z-score standardization.

## 02-covariance-and-correlation.md

- **Core Sections:** Covariance direction and formula; covariance matrix ($\Sigma$) and PCA connection; Pearson ($r$), Spearman ($\rho$), and Kendall's $\tau$.
- **Proactive Corollary Subsections:**
  - The "units/scale" problem in covariance and why standardization solves it
  - Uncorrelated $\neq$ independent (non-linear relationships like $Y = X^2$), outlier distortion on Pearson, and Simpson's paradox
- **Mermaid Diagram:** Decision flowchart selecting Pearson vs. Spearman vs. Kendall's $\tau$ based on linearity, monotonicity, outliers, and sample size/ties.
- **Worked Examples:** Computing covariance and Pearson vs. Spearman on a dataset with a single extreme outlier or monotonic exponential curve ($Y = e^X$).

## 03-counting-and-probability-basics.md

- **Core Sections:** Arithmetic & geometric progressions (and infinite GP convergence); fundamental counting rules; permutations vs. combinations; circular arrangements, combinations with repetition, and permutations with repetition (multinomial); probability axioms; conditional probability; multiplication rule; independence vs. dependence.
- **Proactive Corollary Subsections:**
  - Independent vs. mutually exclusive events (why disjoint events with non-zero probability are actually dependent)
  - Why GP infinite series ($\sum \gamma^t$) and combinatorics show up directly in RL discount factors, learning rate schedules, and grid-search sizing
- **Mermaid Diagram:** Decision tree distinguishing permutations, combinations, and repetition formulas ("Does order matter? Is repetition allowed?").
- **Worked Examples:** GPU cluster assignment ($nPr$) vs. feature subset selection ($nCr$); card-deck conditional probability $P(\text{King} \mid \text{Face Card})$; MISSISSIPPI multinomial arrangement; AP/GP, stars-and-bars, and probability-rule drills.

## 04-bayes-theorem-and-naive-bayes.md

- **Core Sections:** Law of Total Probability; Bayes' Theorem (prior, likelihood, evidence, posterior); Naive Bayes text classification; Laplace (add-one) smoothing.
- **Proactive Corollary Subsections:**
  - The Base-Rate Fallacy (why a 99% sensitive test on a 1% rare event yields ~16.6% posterior probability)
  - The "Zero Frequency" disaster in Naive Bayes and why log-probabilities + Laplace smoothing are required in practice
- **Mermaid Diagram:** Probability tree splitting true positives vs. false positives under base rates, plus a Naive Bayes inference pipeline flowchart.
- **Worked Examples:** Law of Total Probability with defective parts from three machines; rare disease medical test walkthrough; full 4-email Spam vs. Ham Naive Bayes calculation with Laplace smoothing.

## 05-random-variables-and-moments.md

- **Core Sections:** Discrete vs. continuous random variables; PMF, PDF, and CDF properties; expected value $\mathbb{E}[X]$ and variance $\text{Var}(X)$; linearity of expectation; expectation of a product $\mathbb{E}[XY]$; Law of Large Numbers (LLN); Law of Total Expectation and Law of Total Variance.
- **Proactive Corollary Subsections:**
  - Why $P(X = x) = 0$ for a continuous random variable (area under a single point vs. interval probability)
  - Aleatoric vs. epistemic uncertainty decomposition via the Law of Total Variance
- **Mermaid Diagram:** Flowchart comparing discrete (PMF/sum) vs. continuous (PDF/integral) representations and how CDF unifies both.
- **Worked Examples:** Expected value and variance calculation for a discrete game/loss distribution; applying linearity of expectation when variables are dependent; LLN concentration with coin flips; $\mathbb{E}[XY]$ for independent vs. dependent variables.

## 06-discrete-distributions.md

- **Core Sections:** Bernoulli, Binomial, Geometric, Negative Binomial, and Poisson distributions (parameters, PMF, mean, variance, ML use cases).
- **Proactive Corollary Subsections:**
  - The Poisson Limit Theorem (approximating Binomial when $n$ is large and $p$ is small, $n \ge 20, p \le 0.05$)
  - Overdispersion in count data ($\text{Var}(X) > \mathbb{E}[X]$) and when to switch from Poisson to Negative Binomial
- **Mermaid Diagram:** Flowchart mapping discrete scenarios (single trial, fixed $n$ trials, waiting for 1st vs. $r$-th success, fixed time/space rate) to the right distribution.
- **Worked Examples:** Conversion count probability with Binomial; API request spikes with Poisson vs. Binomial approximation.

## 07-continuous-distributions.md

- **Core Sections:** Uniform, Normal (Gaussian), Standard Normal ($Z$), Log-Normal, Exponential, Gamma, Beta, Student's $t$, and Chi-Square ($\chi^2$) distributions.
- **Proactive Corollary Subsections:**
  - The Memoryless Property of the Exponential distribution (and why real-world wear-out uses Weibull instead)
  - The Poisson–Exponential duality (counting events vs. waiting time between events)
  - Why Beta is bounded on $[0, 1]$ and acts as the natural conjugate prior for CTR/conversion probabilities
- **Mermaid Diagram:** Relationship flowchart linking Normal, Standard Normal, Chi-Square, Student's $t$, Poisson, Exponential, Gamma, and Beta.
- **Worked Examples:** Server time-between-failures with Exponential; modeling skewed API latency with Log-Normal; Bayesian CTR smoothing with Beta-Binomial.

## 08-sampling-clt-and-estimation.md

- **Core Sections:** Sampling methods & selection bias; Central Limit Theorem (CLT); Standard Error vs. Standard Deviation; Confidence Intervals ($Z$ vs. $t$); non-parametric Bootstrap; point estimation, MLE, and MAP.
- **Proactive Corollary Subsections:**
  - The classic 95% Confidence Interval interpretation trap (frequentist coverage vs. probability of a fixed parameter)
  - Why diminishing returns hit sample size ($SE = \sigma / \sqrt{n}$, needing $4\times$ data to halve error)
  - How MAP estimation with Gaussian/Laplace priors maps directly to L2 (Ridge) and L1 (Lasso) regularization
- **Mermaid Diagram:** Flowchart showing how non-normal populations map via repeated sampling ($n \ge 30$) through the CLT into Confidence Intervals and Hypothesis Tests.
- **Worked Examples:** Computing a 95% CI for model accuracy; comparing MLE vs. MAP on a small coin-flip / CTR sample with zero observed clicks.

## 09-hypothesis-testing-and-ab-tests.md

- **Core Sections:** Null ($H_0$) vs. Alternative ($H_1$); test selection flow ($Z$-test, one-sample/independent/paired $t$-tests, one-way & two-way ANOVA, Tukey's HSD post-hoc, Chi-Square goodness-of-fit & independence); p-values & $\alpha$; Type I ($\alpha$), Type II ($\beta$), and Statistical Power ($1 - \beta$); A/B testing workflow.
- **Proactive Corollary Subsections:**
  - Why running multiple pairwise $t$-tests inflates Family-Wise Error Rate (FWER) and how ANOVA, Bonferroni, and Benjamini-Hochberg (FDR) fix it
  - Production A/B testing pitfalls: peeking/optional stopping, Sample Ratio Mismatch (SRM), novelty effects, and variance reduction (CUPED intuition)
- **Mermaid Diagram:** Step-by-step test-selection flowchart (Numerical vs. Categorical $\rightarrow$ number of groups $\rightarrow$ paired vs. independent $\rightarrow$ sample size / known variance).
- **Worked Examples:** Walkthrough of an online model A/B test comparing two click-through rates, including power/sample-size trade-offs and CI-to-p-value duality.

## 10-time-series-foundations.md

- **Core Sections:** Time series components (Trend, Seasonality, Cyclical, Irregular/Noise); Additive vs. Multiplicative decomposition; Stationarity & the Augmented Dickey-Fuller (ADF) test; ACF vs. PACF diagnostics; ARIMA $(p, d, q)$, SARIMA, and ARIMAX; AIC and Ljung-Box residual checks.
- **Proactive Corollary Subsections:**
  - Seasonal vs. Cyclical differences (fixed period vs. variable economic/business cycles)
  - Why multiplicative series need a log transform before linear/ARIMA modeling, and why differencing removes trend/seasonality
  - Direct vs. indirect lag correlation (why ACF tails off while PACF cuts off in AR processes, and vice versa for MA)
- **Mermaid Diagram:** End-to-end ARIMA modeling workflow flowchart (Decompose $\rightarrow$ ADF Stationarity Check $\rightarrow$ Difference $d$ $\rightarrow$ Read PACF/ACF for $p, q$ $\rightarrow$ Fit & Ljung-Box Residual Check).
- **Worked Examples:** Diagnosing $(p, d, q)$ from sample ADF p-values and ACF/PACF cut-off patterns; setting up an ARIMAX equation with exogenous features.
