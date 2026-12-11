# Bayes' Theorem and Naive Bayes

Bayes' Theorem is how we update beliefs when new evidence arrives, and Naive Bayes is one of the most widely used (and most commonly whiteboarded) classifiers built on it. This note covers the Law of Total Probability, Bayes' Theorem and its base-rate trap, and the Naive Bayes classifier with Laplace smoothing and log-probabilities.

---

## 1. The Law of Total Probability

To compute the probability of an event $B$, break the world into a set of mutually exclusive, exhaustive events $\{A_1, A_2, \dots, A_n\}$ and sum over the ways $B$ can happen:

$$
P(B) = \sum_{i=1}^{n} P(B \mid A_i)\, P(A_i)
$$

- The $A_i$ must **partition** the sample space: disjoint ($A_i \cap A_j = \emptyset$) and exhaustive ($\bigcup_i A_i = S$).
- This is the "marginal" (evidence) term that lives in the denominator of Bayes' Theorem.

### 1.1 Worked Example: Defective Parts from Three Machines

**Setup:** a factory's parts come from three machines:

- Machine A produces $50\%$ of output, with a $2\%$ defect rate.
- Machine B produces $30\%$ of output, with a $3\%$ defect rate.
- Machine C produces $20\%$ of output, with a $5\%$ defect rate.

A part is picked at random. What is the probability it is defective ($D$)?

The three machines form a partition (disjoint and exhaustive), so the Law of Total Probability applies:

$$
P(D) = P(D \mid A)P(A) + P(D \mid B)P(B) + P(D \mid C)P(C)
$$

$$
P(D) = (0.02)(0.50) + (0.03)(0.30) + (0.05)(0.20) = 0.01 + 0.009 + 0.01 = 0.029
$$

| Machine | Share of output $P(\cdot)$ | Defect rate $P(D \mid \cdot)$ | Contribution |
|---|---|---|---|
| A | 0.50 | 0.02 | 0.010 |
| B | 0.30 | 0.03 | 0.009 |
| C | 0.20 | 0.05 | 0.010 |
| **Total** | 1.00 | — | **0.029** |

> **Answer: 2.9%.** The overall defect rate is the **weighted average** of the three machine defect rates, weighted by how much each machine contributes — that weighting is the entire idea of the Law of Total Probability. (To flip the question — "given a defective part, which machine did it come from?" — you'd apply Bayes' Theorem; see [2. Bayes' Theorem](#2-bayes-theorem) and [5.1 Rare Disease Test (Base-Rate Fallacy)](#51-rare-disease-test-base-rate-fallacy).)

---

## 2. Bayes' Theorem

### 2.1 The Formula and Its Parts

$$
P(A \mid B) = \frac{P(B \mid A)\, P(A)}{P(B)}
$$

The four quantities have standard names:

| Term | Name | Meaning |
|---|---|---|
| $P(A)$ | **Prior** | Belief about $A$ before seeing evidence $B$ |
| $P(B \mid A)$ | **Likelihood** | How probable the evidence is, assuming $A$ is true |
| $P(B)$ | **Evidence / marginal** | Overall probability of the evidence (from the Law of Total Probability) |
| $P(A \mid B)$ | **Posterior** | Updated belief about $A$ after seeing $B$ |

> Bayes' Theorem is just the conditional-probability definition rearranged, with $P(B)$ expanded by total probability: $P(A \mid B) = \frac{P(A \cap B)}{P(B)}$ and $P(A \cap B) = P(B \mid A)P(A)$.

### 2.2 The Base-Rate Fallacy

People ignore the **prior** $P(A)$ and fixate on the test's accuracy, dramatically overestimating the posterior. A "99% accurate" test on a rare disease is far less impressive once you weight by how rare the disease is.

- **The trap:** the posterior depends on *both* the test's sensitivity **and** the base rate. A rare disease means most positive tests are false positives.
- **Worked numbers** are in [5.1 Rare Disease Test (Base-Rate Fallacy)](#51-rare-disease-test-base-rate-fallacy) — a 99%-sensitive, 95%-specific test on a 1%-prevalent disease yields only about **$16.7\%$** posterior probability of disease given a positive result.

> Rule of thumb: when the base rate is much smaller than the false-positive rate, even a highly "accurate" test produces mostly false positives.

---

## 3. Naive Bayes Classifier

### 3.1 The "Naive" Assumption

For a document $\mathbf{x} = (x_1, \dots, x_n)$ and class $C$, Bayes' rule says:

$$
P(C \mid \mathbf{x}) = \frac{P(C)\, P(\mathbf{x} \mid C)}{P(\mathbf{x})}
$$

The joint likelihood $P(\mathbf{x} \mid C)$ over *all* features is intractable, so Naive Bayes assumes features are **conditionally independent given the class**:

$$
P(\mathbf{x} \mid C) = \prod_{i=1}^{n} P(x_i \mid C)
$$

This is "naive" because words in a document are clearly not independent (e.g. "New" is usually followed by "York"), yet the model works surprisingly well in practice because the *ranking* of classes is often still correct.

### 3.2 Inference

Since $P(\mathbf{x})$ is the same for every class, we classify by the maximum score:

$$
\hat{y} = \arg\max_{C}\; P(C) \prod_{i=1}^{n} P(x_i \mid C)
$$

- **Prior:** $P(C) = \frac{\text{number of training docs in } C}{\text{total training docs}}$.
- **Likelihood (Multinomial NB):** $P(w \mid C) = \frac{\text{count of } w \text{ in class } C}{\text{total words in class } C}$.

### 3.3 The Zero-Frequency Disaster and Laplace Smoothing

**The problem:** if a word in the test document never appeared in a class's training data, its likelihood is $0$, and — because we *multiply* — a single zero collapses the entire product to $0$:

$$
P(\text{"meeting"} \mid \text{Spam}) = 0 \;\Rightarrow\; \prod_i P(x_i \mid \text{Spam}) = 0
$$

That's wrong: an unseen word is evidence of "unlikely," not "impossible." **Laplace (add-one) smoothing** fixes it by adding a pseudo-count $\alpha$ to every word:

$$
P(w \mid C) = \frac{\text{count}(w, C) + \alpha}{\text{count}(\text{all words}, C) + \alpha |V|}
$$

- $|V|$ is the vocabulary size (the number of distinct words across all classes).
- $\alpha = 1$ is classic Laplace/add-one smoothing; smaller $\alpha$ (e.g. $0.1$, Lidstone) shrinks the correction.
- Adding $\alpha |V|$ to the denominator keeps the probabilities summing to 1.

### 3.4 Why Log-Probabilities Are Required in Practice

With thousands of features, the product of thousands of probabilities (each in $[0,1]$) **underflows** to 0 in floating point. Taking the log converts products into sums:

$$
\log P(C \mid \mathbf{x}) \propto \log P(C) + \sum_{i=1}^{n} \log P(x_i \mid C)
$$

- **No underflow:** summing logs is numerically stable.
- **Same argmax:** log is monotonic, so the class with the largest log-score is the same as the largest raw score.
- **Faster:** addition beats multiplication.

---

## 4. Diagrams

### 4.1 Probability Tree (Base Rates, True vs. False Positives)

```mermaid
flowchart TD
    P["Population: 1% diseased, 99% healthy"]
    P -->|"1%"| D["Diseased"]
    P -->|"99%"| H["Healthy"]
    D -->|"99% sensitivity"| TP["Test + (true positive)"]
    D -->|"1%"| FN["Test - (false negative)"]
    H -->|"5% false positive"| FP["Test + (false positive)"]
    H -->|"95% specificity"| TN["Test - (true negative)"]
```

- The posterior $P(\text{disease} \mid +)$ is the share of **true positives among all positives**: $\frac{TP}{TP + FP}$ — which is small precisely because the healthy branch (99%) is so much larger than the diseased branch (1%).

### 4.2 Naive Bayes Inference Pipeline

```mermaid
flowchart LR
    A["Raw text"] --> B["Tokenize & build vocabulary"]
    B --> C["Compute class priors P(C)"]
    B --> D["Count words per class"]
    D --> E["Apply Laplace smoothing"]
    C --> F["Score = P(C) * prod P(w | C)"]
    E --> F
    F --> G["Convert to log-space sum"]
    G --> H["Pick class with max score"]
```

---

## 5. Worked Examples

### 5.1 Rare Disease Test (Base-Rate Fallacy)

**Setup:** a disease affects $1\%$ of people. A test is $99\%$ sensitive (catches $99\%$ of the truly sick) and $95\%$ specific ($95\%$ of healthy people test negative). You test positive. What is $P(\text{disease} \mid +)$?

1. **Priors:** $P(D) = 0.01$, $P(\neg D) = 0.99$.
2. **Likelihoods:** $P(+ \mid D) = 0.99$ (sensitivity); $P(+ \mid \neg D) = 0.05$ (false-positive rate = $1 - 0.95$).
3. **Evidence** (Law of Total Probability):

$$
P(+) = P(+ \mid D)P(D) + P(+ \mid \neg D)P(\neg D) = (0.99)(0.01) + (0.05)(0.99) = 0.0099 + 0.0495 = 0.0594
$$

4. **Posterior** (Bayes):

$$
P(D \mid +) = \frac{P(+ \mid D)P(D)}{P(+)} = \frac{0.0099}{0.0594} \approx 0.1667
$$

> **Answer: only $\approx 16.7\%$** — even with a 99%-sensitive test. Out of ~6 people who test positive, only ~1 is actually sick; the other 5 are false positives drawn from the large healthy majority.

> Contrast: if the test were also 99% specific (false-positive rate 1%), the posterior would jump to 50%. The false-positive rate, not just the sensitivity, is what matters once the disease is rare.

### 5.2 Full Naive Bayes Calculation (4-Email Spam vs. Ham)

**Training set** (vocabulary $V = \{\text{free, win, money, hello, meeting, schedule}\}$, so $|V| = 6$):

| Email | Class | Words |
|---|---|---|
| 1 | Spam | free win money |
| 2 | Spam | free money free |
| 3 | Ham | hello meeting |
| 4 | Ham | meeting schedule hello |

**Step 1 — Class priors:**

$$
P(\text{Spam}) = \tfrac{2}{4} = 0.5, \qquad P(\text{Ham}) = \tfrac{2}{4} = 0.5
$$

**Step 2 — Word counts per class:**

- Spam (6 total words): free=3, win=1, money=2, others=0.
- Ham (5 total words): hello=2, meeting=2, schedule=1, others=0.

**Step 3 — Laplace-smoothed likelihoods** ($\alpha = 1$, so Spam denominator $6 + 6 = 12$, Ham denominator $5 + 6 = 11$):

| Word | $P(\text{word} \mid \text{Spam})$ | $P(\text{word} \mid \text{Ham})$ |
|---|---|---|
| free | $\frac{3+1}{12} = \frac{1}{3}$ | $\frac{0+1}{11} = \frac{1}{11}$ |
| win | $\frac{1+1}{12} = \frac{1}{6}$ | $\frac{1}{11}$ |
| money | $\frac{2+1}{12} = \frac{1}{4}$ | $\frac{1}{11}$ |
| hello | $\frac{0+1}{12} = \frac{1}{12}$ | $\frac{2+1}{11} = \frac{3}{11}$ |
| meeting | $\frac{1}{12}$ | $\frac{3}{11}$ |
| schedule | $\frac{1}{12}$ | $\frac{2}{11}$ |

**Step 4 — Classify the test email "free money":**

$$
\text{Spam score} = 0.5 \times \frac{1}{3} \times \frac{1}{4} = 0.5 \times \frac{1}{12} = \frac{1}{24} \approx 0.0417
$$

$$
\text{Ham score} = 0.5 \times \frac{1}{11} \times \frac{1}{11} = \frac{1}{242} \approx 0.0041
$$

> **Answer: Spam** ($\frac{1}{24} \gg \frac{1}{242}$). Without smoothing, the Ham score would have been $0.5 \times 0 \times 0 = 0$ — a hard "impossible" instead of the correct "unlikely but nonzero."

**Step 5 — Log-space version** (numerically stable in real systems):

$$
\log P(\text{Spam} \mid \text{free money}) \propto \log 0.5 + \log\tfrac{1}{3} + \log\tfrac{1}{4} \approx -0.693 - 1.099 - 1.386 = -3.178
$$

$$
\log P(\text{Ham} \mid \text{free money}) \propto \log 0.5 + \log\tfrac{1}{11} + \log\tfrac{1}{11} \approx -0.693 - 2.398 - 2.398 = -5.489
$$

Spam's log-score ($-3.178$) is higher, so the classification is unchanged — but the computation no longer risks floating-point underflow.

---

## 6. Quick Reference Summary

### 6.1 Core formulas

| Concept | Formula |
|---|---|
| Law of Total Probability | $P(B) = \sum_i P(B \mid A_i) P(A_i)$ |
| Bayes' Theorem | $P(A \mid B) = \frac{P(B \mid A) P(A)}{P(B)}$ |
| NB independence assumption | $P(\mathbf{x} \mid C) = \prod_i P(x_i \mid C)$ |
| NB decision rule | $\arg\max_C P(C) \prod_i P(x_i \mid C)$ |
| Laplace-smoothed likelihood | $\frac{\text{count}(w,C) + \alpha}{\text{count}(\text{all},C) + \alpha \lvert V \rvert}$ |
| Log-space NB | $\log P(C) + \sum_i \log P(x_i \mid C)$ |

### 6.2 Bayesian vocabulary

| Term | Question it answers |
|---|---|
| Prior $P(A)$ | What did I believe before evidence? |
| Likelihood $P(B \mid A)$ | How well does $A$ explain the evidence? |
| Evidence $P(B)$ | How common is the evidence overall? |
| Posterior $P(A \mid B)$ | What should I believe now? |

### 6.3 Interview traps to remember

- **Base-rate fallacy** — never report sensitivity without the base rate; rare disease + "99% accurate" test $\Rightarrow$ mostly false positives.
- **Zero-frequency problem** — one unseen word kills the whole product; always smooth.
- **Log-probabilities** — required to avoid underflow on long documents; sum of logs, not product.
- **"Naive" assumption** — features are conditionally independent *given the class*, which is false for text but still works for classification.
- **Priors matter** — with imbalanced classes, Naive Bayes priors can skew predictions; calibrate or rebalance.
- **$P(\mathbf{x})$ is constant** across classes, so it can be ignored in the argmax.

---

## Related Notes

- [Counting and Probability Basics](03-counting-and-probability-basics.md) — conditional probability and independence, the foundation of Bayes' Theorem.
- [Random Variables and Moments](05-random-variables-and-moments.md) — expectation and the Law of Total Expectation, the random-variable analogue of total probability.
- [Discrete Distributions](06-discrete-distributions.md) — the Binomial and Multinomial distributions behind word counts in NB.
- [Sampling, CLT, and Estimation](08-sampling-clt-and-estimation.md) — MAP estimation, the Bayesian cousin of MLE that pairs with priors.
