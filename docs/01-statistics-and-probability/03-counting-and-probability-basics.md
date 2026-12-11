# Counting and Probability Basics

Counting and probability underpin everything from Naive Bayes and grid search to A/B test power. This note builds the two foundations — **sequences** (AP/GP) and **combinatorics** (permutations/combinations) — then turns them into the **axioms and rules of probability**. It's dense with worked examples because these are the most commonly whiteboarded problems in ML interviews.

---

## 1. Sequences: Arithmetic and Geometric Progressions

### 1.1 Arithmetic Progression (AP)

A sequence where the difference between consecutive terms is constant ($d$).

- **$n$-th term:** $a_n = a_1 + (n-1)d$
- **Sum of first $n$ terms:** $S_n = \frac{n}{2}(2a_1 + (n-1)d) = \frac{n}{2}(a_1 + a_n)$

> The "average of first and last, times count" form is the fast interview trick: $S_n = n \cdot \frac{a_1 + a_n}{2}$.

### 1.2 Geometric Progression (GP)

A sequence where the ratio between consecutive terms is constant ($r$).

- **$n$-th term:** $a_n = a_1 r^{n-1}$
- **Sum of first $n$ terms** ($r \neq 1$): $S_n = a_1 \frac{1 - r^n}{1 - r}$

### 1.3 Infinite GP Convergence

If $|r| < 1$, the infinite sum converges to a finite value:

$$
\sum_{t=0}^{\infty} a r^t = \frac{a}{1 - r}
$$

- If $|r| \ge 1$, the series **diverges** (no finite sum).
- This is the single most useful series in ML/RL — see the corollary below.

### 1.4 Why GP and Combinatorics Show Up Everywhere in ML

Interviewers expect you to connect these to real models:

- **RL discount factors:** the return is a discounted sum of rewards $G_t = \sum_{k=0}^{\infty} \gamma^k R_{t+k+1}$. With constant reward $R$ and discount $0 \le \gamma < 1$, the infinite GP sums to $\frac{R}{1-\gamma}$ — exactly why a larger $\gamma$ values the future more.
- **Learning-rate schedules:** geometric/exponential decay is a GP: $\eta_t = \eta_0 \gamma^{t}$, where $\gamma < 1$. Each step multiplies the rate by $\gamma$.
- **Grid-search sizing:** with $k$ hyperparameters each taking $m$ candidate values, the search space is $m^k$ combinations — combinatorial **explosion**. This is why random search and Bayesian optimization beat full grid search in high dimensions.

> Memorize the pattern: any "multiply by a constant factor each step" process is a GP; any "add a constant each step" process is an AP.

---

## 2. Counting: The Fundamental Rules

### 2.1 The Fundamental Counting Principle

If one task can be done in $n_1$ ways and a second independent task in $n_2$ ways, both together can be done in $n_1 \times n_2$ ways. This generalizes by multiplying across all steps.

### 2.2 Permutations (order matters, no repetition)

Arrangements of $r$ items chosen from $n$ distinct items, where order matters:

$$
P(n, r) = \frac{n!}{(n - r)!}
$$

- **All $n$ items:** $n!$ arrangements.

### 2.3 Combinations (order does not matter, no repetition)

Selections of $r$ items from $n$ where order is irrelevant:

$$
C(n, r) = \binom{n}{r} = \frac{n!}{r!\,(n - r)!}
$$

- **Key relationship:** $P(n, r) = r! \times C(n, r)$ — each combination can be ordered in $r!$ ways.
- **Symmetry:** $\binom{n}{r} = \binom{n}{n-r}$.

### 2.4 Circular Arrangements

Seating $n$ distinct people around a round table: rotations are considered the same, so fix one person and arrange the rest:

$$
(n - 1)!
$$

- **Why $n-1$:** there are $n$ rotations of each linear arrangement that look identical on a circle.

### 2.5 Combinations with Repetition (Stars and Bars)

Number of ways to choose $r$ items from $n$ **types** when repetition is allowed (equivalently, the number of non-negative integer solutions to $x_1 + x_2 + \cdots + x_n = r$):

$$
\binom{n + r - 1}{r} = \binom{n + r - 1}{n - 1}
$$

### 2.6 Permutations with Repetition (Multinomial)

Arrangements of $n$ items where there are groups of identical items (counts $n_1, n_2, \dots, n_k$, summing to $n$):

$$
\frac{n!}{n_1!\, n_2! \cdots n_k!}
$$

### 2.7 The Decision Tree

```mermaid
flowchart TD
    A["Selecting r items from n: does ORDER matter?"]
    A -->|"yes"| B["Is REPETITION allowed?"]
    B -->|"no"| C["Permutation: nPr = n! / (n-r)!"]
    B -->|"yes"| D["n^r (or multinomial for identical groups)"]
    A -->|"no"| E["Is REPETITION allowed?"]
    E -->|"no"| F["Combination: nCr = n! / (r! (n-r)!)"]
    E -->|"yes"| G["Stars and bars: C(n+r-1, r)"]
```

> Side rules: **circular** arrangements use $(n-1)!$; **identical items** use the multinomial formula. When in doubt, ask the two questions in the tree: "order?" and "repetition?".

---

## 3. Probability Foundations

### 3.1 Sample Space and Events

- **Sample space $S$:** the set of all possible outcomes.
- **Event $A$:** any subset of $S$.
- **Probability** $P(A) = \frac{\text{favorable outcomes}}{\text{total outcomes}}$ when outcomes are equally likely.

### 3.2 The Probability Axioms

1. **Non-negativity:** $P(A) \ge 0$ for every event $A$.
2. **Normalization:** $P(S) = 1$.
3. **Additivity:** for mutually exclusive events, $P(A \cup B) = P(A) + P(B)$.

From these follows the general **addition rule**:

$$
P(A \cup B) = P(A) + P(B) - P(A \cap B)
$$

### 3.3 Conditional Probability

The probability of $A$ given that $B$ has occurred — we shrink the sample space to $B$:

$$
P(A \mid B) = \frac{P(A \cap B)}{P(B)}
$$

### 3.4 The Multiplication Rule

Rearranging the conditional definition:

$$
P(A \cap B) = P(A)\, P(B \mid A) = P(B)\, P(A \mid B)
$$

- For **more than two events**, chain it: $P(A \cap B \cap C) = P(A) P(B \mid A) P(C \mid A \cap B)$.

### 3.5 Independence vs. Dependence

Two events are **independent** if knowing one occurred tells you nothing about the other:

$$
P(A \cap B) = P(A)\, P(B) \quad \Longleftrightarrow \quad P(A \mid B) = P(A)
$$

- Otherwise they are **dependent**. Drawing cards *without replacement* is the classic dependent setup.

### 3.6 Independent $\neq$ Mutually Exclusive

This is a favorite interview trap. Two events are **mutually exclusive (disjoint)** if they cannot both happen: $P(A \cap B) = 0$.

- **The corollary:** if two disjoint events each have non-zero probability, they are **dependent**, not independent. Knowing one happened forces the other's probability to zero:

$$
P(A \mid B) = \frac{P(A \cap B)}{P(B)} = \frac{0}{P(B)} = 0 \neq P(A)
$$

- **Intuition:** independence means "no information about each other"; mutual exclusivity means "maximum information — if one happens, the other cannot."

> One-line summary: mutually exclusive → $P(A \cap B) = 0$; independent → $P(A \cap B) = P(A)P(B)$. They are different (in fact, nearly opposite) conditions.

---

## 4. Worked Examples

### 4.1 Sequences (AP/GP)

**Example 1 — AP sum.** Find the sum of the first 100 positive integers.

- $a_1 = 1$, $a_{100} = 100$, so $S_{100} = \frac{100}{2}(1 + 100) = 5050$.

**Example 2 — Infinite GP (RL discount).** A reward of $R = 10$ arrives every step with discount $\gamma = 0.9$. What is the total discounted return?

- $G = \sum_{t=0}^{\infty} 10 \times 0.9^t = \frac{10}{1 - 0.9} = 100$.

**Example 3 — Learning-rate decay.** $\eta_0 = 0.1$, decay $\gamma = 0.95$ per epoch. What is the rate after 10 epochs?

- $\eta_{10} = 0.1 \times 0.95^{10} \approx 0.1 \times 0.5987 \approx 0.0599$.

### 4.2 Permutations (order matters)

**Example 4 — Race medals.** 8 runners; how many ways to award gold, silver, bronze?

- Order matters (gold ≠ silver): $P(8, 3) = 8 \times 7 \times 6 = 336$.

**Example 5 — GPU cluster assignment ($nPr$).** Schedule 3 jobs (each distinct) onto 5 GPUs (at most one job per GPU).

- Jobs are distinct and GPU assignment is ordered: $P(5, 3) = \frac{5!}{2!} = 5 \times 4 \times 3 = 60$.

**Example 6 — Codes.** How many 4-letter codes from 26 distinct letters, no repeats?

- $P(26, 4) = 26 \times 25 \times 24 \times 23 = 358{,}800$.

### 4.3 Combinations (order does not matter)

**Example 7 — Committee.** Choose a 3-person committee from 10 people.

- Order irrelevant: $\binom{10}{3} = \frac{10 \times 9 \times 8}{3 \times 2 \times 1} = 120$.

**Example 8 — Feature subset selection ($nCr$).** Choose 5 features out of 20 for a model.

- Subset, order doesn't matter: $\binom{20}{5} = 15{,}504$.

**Example 9 — Poker hand.** Number of 5-card hands from a 52-card deck.

- $\binom{52}{5} = 2{,}598{,}960$.

### 4.4 Repetition and Special Arrangements

**Example 10 — PIN with repetition.** 6-digit PIN from digits 0–9.

- Order matters, repetition allowed: $10^6 = 1{,}000{,}000$.

**Example 11 — Circular table.** Seat 5 people around a round table.

- $(5 - 1)! = 4! = 24$.

**Example 12 — Stars and bars.** Distribute 5 identical candies among 3 children (a child may get zero).

- Non-negative solutions to $x_1 + x_2 + x_3 = 5$: $\binom{5 + 3 - 1}{5} = \binom{7}{5} = 21$.

**Example 13 — MISSISSIPPI.** How many distinct arrangements of "MISSISSIPPI"?

- Counts: M=1, I=4, S=4, P=2, total 11. Arrangements $= \frac{11!}{1!\,4!\,4!\,2!} = 34{,}650$.

### 4.5 Probability Rules

**Example 14 — Two dice sum to 7.** Rolling two fair dice.

- Favorable outcomes: (1,6),(2,5),(3,4),(4,3),(5,2),(6,1) → 6 of 36. $P = \frac{6}{36} = \frac{1}{6}$.

**Example 15 — Addition rule.** Draw one card: $P(\text{Heart or King})$.

- $P(H) = \frac{13}{52}$, $P(K) = \frac{4}{52}$, $P(H \cap K) = \frac{1}{52}$ (King of Hearts).
- $P(H \cup K) = \frac{13}{52} + \frac{4}{52} - \frac{1}{52} = \frac{16}{52} = \frac{4}{13}$.

**Example 16 — Conditional probability ($P(\text{King} \mid \text{Face Card})$).** Face cards are J, Q, K (12 total).

- $P(\text{King} \mid \text{Face}) = \frac{P(\text{King} \cap \text{Face})}{P(\text{Face})} = \frac{4/52}{12/52} = \frac{4}{12} = \frac{1}{3}$.

**Example 17 — Multiplication rule.** Draw two cards without replacement; $P(\text{both aces})$.

- $P(A_1 \cap A_2) = P(A_1) P(A_2 \mid A_1) = \frac{4}{52} \times \frac{3}{51} = \frac{12}{2652} = \frac{1}{221}$.

**Example 18 — Independence.** Draw one card; are "Heart" and "King" independent?

- $P(H)P(K) = \frac{13}{52} \times \frac{4}{52} = \frac{52}{2704} = \frac{1}{52} = P(H \cap K)$, so **yes, independent** (and not mutually exclusive — the King of Hearts is in both).

**Example 19 — Mutually exclusive vs. independent.** Roll one die: $A = \{\text{even}\}$, $B = \{\text{odd}\}$.

- $P(A \cap B) = 0$ → mutually exclusive. Since $P(A) = P(B) = \frac{1}{2} \neq 0$, they are **dependent**: $P(A \mid B) = 0 \neq P(A)$.

---

## 5. Quick Reference Summary

### 5.1 Core formulas

| Concept | Formula |
|---|---|
| AP $n$-th term | $a_1 + (n-1)d$ |
| AP sum | $\frac{n}{2}(a_1 + a_n)$ |
| GP $n$-th term | $a_1 r^{n-1}$ |
| GP finite sum | $a_1 \frac{1 - r^n}{1 - r}$ |
| Infinite GP ($|r|<1$) | $\frac{a}{1 - r}$ |
| Permutation | $P(n,r) = \frac{n!}{(n-r)!}$ |
| Combination | $\binom{n}{r} = \frac{n!}{r!(n-r)!}$ |
| Circular arrangement | $(n-1)!$ |
| Combinations w/ repetition | $\binom{n+r-1}{r}$ |
| Multinomial | $\frac{n!}{n_1! n_2! \cdots n_k!}$ |
| Addition rule | $P(A \cup B) = P(A) + P(B) - P(A \cap B)$ |
| Conditional probability | $P(A \mid B) = \frac{P(A \cap B)}{P(B)}$ |
| Multiplication rule | $P(A \cap B) = P(A) P(B \mid A)$ |
| Independence | $P(A \cap B) = P(A)P(B)$ |

### 5.2 "Which counting formula?"

| Question | Order matters? | Repetition? | Formula |
|---|---|---|---|
| Medals, rankings, GPU jobs | Yes | No | $P(n,r)$ |
| PIN, passwords, sequences | Yes | Yes | $n^r$ |
| Committees, feature subsets | No | No | $\binom{n}{r}$ |
| Identical items distributed | No | Yes | $\binom{n+r-1}{r}$ |
| Round table | (rotations same) | No | $(n-1)!$ |
| Arrange with duplicates | — | — | multinomial |

### 5.3 Interview traps to remember

- **Order vs. repetition** — always clarify both before computing; this single ambiguity changes the answer completely.
- **Mutually exclusive ≠ independent** — disjoint events with positive probability are *dependent*.
- **Independence ≠ no overlap** — "Heart" and "King" overlap (King of Hearts) yet are independent.
- **Infinite GP needs $|r|<1$** — otherwise the sum diverges; $\sum \gamma^t = \frac{1}{1-\gamma}$.
- **Conditional probability shrinks the sample space** — $P(A \mid B)$ renormalizes by $P(B)$, not by all outcomes.
- **Without replacement ⇒ dependence** — the card-drawing chain $\frac{4}{52}\times\frac{3}{51}$ is the classic case.

---

## Related Notes

- [Bayes' Theorem and Naive Bayes](04-bayes-theorem-and-naive-bayes.md) — Bayes' Theorem, the direct extension of conditional probability.
- [Random Variables and Moments](05-random-variables-and-moments.md) — expectation and variance built on these probability rules.
- [Discrete Distributions](06-discrete-distributions.md) — the Binomial's PMF is $\binom{n}{k} p^k (1-p)^{n-k}$, counting in action.
