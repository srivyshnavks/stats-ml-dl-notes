# Time Series Foundations

Time series analysis is forecasting and modeling data that is ordered in time and where past values carry information about the future. This note covers the four components, decomposition, stationarity and the ADF test, ACF/PACF diagnostics, and the ARIMA/SARIMA/ARIMAX family, plus the workflow that ties them together.

---

## 1. The Four Components

A time series is classically viewed as a combination of four parts:

- **Trend ($T_t$):** the long-run direction (upward, downward, or flat) — e.g. a product's growing sales.
- **Seasonality ($S_t$):** regular, repeating patterns with a **fixed, known period** — e.g. higher sales every December, more traffic every weekend.
- **Cyclical ($C_t$):** rises and falls with **no fixed period**, tied to economic/business cycles — e.g. recessions and booms.
- **Irregular / noise ($R_t$):** random, unpredictable fluctuations left after removing the rest.

### 1.1 Seasonal vs. Cyclical (the Trap)

Interviewers often ask you to distinguish these:

| | Seasonal | Cyclical |
|---|---|---|
| Period | Fixed, known (day, week, month) | Variable, unknown |
| Driven by | Calendar/time | Economic/business cycle |
| Example | Retail spike each December | Multi-year recession/expansion |
| Length | Predictable | Unpredictable |

> Seasonality is *clock-driven* and predictable; cyclicality is *economy-driven* and irregular. They are removed/handled differently.

---

## 2. Decomposition: Additive vs. Multiplicative

Decomposition separates the series into its components.

- **Additive** (components add; magnitude of fluctuations is constant over time):

$$
Y_t = T_t + S_t + C_t + R_t
$$

- **Multiplicative** (components multiply; fluctuations grow with the level):

$$
Y_t = T_t \times S_t \times C_t \times R_t
$$

- **Choose additive** when the seasonal swings are roughly the *same size* regardless of the level; **choose multiplicative** when the swings *grow* as the series grows.

### 2.1 Why Multiplicative Series Need a Log Transform

Taking the log turns a multiplicative model into an additive one:

$$
\log Y_t = \log T_t + \log S_t + \log R_t
$$

- **Stabilizes variance:** when amplitude grows with level, the log makes fluctuations roughly constant — a key assumption for linear/ARIMA models.
- **Enables linear tools:** after logging, additive decomposition and linear models apply.

> If a series shows increasing seasonal amplitude, log it first, then model the logged series additively.

---

## 3. Stationarity and the ADF Test

### 3.1 What Stationarity Means

A series is **stationary** if its statistical properties — mean, variance, autocorrelation — don't change over time.

- Most time-series models (ARMA/ARIMA) **require** stationarity; they forecast by exploiting a stable dependence structure.
- A series with trend or seasonality is **non-stationary** and must be transformed first.

### 3.2 The Augmented Dickey-Fuller (ADF) Test

The ADF test decides whether a series has a **unit root** (is non-stationary):

- $H_0$: the series has a unit root (**non-stationary**).
- $H_1$: the series is stationary.

- **Reject $H_0$** ($p < 0.05$) → stationary.
- **Fail to reject** ($p > 0.05$) → non-stationary; difference and re-test.

### 3.3 Why Differencing Removes Trend (and Seasonality)

Differencing is the standard cure for non-stationarity:

- **First difference:** $\nabla Y_t = Y_t - Y_{t-1}$ removes a **linear trend** (a trend is a persistent level change; differencing strips it).
- **Seasonal difference:** $Y_t - Y_{t-s}$ (where $s$ is the seasonal period) removes **seasonality**.
- You difference **until the series is stationary**; the number of differences is the $d$ in ARIMA$(p,d,q)$.

> A linear trend has a *constant* first difference, so one difference makes it mean-stationary. A seasonal pattern repeats every $s$ steps, so lag-$s$ differencing cancels it.

---

## 4. ACF and PACF Diagnostics

These two plots reveal the *order* of the AR and MA terms.

### 4.1 ACF (Autocorrelation Function)

The ACF at lag $k$ is the **total** correlation between $Y_t$ and $Y_{t-k}$ — including any influence routed *through* the intermediate lags.

### 4.2 PACF (Partial Autocorrelation Function)

The PACF at lag $k$ is the correlation between $Y_t$ and $Y_{t-k}$ **after removing** the effect of the intermediate lags $Y_{t-1}, \dots, Y_{t-k+1}$. It isolates the *direct* relationship.

### 4.3 Direct vs. Indirect Lag Correlation (Why the Patterns Differ)

- **AR$(p)$ process:** $Y_t$ depends directly on only its last $p$ lags, so the **PACF cuts off after lag $p$**. But because $Y_{t-1}$ depends on $Y_{t-2}$ which depends on $Y_{t-3}$, the *indirect* ripple keeps the **ACF tailing off** (decaying gradually).
- **MA$(q)$ process:** the shock $\epsilon$ enters directly into only $q$ future values, so the **ACF cuts off after lag $q$**. But $Y_t$ and $Y_{t-k}$ still share a common shock history, so the **PACF tails off**.

| Pattern | ACF | PACF | Conclusion |
|---|---|---|---|
| AR$(p)$ | Tails off (decays) | **Cuts off after lag $p$** | $p$ from PACF |
| MA$(q)$ | **Cuts off after lag $q$** | Tails off | $q$ from ACF |
| ARMA$(p,q)$ | Tails off | Tails off | both, from trial/AIC |

> Mnemonic: **AR** → PACF **cuts** (order read from PACF); **MA** → ACF **cuts** (order read from ACF). "AR cuts in PACF; MA cuts in ACF."

---

## 5. ARIMA, SARIMA, and ARIMAX

### 5.1 AR($p$) — Autoregressive

$Y_t$ is regressed on its own past values:

$$
Y_t = c + \phi_1 Y_{t-1} + \phi_2 Y_{t-2} + \cdots + \phi_p Y_{t-p} + \epsilon_t
$$

### 5.2 MA($q$) — Moving Average

$Y_t$ depends on past *forecast errors* (shocks):

$$
Y_t = c + \epsilon_t + \theta_1 \epsilon_{t-1} + \cdots + \theta_q \epsilon_{t-q}
$$

### 5.3 ARIMA($p,d,q$)

AR and MA applied to a **differenced** series, so non-stationary data can be modeled:

- $p$ = AR order, $d$ = degree of differencing, $q$ = MA order.
- The model is ARMA$(p,q)$ on $\nabla^d Y_t$.

### 5.4 SARIMA — Seasonal ARIMA

Adds seasonal orders for series with regular seasonality:

$$
\text{SARIMA}(p,d,q)(P,D,Q)_s
$$

- $P, D, Q$ are the seasonal AR, differencing, and MA orders; $s$ is the seasonal period (e.g. $s=7$ for daily/weekly, $s=12$ for monthly).

### 5.5 ARIMAX — ARIMA with Exogenous Variables

ARIMA plus external regressors (price, weather, marketing spend) that are **known** for the forecast horizon. Using the backshift operator $B$:

$$
(1 - \phi_1 B - \cdots - \phi_p B^p)\,(1-B)^d\, Y_t = \beta X_t + (1 + \theta_1 B + \cdots + \theta_q B^q)\,\epsilon_t
$$

---

## 6. Model Selection: AIC and Ljung-Box

- **AIC (Akaike Information Criterion):** penalizes complexity, $AIC = 2k - 2\ln(L)$ where $k$ is the number of parameters. **Lower is better** — it balances fit against overfitting.
- **Ljung-Box test:** checks whether the model's **residuals are white noise** (no leftover autocorrelation).
  - $H_0$: residuals are uncorrelated (good).
  - $p > 0.05$ → residuals look like noise → the model has captured the structure.
  - $p < 0.05$ → leftover autocorrelation → the model is under-specified; revisit $p$/$q$.

> Fit → check residuals with Ljung-Box → if they still correlate, the model missed something. Compare candidate models with AIC.

---

## 7. Diagram: The ARIMA Modeling Workflow

```mermaid
flowchart TD
    A["Plot & decompose (trend, seasonality, noise)"] --> B["ADF stationarity test"]
    B -->|"p > 0.05 (non-stationary)"| C["Log + difference (choose d)"]
    C --> B
    B -->|"p < 0.05 (stationary)"| D["Read ACF & PACF plots"]
    D --> E["Choose p (AR) and q (MA)"]
    E --> F["Fit ARIMA / SARIMA / ARIMAX"]
    F --> G["Ljung-Box residual check"]
    G -->|"residuals still correlated"| D
    G -->|"residuals are white noise"| H["Compare models with AIC; done"]
```

---

## 8. Worked Examples

### 8.1 Diagnosing $(p, d, q)$ from ADF and ACF/PACF

Suppose you're modeling daily sales and observe:

| Step | Evidence | Conclusion |
|---|---|---|
| ADF on original series | $p = 0.42$ | Fail to reject → non-stationary |
| ADF after 1st difference | $p = 0.001$ | Reject → stationary, so $d = 1$ |
| ACF of differenced series | Tails off (slow decay) | Suggests an AR component |
| PACF of differenced series | Cuts off after lag 1 | $p = 1$ |

**Diagnosis:** ARIMA$(1, 1, 0)$ — one AR term, one difference, no MA term.

Contrast with an MA-flavored case:

| Step | Evidence | Conclusion |
|---|---|---|
| ACF of differenced series | Cuts off after lag 2 | $q = 2$ |
| PACF of differenced series | Tails off | Suggests MA component |

**Diagnosis:** ARIMA$(0, 1, 2)$.

> The rule: read $p$ from where the **PACF cuts off**, $q$ from where the **ACF cuts off**, and $d$ from how many differences it took to pass the ADF test.

### 8.2 Setting Up an ARIMAX Equation

**Setup:** forecast daily revenue $Y_t$, using marketing spend $X_t$ as an exogenous regressor, with an ARIMAX$(1,1,1)$ structure.

1. **Differenced target:** $\nabla Y_t = Y_t - Y_{t-1}$ (because $d = 1$).
2. **ARIMAX$(1,1,1)$ equation:**

$$
\nabla Y_t = \phi_1 \nabla Y_{t-1} + \beta X_t + \epsilon_t + \theta_1 \epsilon_{t-1}
$$

3. **Fully expanded** (substituting $\nabla Y_t = Y_t - Y_{t-1}$):

$$
Y_t - Y_{t-1} = \phi_1 (Y_{t-1} - Y_{t-2}) + \beta X_t + \epsilon_t + \theta_1 \epsilon_{t-1}
$$

4. **Interpretation:**
   - $\phi_1$: how strongly today's *change* carries over from yesterday's change.
   - $\beta$: the immediate effect of marketing spend on revenue.
   - $\theta_1$: how much yesterday's forecast error carries into today.

> ARIMAX is the right tool when you need both the series' own history *and* known external drivers (price, spend, weather) in the forecast.

---

## 9. Quick Reference Summary

### 9.1 Components

| Component | Meaning | Period |
|---|---|---|
| Trend | Long-run direction | n/a |
| Seasonality | Fixed, repeating pattern | Known/fixed |
| Cyclical | Economic/business swings | Variable |
| Irregular | Random noise | n/a |

### 9.2 Model identification

| | ACF | PACF |
|---|---|---|
| AR$(p)$ | Tails off | Cuts off after lag $p$ |
| MA$(q)$ | Cuts off after lag $q$ | Tails off |
| ARMA$(p,q)$ | Tails off | Tails off |

### 9.3 The ARIMA family

| Model | What it adds |
|---|---|
| AR$(p)$ | Own past values |
| MA$(q)$ | Past forecast errors |
| ARIMA$(p,d,q)$ | Differencing $d$ for non-stationarity |
| SARIMA$(p,d,q)(P,D,Q)_s$ | Seasonal terms + seasonal period $s$ |
| ARIMAX | Exogenous regressors $X_t$ |

### 9.4 Interview traps to remember

- **Seasonal vs. cyclical** — fixed calendar period vs. variable economic cycle.
- **Log first for multiplicative** — amplitude growing with level means log-transform to additive.
- **ADF's $H_0$ is non-stationary** — you *want* to reject it; $p < 0.05$ ⇒ stationary.
- **$d$ = number of differences** to reach stationarity, not an arbitrary choice.
- **AR cuts in PACF, MA cuts in ACF** — the single most useful identification rule.
- **Ljung-Box $p > 0.05$** means residuals are clean; $p < 0.05$ means the model missed structure.
- **AIC lower = better**, but only for comparing models on the *same* series.

---

## Related Notes

- [Central Tendency and Spread](01-central-tendency-and-spread.md) — variance/SD, which underlies the variance-stabilizing log transform.
- [Sampling, CLT, and Estimation](08-sampling-clt-and-estimation.md) — estimation and the likelihood behind AIC.
- [Hypothesis Testing and A/B Tests](09-hypothesis-testing-and-ab-tests.md) — the hypothesis-testing machinery (p-values) behind ADF and Ljung-Box.
