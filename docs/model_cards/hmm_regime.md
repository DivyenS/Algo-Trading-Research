# Model Card: `hmm_regime`

- Date: 2026-12-09
- Status: Trained on pre-holdout `2016–2024`, registered in MLflow (`@production`), filtered probabilities persisted to `regimes`
- Feature Set Version: `FEATURE_SET_VERSION = 1`

## 1. Purpose
Infer latent daily market regimes (calm trending, transitional/choppy, stressed/high-volatility) causally using a Gaussian Hidden Markov Model, write forward-filtered probabilities to `regimes`, and supply training-learned regime multipliers to the equal-risk portfolio combiner (`services/engine/src/engine/ml/hmm_regime.py`).

## 2. Data
- Source: Alpaca Market Data API (free plan, SIP adjusted daily bars, `bars_daily_adj`).
- Universe: SPY (benchmark) + 53 core stocks (for market breadth).
- Training Range (Pre-Holdout Only): 2016-01-01 to 2024-12-31 (strictly `< HOLDOUT_START = 2025-01-01`).

## 3. Features (Causal Observations at `t`)
1. `spy_ret_1d`: SPY daily percentage return (`close[t] / close[t-1] - 1`).
2. `spy_rvol_20`: SPY 20-day annualised realised volatility (`std(ddof=1) * sqrt(252)`).
3. `breadth_above_sma50`: fraction of core stocks with `close[t] > SMA50[t]`.

## 4. Model & Inference Guarantees
- Architecture: Diagonal-covariance Gaussian HMM (`GaussianHMMModel`), fit via multi-start Baum-Welch EM (`n_init=5`, `seed=42`) on standardized training observations.
- Model Selection: Compares `K = 3` and `K = 4` states by lowest **BIC** (`-2 * log L + p * log N`). States are canonically ordered by ascending unscaled mean `spy_rvol_20` (State 0 = calmest volatility regime).
- Look-Ahead-Free Inference: Production & backtest inference uses **the forward algorithm** `P(S_t = k | x_{0..t})` - never forward-backward smoothing or Viterbi decoding. Verified by unit look-ahead truncation tests (`atol = 1e-12`).

## 5. Metrics & Learned Parameters (Pre-Holdout 2016-01-01 to 2024-12-31, `N = 2,215`)

- MLflow Registered Model: `hmm_regime` v1 (`@production`), run `02e0607606b24ccb98ff3c7cce16f194`
- Database Persistence: 2,215 forward-filtered daily rows stored in `regimes` (`model_version = hmm_regime_v1`)

### BIC Model Selection

| Candidate States ($K$) | Log-Likelihood | BIC | Selected |
|---:|---:|---:|---|
| 3 | -5,888.01 | 11,976.30 | No |
| **4** | **-5,262.12** | **10,824.65** | **Yes** |

### Learned State Emissions (Unscaled Means) & Persistence

| State | Interpretation | Mean SPY Ret (%/d) | Mean SPY 20d Vol | Mean Breadth (>SMA50) | Persistence $A_{k,k}$ |
|---:|---|---:|---:|---:|---:|
| 0 | Calm Low-Vol Trend | +0.104% | 6.7% | 75.8% | 0.973 |
| 1 | Normal Uptrend | +0.078% | 10.2% | 68.9% | 0.955 |
| 2 | Choppy / Elevated Vol | +0.063% | 17.0% | 56.0% | 0.965 |
| 3 | High-Vol Stress / Bear | -0.071% | 32.7% | 39.2% | 0.971 |

### Training-Only Regime Strategy Multipliers (for the Combiner)

| State | `trend_ma_adx` | `donchian_turtle` | `xs_momentum` | `bb_rsi2_meanrev` | `pairs_kalman` |
|---:|---:|---:|---:|---:|---:|
| 0 (Calm Trend) | 1.209 | 1.112 | 1.005 | 0.954 | 0.720 |
| 1 (Normal Trend) | 1.003 | 1.106 | 1.070 | 1.044 | 0.777 |
| 2 (Choppy) | 1.017 | 1.003 | 0.985 | 1.065 | 0.930 |
| 3 (Stress/Bear) | 0.898 | 0.920 | 1.154 | 0.904 | 1.124 |

## 6. Limitations & Risks
- Stationarity Assumption: Transition matrix and state emission Gaussians are fixed from the `2016–2024` training period; structural volatility shifts outside historical norms can cause rapid state flips.
- In-Sample Regime Mapping: The regime-to-strategy multiplier map is learned on pre-holdout training returns (`2016–2024`) with 50% shrinkage toward neutral 1.0 and `[0.5, 1.5]` bounds to curb overfitting, and will be evaluated out-of-sample on `>= 2025-01-01` in the final hold-out evaluation.
- Lag Inherent to Filtering: Forward-only probabilities react slightly later to regime transitions than smoothed hindsight labels - this lag is a deliberate, necessary cost of eliminating look-ahead bias.
