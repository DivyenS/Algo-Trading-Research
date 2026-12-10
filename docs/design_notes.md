# Design notes

Short notes on the choices that matter most for whether the results can be trusted.
Most of the code exists to enforce these.

## Timing and look-ahead

- Daily signals are computed after the close on day `t` and filled at the open of `t+1`.
  `common.calendar.next_open` handles the boundary: anything at or before 09:30 New York
  fills at that day's open, anything after fills at the next session's open.
- Documents (filings, news) only become usable after their `available_at` timestamp, using
  the same `next_open` rule.
- Every feature in `packages/features` goes through `features.lookahead.assert_no_lookahead`,
  which recomputes the feature on truncated history and checks that past values don't change.
  A deliberately leaky feature (`shift(-1)`) is in the tests to make sure the harness fails.
- Daily bars are stamped at 16:00 New York (converted to UTC) regardless of what timestamp
  the API returns, so joins between bars, signals and documents line up.

## Hold-out

Everything after `HOLDOUT_START` (2025-01-01) is excluded from research.
`run_and_persist_backtest` refuses an end date on or after it unless `allow_holdout=True`
is passed. All numbers in the README are from 2016-2024 only; the hold-out test hasn't been run yet.

## Costs

`config/costs.yaml` models a UK retail broker with zero commission and a 15 bps FX fee on
every buy and sell, plus a per-symbol half-spread, size-dependent slippage, and
0.5%/yr borrow on shorts. Costs only ever get stricter. The FX fee was added part-way
through, once I'd settled on a broker, and it made every result slightly worse.

## Survivorship bias

The first version of the project used a 53-stock "core" universe that I picked in 2026.
That list is full of hindsight (it's basically today's winners), and the results on it
looked far better than they should have. The fix was a point-in-time S&P 500 universe:

- Historical membership snapshots, so a stock can only be bought while it is actually in the index.
- Delisted/acquired names are force-exited at their last valid close instead of being held forever.
- Ticker renames and reused tickers (e.g. `SNDK`, `STI`, `TE`) are mapped in `config/sp500_aliases.yaml`.
- Cross-sectional ranks and z-scores only use stocks that are members at time `t`.

Moving from Core-53 to point-in-time membership cut `xs_momentum` from 21.5% to 5.4% net CAGR.
About half of that drop is survivorship bias and the rest is the risk layer's sector and drawdown caps.

## Multiple testing

Each strategy report includes the Deflated Sharpe Ratio (Bailey & López de Prado), with
`n_trials` counting every variant tried. Strategy parameters in `config/strategies.yaml`
were frozen before the point-in-time rerun and were not re-tuned on it.

## Benchmark test (decided before running the S&P 500 experiments)

A strategy only "beats SPY" over 2016-2024, after all costs, if **all three** hold:

1. Net Sharpe higher than SPY's
2. Net CAGR higher than SPY's
3. Max drawdown no worse than SPY's

No strategy passes. See the README for the numbers.

## Infrastructure

- `uv` workspace with `src/` layout: `packages/common`, `packages/features`, and four services.
- TimescaleDB + pgvector in one Postgres image. MLflow gets its own database so its
  migrations don't mix with the app's Alembic history.
- `signals` is a hypertable, so its primary key is `(id, ts)`. Postgres can't point a foreign key
  at a hypertable, so `meta_scores.signal_id` is checked with a trigger instead.
- The dashboard and the `/explain` endpoint connect with a read-only DB role.
- The engine won't load a `@production` MLflow model whose `feature_set_version` tag differs
  from the running feature set.
- The default embedding backend is a deterministic hashing embedding (no API cost), so the whole
  pipeline runs offline. OpenAI/Azure/Ollama backends can be switched in through config.
