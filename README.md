# Can a retail quant pipeline beat SPY?

I built an end-to-end research platform to answer one question: after realistic costs, and
without survivorship bias or look-ahead, can any of the usual systematic strategies (rule-based,
ML or LLM-driven) beat just buying and holding SPY?

**Short answer: no.** Over 2016-2024, buy-and-hold SPY returned **14.5% a year with a Sharpe of 0.86**.
On a point-in-time S&P 500 universe, the best strategy I tested managed 9.4% and 0.72.

![Strategies vs SPY](reports/img/spy_vs_strategies.png)

The platform only produces recommendations. It never places orders, and a CI test
([`tests/test_no_execution.py`](tests/test_no_execution.py)) fails the build if any broker
trading code is added.

## Results

All numbers are after costs, on data before 2025-01-01. The 2025+ hold-out has deliberately
not been used yet.

| Strategy | Type | Net CAGR | Ann. vol | Sharpe | Max DD |
|---|---|---:|---:|---:|---:|
| **SPY buy & hold** | benchmark | **14.46%** | 17.54% | **0.86** | -33.79% |
| lazy_prices (embeddings) | 10-K text similarity | 9.43% | 13.86% | 0.72 | -27.76% |
| lazy_prices (TF-IDF) | 10-K text similarity | 7.92% | 13.54% | 0.63 | -27.20% |
| lgbm_ranker v1 | LightGBM cross-sectional ranker | 5.92% | 11.69% | 0.55 | -22.68% |
| xs_momentum | 12-1 momentum, top decile | 5.39% | 16.42% | 0.40 | -27.70% |
| donchian_turtle | breakout trend-following | 3.95% | 11.01% | 0.41 | -21.17% |
| trend_ma_adx | MA crossover + ADX filter | 1.84% | 3.86% | 0.49 | -10.79% |
| bb_rsi2_meanrev | Bollinger/RSI(2) mean reversion | -0.82% | 9.64% | -0.04 | -32.42% |

The rule-based strategies run from 2016-01-04. `lgbm_ranker` and `lazy_prices` start in early 2017 because
they need a training or filing history. Over those shorter windows SPY did 14.5% / 0.84, so
the comparison doesn't change. Reproduce the SPY row with `uv run python scripts/spy_benchmark.py`.

Before running the S&P 500 experiments I fixed the test for "beats SPY": higher net Sharpe **and**
higher net CAGR **and** a max drawdown no worse than SPY's. Every strategy fails on the first two.
Most strategies do have smaller drawdowns, but mainly because they are only partly invested
and carry less market beta (0.17-0.71). That doesn't make up for the lost return.

### Why the first results looked good (and why they were wrong)

My first universe was 53 large caps I picked by hand. On that list, `xs_momentum` made 21.5%
a year and several strategies had Sharpe ratios around 1.0, which is better than SPY. The problem
is that the list was picked in 2026, so it only contains companies that turned out to be
winners. Rerunning with historical S&P 500 membership (including names that were later
removed or delisted) cut `xs_momentum` to 5.4%. About half of the drop was
survivorship bias, and the rest came from the risk layer's sector and drawdown caps.
The full breakdown is in [reports/sp500_universe.md](reports/sp500_universe.md).

### What I take from this

- Costs matter more for high-turnover strategies. `bb_rsi2_meanrev` turns over about 31x a year
  and loses money once spread, slippage and the 15 bps FX fee are included.
- On the point-in-time universe the ML ranker's top-minus-bottom decile spread is slightly
  negative. What it learned is mostly a volatility tilt, and weekly rebalancing costs about 3% a year.
- The 10-K "lazy prices" text signal was the strongest idea here, and it still trails the index.
- For a retail investor paying retail costs, holding SPY was the better choice over this period.
  The only thing that could change that conclusion is the untouched 2025+ hold-out, and I'd
  expect it to agree.

## What's in the repo

```mermaid
flowchart LR
    Alpaca["Alpaca market data + Parquet seed"] --> A["ingestion"]
    SEC["SEC EDGAR + Alpaca news"] --> D["llm"]
    A --> B[("TimescaleDB + pgvector")]
    D --> B
    B --> FLIB["packages/features (102 point-in-time features)"]
    FLIB --> C["engine: backtester, strategies, combiner, risk"]
    B --> C
    Colab["Colab notebooks"] --> E["MLflow registry"]
    E --> C
    C -->|"17:30 NY recommendations"| Notify["Discord / Telegram / email"]
    B -->|"read-only role"| F["Streamlit dashboard"]
    D -->|"/explain"| F
```

| Path | What it does |
|---|---|
| `services/ingestion` | Alpaca daily/minute bars, corporate actions, point-in-time S&P 500 membership, data-quality checks |
| `services/engine` | Vectorised daily backtester, strategies, equal-risk combiner, risk layer, ML training, meta-labelling |
| `services/llm` | SEC filing and news ingestion, cached and budgeted LLM extraction, embeddings, trade explanations |
| `services/dashboard` | Streamlit UI for backtests, data quality and the manual trade journal |
| `packages/features` | Standalone point-in-time feature library (`mypy --strict`, installable in Colab) |
| `packages/common` | Settings, DB models, calendar/time helpers, repositories |
| `db/` | Alembic migrations (the schema is only changed through these) |
| `reports/` | Per-strategy reports, model evaluation, the survivorship study |
| `notebooks/` | Colab notebooks for the GPU-heavy models |

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/design_notes.md](docs/design_notes.md).

### Methodology rules the code enforces

- No-execution rule: recommendations only, never orders. Alpaca is used for data only.
- No-look-ahead rule: signals at close `t` fill at open `t+1`. Documents count only after `available_at`.
  Every feature has a truncation test.
- Hold-out rule: research stops at 2024-12-31. The backtester refuses later dates unless told otherwise.
- No-weakening rule: costs, test thresholds and gold labels are never loosened to improve results.
- Idempotency rule: all ingestion is an upsert on natural keys, so jobs can be safely re-run.
- Migrations-only rule: schema changes only through Alembic.
- Rate-limit rule: SEC EDGAR is capped at 8 requests/s, Alpaca at 180 calls/min with backoff.
- LLM-budget rule: every LLM call is cached on `(document_hash, prompt_version, model)` and
  stopped at a daily spend cap.
- Untrusted-text rule: filings and news are treated as data and kept inside delimited
  blocks in prompts.

## Running it

Needs Docker, Python 3.12 and [uv](https://docs.astral.sh/uv/). Free Alpaca market-data keys
are enough.

```bash
cp .env.example .env          # add ALPACA_API_KEY / ALPACA_SECRET_KEY and SEC_USER_AGENT
uv sync --all-packages --dev
make up                       # db, mlflow, ingestion, engine, llm, dashboard
make migrate
make seed

uv run python scripts/download_alpaca.py --skip-news   # daily bars + corporate actions
make backfill
uv run python -m ingestion dq

uv run python -m engine features --version 1
uv run python -m engine rule-reports            # rule-based strategy backtests
uv run python -m engine portfolio-backtest
uv run python scripts/spy_benchmark.py        # SPY benchmark row
```

Dashboard at `http://localhost:8501`, MLflow at `http://localhost:5000`. Set `POSTGRES_HOST=localhost`
when running CLI commands from the host. On Windows without `make`, run the commands
inside the [`Makefile`](Makefile) directly.

<details>
<summary>More commands</summary>

```bash
# tests and linting
make test          # unit tests, including the look-ahead and no-execution guards
make test-int      # integration tests (starts the DB)
make lint          # ruff + mypy

# single backtest / S&P 500 point-in-time study
make backtest S=donchian_turtle
uv run python -m ingestion ingest-sp500
uv run python -m engine sp500-features
uv run python -m engine sp500-research --step all

# ML models (MLFLOW_TRACKING_URI=http://localhost:5000)
uv run python -m engine train-hmm
uv run python -m engine train-lgbm
uv run python -m engine train-meta

# LLM pipeline
uv run python -m llm eval                       # cached 20-item gold-set regression check
uv run python -m llm ingest-filings --start 2016-01-01 --end 2024-12-31 --forms 10-K
uv run python -m llm ingest-news --parquet-only

# backups
bash infra/backup.sh
bash infra/restore.sh backups/<file>.dump <db_name>
```
</details>

## Reports

- Point-in-time S&P 500 study: [sp500_universe.md](reports/sp500_universe.md)
- Rule-based: [trend_ma_adx](reports/strategies/trend_ma_adx.md), [xs_momentum](reports/strategies/xs_momentum.md), [xs_momentum_sp500](reports/strategies/xs_momentum_sp500.md), [bb_rsi2_meanrev](reports/strategies/bb_rsi2_meanrev.md), [donchian_turtle](reports/strategies/donchian_turtle.md), [pairs_kalman](reports/strategies/pairs_kalman.md)
- ML: [lgbm_ranker](reports/strategies/lgbm_ranker.md), [lgbm_ranker_sp500_v1](reports/strategies/lgbm_ranker_sp500_v1.md), [seq_triple_barrier](reports/strategies/seq_triple_barrier.md), [meta_labelling](reports/meta_labelling.md)
- LLM: [llm_eval](reports/llm_eval.md), [llm_lookahead](reports/llm_lookahead.md), [llm_pead](reports/llm_pead.md), [lazy_prices](reports/strategies/lazy_prices.md), [llm_distillation](reports/llm_distillation.md)
- Position sizing: [sizing_comparison](reports/sizing_comparison.md)
- Model cards: [docs/model_cards/](docs/model_cards/)

Reports marked Core-53 use the hand-picked universe and are survivorship-biased. Use the `sp500_pit` numbers.

## Limitations and next steps

- The 2025+ hold-out hasn't been run yet. That will be the real out-of-sample check.
- Some ideas I didn't finish: SEC XBRL fundamentals as features, a volatility-targeted combined
  portfolio, and a monthly long-only "practical book".
- The LLM distillation step (fine-tuning a small model on teacher labels) is set up but not trained.
- One market and one period. 2016-2024 was a strong decade for US large caps, which makes
  SPY a hard benchmark to beat.

This is a research project, not investment advice.
