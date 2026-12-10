# Architecture

High-level architecture for the containerised research and daily trade-recommendation platform (recommendations only - never places trades).

```mermaid
flowchart LR
    Alpaca[Alpaca Market Data API & Parquet Seed] --> A[ingestion]
    SEC[SEC EDGAR & Alpaca News] --> D[llm]
    A --> B[(TimescaleDB + pgvector)]
    D --> B
    B --> F_LIB[packages/features]
    F_LIB --> C[engine]
    B --> C
    Colab[Colab Training Notebooks] --> E[MLflow Registry]
    E --> C
    C -->|17:30 NY Recommendations| Notify[Discord / Telegram / Email]
    User[Manual Trade Journal] --> F[dashboard]
    F -->|POST /journal| C
    C --> B
    B --> D
    D -->|/explain| F
    B -->|readonly role| F
```

## Services
- `ingestion`: Parquet seed loader (`data/alpaca/*.parquet`), API gap-fill, daily 17:00 NY SIP update, optional live IEX stream (max 30 symbols), data-quality checks.
- `db`: TimescaleDB (PostgreSQL 16) + pgvector, managed exclusively via Alembic migrations.
- `engine`: FastAPI backtester, strategies, ML inference, meta-labelling, risk layer, daily recommendations, model vs actual book tracking, pause switch.
- `llm`: FastAPI SEC/news ingestion (Parquet seed + API/WS), cached/budgeted structured extraction, embeddings, LLM signals, `/explain`.
- `mlflow`: Experiment tracking and model registry (separate `mlflow` DB in Postgres + named artifact volume).
- `dashboard`: Streamlit UI (recommendations, manual trade journal, model vs actual book, backtests, monitoring) reading via the `readonly` DB role.
