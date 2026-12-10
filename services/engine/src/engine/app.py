"""FastAPI application for the signal, backtest, ML model, and recommendation engine service."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from common.db import check_db_connection, create_db_engine
from common.logging import configure_logging, get_logger
from engine.meta.service import score_signals_in_db
from engine.ml.registry import FeatureSetVersionMismatchError, ModelRegistryLoader
from engine.settings import EngineSettings
from engine.strategies import list_strategies


class HealthResponse(BaseModel):
    """Health check response payload for the engine service."""

    status: Literal["ok", "degraded"]
    service: Literal["engine"] = "engine"
    mode: Literal["backtest", "recommend"]
    feature_set_version: int
    db_ok: bool


class LoadedModelMetadata(BaseModel):
    """Metadata of a production model loaded in the engine."""

    name: str
    version: str
    alias: str
    run_id: str
    feature_set_version: int
    train_start: str | None = None
    train_end: str | None = None
    git_hash: str | None = None
    model_card_path: str | None = None
    loaded_at: str


class ModelsStatusResponse(BaseModel):
    """Response payload for ``GET /models`` and ``POST /models/reload``."""

    running_feature_set_version: int
    tracking_uri: str
    alias: str
    loaded: list[LoadedModelMetadata] = Field(default_factory=list)
    rejected: dict[str, str] = Field(default_factory=dict)


class ReloadModelsRequest(BaseModel):
    """Optional request body for ``POST /models/reload``."""

    models: list[str] | None = None
    strict: bool = False


class StrategiesResponse(BaseModel):
    """Response payload for ``GET /strategies``."""

    strategies: list[str]


class MetaScoreRequest(BaseModel):
    """Request body for ``POST /meta/score``."""

    signal_ids: list[int] = Field(min_length=1)
    model_name: str = "meta_labeller"


class MetaScoreItem(BaseModel):
    """Scored primary signal returned by ``POST /meta/score``."""

    signal_id: int
    symbol: str
    strategy: str
    ts: str
    side: int
    prob: float
    bet_size: float
    model_version: str


class MetaScoreResponse(BaseModel):
    """Response payload for ``POST /meta/score``."""

    model_version: str
    scores: list[MetaScoreItem]


def create_app(
    settings: EngineSettings | None = None,
    *,
    db_health_check: Callable[[], bool] | None = None,
    model_loader: ModelRegistryLoader | None = None,
    load_models_on_startup: bool = True,
) -> FastAPI:
    """Create and configure the engine FastAPI application."""
    cfg = settings or EngineSettings()
    configure_logging("engine", cfg.log_level)
    logger = get_logger("engine.app")

    engine = None if db_health_check is not None else create_db_engine(cfg)
    loader = model_loader or ModelRegistryLoader(
        tracking_uri=cfg.mlflow_tracking_uri,
        running_feature_set_version=cfg.feature_set_version,
    )

    def _check_db() -> bool:
        if db_health_check is not None:
            return db_health_check()
        assert engine is not None
        return check_db_connection(engine)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if load_models_on_startup:
            try:
                res = loader.reload_all()
                logger.info(
                    "startup_models_loaded",
                    loaded=sorted(res.loaded.keys()),
                    rejected=sorted(res.rejected.keys()),
                )
            except Exception as exc:
                logger.warning("startup_model_reload_skipped", error=str(exc))
        yield
        if engine is not None:
            engine.dispose()

    app = FastAPI(
        title="Trading Platform - Engine Service",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.model_loader = loader

    @app.get("/health", response_model=HealthResponse)
    def health() -> JSONResponse:
        """Report service liveness, runtime mode, and database connectivity."""
        db_ok = _check_db()
        payload = HealthResponse(
            status="ok" if db_ok else "degraded",
            mode=cfg.engine_mode,
            feature_set_version=cfg.feature_set_version,
            db_ok=db_ok,
        )
        code = status.HTTP_200_OK if db_ok else status.HTTP_503_SERVICE_UNAVAILABLE
        logger.debug("health_checked", db_ok=db_ok, status_code=code)
        return JSONResponse(status_code=code, content=payload.model_dump())

    @app.get("/strategies", response_model=StrategiesResponse)
    def strategies() -> StrategiesResponse:
        """List registered strategies in the engine."""
        return StrategiesResponse(strategies=list_strategies())

    @app.get("/models", response_model=ModelsStatusResponse)
    def get_models() -> ModelsStatusResponse:
        """Report currently loaded production ML models and any rejected versions."""
        snap: dict[str, Any] = loader.status_snapshot()
        return ModelsStatusResponse(**snap)

    @app.post("/models/reload", response_model=ModelsStatusResponse)
    def reload_models(body: ReloadModelsRequest | None = None) -> ModelsStatusResponse:
        """Reload ``@production`` models from MLflow, refusing feature_set_version mismatches."""
        req = body or ReloadModelsRequest()
        try:
            loader.reload_all(model_names=req.models, strict=req.strict)
        except FeatureSetVersionMismatchError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"MLflow registry reload failed: {exc}",
            ) from exc
        return ModelsStatusResponse(**loader.status_snapshot())

    @app.post("/meta/score", response_model=MetaScoreResponse)
    def score_meta(body: MetaScoreRequest) -> MetaScoreResponse:
        """Score primary ``signals`` rows with ``meta_labeller@production`` and write DB scores."""
        if engine is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Database engine unavailable for /meta/score",
            )
        loaded_meta = loader.get_model(body.model_name)
        if loaded_meta is None:
            try:
                loaded_meta = loader.load_model(body.model_name)
            except FeatureSetVersionMismatchError as exc:
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=f"Meta model '{body.model_name}@production' not loaded: {exc}",
                ) from exc

        model_ver = f"{loaded_meta.name}_v{loaded_meta.version}"
        scored = score_signals_in_db(
            engine,
            body.signal_ids,
            meta_model=loaded_meta.model,
            model_version=model_ver,
            feature_set_version=cfg.feature_set_version,
        )
        return MetaScoreResponse(
            model_version=model_ver,
            scores=[MetaScoreItem(**item) for item in scored],
        )

    return app


app = create_app()
