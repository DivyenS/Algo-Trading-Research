"""MLflow model logging helper and version-guarded registry loader."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import mlflow
import mlflow.pyfunc
from mlflow.pyfunc import PythonModel
from mlflow.tracking import MlflowClient

from common.logging import get_logger
from engine.backtest.runner import get_git_hash

logger = get_logger("engine.ml.registry")

TAG_FEATURE_SET_VERSION = "feature_set_version"
TAG_TRAIN_START = "train_start"
TAG_TRAIN_END = "train_end"
TAG_MODEL_CARD_PATH = "model_card_path"
TAG_GIT_HASH = "git_hash"
DEFAULT_PRODUCTION_ALIAS = "production"


class FeatureSetVersionMismatchError(RuntimeError):
    """Raised when a model's ``feature_set_version`` does not match the running engine."""

    def __init__(
        self,
        *,
        model_name: str,
        model_version: str,
        model_feature_set_version: int | None,
        running_feature_set_version: int,
    ) -> None:
        self.model_name = model_name
        self.model_version = model_version
        self.model_feature_set_version = model_feature_set_version
        self.running_feature_set_version = running_feature_set_version
        super().__init__(
            f"Refusing to load model '{model_name}' v{model_version}: "
            f"model feature_set_version={model_feature_set_version!r} != "
            f"running FEATURE_SET_VERSION={running_feature_set_version}"
        )


class _GenericPyfuncWrapper(PythonModel):
    """Thin pyfunc adapter allowing any picklable model with ``.predict()`` to log cleanly."""

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator

    def predict(
        self,
        context: Any,
        model_input: Any,
        params: dict[str, Any] | None = None,
    ) -> Any:
        del context, params
        return self.estimator.predict(model_input)


@dataclass(frozen=True, slots=True)
class LoggedModelInfo:
    """Metadata returned by ``log_model_with_metadata``."""

    run_id: str
    model_name: str
    registered_model_name: str | None
    model_version: str | None
    alias: str | None
    feature_set_version: int
    train_start: str
    train_end: str
    git_hash: str
    model_uri: str


@dataclass(frozen=True, slots=True)
class LoadedModel:
    """In-memory handle for a validated production model loaded from MLflow."""

    name: str
    version: str
    alias: str
    run_id: str
    feature_set_version: int
    train_start: str | None
    train_end: str | None
    git_hash: str | None
    model_card_path: str | None
    loaded_at: datetime
    model: Any

    def unwrap(self) -> Any:
        """Return underlying ``PythonModel`` when loaded via ``mlflow.pyfunc``."""
        if hasattr(self.model, "unwrap_python_model"):
            return self.model.unwrap_python_model()
        return self.model

    def to_metadata_dict(self) -> dict[str, Any]:
        """Serialize safe metadata (excluding the in-memory model object) for API responses."""
        return {
            "name": self.name,
            "version": self.version,
            "alias": self.alias,
            "run_id": self.run_id,
            "feature_set_version": self.feature_set_version,
            "train_start": self.train_start,
            "train_end": self.train_end,
            "git_hash": self.git_hash,
            "model_card_path": self.model_card_path,
            "loaded_at": self.loaded_at.isoformat(),
        }


@dataclass(frozen=True, slots=True)
class ReloadResult:
    """Result summary of ``ModelRegistryLoader.reload_all``."""

    running_feature_set_version: int
    loaded: dict[str, LoadedModel] = field(default_factory=dict)
    rejected: dict[str, str] = field(default_factory=dict)


def _format_date_bound(bound: date | datetime | str) -> str:
    if isinstance(bound, datetime):
        return bound.date().isoformat()
    if isinstance(bound, date):
        return bound.isoformat()
    return str(bound).strip()


def log_model_with_metadata(
    model: Any,
    feature_set_version: int,
    train_range: tuple[date | datetime | str, date | datetime | str],
    metrics: Mapping[str, float],
    model_card_path: str | Path,
    *,
    model_name: str = "model",
    registered_model_name: str | None = None,
    params: Mapping[str, Any] | None = None,
    extra_tags: Mapping[str, str] | None = None,
    artifacts: Mapping[str, str | Path] | None = None,
    experiment_name: str | None = None,
    tracking_uri: str | None = None,
    promote_alias: str | None = None,
    git_hash: str | None = None,
) -> LoggedModelInfo:
    """Log an ML model to MLflow with mandatory provenance tags and model card.

    Records ``feature_set_version``, ``train_start``, ``train_end``, ``git_hash``, and
    ``model_card_path`` on both the MLflow run and the registered model version so the
    engine's startup/reload guard can validate compatibility prior to loading.
    """
    fsv = int(feature_set_version)
    if fsv < 1:
        raise ValueError(f"feature_set_version must be >= 1, got {feature_set_version!r}")

    train_start_str = _format_date_bound(train_range[0])
    train_end_str = _format_date_bound(train_range[1])
    resolved_git = git_hash or get_git_hash()
    card_path = Path(model_card_path)

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    if experiment_name:
        mlflow.set_experiment(experiment_name)

    py_model: PythonModel = (
        model if isinstance(model, PythonModel) else _GenericPyfuncWrapper(model)
    )

    artifact_map: dict[str, str] | None = None
    if artifacts:
        artifact_map = {k: str(Path(v).resolve()) for k, v in artifacts.items()}

    reg_name = registered_model_name

    tags: dict[str, str] = {
        TAG_FEATURE_SET_VERSION: str(fsv),
        TAG_TRAIN_START: train_start_str,
        TAG_TRAIN_END: train_end_str,
        TAG_GIT_HASH: resolved_git,
        TAG_MODEL_CARD_PATH: str(card_path).replace("\\", "/"),
    }
    if extra_tags:
        tags.update({str(k): str(v) for k, v in extra_tags.items()})

    with mlflow.start_run(run_name=model_name) as active_run:
        run_id = str(active_run.info.run_id)
        mlflow.set_tags(tags)

        logged_params: dict[str, Any] = {
            TAG_FEATURE_SET_VERSION: fsv,
            TAG_TRAIN_START: train_start_str,
            TAG_TRAIN_END: train_end_str,
            TAG_GIT_HASH: resolved_git,
        }
        if params:
            logged_params.update({str(k): v for k, v in params.items()})
        mlflow.log_params(logged_params)

        clean_metrics = {
            str(k): float(v)
            for k, v in metrics.items()
            if isinstance(v, (int, float)) and math.isfinite(float(v))
        }
        if clean_metrics:
            mlflow.log_metrics(clean_metrics)

        if card_path.is_file():
            mlflow.log_artifact(str(card_path), artifact_path="model_card")

        model_info = mlflow.pyfunc.log_model(
            artifact_path=model_name,
            python_model=py_model,
            artifacts=artifact_map,
            registered_model_name=reg_name,
        )
        model_uri = str(model_info.model_uri)

    mv_version: str | None = None
    if reg_name:
        client = MlflowClient(tracking_uri=tracking_uri) if tracking_uri else MlflowClient()
        versions = client.search_model_versions(f"name='{reg_name}' and run_id='{run_id}'")
        if versions:
            mv = max(versions, key=lambda v: int(v.version))
            mv_version = str(mv.version)
            for t_key, t_val in tags.items():
                client.set_model_version_tag(reg_name, mv_version, t_key, t_val)
            if promote_alias:
                client.set_registered_model_alias(reg_name, promote_alias, mv_version)

    logger.info(
        "mlflow_model_logged",
        run_id=run_id,
        registered_model_name=reg_name,
        model_version=mv_version,
        alias=promote_alias,
        feature_set_version=fsv,
        train_start=train_start_str,
        train_end=train_end_str,
    )
    return LoggedModelInfo(
        run_id=run_id,
        model_name=model_name,
        registered_model_name=reg_name,
        model_version=mv_version,
        alias=promote_alias,
        feature_set_version=fsv,
        train_start=train_start_str,
        train_end=train_end_str,
        git_hash=resolved_git,
        model_uri=model_uri,
    )


def _extract_feature_set_version(
    mv_tags: Mapping[str, str],
    run_tags: Mapping[str, str],
    run_params: Mapping[str, str],
) -> int | None:
    raw = (
        mv_tags.get(TAG_FEATURE_SET_VERSION)
        or run_tags.get(TAG_FEATURE_SET_VERSION)
        or run_params.get(TAG_FEATURE_SET_VERSION)
    )
    if raw is None:
        return None
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError):
        return None


class ModelRegistryLoader:
    """Loads ``@production`` models from MLflow while enforcing ``FEATURE_SET_VERSION``."""

    def __init__(
        self,
        *,
        tracking_uri: str,
        running_feature_set_version: int,
        alias: str = DEFAULT_PRODUCTION_ALIAS,
        client: Any | None = None,
        pyfunc_loader: Callable[[str], Any] | None = None,
    ) -> None:
        if running_feature_set_version < 1:
            raise ValueError("running_feature_set_version must be >= 1")
        self.tracking_uri = tracking_uri
        self.running_feature_set_version = int(running_feature_set_version)
        self.alias = alias
        self._client = client
        self._pyfunc_loader = pyfunc_loader
        self._loaded: dict[str, LoadedModel] = {}
        self._rejected: dict[str, str] = {}

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        mlflow.set_tracking_uri(self.tracking_uri)
        return MlflowClient(tracking_uri=self.tracking_uri)

    def _load_uri(self, uri: str) -> Any:
        if self._pyfunc_loader is not None:
            return self._pyfunc_loader(uri)
        mlflow.set_tracking_uri(self.tracking_uri)
        return mlflow.pyfunc.load_model(uri)

    def _resolve_model_version(self, client: Any, model_name: str, alias: str) -> tuple[Any, str]:
        try:
            mv = client.get_model_version_by_alias(model_name, alias)
            return mv, f"models:/{model_name}@{alias}"
        except Exception:
            # Fallback to legacy MLflow stage "Production" if alias is unset
            if alias.lower() == "production" and hasattr(client, "get_latest_versions"):
                staged = client.get_latest_versions(model_name, stages=["Production"])
                if staged:
                    mv = staged[0]
                    return mv, f"models:/{model_name}/{mv.version}"
            raise

    def load_model(self, model_name: str, *, alias: str | None = None) -> LoadedModel:
        """Validate ``feature_set_version`` and load a single registered model from MLflow."""
        use_alias = alias or self.alias
        client = self._get_client()
        mv, model_uri = self._resolve_model_version(client, model_name, use_alias)

        mv_tags: dict[str, str] = dict(getattr(mv, "tags", None) or {})
        run_tags: dict[str, str] = {}
        run_params: dict[str, str] = {}
        run_id = str(getattr(mv, "run_id", "") or "")
        if run_id and hasattr(client, "get_run"):
            try:
                run = client.get_run(run_id)
                run_tags = dict(getattr(run.data, "tags", None) or {})
                run_params = dict(getattr(run.data, "params", None) or {})
            except Exception as exc:
                logger.warning(
                    "mlflow_run_lookup_failed", model=model_name, run_id=run_id, err=str(exc)
                )

        model_fsv = _extract_feature_set_version(mv_tags, run_tags, run_params)
        version_str = str(getattr(mv, "version", "unknown"))

        if model_fsv is None or model_fsv != self.running_feature_set_version:
            err = FeatureSetVersionMismatchError(
                model_name=model_name,
                model_version=version_str,
                model_feature_set_version=model_fsv,
                running_feature_set_version=self.running_feature_set_version,
            )
            self._rejected[model_name] = str(err)
            self._loaded.pop(model_name, None)
            logger.error(
                "model_feature_set_version_mismatch",
                model=model_name,
                version=version_str,
                model_feature_set_version=model_fsv,
                running_feature_set_version=self.running_feature_set_version,
            )
            raise err

        py_model = self._load_uri(model_uri)
        loaded = LoadedModel(
            name=model_name,
            version=version_str,
            alias=use_alias,
            run_id=run_id,
            feature_set_version=model_fsv,
            train_start=mv_tags.get(TAG_TRAIN_START) or run_tags.get(TAG_TRAIN_START),
            train_end=mv_tags.get(TAG_TRAIN_END) or run_tags.get(TAG_TRAIN_END),
            git_hash=mv_tags.get(TAG_GIT_HASH) or run_tags.get(TAG_GIT_HASH),
            model_card_path=mv_tags.get(TAG_MODEL_CARD_PATH) or run_tags.get(TAG_MODEL_CARD_PATH),
            loaded_at=datetime.now(UTC),
            model=py_model,
        )
        self._loaded[model_name] = loaded
        self._rejected.pop(model_name, None)
        logger.info(
            "model_loaded_from_registry",
            model=model_name,
            version=version_str,
            alias=use_alias,
            feature_set_version=model_fsv,
        )
        return loaded

    def discover_production_models(self) -> list[str]:
        """List registered model names that currently hold the production alias."""
        client = self._get_client()
        names: list[str] = []
        for rm in client.search_registered_models():
            aliases = getattr(rm, "aliases", None) or {}
            if self.alias in aliases:
                names.append(str(rm.name))
        return sorted(names)

    def reload_all(
        self,
        model_names: Sequence[str] | None = None,
        *,
        strict: bool = False,
    ) -> ReloadResult:
        """Reload all production models (or an explicit subset) from MLflow."""
        targets = (
            list(model_names) if model_names is not None else self.discover_production_models()
        )
        loaded_now: dict[str, LoadedModel] = {}
        rejected_now: dict[str, str] = {}

        for name in targets:
            try:
                loaded_now[name] = self.load_model(name)
            except FeatureSetVersionMismatchError as exc:
                rejected_now[name] = str(exc)
                if strict:
                    raise
            except Exception as exc:
                msg = f"Failed to load model '{name}@{self.alias}': {exc}"
                self._rejected[name] = msg
                rejected_now[name] = msg
                logger.warning("model_reload_failed", model=name, error=str(exc))

        if model_names is None:
            # Clear stale entries no longer in production registry
            stale = set(self._loaded) - set(loaded_now)
            for s in stale:
                self._loaded.pop(s, None)

        return ReloadResult(
            running_feature_set_version=self.running_feature_set_version,
            loaded=dict(self._loaded),
            rejected=dict(self._rejected),
        )

    def get_model(self, model_name: str) -> LoadedModel | None:
        """Return a loaded model handle by registered name, or ``None`` if not loaded."""
        return self._loaded.get(model_name)

    def status_snapshot(self) -> dict[str, Any]:
        """Return JSON-serializable summary of loaded & rejected models for ``GET /models``."""
        return {
            "running_feature_set_version": self.running_feature_set_version,
            "tracking_uri": self.tracking_uri,
            "alias": self.alias,
            "loaded": [m.to_metadata_dict() for m in self._loaded.values()],
            "rejected": dict(self._rejected),
        }
