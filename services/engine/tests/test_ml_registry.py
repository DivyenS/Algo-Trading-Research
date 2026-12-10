"""Unit and integration tests for MLflow metadata helper and version-guarded loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import mlflow
import mlflow.pyfunc
import pytest
from fastapi.testclient import TestClient

from engine.app import create_app
from engine.ml.registry import (
    FeatureSetVersionMismatchError,
    ModelRegistryLoader,
    log_model_with_metadata,
)
from engine.settings import EngineSettings


@dataclass
class _FakeModelVersion:
    name: str
    version: str
    run_id: str
    tags: dict[str, str] = field(default_factory=dict)


@dataclass
class _FakeRunData:
    tags: dict[str, str] = field(default_factory=dict)
    params: dict[str, str] = field(default_factory=dict)


@dataclass
class _FakeRun:
    data: _FakeRunData


@dataclass
class _FakeRegisteredModel:
    name: str
    aliases: dict[str, str]


class _FakeMlflowClient:
    def __init__(
        self,
        versions: dict[tuple[str, str], _FakeModelVersion],
        runs: dict[str, _FakeRun] | None = None,
    ) -> None:
        self._versions = versions
        self._runs = runs or {}

    def get_model_version_by_alias(self, name: str, alias: str) -> _FakeModelVersion:
        key = (name, alias)
        if key not in self._versions:
            raise KeyError(f"Alias {alias} not found for {name}")
        return self._versions[key]

    def get_run(self, run_id: str) -> _FakeRun:
        return self._runs.get(run_id, _FakeRun(data=_FakeRunData()))

    def search_registered_models(self) -> list[_FakeRegisteredModel]:
        by_name: dict[str, dict[str, str]] = {}
        for (name, alias), mv in self._versions.items():
            by_name.setdefault(name, {})[alias] = mv.version
        return [_FakeRegisteredModel(name=n, aliases=a) for n, a in by_name.items()]


class _DummyPyModel(mlflow.pyfunc.PythonModel):
    def predict(
        self,
        context: Any,
        model_input: Any,
        params: dict[str, Any] | None = None,
    ) -> Any:
        del context, params
        return [0.42 for _ in range(len(model_input))]


@pytest.mark.unit
def test_model_loader_refuses_feature_set_version_mismatch() -> None:
    """Loader must refuse to load when model feature_set_version != running version."""
    fake_client = _FakeMlflowClient(
        versions={
            (
                "lgbm_ranker",
                "production",
            ): _FakeModelVersion(
                name="lgbm_ranker",
                version="3",
                run_id="run-bad",
                tags={"feature_set_version": "2", "train_start": "2016-01-01"},
            ),
            (
                "hmm_regime",
                "production",
            ): _FakeModelVersion(
                name="hmm_regime",
                version="1",
                run_id="run-good",
                tags={"feature_set_version": "1", "train_start": "2016-01-01"},
            ),
        }
    )
    loaded_uris: list[str] = []

    def _fake_loader(uri: str) -> str:
        loaded_uris.append(uri)
        return f"loaded:{uri}"

    loader = ModelRegistryLoader(
        tracking_uri="http://fake-mlflow:5000",
        running_feature_set_version=1,
        client=fake_client,
        pyfunc_loader=_fake_loader,
    )

    # Direct load of mismatched model raises FeatureSetVersionMismatchError BEFORE artifact fetch
    with pytest.raises(FeatureSetVersionMismatchError) as exc_info:
        loader.load_model("lgbm_ranker")
    assert exc_info.value.model_feature_set_version == 2
    assert exc_info.value.running_feature_set_version == 1
    assert "models:/lgbm_ranker@production" not in loaded_uris

    # Reload all loads matching model and rejects mismatched model cleanly
    res = loader.reload_all()
    assert "hmm_regime" in res.loaded
    assert "lgbm_ranker" not in res.loaded
    assert "lgbm_ranker" in res.rejected
    assert "feature_set_version=2" in res.rejected["lgbm_ranker"]
    assert loaded_uris == ["models:/hmm_regime@production"]


@pytest.mark.unit
def test_fastapi_models_endpoints_and_strict_mismatch_409() -> None:
    """Verify GET /models and POST /models/reload report loaded/rejected and 409 on strict."""
    fake_client = _FakeMlflowClient(
        versions={
            (
                "good_model",
                "production",
            ): _FakeModelVersion(
                name="good_model",
                version="1",
                run_id="r1",
                tags={"feature_set_version": "1", "train_end": "2024-12-31"},
            ),
            (
                "stale_model",
                "production",
            ): _FakeModelVersion(
                name="stale_model",
                version="4",
                run_id="r4",
                tags={"feature_set_version": "99"},
            ),
        }
    )
    loader = ModelRegistryLoader(
        tracking_uri="http://fake:5000",
        running_feature_set_version=1,
        client=fake_client,
        pyfunc_loader=lambda uri: {"uri": uri},
    )
    app = create_app(
        settings=EngineSettings(feature_set_version=1),
        db_health_check=lambda: True,
        model_loader=loader,
        load_models_on_startup=True,
    )
    with TestClient(app) as client:
        r_get = client.get("/models")
        assert r_get.status_code == 200
        body = r_get.json()
        assert body["running_feature_set_version"] == 1
        assert [m["name"] for m in body["loaded"]] == ["good_model"]
        assert "stale_model" in body["rejected"]

        r_strict = client.post("/models/reload", json={"models": ["stale_model"], "strict": True})
        assert r_strict.status_code == 409
        assert "Refusing to load" in r_strict.json()["detail"]

        r_ok = client.post("/models/reload", json={"models": ["good_model"], "strict": True})
        assert r_ok.status_code == 200
        assert any(m["name"] == "good_model" for m in r_ok.json()["loaded"])


@pytest.mark.unit
def test_log_model_with_metadata_local_file_store(tmp_path: Path) -> None:
    """Verify helper logs run tags, params, metrics, model card, and pyfunc artifact."""
    tracking_uri = (tmp_path / "mlruns").resolve().as_uri()
    card = tmp_path / "dummy_card.md"
    card.write_text("# Dummy Model Card\n", encoding="utf-8")

    info = log_model_with_metadata(
        _DummyPyModel(),
        feature_set_version=1,
        train_range=(date(2016, 1, 1), date(2024, 12, 31)),
        metrics={"mean_ic": 0.042, "sharpe": 0.85},
        model_card_path=card,
        model_name="dummy_unit_model",
        registered_model_name=None,
        params={"seed": 42},
        experiment_name="unit-test-m7",
        tracking_uri=tracking_uri,
        git_hash="abc1234",
    )
    assert info.feature_set_version == 1
    assert info.train_start == "2016-01-01"
    assert info.train_end == "2024-12-31"
    loaded = mlflow.pyfunc.load_model(info.model_uri)
    assert loaded.predict([1, 2, 3]) == [0.42, 0.42, 0.42]


@pytest.mark.integration
def test_log_and_reload_against_live_mlflow_server(tmp_path: Path) -> None:
    """End-to-end MLflow helper + loader against Docker MLflow server (http://localhost:5000)."""
    import httpx

    tracking_uri = "http://localhost:5000"
    try:
        r = httpx.get(f"{tracking_uri}/health", timeout=2.0)
        if r.status_code != 200:
            pytest.skip("MLflow server not healthy on localhost:5000")
    except Exception:
        pytest.skip("MLflow server not reachable on localhost:5000")

    card = tmp_path / "live_card.md"
    card.write_text("# Live Test Card\n", encoding="utf-8")
    reg_name = "test_m7_version_guard_model"

    info = log_model_with_metadata(
        _DummyPyModel(),
        feature_set_version=1,
        train_range=(date(2016, 1, 1), date(2024, 12, 31)),
        metrics={"mean_ic": 0.05},
        model_card_path=card,
        model_name=reg_name,
        registered_model_name=reg_name,
        params={"seed": 42},
        experiment_name="integration-test-m7",
        tracking_uri=tracking_uri,
        promote_alias="production",
        git_hash="test123",
    )
    assert info.model_version is not None
    assert info.alias == "production"

    loader_v1 = ModelRegistryLoader(tracking_uri=tracking_uri, running_feature_set_version=1)
    loaded = loader_v1.load_model(reg_name)
    assert loaded.feature_set_version == 1
    assert loaded.model.predict([1, 2]) == [0.42, 0.42]

    loader_v2 = ModelRegistryLoader(tracking_uri=tracking_uri, running_feature_set_version=2)
    with pytest.raises(FeatureSetVersionMismatchError):
        loader_v2.load_model(reg_name)

    # Clean up test registered model so production registry stays tidy
    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    client.delete_registered_model(reg_name)
