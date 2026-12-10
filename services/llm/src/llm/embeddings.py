"""Document embedding client and pgvector persistence (near-dup & lazy_prices)."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence

import httpx
import numpy as np
from sqlalchemy import Engine

from common.db import create_session_factory, session_scope
from common.repositories import EmbeddingRecord, upsert_embeddings
from llm.settings import LLMSettings

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


def cosine_similarity(
    vec_a: Sequence[float] | np.ndarray, vec_b: Sequence[float] | np.ndarray
) -> float:
    """Compute cosine similarity between two numeric vectors in ``[-1, 1]``."""
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    if a.size == 0 or b.size == 0 or a.shape != b.shape:
        return 0.0
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(a, b) / (norm_a * norm_b), -1.0, 1.0))


def local_hashing_embedding(text: str, *, dim: int = 1536) -> list[float]:
    """Deterministic zero-cost signed-hashing TF-log embedding of exact length ``dim``.

    Uses unigrams + word bigrams hashed via BLAKE2b into signed feature buckets, then
    L2-normalizes to unit length so pgvector ``vector_cosine_ops`` gives exact cosine
    similarity for near-duplicate detection and 10-K YoY similarity.
    """
    vec = np.zeros(dim, dtype=np.float64)
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return vec.tolist()

    counts: dict[str, int] = {}
    for tok in tokens:
        counts[tok] = counts.get(tok, 0) + 1
    for i in range(len(tokens) - 1):
        bg = f"{tokens[i]}_{tokens[i + 1]}"
        counts[bg] = counts.get(bg, 0) + 1

    for feat, cnt in counts.items():
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        bucket = val % dim
        sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
        vec[bucket] += sign * (1.0 + math.log(float(cnt)))

    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec /= norm
    return [float(x) for x in vec.tolist()]


def _fit_dimension(raw_vec: Sequence[float], dim: int) -> list[float]:
    arr = np.asarray(raw_vec, dtype=np.float64)
    if arr.size < dim:
        out = np.zeros(dim, dtype=np.float64)
        out[: arr.size] = arr
    elif arr.size > dim:
        out = arr[:dim]
    else:
        out = arr
    norm = float(np.linalg.norm(out))
    if norm > 1e-12:
        out = out / norm
    return [float(x) for x in out.tolist()]


class EmbeddingClient:
    """Embedding provider (local_hashing, openai, azure_openai, ollama)."""

    def __init__(
        self,
        settings: LLMSettings | None = None,
        *,
        backend: str | None = None,
        model_name: str | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings or LLMSettings()
        self.backend = (backend or self.settings.llm_embedding_backend).strip().lower()
        self.dim = int(self.settings.embedding_dim)
        if model_name and model_name.strip():
            self.model_name = model_name.strip()
        elif self.settings.embedding_model.strip():
            self.model_name = self.settings.embedding_model.strip()
        elif self.backend == "local_hashing":
            self.model_name = "local_hashing_v1"
        elif self.backend == "ollama":
            self.model_name = "nomic-embed-text"
        else:
            self.model_name = "text-embedding-3-small"
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=30.0)

    def close(self) -> None:
        """Close the owned HTTP client."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> EmbeddingClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of texts into L2-normalized vectors of length ``self.dim``."""
        if not texts:
            return []
        if self.backend == "local_hashing":
            return [local_hashing_embedding(t, dim=self.dim) for t in texts]
        if self.backend == "openai":
            return self._embed_openai(texts)
        if self.backend == "azure_openai":
            return self._embed_azure_openai(texts)
        if self.backend == "ollama":
            return self._embed_ollama(texts)
        raise ValueError(f"Unsupported embedding backend: {self.backend}")

    def embed_one(self, text: str) -> list[float]:
        """Embed a single text string."""
        return self.embed_texts([text])[0]

    def _embed_openai(self, texts: Sequence[str]) -> list[list[float]]:
        api_key = self.settings.llm_api_key.strip()
        if not api_key:
            return [local_hashing_embedding(t, dim=self.dim) for t in texts]
        url = f"{self.settings.llm_openai_base_url.rstrip('/')}/embeddings"
        resp = self._client.post(
            url,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"model": self.model_name, "input": [t[:8000] for t in texts]},
        )
        resp.raise_for_status()
        items = sorted(resp.json().get("data", []), key=lambda x: int(x.get("index", 0)))
        return [_fit_dimension(item["embedding"], self.dim) for item in items]

    def _embed_azure_openai(self, texts: Sequence[str]) -> list[list[float]]:
        api_key = self.settings.llm_api_key.strip()
        endpoint = self.settings.llm_azure_endpoint.strip().rstrip("/")
        if not api_key or not endpoint:
            return [local_hashing_embedding(t, dim=self.dim) for t in texts]
        url = (
            f"{endpoint}/openai/deployments/{self.model_name}/embeddings"
            f"?api-version={self.settings.llm_azure_api_version}"
        )
        resp = self._client.post(
            url,
            headers={"api-key": api_key, "Content-Type": "application/json"},
            json={"input": [t[:8000] for t in texts]},
        )
        resp.raise_for_status()
        items = sorted(resp.json().get("data", []), key=lambda x: int(x.get("index", 0)))
        return [_fit_dimension(item["embedding"], self.dim) for item in items]

    def _embed_ollama(self, texts: Sequence[str]) -> list[list[float]]:
        base = self.settings.llm_small_model_endpoint.rstrip("/")
        out: list[list[float]] = []
        for t in texts:
            resp = self._client.post(
                f"{base}/api/embeddings",
                json={"model": self.model_name, "prompt": t[:8000]},
            )
            resp.raise_for_status()
            out.append(_fit_dimension(resp.json()["embedding"], self.dim))
        return out


def persist_document_embeddings(
    engine: Engine,
    doc_ids_and_texts: Sequence[tuple[int, str]],
    *,
    embedder: EmbeddingClient | None = None,
    batch_size: int = 64,
) -> int:
    """Compute and idempotently upsert embeddings into ``embeddings``."""
    if not doc_ids_and_texts:
        return 0
    client = embedder or EmbeddingClient()
    owns = embedder is None
    session_factory = create_session_factory(engine)
    total = 0
    try:
        for i in range(0, len(doc_ids_and_texts), batch_size):
            batch = doc_ids_and_texts[i : i + batch_size]
            vecs = client.embed_texts([txt for _, txt in batch])
            records = [
                EmbeddingRecord(
                    document_id=doc_id,
                    model=client.model_name,
                    embedding=vec,
                )
                for (doc_id, _), vec in zip(batch, vecs, strict=True)
            ]
            with session_scope(session_factory) as session:
                total += upsert_embeddings(session, records)
    finally:
        if owns:
            client.close()
    return total
