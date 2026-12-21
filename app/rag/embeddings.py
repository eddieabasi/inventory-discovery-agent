"""Embedding providers. Tests and local runs use the deterministic mock."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

from app.config import Settings

_TOKEN = re.compile(r"[a-z0-9]+")


class EmbeddingClient(Protocol):
    dimensions: int

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        ...

    async def embed_query(self, text: str) -> list[float]:
        ...


class MockEmbeddingClient:
    """Hashing bag-of-words embedding. No network, stable across runs."""

    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        tokens = _TOKEN.findall(text.lower())
        if not tokens:
            return vector
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        return _l2_normalize(vector)


class VertexEmbeddingClient:
    """Vertex AI text embeddings via the Google Gen AI SDK."""

    def __init__(self, settings: Settings) -> None:
        if not settings.google_cloud_project:
            raise ValueError("GOOGLE_CLOUD_PROJECT is required for Vertex embeddings")
        self.dimensions = settings.embedding_dimensions
        self._model = settings.embedding_model
        self._project = settings.google_cloud_project
        self._location = settings.google_cloud_location
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google import genai

            self._client = genai.Client(
                vertexai=True,
                project=self._project,
                location=self._location,
            )
        return self._client

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._embed(texts)

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self._embed([text])
        return vectors[0]

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        from google.genai import types

        client = self._get_client()
        response = await client.aio.models.embed_content(
            model=self._model,
            contents=texts,
            config=types.EmbedContentConfig(output_dimensionality=self.dimensions),
        )
        vectors: list[list[float]] = []
        for embedding in response.embeddings or []:
            values = list(embedding.values or [])
            vectors.append(_l2_normalize(values))
        if len(vectors) != len(texts):
            raise RuntimeError("Vertex embedding response size did not match the request")
        return vectors


def build_embedding_client(settings: Settings) -> EmbeddingClient:
    if settings.embedding_provider == "vertex":
        return VertexEmbeddingClient(settings)
    return MockEmbeddingClient(settings.embedding_dimensions)


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    return max(0.0, min(1.0, dot))


def _l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]
