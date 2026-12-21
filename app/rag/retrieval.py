"""Hybrid retrieval: keyword overlap plus embedding similarity."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.rag.embeddings import cosine_similarity
from app.rag.store import StoredDocument

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "for",
    "to",
    "of",
    "in",
    "on",
    "with",
    "during",
    "from",
}


@dataclass(frozen=True)
class RetrievedChunk:
    doc_id: str
    kind: str
    text: str
    score: float
    inventory_id: str | None
    keyword_score: float
    vector_score: float


def hybrid_retrieve(
    documents: list[StoredDocument],
    query: str,
    query_embedding: list[float],
    top_k: int = 6,
) -> list[RetrievedChunk]:
    scored: list[RetrievedChunk] = []
    query_tokens = _tokens(query)
    for document in documents:
        keyword = keyword_score(query_tokens, _tokens(document.text))
        vector = cosine_similarity(query_embedding, document.embedding)
        score = (0.45 * keyword) + (0.55 * vector)
        scored.append(
            RetrievedChunk(
                doc_id=document.doc_id,
                kind=document.kind,
                text=document.text,
                score=round(score, 4),
                inventory_id=document.inventory_id,
                keyword_score=round(keyword, 4),
                vector_score=round(vector, 4),
            )
        )
    scored.sort(key=lambda chunk: chunk.score, reverse=True)
    return scored[: max(top_k, 0)]


def keyword_score(query_tokens: set[str], document_tokens: set[str]) -> float:
    if not query_tokens or not document_tokens:
        return 0.0
    overlap = query_tokens & document_tokens
    return len(overlap) / len(query_tokens)


def _tokens(text: str) -> set[str]:
    return {token for token in _TOKEN.findall(text.lower()) if token not in _STOP and len(token) > 1}
