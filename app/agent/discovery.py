"""Core discovery agent: filter, retrieve, reason, rank."""

from __future__ import annotations

import logging
import uuid

from app.agent.filters import apply_filters
from app.agent.gemini import RankingModel
from app.agent.prompts import build_ranking_prompt
from app.agent.ranking import rank_deterministically, retrieval_scores_for_inventory
from app.config import Settings
from app.models.schemas import DiscoveryRequest, DiscoveryResponse, InventoryRecord
from app.rag.embeddings import EmbeddingClient
from app.rag.retrieval import RetrievedChunk, hybrid_retrieve
from app.rag.store import InventoryStore

logger = logging.getLogger(__name__)


class DiscoveryAgent:
    def __init__(
        self,
        store: InventoryStore,
        embeddings: EmbeddingClient,
        ranking_model: RankingModel,
        settings: Settings,
    ) -> None:
        self._store = store
        self._embeddings = embeddings
        self._ranking_model = ranking_model
        self._settings = settings

    async def discover(self, request: DiscoveryRequest) -> DiscoveryResponse:
        request_id = str(uuid.uuid4())
        records = await self._store.list_inventory()
        kept, rejected = apply_filters(records, request)

        query_text = _retrieval_query(request)
        query_embedding = await self._embeddings.embed_query(query_text)
        documents = await self._store.list_documents()
        chunks = hybrid_retrieve(
            documents,
            query_text,
            query_embedding,
            top_k=self._settings.retrieval_top_k,
        )
        retrieval_scores = retrieval_scores_for_inventory(chunks)
        candidates = _select_candidates(
            kept,
            retrieval_scores,
            self._settings.max_ranking_candidates,
        )
        prompt = build_ranking_prompt(request, candidates, chunks)

        if candidates:
            ranked = await self._ranking_model.rank(request, candidates, chunks, prompt)
        else:
            ranked = []

        # Keep a deterministic order if the model returns an empty shortlist unexpectedly.
        if candidates and not ranked:
            ranked = rank_deterministically(candidates, request, retrieval_scores)

        limited = ranked[: request.limit]
        notes = _retrieval_notes(chunks, len(kept), len(rejected))
        logger.info(
            "discovery completed",
            extra={
                "request_id": request_id,
                "kept": len(kept),
                "rejected": len(rejected),
                "returned": len(limited),
                "model": self._ranking_model.name,
            },
        )
        return DiscoveryResponse(
            request_id=request_id,
            query=request.query,
            opportunities=limited,
            filtered_out=rejected,
            retrieval_notes=notes,
            model=self._ranking_model.name,
            candidate_count=len(candidates),
        )

    async def list_inventory(self) -> list[InventoryRecord]:
        return await self._store.list_inventory()

    async def get_inventory(self, inventory_id: str) -> InventoryRecord | None:
        return await self._store.get_inventory(inventory_id)


def _retrieval_query(request: DiscoveryRequest) -> str:
    parts = [request.query]
    parts.extend(request.inventory_types)
    parts.extend(request.targeting.geos)
    parts.extend(request.targeting.demos)
    parts.extend(request.targeting.interests)
    return " ".join(parts)


def _select_candidates(
    kept: list[InventoryRecord],
    retrieval_scores: dict[str, float],
    limit: int,
) -> list[InventoryRecord]:
    ordered = sorted(
        kept,
        key=lambda record: retrieval_scores.get(record.id, 0.0),
        reverse=True,
    )
    return ordered[:limit]


def _retrieval_notes(chunks: list[RetrievedChunk], kept: int, rejected: int) -> str:
    top = ", ".join(f"{chunk.doc_id}:{chunk.score:.2f}" for chunk in chunks[:3]) or "none"
    return (
        f"Retrieved {len(chunks)} chunks after filtering; "
        f"{kept} records kept and {rejected} filtered out. Top chunks: {top}."
    )
