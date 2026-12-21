"""Deterministic ranking used for pre-ranking and the mock Gemini provider."""

from __future__ import annotations

import logging
import re

from app.agent.filters import matched_criteria
from app.models.schemas import DiscoveryRequest, InventoryRecord, RankedOpportunity
from app.rag.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9]+")


def score_record(
    record: InventoryRecord,
    request: DiscoveryRequest,
    retrieval_score: float,
) -> float:
    targeting = request.targeting
    interest = _overlap_ratio(record.interests, targeting.interests)
    geo = _overlap_ratio(record.geos, targeting.geos) if targeting.geos else 1.0
    demo = _overlap_ratio(record.demos, targeting.demos)
    lexical = _lexical_score(request.query, record.document_text())
    price = _price_efficiency(record, request)

    score = (
        0.25 * interest
        + 0.15 * geo
        + 0.15 * demo
        + 0.25 * max(0.0, min(1.0, retrieval_score))
        + 0.10 * lexical
        + 0.10 * price
    )
    return round(score * 100, 2)


def rank_deterministically(
    records: list[InventoryRecord],
    request: DiscoveryRequest,
    retrieval_scores: dict[str, float],
) -> list[RankedOpportunity]:
    ranked: list[RankedOpportunity] = []
    for record in records:
        retrieval_score = retrieval_scores.get(record.id, 0.0)
        score = score_record(record, request, retrieval_score)
        explanation = explain_record(record, request, score, retrieval_score)
        ranked.append(
            RankedOpportunity(
                inventory=record,
                score=score,
                explanation=explanation,
                matched_criteria=matched_criteria(record, request),
                estimated_cost=record.estimated_cost,
                retrieval_score=retrieval_score,
            )
        )
    ranked.sort(key=lambda item: (item.score, -item.inventory.floor_cpm), reverse=True)
    for item in ranked:
        logger.info(
            "ranked inventory",
            extra={
                "inventory_id": item.inventory.id,
                "score": item.score,
                "retrieval_score": item.retrieval_score,
            },
        )
    return ranked


def explain_record(
    record: InventoryRecord,
    request: DiscoveryRequest,
    score: float,
    retrieval_score: float,
) -> str:
    bits = [
        f"{record.name} scored {score:.1f}",
        f"because it is {record.inventory_type} inventory from {record.publisher}",
    ]
    if request.targeting.interests:
        overlap = sorted(set(record.interests) & set(request.targeting.interests))
        if overlap:
            bits.append(f"with interest overlap on {', '.join(overlap)}")
    if request.targeting.geos:
        bits.append(f"available in {', '.join(record.geos)}")
    bits.append(
        f"floor CPM {record.floor_cpm} and estimated cost {record.estimated_cost}"
    )
    if retrieval_score:
        bits.append(f"retrieval relevance {retrieval_score:.2f}")
    bits.append(f"brand safety {record.brand_safety}")
    return "; ".join(bits) + "."


def retrieval_scores_for_inventory(chunks: list[RetrievedChunk]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for chunk in chunks:
        if chunk.inventory_id:
            scores[chunk.inventory_id] = max(scores.get(chunk.inventory_id, 0.0), chunk.score)
    return scores


def _overlap_ratio(values: list[str], requested: list[str]) -> float:
    if not requested:
        return 1.0
    if not values:
        return 0.0
    return len(set(values) & set(requested)) / len(set(requested))


def _lexical_score(query: str, document: str) -> float:
    query_tokens = set(_TOKEN.findall(query.lower()))
    if not query_tokens:
        return 0.0
    document_tokens = set(_TOKEN.findall(document.lower()))
    return len(query_tokens & document_tokens) / len(query_tokens)


def _price_efficiency(record: InventoryRecord, request: DiscoveryRequest) -> float:
    if request.max_floor_price:
        return max(0.0, 1.0 - (record.floor_cpm / request.max_floor_price) * 0.5)
    if request.budget:
        return max(0.0, 1.0 - (record.estimated_cost / request.budget) * 0.5)
    return 0.5
