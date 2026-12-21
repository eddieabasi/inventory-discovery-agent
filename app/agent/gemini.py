"""Gemini ranking clients. The mock provider never calls Vertex AI."""

from __future__ import annotations

import json
import logging
import re
from typing import Protocol

from app.agent.prompts import load_ranking_system_prompt
from app.agent.ranking import rank_deterministically, retrieval_scores_for_inventory
from app.config import Settings
from app.models.schemas import DiscoveryRequest, InventoryRecord, RankedOpportunity
from app.rag.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


class RankingModel(Protocol):
    name: str

    async def rank(
        self,
        request: DiscoveryRequest,
        candidates: list[InventoryRecord],
        chunks: list[RetrievedChunk],
        prompt: str,
    ) -> list[RankedOpportunity]:
        ...


class MockRankingModel:
    """Deterministic stand-in for Gemini. Used by tests and local demos."""

    name = "mock-gemini"

    async def rank(
        self,
        request: DiscoveryRequest,
        candidates: list[InventoryRecord],
        chunks: list[RetrievedChunk],
        prompt: str,
    ) -> list[RankedOpportunity]:
        logger.info("mock gemini ranking", extra={"candidate_count": len(candidates)})
        return rank_deterministically(
            candidates,
            request,
            retrieval_scores_for_inventory(chunks),
        )


class VertexRankingModel:
    name: str

    def __init__(self, settings: Settings) -> None:
        if not settings.google_cloud_project:
            raise ValueError("GOOGLE_CLOUD_PROJECT is required for Vertex Gemini")
        self.name = settings.gemini_model
        self._settings = settings
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google import genai

            self._client = genai.Client(
                vertexai=True,
                project=self._settings.google_cloud_project,
                location=self._settings.google_cloud_location,
            )
        return self._client

    async def rank(
        self,
        request: DiscoveryRequest,
        candidates: list[InventoryRecord],
        chunks: list[RetrievedChunk],
        prompt: str,
    ) -> list[RankedOpportunity]:
        from google.genai import types

        client = self._get_client()
        response = await client.aio.models.generate_content(
            model=self._settings.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=load_ranking_system_prompt(),
                temperature=0.2,
                response_mime_type="application/json",
            ),
        )
        text = response.text or ""
        parsed = parse_ranking_response(text)
        fallback = {
            item.inventory.id: item
            for item in rank_deterministically(
                candidates,
                request,
                retrieval_scores_for_inventory(chunks),
            )
        }
        ranked = merge_model_rankings(parsed, fallback)
        if not ranked:
            logger.warning("gemini returned no usable rankings; using deterministic fallback")
            return list(fallback.values())
        return ranked


def parse_ranking_response(text: str) -> list[dict]:
    payload = text.strip()
    if not payload:
        return []
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        match = _JSON_BLOCK.search(payload)
        if not match:
            return []
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return []
    rankings = data.get("rankings", data if isinstance(data, list) else [])
    if not isinstance(rankings, list):
        return []
    cleaned: list[dict] = []
    for item in rankings:
        if isinstance(item, dict) and item.get("inventory_id"):
            cleaned.append(item)
    return cleaned


def merge_model_rankings(
    parsed: list[dict],
    fallback: dict[str, RankedOpportunity],
) -> list[RankedOpportunity]:
    merged: list[RankedOpportunity] = []
    seen: set[str] = set()
    for item in parsed:
        inventory_id = str(item["inventory_id"])
        base = fallback.get(inventory_id)
        if base is None or inventory_id in seen:
            continue
        score = _clamp_score(item.get("score"), base.score)
        explanation = str(item.get("explanation") or base.explanation)
        merged.append(base.model_copy(update={"score": score, "explanation": explanation}))
        seen.add(inventory_id)
    for inventory_id, base in fallback.items():
        if inventory_id not in seen:
            merged.append(base)
    return merged


def build_ranking_model(settings: Settings) -> RankingModel:
    if settings.gemini_provider == "vertex":
        return VertexRankingModel(settings)
    return MockRankingModel()


def _clamp_score(value: object, default: float) -> float:
    try:
        score = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return max(0.0, min(100.0, score))
