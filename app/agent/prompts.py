"""Prompt construction for Gemini ranking."""

from __future__ import annotations

import json
from pathlib import Path

from app.models.schemas import DiscoveryRequest, InventoryRecord
from app.rag.retrieval import RetrievedChunk

PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"
MAX_DESCRIPTION_CHARS = 400
MAX_CHUNK_CHARS = 500


def load_ranking_system_prompt() -> str:
    return (PROMPT_DIR / "ranking_system.md").read_text(encoding="utf-8").strip()


def build_ranking_prompt(
    request: DiscoveryRequest,
    candidates: list[InventoryRecord],
    chunks: list[RetrievedChunk],
) -> str:
    """Build a bounded ranking prompt from the request, candidates, and retrieved notes."""
    candidate_payload = [
        {
            "id": record.id,
            "name": record.name,
            "inventory_type": record.inventory_type,
            "publisher": record.publisher,
            "geos": record.geos,
            "demos": record.demos,
            "interests": record.interests,
            "floor_cpm": record.floor_cpm,
            "estimated_impressions": record.estimated_impressions,
            "estimated_cost": record.estimated_cost,
            "available_from": record.available_from.isoformat(),
            "available_to": record.available_to.isoformat(),
            "brand_safety": record.brand_safety,
            "formats": record.formats,
            "description": _clip(record.description, MAX_DESCRIPTION_CHARS),
        }
        for record in candidates
    ]
    context_payload = [
        {
            "id": chunk.doc_id,
            "kind": chunk.kind,
            "score": chunk.score,
            "text": _clip(chunk.text, MAX_CHUNK_CHARS),
        }
        for chunk in chunks
    ]
    body = {
        "request": request.model_dump(mode="json"),
        "candidates": candidate_payload,
        "retrieved_context": context_payload,
    }
    return (
        "Rank the candidate inventory for this planning-time discovery request.\n"
        "Use the retrieved context only as supporting notes.\n"
        f"{json.dumps(body, indent=2)}"
    )


def _clip(text: str, limit: int) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3] + "..."
