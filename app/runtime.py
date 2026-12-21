"""Wire store, embeddings, and ranking model from settings."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from app.agent.discovery import DiscoveryAgent
from app.agent.gemini import RankingModel, build_ranking_model
from app.config import Settings
from app.rag.embeddings import EmbeddingClient, build_embedding_client
from app.rag.seed import seed_store
from app.rag.store import InventoryStore, build_store
from app.secrets import resolve_database_url

logger = logging.getLogger(__name__)


@dataclass
class Runtime:
    settings: Settings
    store: InventoryStore
    embeddings: EmbeddingClient
    ranking_model: RankingModel
    agent: DiscoveryAgent


async def build_runtime(
    settings: Settings,
    *,
    store: InventoryStore | None = None,
    embeddings: EmbeddingClient | None = None,
    ranking_model: RankingModel | None = None,
) -> Runtime:
    database_url = ""
    if settings.inventory_store == "postgres":
        database_url = await resolve_database_url(
            settings.database_url,
            settings.database_url_secret,
        )
    resolved_store = store or build_store(settings, database_url)
    resolved_embeddings = embeddings or build_embedding_client(settings)
    resolved_model = ranking_model or build_ranking_model(settings)
    await resolved_store.connect()
    if settings.seed_on_startup and await resolved_store.inventory_count() == 0:
        await seed_store(resolved_store, resolved_embeddings)
    agent = DiscoveryAgent(
        resolved_store,
        resolved_embeddings,
        resolved_model,
        settings,
    )
    logger.info(
        "runtime ready",
        extra={
            "store": settings.inventory_store,
            "gemini": resolved_model.name,
            "embeddings": settings.embedding_provider,
        },
    )
    return Runtime(
        settings=settings,
        store=resolved_store,
        embeddings=resolved_embeddings,
        ranking_model=resolved_model,
        agent=agent,
    )
