"""Seed inventory into the configured store."""

from __future__ import annotations

import asyncio
import logging

from app.config import Settings
from app.logging_config import configure_logging
from app.rag.embeddings import build_embedding_client
from app.rag.seed import seed_store
from app.rag.store import build_store
from app.secrets import resolve_database_url

logger = logging.getLogger(__name__)


async def main() -> None:
    settings = Settings()
    configure_logging(settings.log_level)
    database_url = ""
    if settings.inventory_store == "postgres":
        database_url = await resolve_database_url(settings.database_url, settings.database_url_secret)
    store = build_store(settings, database_url)
    embeddings = build_embedding_client(settings)
    await store.connect()
    try:
        count = await seed_store(store, embeddings)
        logger.info("seed complete", extra={"inventory_count": count, "store": settings.inventory_store})
        print(f"Seeded {count} inventory records into the {settings.inventory_store} store.")
    finally:
        await store.close()


if __name__ == "__main__":
    asyncio.run(main())
