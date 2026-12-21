"""Load demo inventory and knowledge, then embed documents."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from app.models.schemas import InventoryRecord, KnowledgeDocument
from app.rag.embeddings import EmbeddingClient
from app.rag.store import InventoryStore

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_seed_inventory() -> list[InventoryRecord]:
    payload = json.loads((DATA_DIR / "inventory.json").read_text(encoding="utf-8"))
    return [InventoryRecord.model_validate(item) for item in payload]


def load_seed_knowledge() -> list[KnowledgeDocument]:
    payload = json.loads((DATA_DIR / "knowledge.json").read_text(encoding="utf-8"))
    return [KnowledgeDocument.model_validate(item) for item in payload]


async def seed_store(store: InventoryStore, embeddings: EmbeddingClient) -> int:
    records = load_seed_inventory()
    knowledge = load_seed_knowledge()
    await store.replace_inventory(records)
    await store.replace_knowledge(knowledge)

    documents = await store.list_documents()
    texts = [document.text for document in documents]
    vectors = await embeddings.embed_documents(texts)
    await store.set_embeddings(
        {document.doc_id: vector for document, vector in zip(documents, vectors, strict=True)}
    )
    logger.info(
        "seeded inventory store",
        extra={"inventory_count": len(records), "knowledge_count": len(knowledge)},
    )
    return len(records)
