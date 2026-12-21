"""Inventory stores. Memory is the local default; Postgres is the Cloud SQL path."""

from __future__ import annotations

import json
import logging
from typing import Protocol

from app.config import Settings
from app.models.schemas import InventoryRecord, KnowledgeDocument

logger = logging.getLogger(__name__)


class StoredDocument:
    def __init__(
        self,
        doc_id: str,
        kind: str,
        text: str,
        embedding: list[float],
        inventory_id: str | None = None,
    ) -> None:
        self.doc_id = doc_id
        self.kind = kind
        self.text = text
        self.embedding = embedding
        self.inventory_id = inventory_id


class InventoryStore(Protocol):
    async def connect(self) -> None: ...

    async def close(self) -> None: ...

    async def replace_inventory(self, records: list[InventoryRecord]) -> None: ...

    async def replace_knowledge(self, documents: list[KnowledgeDocument]) -> None: ...

    async def set_embeddings(self, embeddings: dict[str, list[float]]) -> None: ...

    async def list_inventory(self) -> list[InventoryRecord]: ...

    async def get_inventory(self, inventory_id: str) -> InventoryRecord | None: ...

    async def list_documents(self) -> list[StoredDocument]: ...

    async def inventory_count(self) -> int: ...


class MemoryInventoryStore:
    def __init__(self) -> None:
        self._inventory: dict[str, InventoryRecord] = {}
        self._knowledge: dict[str, KnowledgeDocument] = {}
        self._embeddings: dict[str, list[float]] = {}

    async def connect(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def replace_inventory(self, records: list[InventoryRecord]) -> None:
        self._inventory = {record.id: record for record in records}

    async def replace_knowledge(self, documents: list[KnowledgeDocument]) -> None:
        self._knowledge = {document.id: document for document in documents}

    async def set_embeddings(self, embeddings: dict[str, list[float]]) -> None:
        self._embeddings.update(embeddings)

    async def list_inventory(self) -> list[InventoryRecord]:
        return list(self._inventory.values())

    async def get_inventory(self, inventory_id: str) -> InventoryRecord | None:
        return self._inventory.get(inventory_id)

    async def list_documents(self) -> list[StoredDocument]:
        documents: list[StoredDocument] = []
        for record in self._inventory.values():
            documents.append(
                StoredDocument(
                    doc_id=record.id,
                    kind="inventory",
                    text=record.document_text(),
                    embedding=self._embeddings.get(record.id, []),
                    inventory_id=record.id,
                )
            )
        for knowledge in self._knowledge.values():
            documents.append(
                StoredDocument(
                    doc_id=knowledge.id,
                    kind="knowledge",
                    text=knowledge.document_text(),
                    embedding=self._embeddings.get(knowledge.id, []),
                )
            )
        return documents

    async def inventory_count(self) -> int:
        return len(self._inventory)


class PostgresInventoryStore:
    """Cloud SQL / PostgreSQL store. Embeddings are JSON arrays; similarity runs in process.

    pgvector can replace the in-process cosine step later without changing the agent.
    """

    def __init__(self, database_url: str) -> None:
        self._database_url = normalize_database_url(database_url)
        self._pool = None

    async def connect(self) -> None:
        import asyncpg

        self._pool = await asyncpg.create_pool(self._database_url, min_size=1, max_size=5)
        async with self._pool.acquire() as connection:
            await connection.execute(
                """
                CREATE TABLE IF NOT EXISTS inventory (
                    id TEXT PRIMARY KEY,
                    payload JSONB NOT NULL,
                    document TEXT NOT NULL,
                    embedding JSONB
                )
                """
            )
            await connection.execute(
                """
                CREATE TABLE IF NOT EXISTS knowledge (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    body TEXT NOT NULL,
                    tags JSONB NOT NULL,
                    document TEXT NOT NULL,
                    embedding JSONB
                )
                """
            )
        logger.info("connected to postgres inventory store")

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    async def replace_inventory(self, records: list[InventoryRecord]) -> None:
        pool = self._require_pool()
        async with pool.acquire() as connection:
            async with connection.transaction():
                await connection.execute("DELETE FROM inventory")
                for record in records:
                    await connection.execute(
                        """
                        INSERT INTO inventory (id, payload, document, embedding)
                        VALUES ($1, $2::jsonb, $3, NULL)
                        """,
                        record.id,
                        record.model_dump_json(),
                        record.document_text(),
                    )

    async def replace_knowledge(self, documents: list[KnowledgeDocument]) -> None:
        pool = self._require_pool()
        async with pool.acquire() as connection:
            async with connection.transaction():
                await connection.execute("DELETE FROM knowledge")
                for document in documents:
                    await connection.execute(
                        """
                        INSERT INTO knowledge (id, title, body, tags, document, embedding)
                        VALUES ($1, $2, $3, $4::jsonb, $5, NULL)
                        """,
                        document.id,
                        document.title,
                        document.body,
                        json.dumps(document.tags),
                        document.document_text(),
                    )

    async def set_embeddings(self, embeddings: dict[str, list[float]]) -> None:
        pool = self._require_pool()
        async with pool.acquire() as connection:
            async with connection.transaction():
                for doc_id, vector in embeddings.items():
                    payload = json.dumps(vector)
                    updated = await connection.execute(
                        "UPDATE inventory SET embedding = $2::jsonb WHERE id = $1",
                        doc_id,
                        payload,
                    )
                    if updated == "UPDATE 0":
                        await connection.execute(
                            "UPDATE knowledge SET embedding = $2::jsonb WHERE id = $1",
                            doc_id,
                            payload,
                        )

    async def list_inventory(self) -> list[InventoryRecord]:
        pool = self._require_pool()
        async with pool.acquire() as connection:
            rows = await connection.fetch("SELECT payload FROM inventory ORDER BY id")
        return [InventoryRecord.model_validate(_as_dict(row["payload"])) for row in rows]

    async def get_inventory(self, inventory_id: str) -> InventoryRecord | None:
        pool = self._require_pool()
        async with pool.acquire() as connection:
            row = await connection.fetchrow(
                "SELECT payload FROM inventory WHERE id = $1",
                inventory_id,
            )
        if row is None:
            return None
        return InventoryRecord.model_validate(_as_dict(row["payload"]))

    async def list_documents(self) -> list[StoredDocument]:
        pool = self._require_pool()
        async with pool.acquire() as connection:
            inventory_rows = await connection.fetch(
                "SELECT id, document, embedding FROM inventory"
            )
            knowledge_rows = await connection.fetch(
                "SELECT id, document, embedding FROM knowledge"
            )
        documents = [
            StoredDocument(
                doc_id=row["id"],
                kind="inventory",
                text=row["document"],
                embedding=_as_vector(row["embedding"]),
                inventory_id=row["id"],
            )
            for row in inventory_rows
        ]
        documents.extend(
            StoredDocument(
                doc_id=row["id"],
                kind="knowledge",
                text=row["document"],
                embedding=_as_vector(row["embedding"]),
            )
            for row in knowledge_rows
        )
        return documents

    async def inventory_count(self) -> int:
        pool = self._require_pool()
        async with pool.acquire() as connection:
            value = await connection.fetchval("SELECT COUNT(*) FROM inventory")
        return int(value or 0)

    def _require_pool(self):
        if self._pool is None:
            raise RuntimeError("Postgres store is not connected")
        return self._pool


def normalize_database_url(database_url: str) -> str:
    """Accept SQLAlchemy-style URLs and Cloud SQL socket URLs."""
    url = database_url.strip()
    if url.startswith("postgresql+asyncpg://"):
        url = "postgresql://" + url.removeprefix("postgresql+asyncpg://")
    if url.startswith("postgres://"):
        url = "postgresql://" + url.removeprefix("postgres://")
    return url


def build_store(settings: Settings, database_url: str) -> InventoryStore:
    if settings.inventory_store == "postgres":
        if not database_url:
            raise ValueError("DATABASE_URL or DATABASE_URL_SECRET is required for the postgres store")
        return PostgresInventoryStore(database_url)
    return MemoryInventoryStore()


def _as_dict(payload: object) -> dict:
    if isinstance(payload, dict):
        return payload
    if isinstance(payload, str):
        return json.loads(payload)
    return json.loads(str(payload))


def _as_vector(payload: object) -> list[float]:
    if payload is None:
        return []
    if isinstance(payload, str):
        payload = json.loads(payload)
    if isinstance(payload, list):
        return [float(value) for value in payload]
    return []
