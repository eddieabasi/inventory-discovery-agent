import pytest

from app.rag.embeddings import MockEmbeddingClient, cosine_similarity
from app.rag.retrieval import hybrid_retrieve
from app.rag.seed import seed_store
from app.rag.store import MemoryInventoryStore


@pytest.mark.asyncio
async def test_hybrid_retrieval_prefers_sports_ctv_notes():
    store = MemoryInventoryStore()
    embeddings = MockEmbeddingClient(dimensions=256)
    await seed_store(store, embeddings)

    query = "US sports fans connected TV Q1 live games"
    query_vector = await embeddings.embed_query(query)
    chunks = hybrid_retrieve(await store.list_documents(), query, query_vector, top_k=5)

    assert chunks
    top_ids = [chunk.doc_id for chunk in chunks]
    assert "inv-ctv-sports-us" in top_ids or "doc-ctv-sports" in top_ids
    assert chunks[0].score >= chunks[-1].score


@pytest.mark.asyncio
async def test_mock_embeddings_are_deterministic_and_similar_for_related_text():
    client = MockEmbeddingClient(dimensions=64)
    first = await client.embed_query("connected tv sports fans")
    second = await client.embed_query("connected tv sports fans")
    related = await client.embed_query("live sports connected tv")
    unrelated = await client.embed_query("personal finance native articles germany")

    assert first == second
    assert cosine_similarity(first, related) > cosine_similarity(first, unrelated)
