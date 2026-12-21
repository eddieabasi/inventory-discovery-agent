import pytest

from app.agent.gemini import MockRankingModel
from app.agent.prompts import build_ranking_prompt
from app.models.schemas import DiscoveryRequest
from app.rag.embeddings import MockEmbeddingClient
from app.rag.retrieval import hybrid_retrieve
from app.rag.seed import seed_store
from app.rag.store import MemoryInventoryStore


@pytest.mark.asyncio
async def test_mock_gemini_ranks_without_network(inventory):
    store = MemoryInventoryStore()
    embeddings = MockEmbeddingClient()
    await seed_store(store, embeddings)
    request = DiscoveryRequest(query="US sports connected TV", inventory_types=["ctv", "video"])
    candidates = [item for item in inventory if item.inventory_type in {"ctv", "video"}][:3]
    query_vector = await embeddings.embed_query(request.query)
    chunks = hybrid_retrieve(await store.list_documents(), request.query, query_vector, top_k=4)
    prompt = build_ranking_prompt(request, candidates, chunks)

    ranked = await MockRankingModel().rank(request, candidates, chunks, prompt)
    assert ranked
    assert ranked[0].explanation
    assert {item.inventory.id for item in ranked} == {item.id for item in candidates}
