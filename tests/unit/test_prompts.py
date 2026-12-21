from datetime import date

from app.agent.gemini import merge_model_rankings, parse_ranking_response
from app.agent.prompts import build_ranking_prompt, load_ranking_system_prompt
from app.agent.ranking import rank_deterministically
from app.models.schemas import AvailabilityWindow, DiscoveryRequest, Targeting
from app.rag.retrieval import RetrievedChunk


def test_ranking_prompt_includes_constraints_and_candidate_ids(inventory):
    request = DiscoveryRequest(
        query="US sports CTV",
        budget=15000,
        max_floor_price=30,
        inventory_types=["ctv"],
        targeting=Targeting(geos=["US"], interests=["sports"]),
        availability=AvailabilityWindow(start=date(2026, 2, 1), end=date(2026, 2, 28)),
    )
    candidates = [item for item in inventory if item.id == "inv-ctv-sports-us"]
    chunks = [
        RetrievedChunk(
            doc_id="doc-ctv-sports",
            kind="knowledge",
            text="US sports fans are efficiently reached with connected TV.",
            score=0.8,
            inventory_id=None,
            keyword_score=0.7,
            vector_score=0.8,
        )
    ]
    prompt = build_ranking_prompt(request, candidates, chunks)
    system = load_ranking_system_prompt()

    assert "inv-ctv-sports-us" in prompt
    assert "15000" in prompt
    assert "doc-ctv-sports" in prompt
    assert "Never invent an inventory id" in system
    assert "inv-display-news-uk" not in prompt


def test_parse_and_merge_model_rankings_ignores_unknown_ids(inventory):
    request = DiscoveryRequest(query="sports inventory", inventory_types=["ctv", "video"])
    candidates = [
        item
        for item in inventory
        if item.id in {"inv-ctv-sports-us", "inv-video-sports-highlights-us"}
    ]
    fallback = {
        item.inventory.id: item
        for item in rank_deterministically(candidates, request, {})
    }
    parsed = parse_ranking_response(
        '{"rankings":[{"inventory_id":"inv-video-sports-highlights-us","score":91,"explanation":"Efficient sports video."},{"inventory_id":"invented","score":99,"explanation":"nope"}]}'
    )
    merged = merge_model_rankings(parsed, fallback)
    assert merged[0].inventory.id == "inv-video-sports-highlights-us"
    assert merged[0].score == 91
    assert {item.inventory.id for item in merged} == set(fallback)
