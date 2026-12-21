from datetime import date

from app.agent.ranking import rank_deterministically, score_record
from app.models.schemas import AvailabilityWindow, DiscoveryRequest, Targeting


def _request() -> DiscoveryRequest:
    return DiscoveryRequest(
        query="US sports fans connected TV",
        budget=15000,
        max_floor_price=30,
        inventory_types=["ctv", "video"],
        targeting=Targeting(geos=["US"], demos=["25-34"], interests=["sports", "fitness"]),
        availability=AvailabilityWindow(start=date(2026, 2, 1), end=date(2026, 2, 28)),
    )


def test_sports_ctv_outscores_weaker_overlap(inventory):
    request = _request()
    sports = next(item for item in inventory if item.id == "inv-ctv-sports-us")
    highlights = next(item for item in inventory if item.id == "inv-video-sports-highlights-us")
    sports_score = score_record(sports, request, retrieval_score=0.8)
    highlights_score = score_record(highlights, request, retrieval_score=0.4)
    assert sports_score > highlights_score


def test_deterministic_ranking_orders_by_score(inventory):
    request = _request()
    candidates = [
        item
        for item in inventory
        if item.id in {"inv-ctv-sports-us", "inv-video-sports-highlights-us"}
    ]
    ranked = rank_deterministically(
        candidates,
        request,
        {"inv-ctv-sports-us": 0.9, "inv-video-sports-highlights-us": 0.5},
    )
    assert [item.inventory.id for item in ranked][0] == "inv-ctv-sports-us"
    assert ranked[0].explanation
    assert ranked[0].estimated_cost == ranked[0].inventory.estimated_cost
    assert ranked[0].score >= ranked[1].score
