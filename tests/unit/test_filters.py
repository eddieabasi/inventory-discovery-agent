from datetime import date

from app.agent.filters import apply_filters, rejection_reasons
from app.models.schemas import AvailabilityWindow, DiscoveryRequest, Targeting


def _request(**overrides) -> DiscoveryRequest:
    payload = {
        "query": "US sports CTV",
        "budget": 15000,
        "max_floor_price": 30,
        "inventory_types": ["ctv", "video"],
        "targeting": Targeting(geos=["US"], demos=["25-34"], interests=["sports"]),
        "availability": AvailabilityWindow(start=date(2026, 2, 1), end=date(2026, 2, 28)),
        "limit": 5,
    }
    payload.update(overrides)
    return DiscoveryRequest(**payload)


def test_keeps_matching_sports_ctv(inventory):
    record = next(item for item in inventory if item.id == "inv-ctv-sports-us")
    assert rejection_reasons(record, _request()) == []


def test_rejects_budget_floor_geo_interest_and_window(inventory):
    by_id = {item.id: item for item in inventory}
    request = _request()

    premiere = rejection_reasons(by_id["inv-ctv-premiere-us"], request)
    assert any("budget" in reason or "floor" in reason for reason in premiere)

    brazil = rejection_reasons(by_id["inv-video-sports-br"], request)
    assert any("geo" in reason for reason in brazil)

    family = rejection_reasons(by_id["inv-ctv-family-us"], request)
    assert any("interest" in reason for reason in family)

    holiday = rejection_reasons(by_id["inv-display-holiday-us"], request)
    assert any("availability" in reason or "inventory type" in reason for reason in holiday)


def test_apply_filters_splits_kept_and_rejected(inventory):
    kept, rejected = apply_filters(inventory, _request())
    kept_ids = {item.id for item in kept}
    rejected_ids = {item.inventory_id for item in rejected}
    assert "inv-ctv-sports-us" in kept_ids
    assert "inv-video-sports-highlights-us" in kept_ids
    assert "inv-ctv-premiere-us" in rejected_ids
    assert "inv-video-sports-br" in rejected_ids
    assert kept_ids.isdisjoint(rejected_ids)
