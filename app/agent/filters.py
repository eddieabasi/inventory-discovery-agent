"""Hard constraint filters for inventory discovery."""

from __future__ import annotations

import logging

from app.models.schemas import DiscoveryRequest, FilteredItem, InventoryRecord

logger = logging.getLogger(__name__)


def apply_filters(
    records: list[InventoryRecord],
    request: DiscoveryRequest,
) -> tuple[list[InventoryRecord], list[FilteredItem]]:
    kept: list[InventoryRecord] = []
    rejected: list[FilteredItem] = []
    for record in records:
        reasons = rejection_reasons(record, request)
        if reasons:
            logger.info(
                "filtered inventory",
                extra={"inventory_id": record.id, "reasons": reasons},
            )
            rejected.append(FilteredItem(inventory_id=record.id, name=record.name, reasons=reasons))
        else:
            kept.append(record)
    return kept, rejected


def rejection_reasons(record: InventoryRecord, request: DiscoveryRequest) -> list[str]:
    reasons: list[str] = []

    if request.inventory_types and record.inventory_type not in request.inventory_types:
        reasons.append(
            f"inventory type {record.inventory_type} is outside {', '.join(request.inventory_types)}"
        )

    if request.max_floor_price is not None and record.floor_cpm > request.max_floor_price:
        reasons.append(
            f"floor CPM {record.floor_cpm} exceeds max floor price {request.max_floor_price}"
        )

    if request.budget is not None and record.estimated_cost > request.budget:
        reasons.append(
            f"estimated cost {record.estimated_cost} exceeds budget {request.budget}"
        )

    targeting = request.targeting
    if targeting.geos and not _geo_match(record.geos, targeting.geos):
        reasons.append(f"geo {', '.join(record.geos)} does not match {', '.join(targeting.geos)}")

    if targeting.demos and not set(record.demos) & set(targeting.demos):
        reasons.append("demo targeting does not overlap")

    if targeting.interests and not set(record.interests) & set(targeting.interests):
        reasons.append("interest targeting does not overlap")

    if request.availability is not None:
        window = request.availability
        if record.available_to < window.start or record.available_from > window.end:
            reasons.append("availability window does not overlap the requested flight")

    return reasons


def matched_criteria(record: InventoryRecord, request: DiscoveryRequest) -> list[str]:
    matched = [f"type {record.inventory_type}"]
    if request.budget is not None:
        matched.append(f"estimated cost {record.estimated_cost} within budget {request.budget}")
    if request.max_floor_price is not None:
        matched.append(f"floor CPM {record.floor_cpm} within {request.max_floor_price}")
    if request.targeting.geos:
        matched.append(f"geo overlap {', '.join(sorted(set(record.geos) & set(request.targeting.geos)) or record.geos)}")
    if request.targeting.demos:
        overlap = sorted(set(record.demos) & set(request.targeting.demos))
        matched.append(f"demo overlap {', '.join(overlap)}")
    if request.targeting.interests:
        overlap = sorted(set(record.interests) & set(request.targeting.interests))
        matched.append(f"interest overlap {', '.join(overlap)}")
    if request.availability is not None:
        matched.append("availability overlaps the requested flight")
    return matched


def _geo_match(record_geos: list[str], requested: list[str]) -> bool:
    if "GLOBAL" in record_geos:
        return True
    return bool(set(record_geos) & set(requested))
