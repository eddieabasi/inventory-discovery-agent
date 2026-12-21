"""HTTP routes for discovery, health, and demo inventory."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app.models.schemas import (
    DiscoveryRequest,
    DiscoveryResponse,
    HealthResponse,
    InventoryRecord,
)
from app.rag.seed import seed_store
from app.runtime import Runtime

router = APIRouter()


def _runtime(request: Request) -> Runtime:
    runtime = getattr(request.app.state, "runtime", None)
    if runtime is None:
        raise HTTPException(status_code=503, detail="Service is starting")
    return runtime


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    runtime = getattr(request.app.state, "runtime", None)
    if runtime is None:
        return HealthResponse(
            status="starting",
            store="unknown",
            gemini="unknown",
            embeddings="unknown",
            inventory_count=0,
        )
    count = await runtime.store.inventory_count()
    return HealthResponse(
        status="ok",
        store=runtime.settings.inventory_store,
        gemini=runtime.ranking_model.name,
        embeddings=runtime.settings.embedding_provider,
        inventory_count=count,
    )


@router.post("/discover", response_model=DiscoveryResponse)
async def discover(payload: DiscoveryRequest, request: Request) -> DiscoveryResponse:
    runtime = _runtime(request)
    return await runtime.agent.discover(payload)


@router.get("/inventory", response_model=list[InventoryRecord])
async def list_inventory(request: Request) -> list[InventoryRecord]:
    runtime = _runtime(request)
    return await runtime.agent.list_inventory()


@router.get("/inventory/{inventory_id}", response_model=InventoryRecord)
async def get_inventory(inventory_id: str, request: Request) -> InventoryRecord:
    runtime = _runtime(request)
    record = await runtime.agent.get_inventory(inventory_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"inventory {inventory_id} was not found")
    return record


@router.post("/inventory/seed")
async def seed_inventory(request: Request) -> dict[str, int]:
    runtime = _runtime(request)
    count = await seed_store(runtime.store, runtime.embeddings)
    return {"seeded": count}
