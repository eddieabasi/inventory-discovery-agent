"""MCP tools for planning-time inventory discovery."""

from __future__ import annotations

from typing import Any

from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

from app.config import Settings
from app.models.schemas import AvailabilityWindow, DiscoveryRequest, Targeting
from app.runtime import Runtime


def build_mcp_server(settings: Settings) -> MCPServer:
    mcp = MCPServer(
        "inventory-discovery-agent",
        instructions=(
            "Planning-time advertising inventory discovery. "
            "Call discover_inventory with a brief, then inspect ranked opportunities."
        ),
    )

    @mcp.tool(
        name="discover_inventory",
        description=(
            "Discover and rank advertising inventory for a planning brief. "
            "Filters by budget, geo, demo, interest, inventory type, floor price, and flight dates."
        ),
    )
    async def discover_inventory(
        query: str,
        budget: float | None = None,
        max_floor_price: float | None = None,
        inventory_types: list[str] | None = None,
        geos: list[str] | None = None,
        demos: list[str] | None = None,
        interests: list[str] | None = None,
        availability_start: str | None = None,
        availability_end: str | None = None,
        limit: int = 5,
    ) -> dict[str, Any]:
        runtime = _runtime(mcp)
        availability = None
        if availability_start and availability_end:
            availability = AvailabilityWindow(start=availability_start, end=availability_end)
        request = DiscoveryRequest(
            query=query,
            budget=budget,
            max_floor_price=max_floor_price,
            inventory_types=inventory_types or [],
            targeting=Targeting(
                geos=geos or [],
                demos=demos or [],
                interests=interests or [],
            ),
            availability=availability,
            limit=limit,
        )
        response = await runtime.agent.discover(request)
        return response.model_dump(mode="json")

    @mcp.tool(name="list_inventory", description="List seeded inventory records.")
    async def list_inventory() -> dict[str, Any]:
        runtime = _runtime(mcp)
        records = await runtime.agent.list_inventory()
        return {"inventory": [record.model_dump(mode="json") for record in records]}

    @mcp.tool(name="get_inventory", description="Fetch one inventory record by id.")
    async def get_inventory(inventory_id: str) -> dict[str, Any]:
        runtime = _runtime(mcp)
        record = await runtime.agent.get_inventory(inventory_id)
        if record is None:
            return {"error": f"inventory {inventory_id} was not found"}
        return record.model_dump(mode="json")

    mcp.state_settings = settings  # type: ignore[attr-defined]
    return mcp


def mcp_http_app(mcp: MCPServer, settings: Settings):
    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=settings.allowed_hosts,
        allowed_origins=settings.allowed_origins,
    )
    return mcp.streamable_http_app(
        streamable_http_path="/mcp",
        transport_security=security,
    )


def bind_runtime(mcp: MCPServer, runtime: Runtime) -> None:
    mcp.runtime = runtime  # type: ignore[attr-defined]


def _runtime(mcp: MCPServer) -> Runtime:
    runtime = getattr(mcp, "runtime", None)
    if runtime is None:
        raise RuntimeError("MCP runtime is not bound")
    return runtime
