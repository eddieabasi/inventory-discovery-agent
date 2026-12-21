import pytest

from app.config import Settings
from app.main import create_app


@pytest.mark.asyncio
async def test_mcp_tools_cover_discovery_flow(discovery_payload):
    settings = Settings(
        _env_file=None,
        app_env="test",
        inventory_store="memory",
        gemini_provider="mock",
        embedding_provider="mock",
        seed_on_startup=True,
        log_level="WARNING",
    )
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        mcp = app.state.mcp
        tools = await mcp.list_tools()
        names = {tool.name for tool in tools}
        assert {"discover_inventory", "list_inventory", "get_inventory"} <= names

        listed = await mcp.call_tool("list_inventory", {})
        listed_text = listed.content[0].text
        assert "inv-ctv-sports-us" in listed_text

        result = await mcp.call_tool(
            "discover_inventory",
            {
                "query": discovery_payload["query"],
                "budget": discovery_payload["budget"],
                "max_floor_price": discovery_payload["max_floor_price"],
                "inventory_types": discovery_payload["inventory_types"],
                "geos": discovery_payload["targeting"]["geos"],
                "demos": discovery_payload["targeting"]["demos"],
                "interests": discovery_payload["targeting"]["interests"],
                "availability_start": discovery_payload["availability"]["start"],
                "availability_end": discovery_payload["availability"]["end"],
                "limit": discovery_payload["limit"],
            },
        )
        payload = result.content[0].text
        assert "inv-ctv-sports-us" in payload
        assert "opportunities" in payload
