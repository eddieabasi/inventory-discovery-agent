from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.rag.seed import load_seed_inventory

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        app_env="test",
        inventory_store="memory",
        gemini_provider="mock",
        embedding_provider="mock",
        seed_on_startup=True,
        discovery_api_token="",
        log_level="WARNING",
    )


@pytest.fixture
def inventory():
    return load_seed_inventory()


@pytest.fixture
def discovery_payload() -> dict:
    return json.loads((FIXTURES / "discovery_request.json").read_text(encoding="utf-8"))


@pytest.fixture
def client(settings: Settings):
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client
