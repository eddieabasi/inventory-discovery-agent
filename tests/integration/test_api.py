def test_health_reports_local_mocks(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["store"] == "memory"
    assert body["gemini"] == "mock-gemini"
    assert body["embeddings"] == "mock"
    assert body["inventory_count"] >= 10


def test_discover_returns_ranked_opportunities(client, discovery_payload):
    response = client.post("/discover", json=discovery_payload)
    assert response.status_code == 200
    body = response.json()
    assert body["query"] == discovery_payload["query"]
    assert body["model"] == "mock-gemini"
    assert 1 <= len(body["opportunities"]) <= discovery_payload["limit"]
    top = body["opportunities"][0]
    assert top["explanation"]
    assert top["inventory"]["id"]
    assert top["score"] >= body["opportunities"][-1]["score"]


def test_discover_rejects_invalid_payload(client):
    response = client.post("/discover", json={"query": "no"})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_list_and_get_inventory(client):
    listed = client.get("/inventory")
    assert listed.status_code == 200
    records = listed.json()
    assert any(item["id"] == "inv-ctv-sports-us" for item in records)

    found = client.get("/inventory/inv-ctv-sports-us")
    assert found.status_code == 200
    assert found.json()["publisher"] == "Northstar Sports Network"

    missing = client.get("/inventory/does-not-exist")
    assert missing.status_code == 404


def test_seed_endpoint_reloads_inventory(client):
    response = client.post("/inventory/seed")
    assert response.status_code == 200
    assert response.json()["seeded"] >= 10


def test_api_token_protects_discover(settings, discovery_payload):
    from fastapi.testclient import TestClient

    from app.main import create_app

    locked = settings.model_copy(update={"discovery_api_token": "test-token"})
    with TestClient(create_app(locked)) as client:
        denied = client.post("/discover", json=discovery_payload)
        assert denied.status_code == 401
        allowed = client.post(
            "/discover",
            json=discovery_payload,
            headers={"Authorization": "Bearer test-token"},
        )
        assert allowed.status_code == 200
        via_header = client.post(
            "/discover",
            json=discovery_payload,
            headers={"X-Api-Token": "test-token"},
        )
        assert via_header.status_code == 200
        health = client.get("/health")
        assert health.status_code == 200
