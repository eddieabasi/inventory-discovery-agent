"""Fixture-based planning scenario for a US sports flight."""


def test_sports_planning_storyboard(client, discovery_payload):
    response = client.post("/discover", json=discovery_payload)
    assert response.status_code == 200
    body = response.json()

    opportunity_ids = [item["inventory"]["id"] for item in body["opportunities"]]
    filtered_ids = {item["inventory_id"] for item in body["filtered_out"]}

    assert "inv-ctv-sports-us" in opportunity_ids
    assert opportunity_ids[0] in {"inv-ctv-sports-us", "inv-video-sports-highlights-us"}
    assert "inv-ctv-premiere-us" in filtered_ids
    assert "inv-video-sports-br" in filtered_ids
    assert "inv-ctv-family-us" in filtered_ids
    assert "inv-display-holiday-us" in filtered_ids

    for item in body["opportunities"]:
        inventory = item["inventory"]
        assert inventory["inventory_type"] in discovery_payload["inventory_types"]
        assert "US" in inventory["geos"] or "CA" in inventory["geos"]
        assert item["estimated_cost"] <= discovery_payload["budget"]
        assert inventory["floor_cpm"] <= discovery_payload["max_floor_price"]
        assert "sports" in inventory["interests"] or "fitness" in inventory["interests"]
        assert item["explanation"]

    assert "filtered out" in body["retrieval_notes"]
