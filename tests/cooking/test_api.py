from secrets import token_hex

import pytest
from fastapi.testclient import TestClient

from app.domains.cooking import router
from eval.cooking.local_server import create_app


@pytest.fixture
def client():
    key = token_hex(16)
    with TestClient(create_app(key), headers={"X-Internal-Api-Key": key}) as session:
        yield session


@pytest.mark.parametrize("path", ["/health", "/model/status", "/predict"])
def test_key_required(path):
    with TestClient(create_app(token_hex(16))) as session:
        method = "POST" if path == "/predict" else "GET"
        for headers in [{}, {"X-Internal-Api-Key": "wrong"}]:
            assert session.request(method, "/cooking" + path, headers=headers).status_code == 401


def test_status_and_cache(client):
    assert client.get("/cooking/health").json()["ready"]
    first = router.get_service()
    info = client.get("/cooking/model/status").json()
    assert info["trees"] == [293, 293] and info["alphas"] == [0.5, 0.75]
    assert len(info["features"]) == 26 and first is router.get_service()


@pytest.mark.parametrize("mode,minutes,decision", [
    ("normal", 15, "manual"), ("busy", 20, "auto_eligible"),
])
def test_predict(client, payload, mode, minutes, decision):
    response = client.post("/cooking/predict", json=dict(payload, mode=mode))
    assert response.status_code == 200
    result = response.json()
    assert (result["display_minutes"], result["decision"]) == (minutes, decision)
    assert result["unit"] == "virtual_minutes" and result["completion"] == "owner_button"
    assert round(result["raw_p50"], 2) == 15.42 and round(result["raw_p75"], 2) == 18.32


@pytest.mark.parametrize("name,bad", [
    ("hour", 24), ("category_id", 0), ("category_id", 15), ("category_id", True),
    ("is_weekend", 2), ("actual_cooking_minutes", 10), ("pending_order_count", -1),
])
def test_invalid_request(client, payload, name, bad):
    payload["features"][name] = bad
    assert client.post("/cooking/predict", json=payload).status_code == 422


def test_missing_field(client, payload):
    del payload["features"]["total_quantity"]
    assert client.post("/cooking/predict", json=payload).status_code == 422


def test_model_failure(client, monkeypatch):
    def fail():
        raise FileNotFoundError("missing model")

    monkeypatch.setattr(router, "_load_service", fail)
    response = client.get("/cooking/health")
    assert response.status_code == 503
    assert response.json() == {"detail": "COOKING_MODEL_UNAVAILABLE"}
