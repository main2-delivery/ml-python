KEY = {"X-Internal-Api-Key": "local-internal-key"}


def test_health(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "UP"}


def test_voice_parse_needs_internal_key(client):
    res = client.post("/voice/parse", json={"userId": 1, "text": "황금올리브 하나"})
    assert res.status_code == 401


def test_voice_parse_skeleton(client):
    res = client.post("/voice/parse", json={"userId": 1, "text": "황금올리브 하나"}, headers=KEY)
    assert res.status_code == 200
    assert res.json()["status"] == "NOT_UNDERSTOOD"


def test_voice_parse_rejects_empty_text(client):
    res = client.post("/voice/parse", json={"userId": 1, "text": ""}, headers=KEY)
    assert res.status_code == 422