from types import SimpleNamespace

from app.domains.voice import agent

KEY = {"X-Internal-Api-Key": "local-internal-key"}
STORES = [{"storeId": 1, "storeName": "BBQ치킨 을지로입구점",
           "menus": [{"menuId": 101, "menuName": "황금올리브치킨"}, {"menuId": 102, "menuName": "콜라"}]}]


def no_llm(monkeypatch):
    # 테스트에서는 Gemini 를 부르지 않음 (.env 에 키가 있어도) → 규칙으로 동작
    monkeypatch.setattr(agent, "get_settings", lambda: SimpleNamespace(gemini_api_key=""))


def test_health(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "UP"}


def test_voice_parse_needs_internal_key(client):
    res = client.post("/voice/parse", json={"userId": 1, "text": "황금올리브 하나"})
    assert res.status_code == 401


def test_voice_parse_without_stores(client):
    res = client.post("/voice/parse", json={"userId": 1, "text": "황금올리브 하나"}, headers=KEY)
    assert res.status_code == 200
    assert res.json()["status"] == "NOT_UNDERSTOOD"


def test_voice_parse_proposal(client, monkeypatch):
    no_llm(monkeypatch)
    res = client.post("/voice/parse", headers=KEY,
                      json={"userId": 1, "text": "황올 두 마리랑 콜라", "storeId": 1, "stores": STORES})
    body = res.json()
    assert res.status_code == 200 and body["status"] == "PROPOSAL" and body["storeId"] == 1
    assert body["items"] == [{"menuId": 101, "quantity": 2}, {"menuId": 102, "quantity": 1}]
    assert body["source"] == "rules"


def test_voice_parse_rejects_empty_text(client):
    res = client.post("/voice/parse", json={"userId": 1, "text": ""}, headers=KEY)
    assert res.status_code == 422
