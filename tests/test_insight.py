from app.core.config import get_settings
from app.domains.insight import rules
from app.domains.insight.schemas import InsightMetric, InsightRequest

HEADERS = {"X-Internal-Api-Key": "local-internal-key"}


def _request() -> InsightRequest:
    return InsightRequest(
        period="2026-12-23 (어제와 비교)",
        metrics=[
            InsightMetric(key="orders", label="주문 수", value=80, unit="건", previous=100),
            InsightMetric(key="reject_rate", label="주문 거절률", value=9, unit="%", previous=4, higher_is_better=False),
            InsightMetric(key="gmv", label="거래액", value=1_000_000, unit="원", previous=980_000),
            InsightMetric(key="churn_high_risk", label="이탈 위험 높음", value=42, unit="명", higher_is_better=False),
        ],
        notes=["결제 실패가 많음"],
    )


def test_rules_pick_worst_changes_then_churn():
    actions = rules.build(_request())
    assert len(actions) == 3
    assert actions[0].title == "주문 거절률 확인"      # 4% → 9% (125% 나빠짐)이 가장 큼
    assert actions[1].title == "주문 수 확인"          # 100 → 80 (20% 나빠짐)
    assert actions[2].title == "이탈 위험 고객 챙기기"
    assert "결제 실패" in actions[2].evidence


def test_rules_fill_up_to_three():
    request = InsightRequest(period="오늘", metrics=[InsightMetric(key="orders", label="주문 수", value=10)])
    assert len(rules.build(request)) == 3


def test_api_without_llm_key_uses_rules(client, monkeypatch):
    monkeypatch.setattr(get_settings(), "gemini_api_key", "")
    response = client.post("/insight/daily", json=_request().model_dump(), headers=HEADERS)
    assert response.status_code == 200
    body = response.json()
    assert body["source"] == "rules"
    assert len(body["actions"]) == 3
