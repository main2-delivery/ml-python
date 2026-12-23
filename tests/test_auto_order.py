"""자동 발주 API (DUDU-42). 요일 패턴이 있는 가짜 가게 데이터로 확인"""
from datetime import date, timedelta

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.domains.auto_order import service
from app.domains.auto_order.router import router
from app.domains.auto_order.schemas import PlanRequest

TODAY = date(2026, 6, 1)
WEEK = [1.0, 1.0, 1.0, 1.0, 1.2, 1.5, 1.4]          # 월~일 배수


def usage_series(days: int, base: float, seed: int, end: date = TODAY) -> list[float]:
    rng = np.random.default_rng(seed)
    start = end - timedelta(days=days)
    return [round(base * WEEK[(start + timedelta(days=i)).weekday()] * rng.lognormal(0, 0.08), 1) for i in range(days)]


def ingredient(iid: int, days: int, base: float, **kw) -> dict:
    d = dict(ingredientId=iid, usage=usage_series(days, base, iid), usageStart=(TODAY - timedelta(days=days)).isoformat(),
             stock=base * 2, incoming=0, safetyStock=base * 3, packQty=1000, horizonDays=7)
    d.update(kw)
    return d


def request(*ings, today=TODAY, closures=()) -> PlanRequest:
    return PlanRequest.model_validate(dict(storeId=77, today=today.isoformat(), closures=list(closures), ingredients=list(ings)))


@pytest.fixture(autouse=True)
def fresh_cache():
    service._today_models.clear()
    yield
    service._today_models.clear()


def test_young_store_uses_recent_average_and_pack_rounding():
    """가게 기록 8주 미만 → 모델 없이 쓴 만큼 시키기 (최근 14일 평균 × N)"""
    ing = ingredient(1, 30, 5000)
    r = service.plan(request(ing))
    p = r.ingredients[0]
    assert r.model_action == "none" and p.method == "recent"
    expected_daily = np.mean(ing["usage"][-14:])
    assert p.forecast_total == pytest.approx(expected_daily * 7, rel=1e-3)
    want = p.forecast_total + ing["safetyStock"] - ing["stock"]
    assert p.order_qty == pytest.approx(np.ceil(want / 1000) * 1000)
    assert p.pack_count == p.order_qty / 1000


def test_no_order_when_stock_covers_forecast():
    ing = ingredient(1, 30, 5000, stock=10 ** 7)
    p = service.plan(request(ing)).ingredients[0]
    assert p.order_qty == 0 and p.pack_count == 0


def test_old_store_trains_model_and_new_ingredient_waits():
    """가게 기록 1년 → LightGBM. 그 가게에 20일 전 등록한 재료는 기록이 min_history_days 가 될 때까지 쓴 만큼 시키기"""
    r = service.plan(request(ingredient(1, 365, 5000), ingredient(2, 365, 800), ingredient(3, 20, 300)))
    by = {p.ingredient_id: p for p in r.ingredients}
    assert r.model_action == "full" and r.model_trained_on == TODAY
    assert by[1].method == "model" and by[2].method == "model" and by[3].method == "recent"
    # 요일 패턴을 배웠으면 토·일 예측이 평일보다 큼
    daily = by[1].daily
    weekend = [daily[i] for i in range(7) if (TODAY + timedelta(days=i)).weekday() >= 5]
    weekday = [daily[i] for i in range(7) if (TODAY + timedelta(days=i)).weekday() < 4]
    assert np.mean(weekend) > np.mean(weekday) * 1.2


def test_retrain_from_scratch_each_day_and_reuse_within_day():
    """같은 날 다시 부르면 그날 모델을 재사용, 다음 날은 그날까지 전체로 새로 학습 (이어 붙이지 않음)"""
    ings = lambda today: [ingredient(i, 365, b, usageStart=(today - timedelta(days=365)).isoformat(),
                                     usage=usage_series(365, b, i, today)) for i, b in ((1, 5000), (2, 800))]
    first = service.plan(request(*ings(TODAY)))
    again = service.plan(request(*ings(TODAY)))
    assert first.model_action == "full" and again.model_action == "reuse"
    assert again.ingredients[0].daily == first.ingredients[0].daily
    nxt = TODAY + timedelta(days=1)
    r = service.plan(request(*ings(nxt), today=nxt))
    assert r.model_action == "full" and r.model_trained_on == nxt


def test_future_closure_lowers_forecast():
    """앞으로 잡힌 휴무일은 예측이 거의 0 (지난 휴무에서 배움)"""
    past = [dict(start=(TODAY - timedelta(days=k)).isoformat(), end=(TODAY - timedelta(days=k)).isoformat())
            for k in range(10, 360, 23)]
    future = dict(start=(TODAY + timedelta(days=2)).isoformat(), end=(TODAY + timedelta(days=2)).isoformat())
    ing = ingredient(1, 365, 5000)
    for c in past:                                    # 지난 휴무일 사용량은 0
        ing["usage"][365 - (TODAY - date.fromisoformat(c["start"])).days] = 0
    p = service.plan(request(ing, closures=past + [future])).ingredients[0]
    assert p.daily[2] < 0.3 * np.mean([p.daily[i] for i in (0, 1, 3)])


def test_plan_false_ingredient_is_training_only():
    r = service.plan(request(ingredient(1, 365, 5000), ingredient(2, 365, 800, plan=False)))
    assert [p.ingredient_id for p in r.ingredients] == [1]


def test_usage_must_end_yesterday():
    bad = ingredient(1, 30, 5000)
    bad["usage"] = bad["usage"][:-1]
    with pytest.raises(ValueError):
        request(bad)


def test_router_requires_internal_key():
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    body = request(ingredient(1, 30, 5000)).model_dump(mode="json", by_alias=True)
    assert client.post("/auto-order/plan", json=body).status_code == 401
    ok = client.post("/auto-order/plan", json=body, headers={"X-Internal-Api-Key": "local-internal-key"})
    assert ok.status_code == 200 and ok.json()["ingredients"][0]["method"] == "recent"
