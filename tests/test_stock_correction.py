"""실사 보정 API (DUDU-65). 시험 데이터 구간 표(eval/stock_correction/fixtures)로 확인"""
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.domains.stock_correction import model, service
from app.domains.stock_correction.router import router
from app.domains.stock_correction.schemas import FitRequest

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval" / "stock_correction"
DOMAIN = ROOT / "app" / "domains" / "stock_correction"
ORIGIN = datetime(2026, 1, 1, 21, 30)


def fixture(name: str) -> dict:
    return json.loads((EVAL / "fixtures" / f"{name}.json").read_text(encoding="utf-8"))


def ingredient_payload(fx: dict, ing: str) -> dict:
    """fixture 구간(일 번호) → API 요청(시각)"""
    data = fx["ingredients"][ing]
    at = lambda day: (ORIGIN + timedelta(days=day)).isoformat()
    return dict(ingredientId=int(ing), recipe={int(k): v for k, v in data["recipe"].items()},
                intervals=[dict(startAt=at(iv["start_day"]), endAt=at(iv["end_day"]), actualUsage=iv["actual"],
                                startStock=iv["start_stock"], endStock=iv["end_stock"],
                                sold={int(k): v for k, v in iv["sold"].items()}) for iv in data["intervals"]])


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()                       # main.py 등록 없이 라우터만 붙여서 확인
    app.include_router(router)
    return TestClient(app)


def test_model_and_params_same_as_notebook_export():
    # 서비스가 쓰는 model.py·params.json 이 노트북이 내보낸 파일과 같아야 함 (어긋나면 다시 복사)
    assert (DOMAIN / "model.py").read_text(encoding="utf-8") == (EVAL / "model.py").read_text(encoding="utf-8")
    assert json.loads((DOMAIN / "params.json").read_text(encoding="utf-8")) == json.loads((EVAL / "params.json").read_text(encoding="utf-8"))
    assert service.hp() == model.HP()


def test_service_matches_model_directly():
    fx = fixture("test_s2026_menu_overuse")
    req = FitRequest.model_validate(dict(storeId=1, ingredients=[ingredient_payload(fx, "2")]))
    out = service.fit(req).ingredients[0]
    data = fx["ingredients"]["2"]
    intervals = [dict(iv, sold={int(m): q for m, q in iv["sold"].items()}) for iv in data["intervals"]]   # JSON 키는 문자열
    direct = model.fit(intervals, {int(k): v for k, v in data["recipe"].items()}, now_day=intervals[-1]["end_day"])
    assert out.computed and out.interval_count == len(data["intervals"])
    for got, want in zip(out.menus, direct["menus"]):
        assert got.menu_id == want["menu_id"]
        assert got.k == pytest.approx(want["k"], abs=1e-9)
        assert got.suggest == want["suggest"]


def test_finds_latte_milk_overuse():
    # 정답: 카페 라떼(42528)만 우유 12% 더 → 라떼 k 가 다른 메뉴보다 확실히 큼
    fx = fixture("test_s2026_menu_overuse")
    out = service.fit(FitRequest.model_validate(dict(storeId=1, ingredients=[ingredient_payload(fx, "2")]))).ingredients[0]
    k = {m.menu_id: m.k for m in out.menus}
    assert k[42528] > 1.05
    assert all(abs(v - 1) < 0.05 for m, v in k.items() if m != 42528)


def test_too_few_intervals_not_computed():
    fx = fixture("test_s2026_normal")
    payload = ingredient_payload(fx, "2")
    payload["intervals"] = payload["intervals"][:2]
    out = service.fit(FitRequest.model_validate(dict(storeId=1, ingredients=[payload]))).ingredients[0]
    assert not out.computed and out.menus == []


def test_api_requires_internal_key(client):
    fx = fixture("test_s2026_normal")
    body = dict(storeId=1, ingredients=[ingredient_payload(fx, "7")])
    assert client.post("/stock-correction/fit", json=body).status_code == 401
    res = client.post("/stock-correction/fit", json=body, headers={"X-Internal-Api-Key": "local-internal-key"})
    assert res.status_code == 200
    got = res.json()
    assert got["modelVersion"] == 1
    menu = got["ingredients"][0]["menus"][0]
    assert set(menu) == {"menuId", "k", "sd", "recipeQty", "newQty", "suggest"}
