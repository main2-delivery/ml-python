"""재학습 (DUDU-116 노트북 07, V30): 트리 추가 학습 → 같은 검증 구간 비교 → 통과하면 그 source 만 교체·저장."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from secrets import token_hex

from app.domains.cooking import model_store, router
from app.domains.cooking.evaluation import Scores
from app.domains.cooking.online_retraining import OnlineRetrainer, promotable
from app.domains.cooking.predictor import ModelManager
from app.domains.cooking.schemas import RetrainRequest, RetrainSample
from app.domains.cooking.service import CookingService
from eval.cooking.local_server import create_app


def samples(pair, order, count, drift, seed):
    """평소보다 drift 분 느려진 가게: 지금 모델 예측 + drift + 잡음."""
    rng = np.random.default_rng(seed)
    base = order.to_dict("records")[0]
    rows = []
    for _ in range(count):
        f = dict(base)
        f["cooking_order_count"] = int(rng.integers(0, 9))
        f["total_quantity"] = int(rng.integers(1, 6))
        f["recent_order_count_10m"] = float(f["cooking_order_count"] + rng.integers(0, 4))
        rows.append(f)
    frame = pd.DataFrame(rows).astype({"category_id": int})
    p50 = pair.predict(frame)[:, 0]
    actual = np.clip(p50 + drift + rng.normal(0, 1.5, count), 1, 200)
    floats = {"recent_order_count_10m", "store_median_30", "store_p75_30", "category_median_100"}
    for r in rows:
        for k in r:
            r[k] = float(r[k]) if k in floats else int(r[k])
    return [RetrainSample(features=r, actual_minutes=float(a)) for r, a in zip(rows, actual)]


@pytest.fixture
def service(pair):
    return CookingService(ModelManager(pair))


def test_promote_when_store_got_slower(pair, order, service, tmp_path):
    saved = []
    retrainer = OnlineRetrainer(service.managers, save=lambda p, s: saved.append((p.version, s)))
    request = RetrainRequest(source="demo", train=samples(pair, order, 40, 8, 1), gate=samples(pair, order, 15, 8, 2))

    result = retrainer.retrain(request)

    assert result.promoted and result.new.mae < result.old.mae and result.new.pinball < result.old.pinball
    assert result.base_version == "original" and result.version.startswith("demo-")
    assert service.managers["demo"].current().version == result.version
    assert len(service.managers["demo"].current().residuals) == 1
    assert service.managers["real"].current().version == "original"     # 시연 데이터가 실제 모델은 안 바꿈
    assert saved == [(result.version, "demo")]


def test_keep_when_not_better():
    old = Scores(mae=5.0, pinball=2.0, coverage=0.74)
    assert not promotable(old, Scores(mae=4.99, pinball=1.999, coverage=0.75))   # 평균 개선 0.5% 미만
    assert not promotable(old, Scores(mae=4.0, pinball=2.1, coverage=0.75))      # Pinball 악화
    assert not promotable(old, Scores(mae=4.0, pinball=1.5, coverage=0.95))      # 완료율이 75%에서 멀어짐
    assert promotable(old, Scores(mae=4.5, pinball=1.8, coverage=0.67))   # 65~85% 안이면 허용


def test_save_and_restore(pair, order, service, tmp_path):
    retrainer = OnlineRetrainer(service.managers, save=lambda p, s: model_store.save(p, s, tmp_path))
    result = retrainer.retrain(RetrainRequest(source="demo", train=samples(pair, order, 40, 8, 3),
                                              gate=samples(pair, order, 15, 8, 4)))
    assert result.promoted

    restored = model_store.load_active("demo", pair, tmp_path)
    assert restored.version == result.version and len(restored.residuals) == 1
    sample = pd.DataFrame([s.features.model_dump() for s in samples(pair, order, 3, 0, 9)])
    assert np.allclose(restored.predict(sample), service.managers["demo"].current().predict(sample))
    assert model_store.load_active("real", pair, tmp_path) is pair     # 저장본 없으면 원본
    (tmp_path / f"{result.version}_r0_p75.txt").write_text("", encoding="utf-8")
    assert model_store.load_active("demo", pair, tmp_path) is pair     # 깨졌으면 원본


def test_request_limits(pair, order):
    good = samples(pair, order, 10, 0, 5)
    with pytest.raises(ValueError):
        RetrainRequest(source="demo", train=good[:9], gate=good[:5])     # 학습 10건 미만
    with pytest.raises(ValueError):
        RetrainRequest(source="other", train=good, gate=good[:5])


def test_api(pair, order, monkeypatch, tmp_path):
    monkeypatch.setenv("COOKING_MODEL_STORE", str(tmp_path))
    router._load_service.cache_clear()
    router._load_retrainer.cache_clear()
    key = token_hex(16)
    with TestClient(create_app(key), headers={"X-Internal-Api-Key": key}) as client:
        body = dict(source="demo",
                    train=[s.model_dump() for s in samples(pair, order, 40, 8, 6)],
                    gate=[s.model_dump() for s in samples(pair, order, 15, 8, 7)])
        result = client.post("/cooking/retrain", json=body).json()
        assert result["promoted"]
        status = client.get("/cooking/model/status").json()
        versions = {s["source"]: s["version"] for s in status["sources"]}
        assert versions == {"real": "original", "demo": result["version"]}
        assert client.post("/cooking/retrain", json=dict(body, train=body["train"][:3])).status_code == 422
    router._load_service.cache_clear()
    router._load_retrainer.cache_clear()
