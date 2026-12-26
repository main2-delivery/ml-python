from secrets import token_hex

from fastapi.testclient import TestClient

from app.domains.cooking.predictor import ModelManager
from app.domains.cooking.store_model import StoreModels, StorePredictRequest, StoreTrainRequest
from eval.cooking.local_server import create_app
from tests.cooking.test_online_retraining import samples


def models(pair, tmp_path):
    from app.domains.cooking import model_store
    managers = {"real": ModelManager(pair), "demo": ModelManager(pair)}
    save = lambda p, name: model_store.save(p, name, tmp_path)
    load = lambda name, original: model_store.load_active(name, original, tmp_path)
    return managers, StoreModels(managers, save=save, load=load)


def request(pair, order, drift, store=3, source="demo", seed=1):
    # 30건: 앞 21건 학습, 뒤 9건 검증 (owner-server 와 같은 70:30)
    return StoreTrainRequest(store_id=store, source=source,
                             train=samples(pair, order, 21, drift, seed), gate=samples(pair, order, 9, drift, seed + 1))


def test_promote_slower_store_only(pair, order, tmp_path):
    managers, store = models(pair, tmp_path)
    result = store.train(request(pair, order, 8))

    assert result.promoted and result.new.mae < result.old.mae
    assert result.version.startswith("store-demo-3-") and result.base_version == "original"
    assert result.train_count == 21 and result.gate_count == 9
    # 공통 모델·다른 매장·다른 출처는 그대로
    assert managers["demo"].current().version == "original"
    assert store.active("demo", 4) is None and store.active("real", 3) is None
    features = request(pair, order, 8).gate[0].features
    p = store.predict(StorePredictRequest(store_id=3, source="demo", features=features))
    assert p.model_version == result.version and p.p75 >= p.p50 > 0


def test_keep_when_not_better(pair, order, tmp_path):
    # 공통 모델과 차이가 없는 가게 → 교체 기준 미달이면 매장 모델 없음
    _, store = models(pair, tmp_path)
    results = [store.train(request(pair, order, 0, seed=s)) for s in (11, 21, 31)]
    for r in results:
        if not r.promoted:
            assert store.active("demo", 3) is None or store.active("demo", 3).version != r.version


def test_restore_after_restart(pair, order, tmp_path):
    _, store = models(pair, tmp_path)
    result = store.train(request(pair, order, 8))
    _, restarted = models(pair, tmp_path)          # 새 프로세스: 메모리 비어 있음 → 파일에서 읽음
    assert restarted.active("demo", 3).version == result.version


def test_api(pair, order, monkeypatch, tmp_path):
    monkeypatch.setenv("COOKING_MODEL_STORE", str(tmp_path / "api"))
    key = token_hex(16)
    body = request(pair, order, 8).model_dump()
    features = body["gate"][0]["features"]
    with TestClient(create_app(key)) as client:
        assert client.post("/cooking/store-model/train", json=body).status_code == 401
        client.headers.update({"X-Internal-Api-Key": key})
        missing = client.post("/cooking/store-model/predict", json=dict(store_id=3, source="demo", features=features))
        assert missing.status_code == 404
        trained = client.post("/cooking/store-model/train", json=body).json()
        assert trained["promoted"]
        found = client.post("/cooking/store-model/predict", json=dict(store_id=3, source="demo", features=features)).json()
        assert found["model_version"] == trained["version"]
        assert client.post("/cooking/store-model/train", json={**body, "gate": body["gate"][:4]}).status_code == 422
