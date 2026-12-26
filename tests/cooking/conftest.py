import pandas as pd
import pytest

from app.domains.cooking.predictor import ModelPair
from eval.cooking.cooking_test import CSV_PATH


@pytest.fixture(scope="session")
def pair():
    return ModelPair.original()


@pytest.fixture
def order():
    return pd.read_csv(CSV_PATH)


@pytest.fixture
def payload(order):
    return dict(order_id=85001, store_id=59, mode="normal", source="demo",
                features=order.iloc[0:1].to_dict("records")[0])


@pytest.fixture(autouse=True)
def isolated_model_store(tmp_path, monkeypatch):
    # 로컬에서 재학습해 생긴 models/versions 를 테스트가 읽지 않게 (항상 원본 모델로 시작)
    from app.domains.cooking import router
    monkeypatch.setenv("COOKING_MODEL_STORE", str(tmp_path / "model_store"))
    clear = lambda: [getattr(f, "cache_clear", lambda: None)() for f in (router._load_service, router._load_retrainer, router._load_store_models)]
    clear()
    yield
    clear()   # 테스트가 함수를 바꿔 끼웠으면(monkeypatch) 건너뜀
