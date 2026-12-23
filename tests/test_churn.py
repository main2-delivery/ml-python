import io
import json

import boto3
import joblib
import numpy as np
import pandas as pd
import pytest
from moto import mock_aws

from app.core import ml_data
from app.core.config import get_settings
from app.domains.churn import csv_io, model
from app.domains.churn.schemas import RunRequest
from app.domains.churn.service import run

HEADERS = {"X-Internal-Api-Key": "local-internal-key"}
RUN_KEY = "20261223-070000"


def _rows(rng: np.random.Generator, n: int, churn_rate: float = 0.3, start_id: int = 1) -> pd.DataFrame:
    """시드 행동 로그 성향과 비슷하게: 이탈 고객은 주문이 줄고, 마지막 접속이 오래되고, 이탈 신호가 많음
    일부러 겹치게(노이즈) 만들어서 너무 쉬운 문제가 되지 않게"""
    churned = (rng.random(n) < churn_rate).astype(int)
    c = churned * 1.0
    df = pd.DataFrame({"user_id": np.arange(start_id, start_id + n)})
    for f in model.FEATURES:
        if f.startswith("days_since"):
            df[f] = np.round(np.abs(rng.normal(5 + 25 * c, 10)), 1)
        elif f in ("order_rejected", "payment_fail", "address_delete", "notification_change", "cart_clear", "favorite_remove"):
            df[f] = rng.poisson(0.3 + 0.8 * c)
        else:
            df[f] = rng.poisson(np.maximum(0.5, 8 - 5 * c + rng.normal(0, 2, n)))
    df["churned"] = churned
    return df


def _upload(store, n: int = 800, seed: int = 1, same_label: bool = False) -> None:
    rng = np.random.default_rng(seed)
    train = _rows(rng, n)
    if same_label:
        train["churned"] = 0
    predict = _rows(rng, 50, start_id=10_000)
    keys = csv_io.keys(RUN_KEY)
    # owner-server(ChurnCsv)가 만드는 모양: 첫 줄 칸 이름, 쉼표, \n
    store.write_text(keys["train"], train[csv_io.TRAIN_COLUMNS].to_csv(index=False))
    store.write_text(keys["predict"], predict[csv_io.PREDICT_COLUMNS].to_csv(index=False))
    return predict["churned"].to_numpy()   # 예측 고객의 실제 정답 (테스트 확인용)


@pytest.fixture
def local_store(tmp_path, monkeypatch):
    """개발 모드(local 폴더)로 바꿔서 테스트마다 빈 폴더"""
    settings = get_settings()
    monkeypatch.setattr(settings, "ml_data_store", "local")
    monkeypatch.setattr(settings, "ml_data_dir", str(tmp_path))
    ml_data.get_store.cache_clear()
    yield ml_data.get_store()
    ml_data.get_store.cache_clear()


def test_pipeline_compares_three_models_and_writes_results(local_store):
    truth = _upload(local_store)
    result = run(RunRequest(run_key=RUN_KEY))

    # 모델 3개 비교, 1등은 테스트 AUC 가 가장 높은 모델
    names = [m.name for m in result.models]
    assert names == ["logistic", "random_forest", "lightgbm"]
    assert result.best_model == max(result.models, key=lambda m: m.auc).name
    for m in result.models:
        assert m.auc > 0.75                              # 찍기(0.5)보다 확실히 나음
        assert m.train_acc - m.test_acc < 0.1            # 10% 이상 차이 = 과적합
    assert result.metrics.top10_precision > result.metrics.base_rate
    assert result.metrics.train_rows + result.metrics.test_rows == 800
    assert abs(sum(result.importance.values()) - 1) < 0.01

    # predictions.csv: 실제 이탈 고객의 확률이 더 높게
    pred = pd.read_csv(io.StringIO(local_store.read_text(result.predictions_key)))
    assert list(pred.columns) == ["user_id", "probability", "reasons"]
    assert len(pred) == result.prediction_count == 50
    assert pred["probability"][truth == 1].mean() > pred["probability"][truth == 0].mean()
    reasons = pred["reasons"].fillna("").str.split("|")
    assert all(set(r) - {""} <= set(model.FEATURES) for r in reasons)

    # model.pkl: 그대로 불러서 예측 가능 (수업 joblib 저장/로드)
    with open(local_store._path(result.model_key), "rb") as f:
        loaded = joblib.load(f)
    sample = pd.read_csv(io.StringIO(local_store.read_text(csv_io.keys(RUN_KEY)["predict"])))[model.FEATURES]
    assert loaded.predict_proba(sample).shape == (50, 2)

    # metrics.json: 비교표
    metrics = json.loads(local_store.read_text(csv_io.keys(RUN_KEY)["metrics"]))
    assert metrics["best_model"] == result.best_model
    assert len(metrics["models"]) == 3


@pytest.mark.parametrize("name", ["logistic", "random_forest", "lightgbm"])
def test_reasons_work_for_every_model(name):
    rng = np.random.default_rng(3)
    df = _rows(rng, 400)
    X, Y = df[model.FEATURES], df["churned"]
    final = model.train_final(name, X, Y)
    why = model.reasons(name, final, X, Y, X.head(20))
    assert len(why) == 20
    assert all(len(r) <= 3 and set(r) <= set(model.FEATURES) for r in why)
    assert sum(len(r) > 0 for r in why) >= 10   # 대부분 고객에게 이유가 나와야 함
    assert abs(sum(model.importance(name, final).values()) - 1) < 0.01


def test_probability_is_not_inflated(local_store):
    """class_weight 를 안 써서 평균 확률 ≈ 실제 이탈 비율 (화면의 '이탈 확률 %'를 그대로 믿을 수 있게)"""
    _upload(local_store, n=1500, seed=5)
    run(RunRequest(run_key=RUN_KEY))
    pred = pd.read_csv(io.StringIO(local_store.read_text(csv_io.keys(RUN_KEY)["predictions"])))
    assert abs(pred["probability"].mean() - 0.3) < 0.1


def test_one_class_is_rejected(local_store):
    _upload(local_store, same_label=True)
    with pytest.raises(ValueError):
        run(RunRequest(run_key=RUN_KEY))


def test_api_requires_key_and_returns_result(client, local_store):
    _upload(local_store, n=300)
    body = {"run_key": RUN_KEY}
    assert client.post("/churn/run", json=body).status_code == 401
    response = client.post("/churn/run", json=body, headers=HEADERS)
    assert response.status_code == 200
    data = response.json()
    assert data["prediction_count"] == 50
    assert len(data["models"]) == 3


def test_api_errors(client, local_store):
    # CSV 없음 → 404
    assert client.post("/churn/run", json={"run_key": RUN_KEY}, headers=HEADERS).status_code == 404
    # 폴더 이름 형식이 아니면 (경로 조작 등) → 422
    assert client.post("/churn/run", json={"run_key": "../etc"}, headers=HEADERS).status_code == 422
    keys = csv_io.keys(RUN_KEY)
    # 칸 이름이 다르면 → 422 CSV_HEADER
    local_store.write_text(keys["train"], "user_id,orders\n1,2\n")
    local_store.write_text(keys["predict"], "user_id,orders\n1,2\n")
    response = client.post("/churn/run", json={"run_key": RUN_KEY}, headers=HEADERS)
    assert response.status_code == 422 and "CSV_HEADER" in response.json()["detail"]
    # 음수 → 422 CSV_VALUE
    _upload(local_store, n=100)
    text = local_store.read_text(keys["train"]).split("\n")
    text[1] = text[1].split(",", 2)[0] + ",-1," + text[1].split(",", 2)[2]
    local_store.write_text(keys["train"], "\n".join(text))
    response = client.post("/churn/run", json={"run_key": RUN_KEY}, headers=HEADERS)
    assert response.status_code == 422 and "CSV_VALUE" in response.json()["detail"]


def test_local_store_blocks_outside_paths(tmp_path):
    store = ml_data.LocalStore(str(tmp_path))
    with pytest.raises(ValueError):
        store.write_text("../outside.csv", "x")


@mock_aws
def test_s3_store_round_trip():
    s3 = boto3.client("s3", region_name="ap-northeast-2")
    s3.create_bucket(Bucket="ddip-ml-test", CreateBucketConfiguration={"LocationConstraint": "ap-northeast-2"})
    store = ml_data.S3Store("ddip-ml-test", "ap-northeast-2", client=s3)
    _upload(store, n=200)
    assert store.read_text(csv_io.keys(RUN_KEY)["train"]).startswith("user_id,orders,")
    store.write_bytes("churn/x/model.pkl", b"\x00\x01")
    assert s3.get_object(Bucket="ddip-ml-test", Key="churn/x/model.pkl")["Body"].read() == b"\x00\x01"
    with pytest.raises(FileNotFoundError):
        store.read_text("churn/none/train.csv")
