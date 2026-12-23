import io
import json
from datetime import datetime, timezone

import joblib

from app.core.ml_data import get_store

from . import csv_io, model
from .model import FEATURES
from .schemas import Metrics, ModelScore, RunRequest, RunResult

MIN_TRAIN_ROWS = 50   # 너무 적으면 학습 의미 없음


# 이탈 예측 파이프라인 (DUDU-130)
#   ① owner-server 가 올린 CSV 읽기 (DB 직접 접속 안 함)
#   ② 분할 → 로지스틱·랜덤포레스트·LightGBM 비교 → 테스트 AUC 1등 선택
#   ③ 1등 모델을 전체 데이터로 다시 학습 → 예측 고객 이탈 확률·이유
#   ④ predictions.csv · model.pkl · metrics.json 을 같은 폴더에 올림
# 매일 새 데이터로 다시 학습 (모델을 들고 있지 않음). 날짜 폴더에 그날의 데이터·모델·비교표가 남음
def run(request: RunRequest) -> RunResult:
    store = get_store()
    keys = csv_io.keys(request.run_key)

    # ① 데이터 읽기 → 특성(X) / 타깃(Y)
    train_df = csv_io.read(store.read_text(keys["train"]), csv_io.TRAIN_COLUMNS)
    predict_df = csv_io.read(store.read_text(keys["predict"]), csv_io.PREDICT_COLUMNS)
    if len(train_df) < MIN_TRAIN_ROWS or predict_df.empty:
        raise ValueError("NOT_ENOUGH_DATA")
    X = train_df[FEATURES]
    Y = train_df["churned"].astype(int)
    if Y.nunique() < 2:
        raise ValueError("ONE_CLASS")   # 전부 이탈이거나 전부 유지면 배울 게 없음

    # ② 모델 비교
    best_name, scores, train_rows, test_rows = model.compare(X, Y)
    best = next(s for s in scores if s["name"] == best_name)

    # ③ 최종 학습 → 예측
    final = model.train_final(best_name, X, Y)
    X_new = predict_df[FEATURES]
    probability = final.predict_proba(X_new)[:, 1]
    why = model.reasons(best_name, final, X, Y, X_new)

    # ④ 결과 올리기
    version = datetime.now(timezone.utc).strftime("churn-%Y%m%d-%H%M%S")
    user_ids = predict_df["user_id"].astype(int).tolist()
    store.write_text(keys["predictions"], csv_io.write_predictions(user_ids, probability, why))
    buffer = io.BytesIO()
    joblib.dump(final, buffer)
    store.write_bytes(keys["model"], buffer.getvalue())
    importance = model.importance(best_name, final)
    store.write_text(keys["metrics"], json.dumps(
        {"model_version": version, "best_model": best_name, "models": scores, "importance": importance},
        ensure_ascii=False, indent=2))

    return RunResult(
        model_version=version,
        best_model=best_name,
        models=[ModelScore(**s) for s in scores],
        metrics=Metrics(auc=best["auc"], top10_precision=best["top10_precision"], base_rate=round(float(Y.mean()), 4),
                        train_rows=train_rows, test_rows=test_rows),
        importance=importance,
        predictions_key=keys["predictions"],
        model_key=keys["model"],
        prediction_count=len(user_ids),
    )
