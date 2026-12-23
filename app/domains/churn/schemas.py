from pydantic import BaseModel, ConfigDict, Field


# 고객 이탈 예측 (DUDU-130)
# 학습·예측 한 번 = 저장소(배포 S3 / 개발 폴더) churn/<run_key>/ 폴더 하나
#   train.csv       (owner-server 가 올림) user_id, 특성 23개, churned(0/1)
#   predict.csv     (owner-server 가 올림) user_id, 특성 23개
#   predictions.csv (여기서 올림)          user_id, probability, reasons("a|b|c")
#   model.pkl       (여기서 올림)          뽑힌 모델 (joblib)
#   metrics.json    (여기서 올림)          모델 3개 비교표
class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_key: str = Field(pattern=r"^\d{8}-\d{6}$")    # 20261223-070000 (폴더 이름, 다른 경로는 못 넣게)


# 모델 하나의 성능 (테스트 20% 기준)
class ModelScore(BaseModel):
    name: str                                          # logistic / random_forest / lightgbm
    train_acc: float                                   # 학습 정확도
    test_acc: float                                    # 테스트 정확도 (학습과 10% 이상 차이 나면 과적합)
    f1: float                                          # 확률 0.5 기준 이탈 F1
    auc: float                                         # 0.5 = 찍기, 1 = 완벽 (모델을 고르는 기준)
    top10_precision: float                             # 위험 상위 10% 중 실제 이탈 비율
    seconds: float                                     # 학습 소요 시간


class Metrics(BaseModel):
    auc: float                                         # 뽑힌 모델의 테스트 AUC
    top10_precision: float
    base_rate: float                                   # 전체 이탈 비율 (top10_precision 과 비교용)
    train_rows: int
    test_rows: int


class RunResult(BaseModel):
    model_version: str                                 # churn-20261223-070012
    best_model: str                                    # 이번에 뽑힌 모델 이름
    models: list[ModelScore]                           # 3개 비교표
    metrics: Metrics
    importance: dict[str, float]                       # 뽑힌 모델의 특성 중요도 (합 1, 큰 순)
    predictions_key: str                               # churn/<run_key>/predictions.csv
    model_key: str                                     # churn/<run_key>/model.pkl
    prediction_count: int
