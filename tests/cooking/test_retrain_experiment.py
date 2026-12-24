import importlib.util
from pathlib import Path

from app.domains.cooking.predictor import ModelPair

# 재학습 검증 실험 (DUDU-116): 서버와 같은 재학습 경로로 "느린 가게"의 오차가 실제로 줄고,
# 잡음 하한 밑으로는 내려가지 않는지 (내려가면 실험·평가가 잘못된 것)
_PATH = Path(__file__).resolve().parents[2] / "eval" / "cooking" / "retrain_experiment.py"
_spec = importlib.util.spec_from_file_location("retrain_experiment", _PATH)
experiment = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(experiment)


def test_slow_store_gets_better_but_not_below_noise_floor():
    start, floor, curve, promotions = experiment.run_store(ModelPair.original(), 30, 6.0, 1000)

    final = curve[-1][1]
    assert promotions >= 1
    assert final < start - 1.0           # 6분 느린 가게: 오차가 1분 넘게 줄어야
    assert final > floor * 0.95          # 잡음보다 정확해질 수는 없음


def test_same_store_starts_at_noise_floor():
    start, floor, _, _ = experiment.run_store(ModelPair.original(), 30, 0.0, 1000)

    assert abs(start - floor) < 0.3      # 차이 없는 가게: 원본 모델 오차 = 잡음 크기
