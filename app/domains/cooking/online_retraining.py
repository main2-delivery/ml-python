"""owner-server 요청으로 하는 재학습 (DUDU-116 노트북 07번 기준, V30).

노트북은 원본 85,000건 + 신규(가중치 4)로 전체를 다시 학습했지만 서버에는 원본이 없으므로,
원본 모델은 그대로 두고 신규 완료분으로 "원본 예측과 실제의 차이"를 배우는 보정층을 얹는다(continue_pair).
교체 조건(노트북 07 기준): 같은 검증 구간에서 MAE·Pinball 둘 다 나빠지지 않고 평균 개선 0.5% 이상,
P75 완료율이 65~85% 안(밖이면 기존보다 멀어지지 않을 것). 통과 못 하면 기존 모델 유지.
"""
import time
from datetime import datetime
from threading import Lock

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import model_store
from .evaluation import Scores, evaluate_frame
from .predictor import ModelManager, ModelPair
from .preprocessing import preprocess
from .schemas import RetrainRequest, RetrainResult, RetrainScores


EXTRA_ROUNDS = 30          # 보정층 트리 수
LEARNING_RATE = 0.05
MIN_GAIN_PERCENT = 0.5     # MAE·Pinball 평균 개선율 하한 (노트북 07)
COVERAGE_BAND = 0.10       # P75 완료율 허용 폭 (노트북 07: 70~80%, 검증 표본이 적어 조금 넓힘)


def _frame(samples):
    frame = pd.DataFrame([s.features.model_dump() for s in samples])
    return frame, np.array([s.actual_minutes for s in samples], dtype=float)


def continue_pair(base: ModelPair, frame: pd.DataFrame, target, version: str) -> ModelPair:
    """지금 모델 위에 보정층 하나를 더 얹는다.

    처음엔 트리를 이어 붙이는(init_model) 방식을 썼지만, 새 주문이 전부 비슷하게 느려진 경우(가게가 일정하게 느려짐)
    P50 은 기울기가 모두 같아 나눌 곳이 없어 트리가 하나도 안 생겼다. 그래서 "기존 예측과 실제의 차이"를 따로 배운다:
    시작값 = 차이의 분위수(boost_from_average) → 일정한 차이를 바로 잡고, 트리는 조리 중 건수·수량별 차이를 다듬는다.
    """
    inputs = preprocess(frame, base.p50.feature_name())
    current = base.predict(frame)
    layer = []
    for column, alpha in ((0, 0.5), (1, 0.75)):
        residual = np.asarray(target, dtype=float) - current[:, column]
        data = lgb.Dataset(inputs, label=residual, free_raw_data=False)
        params = dict(objective="quantile", alpha=alpha, learning_rate=LEARNING_RATE, num_leaves=7,
                      min_data_in_leaf=5, num_threads=1, verbosity=-1, seed=42, force_col_wise=True,
                      boost_from_average=True)
        layer.append(lgb.train(params, data, num_boost_round=EXTRA_ROUNDS))
    return ModelPair(version, base.p50, base.p75, base.residuals + (tuple(layer),))


def gain_percent(old: Scores, new: Scores) -> float:
    mae = (old.mae - new.mae) / old.mae * 100 if old.mae else 0.0
    pinball = (old.pinball - new.pinball) / old.pinball * 100 if old.pinball else 0.0
    return (mae + pinball) / 2


def promotable(old: Scores, new: Scores) -> bool:
    # P75 완료율: 목표 75% ±10%p 안이면 허용(검증 표본이 적어 1건 차이로 탈락하지 않게), 밖이면 기존보다 멀어지지 않을 것
    coverage_ok = abs(new.coverage - 0.75) <= max(COVERAGE_BAND, abs(old.coverage - 0.75))
    return (new.mae <= old.mae and new.pinball <= old.pinball and coverage_ok
            and gain_percent(old, new) >= MIN_GAIN_PERCENT)


class OnlineRetrainer:
    """source(real/demo)별 모델 관리자에 연결. 재학습은 한 번에 하나만."""

    def __init__(self, managers: dict[str, ModelManager], save=model_store.save):
        self.managers = managers
        self._save = save
        self._lock = Lock()

    def retrain(self, request: RetrainRequest) -> RetrainResult:
        with self._lock:
            manager = self.managers[request.source]
            base = manager.current()
            version = f"{request.source}-{datetime.now():%Y%m%d%H%M%S}"
            if version == base.version:
                version += "b"
            train_frame, train_target = _frame(request.train)
            gate_frame, gate_target = _frame(request.gate)

            start = time.perf_counter()
            candidate = continue_pair(base, train_frame, train_target, version)
            seconds = time.perf_counter() - start

            old = evaluate_frame(base, gate_frame, gate_target)
            new = evaluate_frame(candidate, gate_frame, gate_target)
            promoted = promotable(old, new)
            if promoted:
                # 파일을 먼저 저장하고 교체 (저장이 실패하면 교체하지 않음)
                self._save(candidate, request.source)
                manager.promote(base, candidate)
            return RetrainResult(
                source=request.source, base_version=base.version, version=version, promoted=promoted,
                old=RetrainScores(**vars(old)), new=RetrainScores(**vars(new)),
                train_count=len(request.train), gate_count=len(request.gate), seconds=round(seconds, 3),
            )
