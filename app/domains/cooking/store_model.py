"""매장 전용 조리 시간 모델 (DUDU-116 매장별 학습).

한 매장에서 점주가 직접 접수하고 조리 완료한 주문이 30건 쌓이면 owner-server 가 시간순으로 나눠 보낸다(앞 70% 학습, 뒤 30% 검증).
새 모델을 처음부터 만들지 않는다: 지금 쓰는 모델(공통 모델, 이미 매장 모델이 있으면 그 모델) 위에
공통 재학습과 같은 보정층(continue_pair)을 얹고, 같은 검증 주문으로 기존·후보를 비교해 같은 기준(promotable)을 통과할 때만 적용한다.
30건뿐이라 입력 13개 전체로 새로 학습하면 과적합되기 쉬워, 공통 모델이 배운 패턴은 그대로 두고 "이 매장과의 차이"만 배운다.

저장: model_store 와 같은 파일 형식, 이름표만 store-{source}-{storeId} → ml-python 을 다시 켜도 이어 쓴다.
"""
import time
from datetime import datetime
from threading import Lock
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from . import model_store
from .evaluation import evaluate_frame
from .online_retraining import _frame, continue_pair, gain_percent, promotable
from .predictor import ModelManager, ModelPair
from .schemas import Features, RetrainSample, RetrainScores


class StoreTrainRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    store_id: PositiveInt
    source: Literal["real", "demo"]
    train: list[RetrainSample] = Field(min_length=10)
    gate: list[RetrainSample] = Field(min_length=5)


class StoreTrainResult(BaseModel):
    store_id: int
    source: Literal["real", "demo"]
    base_version: str
    version: str
    promoted: bool
    gain_percent: float
    old: RetrainScores
    new: RetrainScores
    train_count: int
    gate_count: int
    seconds: float


class StorePredictRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    store_id: PositiveInt
    source: Literal["real", "demo"]
    features: Features


class StorePrediction(BaseModel):
    store_id: int
    model_version: str
    p50: float
    p75: float


def key(source: str, store_id: int) -> str:
    return f"store-{source}-{store_id}"


class StoreModels:
    """매장 모델 보관. 없으면 파일에서 읽고, 파일도 없으면 None (owner-server 는 공통 모델로 예측)."""

    def __init__(self, managers: dict[str, ModelManager], save=model_store.save, load=model_store.load_active):
        self.managers = managers
        self._save = save
        self._load = load
        self._models: dict[str, ModelPair] = {}
        self._lock = Lock()       # 보관함 읽기·쓰기
        self._train = Lock()      # 학습은 한 번에 하나 (같은 매장 동시 학습 방지)

    def active(self, source: str, store_id: int) -> ModelPair | None:
        name = key(source, store_id)
        with self._lock:
            if name in self._models:
                return self._models[name]
        original = ModelPair.original()
        loaded = self._load(name, original)
        if loaded is original:    # 저장본 없음 (load_active 가 원본을 그대로 돌려줌)
            return None
        # 저장본의 보정층은 그때의 공통 모델 보정층 + 매장 보정층 전부를 담고 있다
        with self._lock:
            self._models.setdefault(name, loaded)
            return self._models[name]

    def train(self, request: StoreTrainRequest) -> StoreTrainResult:
        with self._train:
            name = key(request.source, request.store_id)
            base = self.active(request.source, request.store_id) or self.managers[request.source].current()
            version = f"{name}-{datetime.now():%Y%m%d%H%M%S%f}"   # 같은 초에 두 번 학습해도 이름이 겹치지 않게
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
                self._save(candidate, name)          # 저장이 실패하면 예외 → 교체하지 않음
                with self._lock:
                    self._models[name] = candidate
            return StoreTrainResult(
                store_id=request.store_id, source=request.source, base_version=base.version, version=version,
                promoted=promoted, gain_percent=round(gain_percent(old, new), 3),
                old=RetrainScores(**vars(old)), new=RetrainScores(**vars(new)),
                train_count=len(request.train), gate_count=len(request.gate), seconds=round(seconds, 3),
            )

    def predict(self, request: StorePredictRequest) -> StorePrediction | None:
        pair = self.active(request.source, request.store_id)
        if pair is None:
            return None
        frame, _ = _frame([RetrainSample(features=request.features, actual_minutes=1.0)])
        p50, p75 = pair.predict_one(frame)
        return StorePrediction(store_id=request.store_id, model_version=pair.version, p50=p50, p75=p75)
