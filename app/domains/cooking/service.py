from dataclasses import dataclass
from math import ceil, floor, isfinite

import pandas as pd

from .correction import StoreHistory
from .predictor import ModelManager
from .schemas import Prediction, PredictRequest


@dataclass(frozen=True)
class Policy:
    step: int = 5
    minimum: int = 5
    display_max: int = 60
    auto_limit: int = 60
    restrict_at: int = 65
    concurrent_limit: int = 10


def decide(mode, cooking_count, p50, p75, policy=Policy()):
    if not all(isfinite(v) and v >= 0 for v in (p50, p75)):
        raise ValueError("유효하지 않은 조리시간입니다.")
    step = policy.step
    if mode == "normal":
        # 정확히 중간이면 큰 쪽으로 반올림한다.
        rounded = floor(p50 / step + 0.5) * step
        return "manual", min(policy.display_max, max(policy.minimum, rounded))
    if mode != "busy":
        raise ValueError("알 수 없는 운영 모드입니다.")

    # 화면 표시용 올림 전에 보정된 P75로 판단한다. 주문 상태는 변경하지 않는다.
    if cooking_count >= policy.concurrent_limit or p75 >= policy.restrict_at:
        decision = "restricted"
    elif p75 > policy.auto_limit:
        decision = "review"
    else:
        decision = "auto_eligible"
    return decision, max(policy.minimum, ceil(p75 / step) * step)


class CookingService:
    # models: 실제 주문 모델, demo: 시연(배속) 주문 모델. 재학습은 각자 따로 (시연 데이터가 실제 모델을 흔들지 않게)
    def __init__(self, models: ModelManager, history=None, policy=Policy(), demo: ModelManager | None = None):
        self.models = models
        self.managers = {"real": models, "demo": demo if demo is not None else ModelManager(models.current())}
        self.history = history if history is not None else StoreHistory()
        self.policy = policy

    def predict(self, request: PredictRequest):
        pair = self.managers[request.source].current()
        raw = pair.predict_one(pd.DataFrame([request.features.model_dump()]))
        p50, p75, n = self.history.adjust(request.source, request.store_id, pair.version, raw)
        decision, minutes = decide(request.mode, request.features.cooking_order_count,
                                   p50, p75, self.policy)
        return Prediction(
            order_id=request.order_id, model_version=pair.version,
            raw_p50=raw[0], raw_p75=raw[1], adjusted_p50=p50, adjusted_p75=p75,
            history_count=n, display_minutes=minutes, decision=decision,
        )
