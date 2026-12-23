from dataclasses import dataclass

import numpy as np
import pandas as pd

from .schemas import Completion


@dataclass(frozen=True)
class Scores:
    mae: float
    pinball: float
    coverage: float


def dataset(events: list[Completion]):
    # 접수 시점의 입력과 실제 완료 후에 알게 된 정답을 분리한다.
    frame = pd.DataFrame([event.features.model_dump() for event in events])
    actual = np.array([event.actual_minutes for event in events])
    return frame, actual


def evaluate(pair, validation):
    frame, actual = dataset(validation)
    return evaluate_frame(pair, frame, actual)


def evaluate_frame(pair, frame, actual):
    actual = np.asarray(actual, dtype=float)
    predictions = pair.predict(frame)
    # 모델 자체의 성능 비교에는 매장 보정이나 5분 정책을 적용하지 않는다.
    error = actual - predictions[:, 1]
    return Scores(
        mae=float(np.abs(actual - predictions[:, 0]).mean()),
        pinball=float(np.maximum(0.75 * error, -0.25 * error).mean()),
        coverage=float((error <= 0).mean()),
    )


def improves(old: Scores, new: Scores):
    # 두 손실과 목표 완료율(75%)과의 거리가 악화되지 않고 손실 하나 이상 개선.
    return (
        new.mae <= old.mae and new.pinball <= old.pinball
        and abs(new.coverage - 0.75) <= abs(old.coverage - 0.75)
        and (new.mae < old.mae or new.pinball < old.pinball)
    )
