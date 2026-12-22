import time
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

import lightgbm as lgb
import numpy as np
import pandas as pd

from .preprocessing import FEATURES, preprocess


MODEL_DIR = Path(__file__).resolve().parent / "models"


def load_model(path: Path):
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"모델이 없거나 비어 있습니다: {path.name}")
    start = time.perf_counter()
    # Python이 한글 경로를 읽고 LightGBM에는 텍스트만 전달한다. 작업 폴더는 그대로 둔다.
    model = lgb.Booster(model_str=path.read_text(encoding="utf-8"))
    return model, time.perf_counter() - start


@dataclass(frozen=True)
class ModelPair:
    version: str
    p50: lgb.Booster
    p75: lgb.Booster
    # 재학습 보정층 (DUDU-116 07, V30): ((p50 보정, p75 보정), ...) 기존 예측과 실제의 차이를 배운 작은 모델.
    # 예측 = 원본 예측 + 보정층 합. 원본 트리는 그대로 둔다
    residuals: tuple = ()
    _lock: Lock = field(default_factory=Lock, init=False, repr=False)

    def __post_init__(self):
        for model, alpha in [(self.p50, 0.5), (self.p75, 0.75)]:
            if model.params.get("objective") != "quantile" or float(model.params.get("alpha", -1)) != alpha:
                raise ValueError(f"분위수 모델 설정 오류: {alpha}")
            if model.num_trees() < 1 or sorted(model.feature_name()) != sorted(FEATURES):
                raise ValueError("모델 트리 또는 입력 변수 오류")
        if self.p50.feature_name() != self.p75.feature_name():
            raise ValueError("두 모델의 입력 순서가 다릅니다.")
        for layer in self.residuals:
            if len(layer) != 2 or any(m.feature_name() != self.p50.feature_name() for m in layer):
                raise ValueError("보정층 입력이 원본 모델과 다릅니다.")

    @classmethod
    def original(cls, directory=MODEL_DIR):
        p50, _ = load_model(directory / "lightgbm_p50.txt")
        p75, _ = load_model(directory / "lightgbm_p75.txt")
        return cls("original", p50, p75)

    def predict(self, data: pd.DataFrame):
        inputs = preprocess(data, self.p50.feature_name())
        # 같은 모델의 네이티브 예측 호출만 직렬화한다. 새 모델 학습과는 잠금을 공유하지 않는다.
        with self._lock:
            results = [
                model.predict(inputs, num_threads=1, validate_features=True)
                for model in (self.p50, self.p75)
            ]
            for r50, r75 in self.residuals:
                results[0] = results[0] + r50.predict(inputs, num_threads=1, validate_features=True)
                results[1] = results[1] + r75.predict(inputs, num_threads=1, validate_features=True)
        # 보정 뒤 음수는 0, P75 가 P50 보다 작으면 P50 으로 (서비스 계약 유지)
        if self.residuals:
            results[0] = np.maximum(results[0], 0)
            results[1] = np.maximum(results[1], results[0])
        values = np.column_stack(results)
        if values.shape != (len(data), 2) or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("모델 예측값이 음수이거나 유효하지 않습니다.")
        return values

    def predict_one(self, data: pd.DataFrame):
        if len(data) != 1:
            raise ValueError("단건 예측에는 한 행이 필요합니다.")
        p50, p75 = self.predict(data)[0]
        return float(p50), float(p75)


class ModelManager:
    """진행 중인 요청은 기존 쌍을 유지하고 다음 요청부터 교체한 쌍을 사용한다."""

    def __init__(self, original: ModelPair):
        self._lock = Lock()
        self._current = original
        self._history = []

    def current(self):
        with self._lock:
            return self._current

    def promote(self, expected, candidate):
        with self._lock:
            if self._current is not expected or candidate.version == expected.version:
                raise RuntimeError("검증 중 모델 버전이 변경되었거나 중복되었습니다.")
            self._history.append(expected)
            self._current = candidate

    def rollback(self):
        with self._lock:
            if not self._history:
                raise RuntimeError("복구할 이전 버전이 없습니다.")
            self._current = self._history.pop()
            return self._current
