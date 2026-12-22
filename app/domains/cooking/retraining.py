"""완료 이벤트를 받아 별도 스레드에서만 학습하는 단일 프로세스용 실험 코드."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock

import lightgbm as lgb
import numpy as np

from .correction import StoreHistory
from .evaluation import Scores, dataset, evaluate, improves
from .predictor import ModelManager, ModelPair
from .preprocessing import FEATURES, preprocess
from .schemas import Completion


BATCH_SIZE = 30
NEW_WEIGHT = 4.0


def train_pair(history, new, version):
    """테스트셋은 입력받지 않는다. 이전 학습 자료와 이번 30건만 결합한다."""
    frame, target = dataset(history + new)
    weights = np.ones(len(frame))
    weights[len(history):] = NEW_WEIGHT
    training = lgb.Dataset(preprocess(frame, FEATURES), label=target, weight=weights,
                           free_raw_data=False)
    # 소규모 기능 검증용 파라미터. Colab의 Optuna 설정을 재현한 값은 아니다.
    models = []
    for alpha in (0.5, 0.75):
        params = dict(objective="quantile", alpha=alpha, learning_rate=0.08,
                      num_leaves=7, min_data_in_leaf=5, num_threads=1,
                      verbosity=-1, seed=42, force_col_wise=True)
        models.append(lgb.train(params, training, num_boost_round=40))
    return ModelPair(version, *models)


@dataclass(frozen=True)
class Comparison:
    version: str
    training_end: int
    validation_ids: tuple[int, ...]
    old: Scores
    new: Scores
    promoted: bool


class Retrainer:
    """하나의 데이터 출처와 하나의 모델 관리자에 연결하는 순차 작업자."""

    def __init__(self, models: ModelManager, base, source, history: StoreHistory):
        self.models = models
        self.history = history
        self.source = source
        self.training = list(base)
        self._seen = {e.order_id for e in self.training}
        if (not self.training or len(self._seen) != len(self.training)
                or any(e.source != source or not e.owner_completed for e in self.training)):
            raise ValueError("학습 원본의 출처, 완료 여부, 고유 주문번호를 확인하세요.")
        self._last_time = max(e.completed_at for e in self.training)
        self._lock = Lock()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cooking-train")
        self._pending = []
        self._candidate = None
        self.comparisons = []
        self._sequence = 0

    def record(self, event: Completion):
        # 완료 시각 순으로 받는 로컬 계약. 지연·중복 이벤트는 누적하지 않는다.
        with self._lock:
            if (not event.owner_completed or event.source != self.source
                    or event.order_id in self._seen or event.completed_at < self._last_time):
                return None
            self._seen.add(event.order_id)
            self._last_time = event.completed_at
            self.history.record(event)
            return self._worker.submit(self._process, event)

    def _process(self, event):
        self._pending.append(event)
        # 재시도 중 먼저 도착한 주문도 포함하되, 학습 종료 시각과 같은 주문은 제외한다.
        if self._candidate is not None:
            previous, candidate, cutoff = self._candidate
            validation = [e for e in self._pending if e.completed_at > cutoff][:BATCH_SIZE]
            if len(validation) < BATCH_SIZE:
                return
            self._candidate = None
            old = evaluate(previous, validation)
            new = evaluate(candidate, validation)
            passed = improves(old, new)
            if passed:
                # 두 모델을 모두 평가한 뒤에만 버전 쌍을 원자적으로 바꾼다.
                self.models.promote(previous, candidate)
            self.comparisons.append(Comparison(
                candidate.version, self.training[-1].order_id,
                tuple(e.order_id for e in validation), old, new, passed,
            ))

        if len(self._pending) >= BATCH_SIZE:
            # 평가가 끝난 구간은 다음 후보 학습에만 허용하고 검증 구간은 앞으로 이동한다.
            batch = self._pending[:BATCH_SIZE]
            previous = self.models.current()
            self._sequence += 1
            version = f"{self.source}-candidate-{self._sequence}"
            candidate = train_pair(self.training, batch, version)
            self.training.extend(batch)
            del self._pending[:BATCH_SIZE]
            self._candidate = (previous, candidate, batch[-1].completed_at)

    def close(self):
        self._worker.shutdown(wait=True)
