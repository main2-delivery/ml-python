from threading import Lock

import numpy as np

from .schemas import Completion


class StoreHistory:
    """실제/시연, 매장, 모델 버전별로 최근 완료 오차를 따로 보관한다."""

    def __init__(self):
        self._rows = {}
        self._seen = set()
        self._lock = Lock()

    def record(self, event: Completion):
        key = (event.source, event.store_id, event.model_version)
        order = (event.source, event.order_id)
        with self._lock:
            if not event.owner_completed or order in self._seen:
                return False
            self._seen.add(order)
            rows = self._rows.setdefault(key, [])
            rows.append((event.completed_at, event.actual_minutes - event.raw_p50,
                         event.actual_minutes - event.raw_p75))
            rows.sort(key=lambda row: row[0])
            del rows[:-30]
        return True

    def adjust(self, source, store_id, version, raw):
        with self._lock:
            rows = list(self._rows.get((source, store_id, version), []))
        p50, p75 = raw
        n = len(rows)
        if n:
            # 실험 기준: 30건까지 표본 수에 비례해 오차 보정 폭을 늘린다.
            strength = n / 30
            p50 += strength * float(np.median([r[1] for r in rows]))
            p75 += strength * float(np.quantile([r[2] for r in rows], 0.75))
        # 독립적으로 학습한 두 분위수가 교차하면 서비스용 P75만 올린다.
        p50 = max(0.0, p50)
        return p50, max(p50, p75), n
