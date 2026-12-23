from threading import Event

import numpy as np
import pytest
from pydantic import ValidationError

from app.domains.cooking import retraining
from app.domains.cooking.correction import StoreHistory
from app.domains.cooking.evaluation import Scores, improves
from app.domains.cooking.predictor import ModelManager, ModelPair
from app.domains.cooking.retraining import Retrainer, train_pair
from app.domains.cooking.schemas import Completion, PredictRequest
from app.domains.cooking.service import CookingService
from eval.cooking.retraining_demo import synthetic_orders


@pytest.fixture(scope="module")
def events():
    return synthetic_orders()


@pytest.fixture(scope="module")
def baseline(events):
    return train_pair(events[:120], [], "synthetic-base")


@pytest.fixture
def worker(events, baseline):
    task = Retrainer(ModelManager(baseline), events[:120], "demo", StoreHistory())
    yield task
    task.close()


def test_history_window_and_shrinkage(events):
    history = StoreHistory()
    for i, event in enumerate(events[:31]):
        row = event.model_copy(update={"store_id": 1, "actual_minutes": float(20 + i)})
        assert history.record(row) and not history.record(row)
        if i == 0:
            assert history.adjust("demo", 1, "fixture", (16, 20)) == pytest.approx((16 + 4/30, 20, 1))
    # 20분은 창에서 빠져 21~50분만 남는다.
    assert history.adjust("demo", 1, "fixture", (16, 20)) == (35.5, 42.75, 30)
    for key in [("demo", 2, "fixture"), ("real", 1, "fixture"), ("demo", 1, "other")]:
        assert history.adjust(*key, (16, 20)) == (16, 20, 0)


def test_exclude_demo_duplicates_and_timer(events, baseline):
    real = events[0].model_copy(update={"source": "real"})
    task = Retrainer(ModelManager(baseline), [real], "real", StoreHistory())
    try:
        assert task.record(events[1]) is None
        row = events[1].model_copy(update={"source": "real"})
        assert task.record(row.model_copy(update={"owner_completed": False})) is None
        task.record(row).result()
        assert task.record(row) is None
        assert task.record(row.model_copy(update={"order_id": 99, "completed_at": real.completed_at})) is None
        with pytest.raises(ValidationError):
            Completion(**dict(row.model_dump(), speed_at_acceptance=20))
    finally:
        task.close()


def test_real_training_future_orders_and_rollback(worker, baseline, events, monkeypatch):
    weights = []
    original = retraining.lgb.Dataset

    def track(*args, **kwargs):
        weights.append(kwargs["weight"].copy())
        return original(*args, **kwargs)

    monkeypatch.setattr(retraining.lgb, "Dataset", track)
    for event in events[120:149]:
        worker.record(event).result()
    assert not weights
    worker.record(events[149]).result()
    assert len(weights) == 1
    np.testing.assert_array_equal(weights[0], [1] * 120 + [4] * 30)
    assert worker.models.current() is baseline
    for event in events[150:179]:
        worker.record(event).result()
    assert not worker.comparisons
    worker.record(events[179]).result()
    result, = worker.comparisons
    assert result.training_end == 150 and result.validation_ids == tuple(range(151, 181))
    assert result.promoted and improves(result.old, result.new)
    assert worker.models.current().version == result.version
    assert worker.models.rollback() is baseline


def test_non_improvement_retains_model(worker, events, baseline, monkeypatch):
    # 고의로 평가를 악화시켜 교체되지 않는지 확인한다.
    monkeypatch.setattr(retraining, "evaluate", lambda pair, rows:
                        Scores(1, 1, .75) if pair is baseline else Scores(2, 1, .75))
    for event in events[120:]:
        worker.record(event).result()
    assert not worker.comparisons[0].promoted
    assert worker.models.current() is baseline


@pytest.mark.parametrize("score", [
    Scores(3, 0.5, .75), Scores(1, 2, .75), Scores(1, .5, .50),
    Scores(1, .5, 1.0), Scores(2, 1, .75),
])
def test_metric_gates(score):
    assert not improves(Scores(2, 1, .75), score)


def test_inference_while_training_and_single_job(worker, events, monkeypatch, baseline, order):
    started, release = Event(), Event()
    calls = []

    def blocked(history, new, version):
        calls.append(version)
        started.set()
        if not release.wait(15):
            raise TimeoutError("학습 중 예측 검증 시간 초과")
        return train_pair(history, new, version)

    monkeypatch.setattr(retraining, "train_pair", blocked)
    try:
        jobs = [worker.record(event) for event in events[120:150]]
        assert started.wait(10)
        assert worker.record(events[149]) is None
        assert worker.models.current() is baseline
        assert len(worker.models.current().predict_one(order)) == 2
    finally:
        release.set()
    for job in jobs:
        job.result()
    assert calls == ["demo-candidate-1"]


def test_failure_keeps_previous_and_retries(worker, baseline, events, monkeypatch):
    def failed(*args):
        raise RuntimeError("학습 실패")

    monkeypatch.setattr(retraining, "train_pair", failed)
    for event in events[120:149]:
        worker.record(event).result()
    with pytest.raises(RuntimeError, match="학습 실패"):
        worker.record(events[149]).result()
    assert worker.models.current() is baseline
    monkeypatch.setattr(retraining, "train_pair", train_pair)
    worker.record(events[150]).result()
    assert len(worker.training) == 150
    for event in events[151:]:
        worker.record(event).result()
    assert worker.comparisons[0].validation_ids == tuple(range(151, 181))


def test_service_uses_only_matching_completed_history(worker, events, payload):
    service = CookingService(worker.models, worker.history)
    request = PredictRequest(**payload)
    before = service.predict(request)
    row = events[120].model_copy(update={
        "store_id": request.store_id, "model_version": before.model_version,
        "raw_p50": before.raw_p50, "raw_p75": before.raw_p75,
        "actual_minutes": before.raw_p75 + 3,
    })
    worker.record(row).result()
    after = service.predict(request)
    assert after.history_count == 1 and after.raw_p75 == before.raw_p75
    assert after.adjusted_p75 == pytest.approx(before.raw_p75 + 0.1)
    assert service.predict(request.model_copy(update={"source": "real"})).history_count == 0


def test_equal_timestamp_not_used_for_validation(worker, events):
    extra = events[149].model_copy(update={"order_id": 1001})
    for row in [*events[120:150], extra, *events[150:]]:
        worker.record(row).result()
    assert worker.comparisons[0].validation_ids == tuple(range(151, 181))


def test_stale_swap_and_rollback(baseline):
    manager = ModelManager(baseline)
    candidate = ModelPair("a", baseline.p50, baseline.p75)
    manager.promote(baseline, candidate)
    with pytest.raises(RuntimeError):
        manager.promote(baseline, ModelPair("b", baseline.p50, baseline.p75))
    assert manager.current() is candidate
    assert manager.rollback() is baseline
