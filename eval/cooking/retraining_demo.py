"""운영 파일을 쓰지 않는 합성 완료 이벤트 기반 재학습 시연."""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from random import Random

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.domains.cooking.correction import StoreHistory
from app.domains.cooking.predictor import ModelManager
from app.domains.cooking.retraining import Retrainer, train_pair
from app.domains.cooking.schemas import Completion, Features


def synthetic_orders(count=180):
    rng = Random(85001)
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    orders = []
    for i in range(1, count + 1):
        category = rng.randint(1, 14)
        quantity = rng.randint(1, 5)
        cooking = rng.randint(0, 7)
        features = Features(
            category_id=category, menu_count=1, total_quantity=quantity,
            cooking_order_count=cooking, pending_order_count=0,
            hour=9, day_of_week=0, is_weekend=0, is_peak_time=0,
            recent_order_count_10m=float(cooking), store_median_30=16.0,
            store_p75_30=20.0, category_median_100=17.0,
        )
        minutes = 7 + quantity + cooking + category / 4 + rng.uniform(-2, 2)
        orders.append(Completion(
            order_id=i, store_id=i % 5 + 1, source="demo", owner_completed=True,
            completed_at=start + timedelta(minutes=i), features=features,
            actual_minutes=minutes, raw_p50=16.0, raw_p75=20.0, model_version="fixture",
        ))
    return orders


def run_demo():
    orders = synthetic_orders()
    base = orders[:120]
    models = ModelManager(train_pair(base, [], "synthetic-base"))
    worker = Retrainer(models, base, "demo", StoreHistory())
    try:
        jobs = [worker.record(order) for order in orders[120:]]
        for job in jobs:
            job.result()
        comparison, = worker.comparisons
        print("Synthetic only: base 1-120, new 121-150 (x4), validation 151-180")
        print("Baseline:", comparison.old)
        print("Candidate:", comparison.new)
        print("Promoted:", comparison.promoted, "| Active:", models.current().version)
        return comparison
    finally:
        worker.close()


if __name__ == "__main__":
    run_demo()
