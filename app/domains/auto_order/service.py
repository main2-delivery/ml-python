"""자동 발주 예측·발주량 계산 (DUDU-42)

흐름 (store-server 가 재료 하나가 안전재고 밑으로 내려갔을 때 그 가게 데이터로 부름)
  1) 가게 모델 준비: 그 가게의 어제까지 기록 전체로 빈 모델에서 새로 학습 (이어 붙이기는 노트북 E7 에서 가장 나빴음).
     같은 날 같은 가게가 다시 부르면 그날 학습한 모델을 메모리에서 다시 씀. 파일로 저장하지 않음
  2) 재료마다 오늘부터 N일 하루 사용량 예측
       가게 기록이나 그 재료 기록이 min_history_days 미만, 모델 없음 → 쓴 만큼 시키기 (최근 14일 하루 평균)
       그 밖 → LightGBM (목표 배수 × 평범한 날 최근 28일 평균)
  3) 발주량 = N일 예측 합계 + 안전재고 − (재고 + 오는 중) → 포장 단위로 올림, 0 이하면 0
숫자 근거는 eval/auto_order/auto_order_experiments.ipynb, 확정 값은 params.json
"""
import json
import logging
import math
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from collections import OrderedDict
from threading import Lock

import lightgbm as lgb
import numpy as np
import pandas as pd

from app.domains.auto_order.features import CATEGORICAL, FEATURES, build_rows, calendar, origin_features
from app.domains.auto_order.schemas import IngredientIn, IngredientPlan, PlanRequest, PlanResult

log = logging.getLogger(__name__)
PARAMS = Path(__file__).with_name("params.json")
RECENT_DAYS = 14
_locks: dict[int, Lock] = {}
_locks_guard = Lock()
_today_models: "OrderedDict[int, tuple[date, lgb.Booster]]" = OrderedDict()   # 가게 → (학습한 날, 모델). 같은 날 재사용용
CACHE_STORES = 256


@lru_cache
def params() -> dict:
    return json.loads(PARAMS.read_text(encoding="utf-8"))


def _store_lock(store_id: int) -> Lock:
    """같은 가게 요청이 동시에 와도 학습은 한 번에 하나 (두 번째는 첫 번째가 학습한 모델을 다시 씀)"""
    with _locks_guard:
        return _locks.setdefault(store_id, Lock())


def _lgb_params(p: dict) -> dict:
    return dict(objective=p["objective"], num_leaves=p["num_leaves"], learning_rate=p["learning_rate"],
                min_data_in_leaf=p["min_data_in_leaf"], feature_fraction=p["feature_fraction"], lambda_l2=p["lambda_l2"],
                verbosity=-1, num_threads=1, seed=42, deterministic=True, force_col_wise=True)


def _frame(req: PlanRequest):
    """요청 → 날짜 × 재료 사용량 표 (등록 전 NaN) + 달력. 0번 날 = 가장 이른 usage_start"""
    start = min(i.usage_start for i in req.ingredients if i.usage) if any(i.usage for i in req.ingredients) else req.today
    horizon = max(i.horizon_days for i in req.ingredients)
    days = (req.today - start).days + horizon
    usage = pd.DataFrame(np.nan, index=range(days), columns=[i.ingredient_id for i in req.ingredients])
    for ing in req.ingredients:
        off = (ing.usage_start - start).days
        usage.iloc[off: off + len(ing.usage), usage.columns.get_loc(ing.ingredient_id)] = ing.usage
    return start, usage, calendar(start, days, req.closures)


def _recent(usage: pd.DataFrame, t: int, ing: int, H: int) -> np.ndarray:
    x = usage[ing].iloc[max(0, t - RECENT_DAYS + 1): t + 1].dropna()
    return np.full(H, float(x.mean()) if len(x) else 0.0)


def _train_rows(usage, cal, feats, t: int, H: int, lo: int) -> pd.DataFrame:
    rows = build_rows(usage, cal, range(max(0, lo), t), H, feats)
    return rows[rows["_d"] <= t] if len(rows) else rows


def _prepare_model(req: PlanRequest, usage, cal, feats, t: int, store_age: int):
    """(모델 또는 None, 한 일 full/reuse/none, 학습한 날)"""
    p = params()
    if store_age < p["min_history_days"]:
        return None, "none", None
    cached = _today_models.get(req.store_id)
    if cached and cached[0] == req.today:
        _today_models.move_to_end(req.store_id)
        return cached[1], "reuse", cached[0]
    lo = t - p["window"] if p["window"] else 0
    rows = _train_rows(usage, cal, feats, t, p["train_horizon"], lo)
    if len(rows) < 200:
        return None, "none", None
    data = lgb.Dataset(rows[FEATURES], label=rows["y"], categorical_feature=CATEGORICAL, free_raw_data=False)
    booster = lgb.train(_lgb_params(p), data, num_boost_round=p["rounds"])
    _today_models[req.store_id] = (req.today, booster)
    _today_models.move_to_end(req.store_id)
    while len(_today_models) > CACHE_STORES:
        _today_models.popitem(last=False)
    return booster, "full", req.today


def _order(ing: IngredientIn, total: float) -> tuple[float, int]:
    want = total + ing.safety_stock - (ing.stock + ing.incoming)
    if want <= 0:
        return 0.0, 0
    packs = math.ceil(want / ing.pack_qty - 1e-9)
    return packs * ing.pack_qty, packs


def plan(req: PlanRequest) -> PlanResult:
    p = params()
    start, usage, cal = _frame(req)
    t = (req.today - start).days - 1                       # 어제 (사용량이 확정된 마지막 날)
    ages = {i.ingredient_id: len(i.usage) for i in req.ingredients}
    store_age = max(ages.values())
    feats = origin_features(usage, cal)
    with _store_lock(req.store_id):
        booster, action, full_on = _prepare_model(req, usage, cal, feats, t, store_age) if t >= 0 else (None, "none", None)
    targets = [i for i in req.ingredients if i.plan]
    model_ok = {i.ingredient_id for i in targets if booster is not None and ages[i.ingredient_id] >= p["min_history_days"]}
    preds = {}
    if model_ok:
        H = max(i.horizon_days for i in targets)
        rows = build_rows(usage, cal, [t], H, feats, with_target=False, only=model_ok)
        if len(rows):
            rows["pred"] = np.maximum(booster.predict(rows[FEATURES]), 0) * rows["_level"]
            for ing, g in rows.groupby("_ing"):
                v = np.zeros(H)
                v[(g["h"] - 1).to_numpy()] = g["pred"].to_numpy()
                preds[ing] = v
    out = []
    for ing in targets:
        H = ing.horizon_days
        if ing.ingredient_id in preds:
            daily, method = preds[ing.ingredient_id][:H], "model"
        else:
            daily, method = (_recent(usage, t, ing.ingredient_id, H) if t >= 0 else np.zeros(H)), "recent"
        total = float(daily.sum())
        qty, packs = _order(ing, total)
        out.append(IngredientPlan(ingredient_id=ing.ingredient_id, method=method, history_days=ages[ing.ingredient_id],
                                  daily=[round(float(x), 2) for x in daily], forecast_total=round(total, 2),
                                  order_qty=qty, pack_count=packs))
    log.info("auto-order plan store=%s action=%s targets=%d model=%d", req.store_id, action, len(targets), len(preds))
    return PlanResult(model_version=int(p.get("version", 1)), model_action=action, model_trained_on=full_on,
                      ingredients=out)
