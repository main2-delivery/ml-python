import json
import logging
from functools import lru_cache
from pathlib import Path

from app.domains.stock_correction import model
from app.domains.stock_correction.schemas import FitRequest, FitResult, IngredientIn, IngredientOut, MenuOut

log = logging.getLogger(__name__)
PARAMS = Path(__file__).with_name("params.json")


# 확정 숫자(params.json)는 한 번만 읽어서 계속 씀. 노트북(eval/stock_correction)이 내보낸 파일을 여기 둔다
@lru_cache
def hp() -> model.HP:
    return model.load_params(PARAMS)


@lru_cache
def model_version() -> int:
    return int(json.loads(PARAMS.read_text(encoding="utf-8")).get("version", 0))


def _intervals(ing: IngredientIn) -> tuple[list[dict], int]:
    """API 구간(시각) → 모델 구간(일 번호). 첫 구간 시작을 0일로 둠"""
    if not ing.intervals:
        return [], 0
    origin = ing.intervals[0].start_at
    day = lambda t: (t - origin).total_seconds() / 86400
    out = [dict(start_day=day(iv.start_at), end_day=day(iv.end_at), days=max(day(iv.end_at) - day(iv.start_at), 1.0),
                actual=iv.actual_usage, start_stock=iv.start_stock, end_stock=iv.end_stock, sold=iv.sold)
           for iv in ing.intervals]
    return out, out[-1]["end_day"]


def fit_one(ing: IngredientIn) -> IngredientOut:
    intervals, now_day = _intervals(ing)
    r = model.fit(intervals, ing.recipe, now_day=now_day, hp=hp()) if ing.recipe else None
    if r is None:
        return IngredientOut(ingredient_id=ing.ingredient_id, interval_count=len(intervals), computed=False)
    return IngredientOut(
        ingredient_id=ing.ingredient_id, interval_count=len(intervals), computed=True,
        k_common=r["K"], waste_per_day=r["waste_per_day"],
        menus=[MenuOut(menu_id=m["menu_id"], k=m["k"], sd=m["sd"], recipe_qty=m["qty"],
                       new_qty=m["new_qty"], suggest=m["suggest"]) for m in r["menus"]],
    )


def fit(req: FitRequest) -> FitResult:
    result = FitResult(model_version=model_version(), ingredients=[fit_one(i) for i in req.ingredients])
    suggested = sum(m.suggest for i in result.ingredients for m in i.menus)
    log.info("실사 보정 storeId=%s 재료 %d개, 제안 %d건", req.store_id, len(result.ingredients), suggested)
    return result
