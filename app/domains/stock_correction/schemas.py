from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

# store-server ↔ ml-python 실사 보정 (DUDU-65). 이름은 JSON(camelCase) 으로 주고받음


class _Camel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


# 실사 구간 한 줄 = 같은 재료를 센 시각 ~ 다음 센 시각 (store-server 의 stocktake_interval)
class IntervalIn(_Camel):
    start_at: datetime
    end_at: datetime
    actual_usage: int                                  # 앞 실사 + 입고 − 사유 있는 폐기 − 뒤 실사
    start_stock: int                                   # 앞 실사 때 센 재고 (실사 오차 크기 계산용)
    end_stock: int
    sold: dict[int, int] = Field(default_factory=dict) # {menuId: 구간 안 판매 수}


class IngredientIn(_Camel):
    ingredient_id: int
    recipe: dict[int, int]                             # {menuId: 지금 레시피 양} (이 재료를 쓰는 메뉴만)
    intervals: list[IntervalIn]                        # 이 재료의 실사 구간 전부 (오래된 것부터)


class FitRequest(_Camel):
    store_id: int                                      # 로그용
    ingredients: list[IngredientIn] = Field(min_length=1, max_length=200)


class MenuOut(_Camel):
    menu_id: int
    k: float                                           # 지금 레시피 대비 실제 사용 배수
    sd: float                                          # k 의 흔들림
    recipe_qty: int
    new_qty: int                                       # 제안 레시피
    suggest: bool                                      # 흔들림을 빼고도 허용 오차 밖일 때만 True


class IngredientOut(_Camel):
    ingredient_id: int
    interval_count: int
    computed: bool                                     # 구간이 3개 미만이면 계산하지 않음 (menus 비어 있음)
    k_common: float | None = None                      # 재료 공통값 K
    waste_per_day: float | None = None                 # 메뉴와 상관없는 하루 로스
    menus: list[MenuOut] = Field(default_factory=list)


class FitResult(_Camel):
    model_version: int
    ingredients: list[IngredientOut]
