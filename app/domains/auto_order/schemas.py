from datetime import date

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic.alias_generators import to_camel

# store-server ↔ ml-python 자동 발주 (DUDU-42). 이름은 JSON(camelCase) 으로 주고받음
# store-server 는 데이터를 모아 보내고, 받은 발주량으로 초안을 저장한다. 예측과 발주량 계산은 여기서 한다


class _Camel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class Closure(_Camel):
    """휴무 기간 (store_closure). 지난 휴무는 학습에, 앞으로의 휴무는 예측에 쓴다. 양 끝 날짜 포함"""
    start: date
    end: date


class IngredientIn(_Camel):
    ingredient_id: int
    usage: list[float] = Field(max_length=800)   # 하루 사용량 (기준 단위). usage_start 부터 어제까지 하루 한 칸, 빈 날은 0. 최대 2년치 (실험 범위)
    usage_start: date                             # usage[0] 의 날짜. 재료 등록일보다 이르면 안 됨 (등록 전은 보내지 않음)
    stock: float                                  # 지금 장부 재고
    incoming: float = 0                           # 확정됐지만 아직 안 들어온 양
    safety_stock: float
    pack_qty: float = Field(gt=0)                 # 기본 거래처 포장 1개 양 (기준 단위)
    horizon_days: int = Field(ge=1, le=60)        # N: 며칠치를 시킬지
    plan: bool = True                             # False 면 학습에만 쓰고 발주량은 계산하지 않음 (다른 거래처 재료)


class PlanRequest(_Camel):
    store_id: int
    today: date                                   # 예측은 오늘부터 N일. 사용량은 어제까지
    closures: list[Closure] = Field(default_factory=list)
    ingredients: list[IngredientIn] = Field(min_length=1, max_length=300)

    @model_validator(mode="after")
    def _usage_ends_yesterday(self):
        for ing in self.ingredients:
            last = ing.usage_start.toordinal() + len(ing.usage) - 1
            if ing.usage and last != self.today.toordinal() - 1:
                raise ValueError(f"재료 {ing.ingredient_id}: usage 마지막 날이 어제가 아님")
        return self


class IngredientPlan(_Camel):
    ingredient_id: int
    method: str                    # model = LightGBM, recent = 쓴 만큼 시키기 (가게나 재료 기록이 8주 미만, 또는 모델 없음)
    history_days: int              # 이 재료의 기록 일수
    daily: list[float]             # 오늘부터 N일 하루 예측 사용량
    forecast_total: float          # N일 합계
    order_qty: float               # 발주량 (기준 단위, 포장 단위로 올림). 필요 없으면 0
    pack_count: int


class PlanResult(_Camel):
    model_version: int             # params.json 의 version
    model_action: str              # full = 어제까지 전체로 새로 학습, reuse = 오늘 이미 학습한 모델, none = 모델 안 씀
    model_trained_on: date | None  # 쓴 모델을 학습한 날
    ingredients: list[IngredientPlan]
