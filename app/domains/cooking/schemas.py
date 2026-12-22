from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, PositiveInt, model_validator


class Features(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False, frozen=True)

    category_id: int = Field(ge=1, le=14)
    menu_count: PositiveInt
    total_quantity: PositiveInt
    cooking_order_count: int = Field(ge=0)
    pending_order_count: int = Field(ge=0)
    hour: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)
    is_weekend: int = Field(ge=0, le=1)
    is_peak_time: int = Field(ge=0, le=1)
    recent_order_count_10m: float = Field(ge=0)
    store_median_30: float = Field(ge=0)
    store_p75_30: float = Field(ge=0)
    category_median_100: float = Field(ge=0)


class PredictRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    order_id: PositiveInt
    store_id: PositiveInt
    mode: Literal["normal", "busy"]
    source: Literal["real", "demo"]
    features: Features


class Prediction(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    order_id: int
    model_version: str
    raw_p50: float
    raw_p75: float
    adjusted_p50: float
    adjusted_p75: float
    history_count: int
    display_minutes: int
    decision: Literal["manual", "auto_eligible", "review", "restricted"]
    unit: Literal["virtual_minutes"] = "virtual_minutes"
    completion: Literal["owner_button"] = "owner_button"


class Health(BaseModel):
    ready: bool
    version: str


class ModelStatus(Health):
    features: list[str]
    trees: list[int]
    alphas: list[float]


class Completion(BaseModel):
    """서버 내부 완료 이벤트 계약 초안. 주문 접수 당시 특성과 예측을 보존한다."""

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False, frozen=True)

    order_id: PositiveInt
    store_id: PositiveInt
    source: Literal["real", "demo"]
    completed_at: AwareDatetime
    owner_completed: bool
    speed_at_acceptance: float = Field(default=1.0, ge=1, le=60)
    features: Features
    actual_minutes: float = Field(gt=0)
    raw_p50: float = Field(ge=0)
    raw_p75: float = Field(ge=0)
    model_version: str = Field(min_length=1)

    @model_validator(mode="after")
    def check_speed(self):
        if self.source == "real" and self.speed_at_acceptance != 1:
            raise ValueError("배속 주문은 시연 데이터로 구분해야 합니다.")
        return self
