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
    sources: list["SourceVersion"] = []   # 실제·시연 모델 버전 (재학습으로 따로 바뀜)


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


class RetrainSample(BaseModel):
    """재학습 표본 1건: 접수 때 입력 13개 + 점주 조리 완료로 알게 된 정답(가상 분)."""

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False, frozen=True)

    features: Features
    actual_minutes: float = Field(gt=0, le=240)


class RetrainRequest(BaseModel):
    """owner-server 가 마지막 교체 이후 완료분을 시간순으로 나눠 보냄: 앞쪽 학습, 뒤쪽 교체 검증."""

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    source: Literal["real", "demo"]
    train: list[RetrainSample] = Field(min_length=10)
    gate: list[RetrainSample] = Field(min_length=5)


class RetrainScores(BaseModel):
    mae: float
    pinball: float
    coverage: float


class RetrainResult(BaseModel):
    source: Literal["real", "demo"]
    base_version: str
    version: str
    promoted: bool
    old: RetrainScores
    new: RetrainScores
    train_count: int
    gate_count: int
    seconds: float


class SourceVersion(BaseModel):
    source: Literal["real", "demo"]
    version: str
    trees: list[int]
