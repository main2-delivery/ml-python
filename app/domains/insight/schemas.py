from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


# 운영 숫자 하나 (DUDU-131). owner-server 가 대시보드 숫자를 모아 보냄 — 개인정보 없이 숫자와 이름표만
class InsightMetric(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    key: str = Field(min_length=1, max_length=40)        # orders, churn_high_risk ...
    label: str = Field(min_length=1, max_length=40)      # 화면·LLM 용 이름 (주문 수)
    value: float
    unit: str = Field(default="", max_length=10)         # 건, 원, %, 명, 분
    previous: float | None = None                        # 비교 기간 값 (없으면 비교 안 함)
    higher_is_better: bool = True                        # 늘면 좋은 숫자인지 (거절률·이탈 위험은 False)


class InsightRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    period: str = Field(min_length=1, max_length=40)     # "2026-12-23 (어제와 비교)" 같은 설명
    metrics: list[InsightMetric] = Field(min_length=1, max_length=40)
    notes: list[str] = Field(default_factory=list, max_length=10)   # 이탈 위험 주요 이유 같은 짧은 문장


class InsightAction(BaseModel):
    title: str                                           # 한 줄 제목
    evidence: str                                        # 근거 숫자
    action: str                                          # 운영자가 할 일


class InsightResult(BaseModel):
    actions: list[InsightAction]
    source: Literal["llm", "rules"]                      # LLM 이 만들었는지, 규칙으로 대신했는지
    model: str | None = None
    fallback_reason: str | None = None
