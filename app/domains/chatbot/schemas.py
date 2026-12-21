from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel


# Spring 이 보내는 요청 JSON: {"userId": 1, "message": "리뷰 왜 안 써져요?"}
# 파이썬 안에서는 user_id(뱀 표기), JSON 에서는 userId(낙타 표기)로 자동 변환
class ChatRequest(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    user_id: int                                        # 로그인한 사람 번호 (3단계 주문 조회에서 씀)
    message: str = Field(min_length=1, max_length=300)  # 질문 (빈 질문·너무 긴 질문은 422 로 막음)


# 돌려줄 응답 JSON: {"answer": "...", "sources": [...], "outOfScope": false, "topScore": 0.71}
class ChatResponse(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    answer: str                          # 챗봇 답
    sources: list[str] = []              # 근거로 쓴 정책 (예: "리뷰 > 리뷰를 쓸 수 있는 조건")
    out_of_scope: bool = False           # 범위 밖이라 거절했는지
    top_score: float | None = None       # 1등 조각 점수 (기준값 정할 때 보려고)


# Gemini 가 채워서 돌려줄 형식 (자유 문장 대신 이 모양의 JSON 으로만 답하게 강제)
class LlmAnswer(BaseModel):
    answer: str              # 사용자에게 보여 줄 답
    used_ids: list[str]      # 답에 실제로 쓴 정책 조각 id (예: ["07_review#1"])
    out_of_scope: bool       # 정책에 근거가 없거나 범위 밖 질문이면 true
