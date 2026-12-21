from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel


# 진행 중인 내 주문 하나 (Spring 이 로그인한 사람 것만 골라서 넣어 줌)
# 주소·전화번호·결제 정보는 받지 않음 (LLM 에 보낼 필요 없는 개인정보)
class ChatOrder(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    order_id: int
    store_name: str                              # 가게 이름
    status: str                                  # PENDING / ACCEPTED / COOKING / COOKED / DELIVERING
    ordered_at: datetime | None = None           # 주문 시각
    estimated_ready_at: datetime | None = None   # 조리 완료 예정 시각 (가게가 접수할 때 정함)
    remaining_minutes: int | None = None         # 배달 중일 때 도착까지 남은 분 (로봇 위치 기준)


# Spring 이 보내는 요청 JSON: {"userId": 1, "message": "내 주문 언제 와?", "orders": [...]}
# 파이썬 안에서는 user_id(뱀 표기), JSON 에서는 userId(낙타 표기)로 자동 변환
class ChatRequest(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    user_id: int                                        # 로그인한 사람 번호 (로그용)
    message: str = Field(min_length=1, max_length=300)  # 질문 (빈 질문·너무 긴 질문은 422 로 막음)
    orders: list[ChatOrder] = []                        # 진행 중인 내 주문 (최신순, 없으면 빈 목록)


# 확인 버튼 하나 (에이전트가 "제안"만 함. 실행은 사용자가 눌렀을 때 앱이 기존 API 로)
# 예) {"type": "CANCEL_ORDER", "label": "주문 취소하기", "orderId": 99366}
#     {"type": "UPDATE_NOTIFICATION", "label": "혜택·광고 알림 끄기", "setting": "marketingPush", "enabled": false}
class ChatAction(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    type: str                      # CANCEL_ORDER / UPDATE_NOTIFICATION
    label: str                     # 버튼 글자
    order_id: int | None = None    # CANCEL_ORDER 일 때
    setting: str | None = None     # UPDATE_NOTIFICATION 일 때 (orderPush / reviewPush / marketingPush / nightPush)
    enabled: bool | None = None    # 켜기 true / 끄기 false


# 돌려줄 응답 JSON: {"answer": "...", "sources": [...], "outOfScope": false, "topScore": 0.71, "action": null, "tools": [...]}
class ChatResponse(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    answer: str                          # 챗봇 답
    sources: list[str] = []              # 근거 (예: "리뷰 > 리뷰를 쓸 수 있는 조건", "내 주문 정보")
    out_of_scope: bool = False           # 범위 밖이라 거절했는지
    top_score: float | None = None       # 1등 조각 점수 (기준값 정할 때 보려고)
    action: ChatAction | None = None     # 확인 버튼 (에이전트가 취소·설정 변경을 제안했을 때만)
    tools: list[str] = []                # 에이전트가 부른 도구 순서 (발표·디버깅·평가용)


# Gemini 가 채워서 돌려줄 형식 (자유 문장 대신 이 모양의 JSON 으로만 답하게 강제)
class LlmAnswer(BaseModel):
    answer: str              # 사용자에게 보여 줄 답
    used_ids: list[str]      # 답에 실제로 쓴 정책 조각 id (예: ["07_review#1"])
    used_my_orders: bool     # [내 주문] 정보를 답에 썼는지
    out_of_scope: bool       # 정책·내 주문에 근거가 없거나 범위 밖 질문이면 true


# 자주 묻는 질문 하나 (정책 문서 조각 하나 = FAQ 하나)
class FaqItem(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    id: str          # 정책 조각 번호 (예: "02_coupon#2")
    category: str    # 분류 = 문서 이름 (예: "쿠폰")
    question: str    # 질문 = 소제목 (예: "쿠폰은 어떤 조건에서 쓸 수 있나요?")
    answer: str      # 답 = 본문
