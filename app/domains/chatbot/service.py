"""AI 상담 챗봇 (RAG + 내 주문 조회)

질문 → 비슷한 정책 조각 찾기 → 점수가 낮으면 바로 거절
     → 아니면 Gemini 에 [규칙 + 정책 조각 + 내 주문 + 질문] → 답
내 주문은 LLM 이 고르게 하지 않고 Spring 이 로그인한 사람 것만 항상 넣어 줌 (다른 사람 주문을 볼 수 없음)
"""
import asyncio
import logging

from google.genai import errors, types

from app.core.config import get_settings
from app.domains.chatbot.policy_index import Chunk, embed, genai_client, get_index
from app.domains.chatbot.schemas import ChatOrder, ChatRequest, ChatResponse, LlmAnswer

log = logging.getLogger(__name__)

OUT_OF_SCOPE = "그 부분은 제가 도와드리기 어려워요. 띱 이용하시면서 궁금한 점이 있으면 편하게 물어봐 주세요."   # 점수 기준에서 바로 거절할 때 (LLM 안 부름)
UNAVAILABLE = "지금은 상담을 이용할 수 없어요. 잠시 후 다시 시도해 주세요."
MY_ORDERS = "내 주문 정보"

# 주문 상태 코드 → 사람이 읽는 말 (LLM 이 코드를 마음대로 해석하지 않게 미리 바꿔서 넣음)
STATUS_TEXT = {
    "PENDING": "가게 접수 대기 중",
    "ACCEPTED": "가게가 주문을 접수함",
    "COOKING": "조리 중",
    "COOKED": "조리 완료, 배달 출발 대기 중",
    "DELIVERING": "배달 중",
}

SYSTEM = """너는 배달앱 '띱'의 AI 상담 챗봇이다.

규칙
- 아래 [정책]과 [내 주문]에 있는 내용만 근거로 답한다. 둘 다에 없는 내용은 지어내지 않는다.
- 내 주문의 상태·도착 시간 질문은 [내 주문]만 보고 답한다.
  - 진행 중인 주문이 없으면 "지금 진행 중인 주문이 없어요."라고 답한다.
  - 주문이 1개면 그 주문의 상태와 시간을 알려 준다.
  - 주문이 2개 이상이면 가게 이름과 함께 주문마다 모두 알려 준다.
  - [내 주문]에 없는 시간은 지어내지 않는다. 시간이 없으면 상태만 알려 준다.
- 주문 취소·변경·환불은 직접 해 줄 수 없다. [정책]에 방법이 있으면 그 방법만 안내한다.
- 띱 이용 질문인데 [정책]과 [내 주문] 어디에도 답이 없으면 out_of_scope 를 true 로 하고
  answer 에 "그 부분은 지금 확인해 드리기 어려워요. 고객센터 전화 상담을 이용해 주세요."라고 쓴다.
- 음식·메뉴 추천, 잡담, 날씨, 길 안내, 법률·의료, 다른 사람 정보 같은 띱과 상관없는 말은 out_of_scope 를 true 로 한다.
  이때 answer 는 그 말에 맞춰 한두 문장으로 짧고 자연스럽게 답한다.
  도와드릴 수 없다는 걸 부드럽게 말하고, 띱 이용 중 궁금한 점을 물어보도록 권한다.
  이때도 정보·추천·행사·사실은 지어내지 않는다.
  예) "같이 축구 하러 갈래?" → "저는 함께 갈 수 없어요. 띱 이용하시면서 궁금한 점이 있으면 편하게 물어봐 주세요."
  예) "오늘 치킨 먹고 싶다" → "메뉴 추천은 도와드리기 어려워요. 주문하시다가 궁금한 점이 생기면 말씀해 주세요."
- 환불·보상 금액이나 처리를 약속하지 않는다.
- 존댓말로 3문장 이내로 답한다. 주문이 여러 개면 주문마다 한 줄씩 써도 된다.
- used_ids 에는 답에 실제로 쓴 정책 조각 id 만 넣는다. [내 주문]을 썼으면 used_my_orders 를 true 로 한다."""


# 내 주문 목록 → LLM 에 넣을 글 (시간 계산·상태 해석은 여기서 끝내고 LLM 은 읽기만)
def _orders_text(orders: list[ChatOrder]) -> str:
    if not orders:
        return "진행 중인 주문 없음"
    lines = []
    for o in orders:
        parts = [STATUS_TEXT.get(o.status, o.status)]
        if o.ordered_at:
            parts.append(f"{o.ordered_at:%H:%M} 주문")
        if o.status == "DELIVERING" and o.remaining_minutes is not None:
            parts.append(f"도착까지 약 {o.remaining_minutes}분")
        elif o.status in ("ACCEPTED", "COOKING") and o.estimated_ready_at:
            parts.append(f"조리 완료 예정 {o.estimated_ready_at:%H:%M}")
        lines.append(f"- {o.store_name}: " + ", ".join(parts))
    return f"진행 중인 주문 {len(orders)}개\n" + "\n".join(lines)


# Gemini 한 번 부르기 (503 과부하면 예비 모델로 한 번 더, 음성 주문과 같은 방식)
async def _ask(prompt: str) -> LlmAnswer:
    settings = get_settings()
    models = [settings.gemini_model]
    if settings.gemini_fallback_model:
        models.append(settings.gemini_fallback_model)

    for n, model in enumerate(models):
        try:
            res = await genai_client().aio.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM,
                    temperature=0,                          # 같은 질문엔 같은 답 (마음대로 바꿔 말하지 않게)
                    response_mime_type="application/json",  # 답을 JSON 으로만
                    response_schema=LlmAnswer,              # 그 JSON 모양은 LlmAnswer 로 강제
                ),
            )
            return res.parsed or LlmAnswer.model_validate_json(res.text)
        except errors.ServerError as e:
            if e.code != 503 or n == len(models) - 1:
                raise
            log.info("Gemini 503 (%s) → 예비 모델로 다시 시도", model)
    raise RuntimeError("unreachable")


# 1) 질문 → 벡터 → 비슷한 정책 조각 k개 (점수 높은 순)
async def retrieve(message: str) -> list[tuple[Chunk, float]]:
    query_vec = (await embed([message], "RETRIEVAL_QUERY"))[0]
    return get_index().search(query_vec, get_settings().chat_top_k)


# 2) 찾은 조각 + 내 주문으로 Gemini 에게 답 받기 (평가 스크립트도 이 함수를 그대로 씀)
async def generate(req: ChatRequest, hits: list[tuple[Chunk, float]]) -> ChatResponse:
    settings = get_settings()
    top_score = round(hits[0][1], 3)

    # 정책 조각마다 <id> 를 붙여서 어떤 조각을 썼는지 돌려받음
    policy = "\n\n".join(f"<{c.id}> [{c.doc}] {c.title}\n{c.text}" for c, _ in hits)
    prompt = f"[정책]\n{policy}\n\n[내 주문]\n{_orders_text(req.orders)}\n\n[질문]\n{req.message}"
    result = await asyncio.wait_for(_ask(prompt), timeout=settings.llm_timeout_seconds)

    # 범위 밖이면 LLM 이 질문에 맞춰 쓴 짧은 거절 문장을 그대로 씀 (비어 있으면 기본 문구)
    if result.out_of_scope:
        return ChatResponse(answer=result.answer.strip() or OUT_OF_SCOPE, out_of_scope=True, top_score=top_score)

    # LLM 이 말한 id 중 실제로 넣어 준 조각만 근거로 인정 (없는 id 를 지어내도 걸러짐)
    by_id = {c.id: c for c, _ in hits}
    sources = [by_id[i].label() for i in result.used_ids if i in by_id]
    if result.used_my_orders:
        sources.append(MY_ORDERS)
    return ChatResponse(answer=result.answer, sources=sources, top_score=top_score)


async def answer(req: ChatRequest) -> ChatResponse:
    settings = get_settings()
    if not settings.gemini_api_key:                          # 키 없으면 동작 불가
        return ChatResponse(answer=UNAVAILABLE)

    try:
        hits = await retrieve(req.message)
        top_score = round(hits[0][1], 3)
        log.info("chat user=%s q=%s 주문=%d개 top=%s", req.user_id, req.message, len(req.orders),
                 [(c.id, round(s, 3)) for c, s in hits])

        # 1등 점수가 기준보다 낮으면 LLM 부르지 않고 바로 거절 (돈·시간 아끼고, 지어낼 기회도 없앰)
        if top_score < settings.chat_min_score:
            return ChatResponse(answer=OUT_OF_SCOPE, out_of_scope=True, top_score=top_score)

        return await generate(req, hits)

    except FileNotFoundError:
        log.error("정책 색인 파일 없음 → python -m app.domains.chatbot.build_index 먼저 실행")
        return ChatResponse(answer=UNAVAILABLE)
    except Exception:                                         # 시간 초과·Gemini 오류 등 → 앱이 멈추지 않게 안내 문구
        log.exception("chat 실패")
        return ChatResponse(answer=UNAVAILABLE)
