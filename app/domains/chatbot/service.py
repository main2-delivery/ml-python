"""AI 상담 챗봇 (RAG)

질문 → 비슷한 정책 조각 찾기 → 점수가 낮으면 바로 거절 → 아니면 Gemini 에 [규칙 + 정책 조각 + 질문] → 답
"""
import asyncio
import logging

from google.genai import errors, types

from app.core.config import get_settings
from app.domains.chatbot.policy_index import embed, genai_client, get_index
from app.domains.chatbot.schemas import ChatRequest, ChatResponse, LlmAnswer

log = logging.getLogger(__name__)

OUT_OF_SCOPE = "죄송해요, 그 질문은 띱 이용 안내 범위 밖이라 답하기 어려워요. 주문·배달·리뷰·주소·알림에 대해 물어봐 주세요."
UNAVAILABLE = "지금은 상담을 이용할 수 없어요. 잠시 후 다시 시도해 주세요."

SYSTEM = """너는 배달앱 '띱'의 AI 상담 챗봇이다.

규칙
- 아래 [정책]에 있는 내용만 근거로 답한다. [정책]에 없는 내용은 지어내지 않는다.
- [정책]에 답이 없으면 answer 에 "그 부분은 확인이 어려워요."라고 쓰고 out_of_scope 를 true 로 한다.
- 음식 추천, 잡담, 날씨, 법률·의료, 다른 사람 정보 질문은 out_of_scope 를 true 로 한다.
- 환불·보상 금액이나 처리를 약속하지 않는다.
- 앱에서 할 수 있는 방법이 [정책]에 있으면 같이 알려 준다.
- 존댓말로 3문장 이내로 답한다.
- used_ids 에는 답에 실제로 쓴 정책 조각 id 만 넣는다."""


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


async def answer(req: ChatRequest) -> ChatResponse:
    settings = get_settings()
    if not settings.gemini_api_key:                          # 키 없으면 동작 불가
        return ChatResponse(answer=UNAVAILABLE)

    try:
        # 1) 질문 → 벡터 → 비슷한 정책 조각 k개
        query_vec = (await embed([req.message], "RETRIEVAL_QUERY"))[0]
        hits = get_index().search(query_vec, settings.chat_top_k)
        top_score = round(hits[0][1], 3)
        log.info("chat 검색 q=%s top=%s", req.message, [(c.id, round(s, 3)) for c, s in hits])

        # 2) 1등 점수가 기준보다 낮으면 LLM 부르지 않고 바로 거절 (돈·시간 아끼고, 지어낼 기회도 없앰)
        if top_score < settings.chat_min_score:
            return ChatResponse(answer=OUT_OF_SCOPE, out_of_scope=True, top_score=top_score)

        # 3) Gemini 에 넣을 글 조립: 정책 조각마다 <id> 를 붙여서 어떤 조각을 썼는지 돌려받음
        policy = "\n\n".join(f"<{c.id}> [{c.doc}] {c.title}\n{c.text}" for c, _ in hits)
        prompt = f"[정책]\n{policy}\n\n[질문]\n{req.message}"
        result = await asyncio.wait_for(_ask(prompt), timeout=settings.llm_timeout_seconds)

        # 4) LLM 이 말한 id 중 실제로 넣어 준 조각만 근거로 인정 (없는 id 를 지어내도 걸러짐)
        by_id = {c.id: c for c, _ in hits}
        sources = [by_id[i].label() for i in result.used_ids if i in by_id]
        if result.out_of_scope:                              # 범위 밖이면 LLM 문장 대신 정해진 안내 문구로 통일
            return ChatResponse(answer=OUT_OF_SCOPE, out_of_scope=True, top_score=top_score)
        return ChatResponse(answer=result.answer, sources=sources,
                            out_of_scope=result.out_of_scope, top_score=top_score)

    except FileNotFoundError:
        log.error("정책 색인 파일 없음 → python -m app.domains.chatbot.build_index 먼저 실행")
        return ChatResponse(answer=UNAVAILABLE)
    except Exception:                                         # 시간 초과·Gemini 오류 등 → 앱이 멈추지 않게 안내 문구
        log.exception("chat 실패")
        return ChatResponse(answer=UNAVAILABLE)
