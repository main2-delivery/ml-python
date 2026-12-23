import asyncio
import json
import logging

from google import genai
from google.genai import types

from app.core.config import get_settings

from . import rules
from .schemas import InsightAction, InsightRequest, InsightResult

logger = logging.getLogger(__name__)

SYSTEM = (
    "너는 로봇 배달 플랫폼 '띱'의 운영 분석가야. 관리자에게 오늘 할 일 정확히 3가지를 한국어로 제안해. "
    "주어진 숫자만 근거로 쓰고, 없는 숫자를 지어내지 마. "
    "각 항목은 title(20자 이내), evidence(근거 숫자를 그대로 인용), action(운영자가 바로 할 수 있는 행동 한 문장)으로. "
    "나빠진 숫자, 이탈 위험, 배차·로봇 상태 순서로 중요하게 봐."
)

# 응답 모양을 고정 (JSON 스키마) → 파싱 실패를 줄임
RESPONSE_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "actions": types.Schema(
            type=types.Type.ARRAY,
            min_items=3,
            max_items=3,
            items=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "title": types.Schema(type=types.Type.STRING),
                    "evidence": types.Schema(type=types.Type.STRING),
                    "action": types.Schema(type=types.Type.STRING),
                },
                required=["title", "evidence", "action"],
            ),
        )
    },
    required=["actions"],
)

_client: genai.Client | None = None


def _get_client(api_key: str) -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=api_key)
    return _client


def _prompt(request: InsightRequest) -> str:
    lines = [f"기간: {request.period}", "숫자:"]
    for m in request.metrics:
        compare = f" (이전 {m.previous:g}{m.unit})" if m.previous is not None else ""
        good = "높을수록 좋음" if m.higher_is_better else "낮을수록 좋음"
        lines.append(f"- {m.label}: {m.value:g}{m.unit}{compare} [{good}]")
    if request.notes:
        lines.append("참고:")
        lines.extend(f"- {note}" for note in request.notes)
    return "\n".join(lines)


def _fallback(request: InsightRequest, reason: str) -> InsightResult:
    return InsightResult(actions=rules.build(request), source="rules", fallback_reason=reason)


async def daily(request: InsightRequest) -> InsightResult:
    settings = get_settings()
    if not settings.gemini_api_key:
        return _fallback(request, "LLM 키 없음")
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM,
        temperature=0.3,
        response_mime_type="application/json",
        response_schema=RESPONSE_SCHEMA,
    )
    try:
        response = await asyncio.wait_for(
            _get_client(settings.gemini_api_key).aio.models.generate_content(
                model=settings.gemini_model, contents=_prompt(request), config=config),
            timeout=settings.insight_timeout_seconds,
        )
        data = json.loads(response.text or "{}")
        actions = [InsightAction(**item) for item in data.get("actions", [])][:3]
        if len(actions) < 3:
            return _fallback(request, "LLM 응답 항목 부족")
        return InsightResult(actions=actions, source="llm", model=settings.gemini_model)
    except asyncio.TimeoutError:
        return _fallback(request, "LLM 시간 초과")
    except Exception as error:   # 키 오류·과부하·JSON 깨짐 → 화면은 규칙 문구로라도 보여 줌
        logger.warning("인사이트 LLM 실패: %s", error)
        return _fallback(request, "LLM 호출 실패")
