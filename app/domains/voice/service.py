from app.domains.voice.schemas import Intent, ParseRequest, ParseResult


# 음성 주문 파이프라인: ① 의도 → ② 가게 → ③ 메뉴 후보 → ④ 후보 안에서 고르기
# 지금은 뼈대만. 다음 단계에서 matcher(rapidfuzz)·llm 을 붙임
async def parse(req: ParseRequest) -> ParseResult:
    return ParseResult(
        status="NOT_UNDERSTOOD",
        intent=Intent.UNKNOWN,
        question="아직 준비 중이에요. 다시 말해 주세요.",
    )