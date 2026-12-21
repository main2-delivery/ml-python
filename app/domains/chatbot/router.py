from fastapi import APIRouter, Depends

from app.core.security import verify_internal_key
from app.domains.chatbot import faq, service
from app.domains.chatbot.schemas import ChatRequest, ChatResponse, FaqItem

# 이 라우터의 API 는 내부 키가 있어야 호출 가능 (Spring 만 부름, 앱이 직접 못 부름)
router = APIRouter(prefix="/chat", tags=["chatbot"], dependencies=[Depends(verify_internal_key)])


@router.post("", response_model=ChatResponse, response_model_by_alias=True)
async def chat(req: ChatRequest) -> ChatResponse:
    return await service.answer(req)


# 자주 묻는 질문 목록 (LLM 안 부름, 정책 문서 그대로)
@router.get("/faq", response_model=list[FaqItem], response_model_by_alias=True)
async def faq_list() -> list[FaqItem]:
    return faq.list_faq()
