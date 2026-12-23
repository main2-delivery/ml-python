from fastapi import APIRouter, Depends

from app.core.security import verify_internal_key

from . import service
from .schemas import InsightRequest, InsightResult

router = APIRouter(prefix="/insight", tags=["insight"], dependencies=[Depends(verify_internal_key)])


# 운영 인사이트 (DUDU-131): 요약 숫자 → 오늘 할 일 3가지. LLM 이 실패해도 규칙 문구로 항상 200
@router.post("/daily", response_model=InsightResult)
async def daily(request: InsightRequest) -> InsightResult:
    return await service.daily(request)
