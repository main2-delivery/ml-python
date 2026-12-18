from fastapi import APIRouter, Depends

from app.core.security import verify_internal_key
from app.domains.voice import service
from app.domains.voice.schemas import ParseRequest, ParseResult

# 이 라우터의 모든 API 는 내부 키가 있어야 호출 가능
router = APIRouter(prefix="/voice", tags=["voice"], dependencies=[Depends(verify_internal_key)])


@router.post("/parse", response_model=ParseResult, response_model_by_alias=True)
async def parse(req: ParseRequest) -> ParseResult:
    return await service.parse(req)