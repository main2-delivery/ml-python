from fastapi import APIRouter, Depends

from app.clients.ddip import DdipClient, get_ddip_client
from app.core.security import verify_internal_key
from app.domains.voice import service
from app.domains.voice.schemas import ParseRequest, ParseResult

# 이 라우터의 모든 API 는 내부 키가 있어야 호출 가능 (Spring 만 부름)
router = APIRouter(prefix="/voice", tags=["voice"], dependencies=[Depends(verify_internal_key)])


@router.post("/parse", response_model=ParseResult, response_model_by_alias=True)
async def parse(req: ParseRequest, client: DdipClient = Depends(get_ddip_client)) -> ParseResult:
    return await service.parse(req, client)
