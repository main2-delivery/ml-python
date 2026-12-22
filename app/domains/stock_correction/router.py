from fastapi import APIRouter, Depends

from app.core.security import verify_internal_key
from app.domains.stock_correction import service
from app.domains.stock_correction.schemas import FitRequest, FitResult

# 실사 보정 (DUDU-65). store-server 만 내부 키로 부름. 계산만 하고 아무것도 저장하지 않음
router = APIRouter(prefix="/stock-correction", tags=["stock-correction"], dependencies=[Depends(verify_internal_key)])


# 계산이 몇 밀리초라 async 대신 일반 함수 (FastAPI 가 스레드에서 돌림)
@router.post("/fit", response_model=FitResult, response_model_by_alias=True)
def fit(req: FitRequest) -> FitResult:
    return service.fit(req)
