from fastapi import APIRouter, Depends

from app.core.security import verify_internal_key
from app.domains.auto_order import service
from app.domains.auto_order.schemas import PlanRequest, PlanResult

# 자동 발주 (DUDU-42). store-server 만 내부 키로 부름. 가게 모델 파일만 저장하고 DB 는 건드리지 않음
router = APIRouter(prefix="/auto-order", tags=["auto-order"], dependencies=[Depends(verify_internal_key)])


# 학습이 수 초 걸릴 수 있어 일반 함수 (FastAPI 가 스레드에서 돌림)
@router.post("/plan", response_model=PlanResult, response_model_by_alias=True)
def plan(req: PlanRequest) -> PlanResult:
    return service.plan(req)
