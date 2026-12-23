from fastapi import APIRouter, Depends, HTTPException

from app.core.security import verify_internal_key

from . import service
from .schemas import RunRequest, RunResult

router = APIRouter(prefix="/churn", tags=["churn"], dependencies=[Depends(verify_internal_key)])


# 이탈 예측 (DUDU-130): owner-server 가 저장소에 CSV 를 올린 뒤 폴더 이름(run_key)만 알려 줌
# → CSV 읽기 → 모델 3개 비교 → 1등으로 예측 → predictions.csv·model.pkl·metrics.json 올리기 → 비교표·결과 위치를 응답
# 3천 명 기준 수 초. 동기 함수라 FastAPI 가 스레드에서 돌려서 다른 요청을 막지 않음
@router.post("/run", response_model=RunResult)
def run(request: RunRequest) -> RunResult:
    try:
        return service.run(request)
    except FileNotFoundError as error:
        raise HTTPException(404, f"CSV_NOT_FOUND: {error}") from error
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
