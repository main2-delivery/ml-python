from functools import lru_cache
from threading import Lock

from fastapi import APIRouter, Depends, HTTPException
from lightgbm.basic import LightGBMError

from app.core.security import verify_internal_key

from .predictor import ModelManager, ModelPair
from .schemas import Health, ModelStatus, Prediction, PredictRequest
from .service import CookingService


router = APIRouter(prefix="/cooking", tags=["cooking"], dependencies=[Depends(verify_internal_key)])
_load_lock = Lock()


@lru_cache(maxsize=1)
def _load_service():
    return CookingService(ModelManager(ModelPair.original()))


def get_service():
    # 첫 요청이 동시에 들어와도 모델은 프로세스마다 한 번만 로딩한다.
    try:
        with _load_lock:
            return _load_service()
    except (OSError, ValueError, LightGBMError, RuntimeError) as error:
        raise HTTPException(503, "COOKING_MODEL_UNAVAILABLE") from error


@router.get("/health", response_model=Health)
def health(service: CookingService = Depends(get_service)):
    return Health(ready=True, version=service.models.current().version)


@router.get("/model/status", response_model=ModelStatus)
def status(service: CookingService = Depends(get_service)):
    pair = service.models.current()
    models = (pair.p50, pair.p75)
    return ModelStatus(
        ready=True, version=pair.version, features=pair.p50.feature_name(),
        trees=[m.num_trees() for m in models], alphas=[float(m.params["alpha"]) for m in models],
    )


@router.post("/predict", response_model=Prediction)
def predict(request: PredictRequest, service: CookingService = Depends(get_service)):
    try:
        return service.predict(request)
    except (ValueError, LightGBMError, RuntimeError) as error:
        raise HTTPException(503, "COOKING_PREDICTION_FAILED") from error
