from functools import lru_cache
from threading import Lock

from fastapi import APIRouter, Depends, HTTPException
from lightgbm.basic import LightGBMError

from app.core.security import verify_internal_key

from . import model_store
from .online_retraining import OnlineRetrainer
from .predictor import ModelManager, ModelPair
from .schemas import Health, ModelStatus, Prediction, PredictRequest, RetrainRequest, RetrainResult, SourceVersion
from .service import CookingService
from .store_model import StoreModels, StorePredictRequest, StorePrediction, StoreTrainRequest, StoreTrainResult


router = APIRouter(prefix="/cooking", tags=["cooking"], dependencies=[Depends(verify_internal_key)])
_load_lock = Lock()


@lru_cache(maxsize=1)
def _load_service():
    # 재학습으로 교체된 모델이 저장돼 있으면 그걸로, 없으면 원본으로 시작
    original = ModelPair.original()
    real = ModelManager(model_store.load_active("real", original))
    demo = ModelManager(model_store.load_active("demo", original))
    return CookingService(real, demo=demo)


@lru_cache(maxsize=1)
def _load_retrainer():
    return OnlineRetrainer(get_service().managers)


@lru_cache(maxsize=1)
def _load_store_models():
    return StoreModels(get_service().managers)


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
        sources=[SourceVersion(source=name, version=m.current().version,
                               trees=[m.current().p50.num_trees(), m.current().p75.num_trees()])
                 for name, m in service.managers.items()],
    )


@router.post("/predict", response_model=Prediction)
def predict(request: PredictRequest, service: CookingService = Depends(get_service)):
    try:
        return service.predict(request)
    except (ValueError, LightGBMError, RuntimeError) as error:
        raise HTTPException(503, "COOKING_PREDICTION_FAILED") from error


# 재학습 (DUDU-116 노트북 07, V30): owner-server 가 완료 30건마다 호출. 통과하면 이 source 모델만 교체
@router.post("/retrain", response_model=RetrainResult)
def retrain(request: RetrainRequest, service: CookingService = Depends(get_service)):
    try:
        return _load_retrainer().retrain(request)
    except (ValueError, LightGBMError, RuntimeError, OSError) as error:
        raise HTTPException(503, "COOKING_RETRAIN_FAILED") from error


# 매장 전용 모델 (DUDU-116 매장별 학습): 매장 직접 접수·완료 30건마다 owner-server 가 호출. 통과하면 이 매장만 교체
@router.post("/store-model/train", response_model=StoreTrainResult)
def store_train(request: StoreTrainRequest, service: CookingService = Depends(get_service)):
    try:
        return _load_store_models().train(request)
    except (ValueError, LightGBMError, RuntimeError, OSError) as error:
        raise HTTPException(503, "COOKING_RETRAIN_FAILED") from error


# 매장 모델로 예측. 매장 모델이 없으면 404 → owner-server 는 공통 모델(/predict)로 예측
@router.post("/store-model/predict", response_model=StorePrediction)
def store_predict(request: StorePredictRequest, service: CookingService = Depends(get_service)):
    try:
        result = _load_store_models().predict(request)
    except (ValueError, LightGBMError, RuntimeError, OSError) as error:
        raise HTTPException(503, "COOKING_PREDICTION_FAILED") from error
    if result is None:
        raise HTTPException(404, "COOKING_STORE_MODEL_NOT_FOUND")
    return result
