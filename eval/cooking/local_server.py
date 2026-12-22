"""공용 main.py와 분리한 조리 API 로컬 실행기."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.core.config import get_settings
from app.domains.cooking.router import router


def create_app(test_key: str):
    if not test_key:
        raise ValueError("로컬 전용 인증값이 필요합니다.")
    app = FastAPI(title="DDIP Cooking Local")
    # 인증 함수는 그대로 실행하고 설정 의존성만 로컬 테스트용으로 바꾼다.
    app.dependency_overrides[get_settings] = lambda: SimpleNamespace(internal_api_key=test_key)
    app.include_router(router)
    return app


if __name__ == "__main__":
    import uvicorn

    # 운영 설정을 읽지 않는다. 포트 0은 OS가 사용 가능한 포트를 할당한다.
    uvicorn.run(create_app(os.environ.get("COOKING_LOCAL_KEY", "")), host="127.0.0.1", port=0)
