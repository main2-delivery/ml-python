from typing import Annotated

from fastapi import Depends, Header, HTTPException, status

from app.core.config import Settings, get_settings


# 내부 API 키 검사: 우리 Spring 서버(customer·owner·store)만 이 서버를 부를 수 있게
# 헤더 이름은 Spring 의 InternalApiKeyFilter.HEADER 와 같게
def verify_internal_key(
    x_internal_api_key: Annotated[str | None, Header()] = None,
    settings: Settings = Depends(get_settings),
) -> None:
    if not x_internal_api_key or x_internal_api_key != settings.internal_api_key:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="INTERNAL_KEY_INVALID")