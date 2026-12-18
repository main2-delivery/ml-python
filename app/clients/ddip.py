import httpx

from app.core.config import get_settings


# customer-server 내부 API 호출 (가게 후보·메뉴판). DB 에 직접 붙지 않고 이 API 로만 읽음
class DdipClient:
    def __init__(self) -> None:
        settings = get_settings()
        self._client = httpx.AsyncClient(
            base_url=settings.ddip_base_url,
            headers={"X-Internal-Api-Key": settings.internal_api_key},
            timeout=httpx.Timeout(3.0, connect=1.0),
        )

    async def close(self) -> None:
        await self._client.aclose()

    # 내 기본 주소로 배달 가능한 가게 (Spring 쪽 API 는 다음 단계에서 만듦)
    async def deliverable_stores(self, user_id: int) -> list[dict]:
        res = await self._client.get("/internal/voice/stores", params={"userId": user_id})
        res.raise_for_status()
        return res.json()["data"]

    # 가게 메뉴판
    async def store_menus(self, store_id: int) -> list[dict]:
        res = await self._client.get(f"/internal/voice/stores/{store_id}/menus")
        res.raise_for_status()
        return res.json()["data"]