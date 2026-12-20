import httpx

from app.core.config import get_settings


# customer-server 내부 API 호출. DB 에 직접 붙지 않고 이 API 로만 읽음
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

    # 가게 메뉴판 (주문 가능한 메뉴만) → [{"menuId", "menuName", ...}]
    async def store_menus(self, store_id: int) -> list[dict]:
        res = await self._client.get(f"/internal/voice/stores/{store_id}/menus")
        res.raise_for_status()
        return res.json()["data"]


_client: DdipClient | None = None


# 앱 전체에서 하나만 씀 (연결 재사용)
def get_ddip_client() -> DdipClient:
    global _client
    if _client is None:
        _client = DdipClient()
    return _client
