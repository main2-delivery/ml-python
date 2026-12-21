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

    # 배달 가능한 가게 전체(반경)에서 가게·메뉴 이름으로 찾기 (가까운 순)
    # → [{"storeId", "storeName", "distanceM", "matchedMenus"}]
    async def search_nearby(self, user_id: int, query: str) -> list[dict]:
        res = await self._client.get("/internal/voice/search", params={"userId": user_id, "q": query})
        res.raise_for_status()
        return res.json()["data"]

    # ---- 상담 에이전트 읽기 도구 (전부 로그인한 사람 user_id 기준, Spring 이 처음에 넘겨 준 값) ----

    # 최근 주문 5개 → [{"orderId", "storeName", "status", "orderedAt", ..., "totalPrice", "cancelable"}]
    async def chat_orders(self, user_id: int) -> list[dict]:
        res = await self._client.get(f"/internal/chat/users/{user_id}/orders")
        res.raise_for_status()
        return res.json()["data"]

    # 주문 하나의 결제·환불 내역 (남의 주문이면 Spring 이 404)
    async def chat_payment(self, user_id: int, order_id: int) -> dict:
        res = await self._client.get(f"/internal/chat/users/{user_id}/orders/{order_id}/payment")
        res.raise_for_status()
        return res.json()["data"]

    # 내 쿠폰함 → [{"couponId", "name", "discountAmount", "minOrderAmount", "status", "expiresAt", "usable"}]
    async def chat_coupons(self, user_id: int) -> list[dict]:
        res = await self._client.get(f"/internal/chat/users/{user_id}/coupons")
        res.raise_for_status()
        return res.json()["data"]

    # 지금 알림 설정 → {"orderPush", "reviewPush", "marketingPush", "nightPush", ...}
    async def chat_notification_settings(self, user_id: int) -> dict:
        res = await self._client.get(f"/internal/chat/users/{user_id}/notification-settings")
        res.raise_for_status()
        return res.json()["data"]


_client: DdipClient | None = None


# 앱 전체에서 하나만 씀 (연결 재사용)
def get_ddip_client() -> DdipClient:
    global _client
    if _client is None:
        _client = DdipClient()
    return _client
