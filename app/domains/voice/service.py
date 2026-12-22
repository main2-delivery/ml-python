import logging

import httpx

from app.clients.ddip import DdipClient
from app.domains.voice import agent
from app.domains.voice.schemas import Choice, ParsedItem, ParseRequest, ParseResult


log = logging.getLogger(__name__)


# 음성 주문 해석: Spring 이 준 가게 목록(+현재 가게 메뉴판)으로 에이전트를 돌려 장바구니 초안을 만듦
# 홈 화면이면 메뉴판은 에이전트가 가게를 고른 뒤 그 가게 것만 내부 API 로 불러옴
async def parse(req: ParseRequest, client: DdipClient) -> ParseResult:
    stores = [
        {
            "storeId": s.store_id,
            "storeName": s.store_name,
            "minOrderAmount": s.min_order_amount,
            "menus": None if s.menus is None else [
                {"menuId": m.menu_id, "menuName": m.menu_name, "price": m.price} for m in s.menus],
        }
        for s in req.stores
    ]
    if not stores:
        return ParseResult(status="NOT_UNDERSTOOD", question="지금 주문할 수 있는 가게가 없어요.")

    async def search(query: str) -> list[dict]:   # 이 고객 주소 기준 배달 가능한 가게 전체에서 찾기
        return await client.search_nearby(req.user_id, query)

    # Spring 메뉴판 조회가 연결 실패·타임아웃·5xx 면 빈 메뉴판으로 (예외가 올라가면 500)
    async def load_menus(store_id: int) -> list[dict]:
        try:
            return await client.store_menus(store_id)
        except httpx.HTTPError as e:
            log.warning("메뉴판 조회 실패 store_id=%s: %s: %s", store_id, type(e).__name__, e)
            return []

    cart = None if req.cart is None else {"storeId": req.cart.store_id, "menuAmount": req.cart.menu_amount}
    try:
        r = await agent.parse(req.text, stores, store_id=req.store_id, load_menus=load_menus, search=search,
                              cart=cart)
    except httpx.HTTPError as e:   # 가게 조회(Spring 내부 API) 연결 실패 → 500 대신 "못 알아들었어요"
        log.warning("음성 주문 중 Spring 조회 실패: %s: %s", type(e).__name__, e)
        return ParseResult(status="NOT_UNDERSTOOD", question="지금은 주문을 알아듣지 못했어요. 잠시 후 다시 말해 주세요.",
                           source="rules", fallback_reason=f"Spring 조회 실패: {type(e).__name__}")
    items = [ParsedItem(menu_id=i.menu_id, quantity=i.quantity) for i in r.items if i.menu_id is not None]
    unmatched = [i.query for i in r.items if i.menu_id is None]
    # 규칙이 "애매하다"고 본 가게는 앱에 보여 주지 않음 (엉뚱한 가게 이름이 뜨지 않게)
    store_id = None if (r.source == "rules" and r.store_ambiguous) else r.store_id
    common = dict(store_id=store_id, source=r.source, fallback_reason=r.fallback_reason, elapsed_ms=round(r.elapsed_ms))

    if r.question or r.store_ambiguous:
        # 가게까지 정했으면 storeId 를 같이 줌 → 앱은 사용자의 답을 이 가게 화면에서 말한 것처럼 다시 보냄
        choices = [Choice(store_id=c["storeId"], store_name=c["storeName"], distance_m=c.get("distanceM"))
                   for c in getattr(r, "choices", [])]
        return ParseResult(status="NEED_ANSWER", question=r.question or "어느 가게에서 주문할까요?",
                           choices=choices, **common)
    if r.store_id is None:
        return ParseResult(status="NOT_UNDERSTOOD", question="가게를 찾지 못했어요. 가게 이름과 메뉴를 같이 말해 주세요.", **common)
    if not items:
        return ParseResult(status="NOT_UNDERSTOOD", question="메뉴를 찾지 못했어요. 메뉴 이름을 다시 말해 주세요.",
                           unmatched=unmatched, **common)
    return ParseResult(status="PROPOSAL", items=items, unmatched=unmatched, **common)
