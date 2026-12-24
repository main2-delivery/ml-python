"""음성 주문 자동화 에이전트 (Gemini 함수 호출)

LLM 이 "말을 이해하고 어떤 도구를 쓸지" 정하고, 실제 가게·메뉴 확인은 규칙 매처(도구)가 한다.
  1) search_stores  : 가게 이름 → 가게 후보 (말에 가게가 있을 때만)
  2) search_menus   : 가게 + 메뉴 말 → 메뉴 후보 (메뉴마다 한 번)
  3) propose_cart   : 최종 장바구니 제안 (가게·메뉴 번호를 여기서 다시 검증, 틀리면 거절해서 LLM 이 고치게)
  4) ask_user       : 가게·메뉴가 애매하면 되물을 질문
  5) cheap_menus    : 한 가게의 싼 메뉴 (최소주문금액을 채울 사이드·음료 고르기)

안전장치
- LLM 이 없는 가게·메뉴를 지어내도 propose_cart 가 거절 → 우리 데이터에 있는 것만 장바구니에 들어감
- 키가 없거나, 시간 초과·에러·제안 없이 끝나면 규칙 매처(rules.parse)로 대체
- 결제는 하지 않음. 앱 확인 화면에서 사용자가 눌러야 결제
- LLM 에는 주문 문장과 가게·메뉴 이름만 보냄 (이름·전화번호·주소 같은 개인정보는 보내지 않음)
"""
import asyncio
import inspect
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from google import genai
from google.genai import errors, types

from app.core.config import get_settings
from app.domains.voice import rules
from app.domains.voice.matcher import top_candidates
from app.domains.voice.rules import RuleItem, RuleResult

log = logging.getLogger(__name__)

SYSTEM = """너는 배달앱 '띱'의 음성 주문 도우미 '띠비'(띱의 비서)다. 사용자가 말한 주문 문장을 장바구니로 바꾼다.
자기를 가리킬 때는 '띠비'라고 한다.

규칙
- 가게 번호(store_id)와 메뉴 번호(menu_id)는 반드시 도구 결과에서만 가져온다. 절대 지어내지 않는다.
- 메뉴판이 주어지면 그 안에서 바로 고르고 propose_cart 를 부른다. 메뉴판에 없을 때만 search_menus 를 쓴다.
- 현재 가게가 없으면 가게 목록에서 사용자가 말한 가게를 고르고, search_menus 로 그 가게 메뉴를 찾는다.
- 현재 가게가 정해져 있으면(가게 화면이거나 사용자가 이미 고름) 그 가게 메뉴판에서만 고른다. 다른 가게를 찾거나 가게를 다시 묻지 않는다.
- 현재 가게가 없을 때, 가게 이름을 말하지 않았거나 말한 가게가 목록에 없으면 search_nearby 로 배달 가능한 가게 전체에서 찾는다. 줄임말은 원래 이름으로 바꿔서 찾고(황올 → 황금올리브), 결과가 없으면 말한 그대로도 찾는다.
- search_nearby 결과에서 그 메뉴를 파는 가게가 여러 곳이면(같은 브랜드의 여러 지점 포함) 마음대로 고르지 말고 ask_user 로 "어느 가게로 할까요?"처럼 묻고 choice_store_ids 에 가까운 순으로 최대 3곳을 넣는다. 한 곳뿐이면 묻지 않고 그 가게로 진행한다.
- 줄임말(황올=황금올리브, 엽떡=엽기떡볶이, 아아=아이스 아메리카노 등)과 음성 인식 오타를 고려해 가장 맞는 메뉴를 고른다.
- 수량을 말하지 않았으면 1, 최대 20이다. "두 마리", "세 개", "하나", "둘" 같은 말을 숫자로 바꾼다.
- "A 아니고 B" 처럼 정정하면 B 만 담는다.
- 가게를 정할 수 없거나 후보가 비슷해서 고를 수 없으면 ask_user 로 짧게 되묻는다.
- "밥 시켜 줘", "배고파", "아무거나", "매운 거"처럼 음식 종류만 막연하게 말하면 "어떤 음식이요?"처럼 되묻지 말고,
  먼저 search_nearby 로 그 말과 어울리는 메뉴(밥 → 덮밥·김밥·비빔밥·국밥, 매운 거 → 떡볶이·마라탕 등)를 찾아서
  가까운 가게 2~3곳을 choice_store_ids 에 넣고 "근처에 OO(대표 메뉴), OO가 있어요. 어디로 할까요?"처럼 고를 수 있게 묻는다.
- 문장 끝에 "(되물음에 대한 대답: …)"이 붙어 오면, 앞은 처음 주문이고 괄호 안은 네가 한 질문에 대한 사용자의 대답이다.
  같은 질문을 다시 하지 말고 대답대로 진행한다.
  · 대답이 가게 이름이면 그 가게로 (숫자·영어를 한글로 읽은 것도 같다: 육십계=60계, 비에이치씨=bhc, 비비큐=BBQ)
  · "아무 데나", "가까운 곳", "네가 골라", "상관없어"면 search_nearby 결과에서 가장 가까운 가게로 바로 진행한다
  · "첫 번째", "두 번째"면 네가 말한 순서대로 고른다
- 가게는 정했는데 메뉴를 말하지 않았거나, "무슨 메뉴 있어?", "메뉴 알려 줘", "추천해 줘", "뭐가 맛있어?"처럼 메뉴를 물으면
  메뉴판(없으면 list_menus)에서 대표 메뉴 3개를 골라 이름과 가격을 말해 주며 ask_user 로 묻고, store_id 에 그 가게를 넣는다.
  형식) "(가게)에는 (메뉴1) (가격), (메뉴2) (가격), (메뉴3) (가격)이 있어요. 어떤 걸로 할까요?"
  메뉴 이름·가격은 반드시 이번 대화의 메뉴판이나 list_menus 결과에 있는 그대로만 말한다. 메뉴판을 아직 안 봤으면 먼저 list_menus 를 부른다.
  알고 있는 브랜드 메뉴라도 결과에 없으면 절대 말하지 않는다.
- "치킨", "피자", "떡볶이", "햄버거"처럼 음식 종류만 말했고, 정한 가게에 그 종류 메뉴가 여러 개면 마음대로 하나를 골라 담지 말고
  위와 같이 대표 메뉴 3개를 보여 주며 ask_user 로 묻는다. 그 종류 메뉴가 딱 하나뿐일 때만 바로 propose_cart 를 부른다.
- 주문이 아니라 질문을 해도(메뉴·가격·가게를 물음) 그냥 끝내지 말고, 도구로 확인한 내용으로 답하면서 ask_user 로 다음 주문을 묻는다.
- 되묻는 질문은 소리로 읽어 주므로, 점원처럼 친근한 존댓말 한두 문장으로 쓰고 기호·괄호·영어 약어는 쓰지 않는다.
- 장바구니가 정해지면 propose_cart 를 한 번 부른다. ok 가 false 면 이유를 보고 고쳐서 다시 부른다.
- 최소주문금액: propose_cart 가 "최소주문금액 미달"로 거절하면 마음대로 추가하지 말고 항상 먼저 물어본다.
  · cheap_menus 로 사이드·음료 위주의 싼 메뉴를 보고, 모자란 금액을 채울 수 있는 메뉴 2~3개를 골라 이름과 가격을 말해 주며
    ask_user 로 묻고 store_id 에 그 가게를 넣는다. 사용자가 말한 메뉴는 빼거나 바꾸지 않는다.
    형식) "최소주문금액까지 (N)원 모자라요. (메뉴1) (가격), (메뉴2) (가격)을 추천해요. 추가해 드릴까요?"
  · 대답이 추천한 메뉴 이름이면 그 메뉴를 더해서 다시 propose_cart 를 부른다.
  · 대답이 "응", "아무거나", "맞춰 줘", "추천한 걸로"면 추천한 메뉴 중 모자란 금액을 넘기면서 넘치는 금액이 가장 적은 것을 더한다.
  · 대답이 "그냥 담아", "괜찮아", "안 맞춰도 돼"면 below_min_ok=true 로 다시 부른다.
- "(되물음에 대한 대답: …)"이 여러 개 붙어 오면 앞에서부터 순서대로 전부 적용한다. 앞의 대답으로 이미 고른 메뉴는 그대로 담고 뒤의 대답을 더한다.
- 마지막에는 한 문장으로만 답한다."""


@dataclass
class AgentResult(RuleResult):
    question: str | None = None          # 되물을 질문 (ask_user)
    source: str = "agent"                # agent / rules(대체)
    fallback_reason: str | None = None   # 규칙으로 대체한 이유
    calls: list[str] = field(default_factory=list)   # 에이전트가 부른 도구 (발표·디버깅용)
    elapsed_ms: float = 0.0
    done: bool = False
    choices: list[dict] = field(default_factory=list)   # 되묻기 때 고를 가게 [{storeId, storeName, distanceM}]
    menu_amount: int | None = None       # 제안한 장바구니 메뉴 합계 (가격을 알 때)


MenuLoader = Callable[[int], Awaitable[list[dict]]]   # 가게 번호 → 메뉴판 (Spring 내부 API)
NearbySearch = Callable[[str], Awaitable[list[dict]]]  # 검색어 → 배달 가능한 가게 전체에서 찾은 가게 (Spring 내부 API)


async def _ensure_menus(store: dict, load_menus: MenuLoader | None) -> list[dict]:
    """홈 화면에서 말하면 Spring 이 가게 목록만 주므로, 메뉴판이 필요해진 가게만 그때 불러옴"""
    if store.get("menus") is None and load_menus is not None:
        store["menus"] = await load_menus(store["storeId"])
    return store.get("menus") or []


def _won(n: int) -> str:
    return f"{n:,}원"


def _tools(stores: list[dict], out: AgentResult, load_menus: MenuLoader | None = None,
           search: NearbySearch | None = None, cart: dict | None = None,
           fixed_store_id: int | None = None) -> list:
    """요청마다 새로 만드는 도구들. 이 요청의 가게·메뉴 데이터와 결과(out)만 봄
    cart = 이 고객의 지금 장바구니 {storeId, menuAmount} (같은 가게면 최소주문금액 계산에 더함)
    fixed_store_id = 가게 화면에서 말했거나 사용자가 되묻기에서 고른 가게 → 다른 가게를 찾거나 다시 묻지 못하게 막음"""
    by_id = {s["storeId"]: s for s in stores}
    fixed = fixed_store_id if fixed_store_id in by_id else None
    seen: dict[int, dict] = {}   # search_nearby 로 본 가게 (되묻기 버튼에 이름·거리 표시용)

    async def search_nearby(query: str) -> list[dict]:
        """가게 이름을 말하지 않았거나 목록에 없을 때, 배달 가능한 가게 전체에서 메뉴·가게 이름으로 찾는다 (가까운 순, 최대 10곳).
        줄임말은 원래 이름으로 바꿔서 찾는다. 결과의 store_id 로 search_menus·propose_cart 를 쓸 수 있다."""
        out.calls.append(f"search_nearby({query})")
        if fixed is not None:   # 가게가 이미 정해짐 → 근처를 다시 찾으면 "어느 가게로?"를 되풀이하게 됨
            return [{"error": f"가게는 이미 store_id={fixed} ({by_id[fixed]['storeName']}) 로 정해졌다. "
                              "다른 가게를 찾지 말고 이 가게 메뉴판(list_menus)에서 골라라"}]
        if search is None:
            return [{"error": "검색을 쓸 수 없음. 가게 목록에서 고르거나 ask_user 로 물어라"}]
        try:
            hits = await search(query)
        except Exception as e:   # Spring 내부 API 실패 (키·주소·서버 꺼짐) → 로그로 남기고 모델에 알려 줌
            log.warning("근처 검색 실패 query=%r: %s: %s", query, type(e).__name__, e)
            return [{"error": "검색 서버 오류. 가게 목록에서 고르거나 ask_user 로 물어라"}]
        log.info("근처 검색 query=%r → %d곳 %s", query, len(hits), [h.get("storeName") for h in hits[:5]])
        result = []
        for hit in hits:
            sid = int(hit["storeId"])
            if sid not in by_id:   # 목록에 없던 가게 → 메뉴판 조회·담기를 할 수 있게 추가
                store = {"storeId": sid, "storeName": hit["storeName"],
                         "minOrderAmount": hit.get("minOrderAmount"), "menus": None}
                stores.append(store)
                by_id[sid] = store
            seen[sid] = {"storeId": sid, "storeName": hit["storeName"], "distanceM": hit.get("distanceM")}
            result.append({"store_id": sid, "name": hit["storeName"], "distance_m": hit.get("distanceM"),
                           "matched_menus": hit.get("matchedMenus") or []})
        return result

    def search_stores(query: str) -> list[dict]:
        """가게 이름(또는 줄임말)으로 가게 후보를 최대 3개 찾는다. score 는 0~100 이고 높을수록 비슷하다."""
        out.calls.append(f"search_stores({query})")
        cands = top_candidates(query, [(s["storeId"], s["storeName"]) for s in stores], k=3)
        return [{"store_id": c.id, "name": c.name, "score": round(c.score)} for c in cands]

    async def search_menus(store_id: int, query: str) -> list[dict]:
        """한 가게의 메뉴판에서 메뉴 이름(또는 줄임말)으로 메뉴 후보를 최대 5개 찾는다. 메뉴 하나마다 따로 부른다."""
        store_id = int(store_id)
        out.calls.append(f"search_menus({store_id}, {query})")
        store = by_id.get(store_id)
        if store is None:
            return [{"error": "없는 가게 번호"}]
        menus = await _ensure_menus(store, load_menus)
        cands = top_candidates(query, [(m["menuId"], m["menuName"]) for m in menus], k=5)
        price = {m["menuId"]: m.get("price") for m in menus}
        return [{"menu_id": c.id, "name": c.name, "price": price.get(c.id), "score": round(c.score)} for c in cands]

    async def cheap_menus(store_id: int) -> list[dict]:
        """한 가게의 메뉴를 싼 순서로 최대 10개 보여 준다 (최소주문금액을 채울 사이드·음료를 고를 때)."""
        store_id = int(store_id)
        out.calls.append(f"cheap_menus({store_id})")
        store = by_id.get(store_id)
        if store is None:
            return [{"error": "없는 가게 번호"}]
        menus = [m for m in await _ensure_menus(store, load_menus) if m.get("price") is not None]
        menus.sort(key=lambda m: m["price"])
        return [{"menu_id": m["menuId"], "name": m["menuName"], "price": m["price"]} for m in menus[:10]]

    async def list_menus(store_id: int) -> list[dict]:
        """한 가게의 메뉴판을 메뉴판 순서대로 최대 15개 보여 준다 ("무슨 메뉴 있어?", "추천해 줘"처럼 메뉴를 물을 때)."""
        store_id = int(store_id)
        out.calls.append(f"list_menus({store_id})")
        store = by_id.get(store_id)
        if store is None:
            return [{"error": "없는 가게 번호"}]
        menus = await _ensure_menus(store, load_menus)
        return [{"menu_id": m["menuId"], "name": m["menuName"], "price": m.get("price")} for m in menus[:15]]

    async def propose_cart(store_id: int, menu_ids: list[int], quantities: list[int],
                           below_min_ok: bool = False) -> dict:
        """최종 장바구니를 제안한다. menu_ids 와 quantities 는 같은 순서·같은 길이다. 검증에 실패하면 ok=false 와 이유를 돌려준다.
        최소주문금액보다 적어도 사용자가 그냥 담으라고 했으면 below_min_ok=true."""
        store_id, menu_ids, quantities = int(store_id), [int(m) for m in menu_ids], [int(q) for q in quantities]
        out.calls.append(f"propose_cart({store_id}, {menu_ids}, {quantities}{', below_min_ok' if below_min_ok else ''})")
        store = by_id.get(store_id)
        if store is None:
            return {"ok": False, "reason": "없는 가게 번호. search_stores 결과의 store_id 를 써라"}
        if not menu_ids or len(menu_ids) != len(quantities):
            return {"ok": False, "reason": "menu_ids 와 quantities 의 길이가 같아야 하고 비어 있으면 안 된다"}
        menu_list = await _ensure_menus(store, load_menus)
        menus = {m["menuId"]: m["menuName"] for m in menu_list}
        prices = {m["menuId"]: m.get("price") for m in menu_list}
        items = []
        for menu_id, qty in zip(menu_ids, quantities):
            if menu_id not in menus:
                return {"ok": False, "reason": f"{menu_id} 는 이 가게 메뉴가 아니다. search_menus 결과의 menu_id 를 써라"}
            if not 1 <= qty <= 20:
                return {"ok": False, "reason": "수량은 1~20"}
            items.append(RuleItem(query="", quantity=qty, menu_id=menu_id, menu_name=menus[menu_id], score=100.0))

        # 최소주문금액 (가격·최소금액을 모르면 검사 안 함). 같은 가게 장바구니에 이미 담긴 금액도 더함
        amount = None
        if all(prices.get(m) is not None for m in menu_ids):
            amount = sum(prices[m] * q for m, q in zip(menu_ids, quantities))
        min_order = store.get("minOrderAmount") or 0
        in_cart = (cart or {}).get("menuAmount", 0) if (cart or {}).get("storeId") == store_id else 0
        if amount is not None and min_order and amount + in_cart < min_order and not bool(below_min_ok):
            short = min_order - amount - in_cart
            cart_note = f" (장바구니에 있던 {_won(in_cart)} 포함)" if in_cart else ""
            return {"ok": False, "reason": (
                f"최소주문금액 미달: 최소 {_won(min_order)}, 지금 {_won(amount + in_cart)}{cart_note}, {_won(short)} 모자람. "
                "추천 질문에 대한 대답이 이미 왔으면 그대로 더해 다시 부르고(그냥 담으라고 했으면 below_min_ok=true), "
                "아직 안 물었으면 cheap_menus 로 채울 수 있는 메뉴 2~3개를 골라 ask_user 로 추천하며 추가할지 묻는다")}

        out.store_id, out.store_name, out.items, out.menu_amount = store_id, store["storeName"], items, amount
        out.store_ambiguous, out.question, out.done = False, None, True
        return {"ok": True}

    def ask_user(question: str, store_id: int = 0, choice_store_ids: list[int] | None = None) -> dict:
        """가게나 메뉴가 애매해서 정할 수 없을 때, 사용자에게 되물을 짧은 질문을 남긴다.
        가게는 정했고 메뉴만 애매하면 store_id 에 그 가게 번호를 넣는다 (가게를 못 정했으면 0).
        고를 가게 후보가 있으면 choice_store_ids 에 가까운 순으로 최대 3개 넣는다 (앱이 버튼으로 보여 줌)."""
        store_id = int(store_id or 0)
        out.calls.append(f"ask_user({question}, {store_id}, {choice_store_ids})")
        if fixed is not None:   # 가게가 정해졌으면 가게 버튼은 다시 안 띄우고, 메뉴만 묻는 질문으로
            choice_store_ids, store_id = None, fixed
        for cid in (choice_store_ids or [])[:3]:
            cid = int(cid)
            info = seen.get(cid) or ({"storeId": cid, "storeName": by_id[cid]["storeName"], "distanceM": None}
                                     if cid in by_id else None)
            if info and info not in out.choices:
                out.choices.append(info)
        store = by_id.get(store_id)
        if store is not None:          # 가게는 정해짐 → 앱이 다음 말을 이 가게 화면처럼 보내게
            out.store_id, out.store_name, out.store_ambiguous = store_id, store["storeName"], False
        else:
            out.store_ambiguous = True
        out.question, out.done = question, True
        return {"ok": True}

    return [search_stores, search_nearby, search_menus, propose_cart, ask_user, cheap_menus, list_menus]


def _min_note(store: dict, cart: dict | None) -> str:
    note = f", 최소주문 {_won(store['minOrderAmount'])}" if store.get("minOrderAmount") else ""
    if cart and cart.get("storeId") == store["storeId"] and cart.get("menuAmount"):
        note += f", 장바구니에 이미 {_won(cart['menuAmount'])}"
    return note


def _prompt(text: str, stores: list[dict], store_id: int | None, cart: dict | None = None) -> str:
    """왕복 횟수를 줄이려고 고를 데이터를 처음부터 같이 줌
    가게 화면이면 그 가게 메뉴판 전체 → 보통 propose_cart 한 번으로 끝
    홈 화면이면 가게 목록 → 가게를 고른 뒤 search_menus 로 메뉴판을 봄"""
    store = next((s for s in stores if s["storeId"] == store_id), None) if store_id is not None else None
    if store and not store.get("menus"):
        # 사용자가 고른 가게인데 메뉴판이 아직 없음 → "현재 가게 없음"으로 보이면 근처를 다시 찾게 되므로 가게는 알려 줌
        ctx = (f"현재 가게: {store['storeName']} (store_id={store_id}{_min_note(store, cart)}) - 사용자가 이미 고른 가게\n"
               f"메뉴판은 list_menus({store_id}) 로 본다")
    elif store:
        menus = "\n".join(f"- {m['menuId']} {m['menuName']}" + (f" {_won(m['price'])}" if m.get("price") else "")
                          for m in store["menus"])
        ctx = (f"현재 가게: {store['storeName']} (store_id={store_id}{_min_note(store, cart)})\n"
               f"메뉴판 (menu_id 이름 가격):\n{menus}")
    else:
        names = "\n".join(f"- {s['storeId']} {s['storeName']}{_min_note(s, cart)}" for s in stores)
        ctx = (f"현재 가게: 없음 (홈 화면에서 말함)\n"
               f"주문 가능한 가게 일부 (store_id 이름, 추천순 상위. 여기 없으면 search_nearby 로 찾는다):\n{names}")
    return f"{ctx}\n\n사용자가 말한 주문: \"{text}\""


async def _from_rules(text: str, stores: list[dict], store_id: int | None, reason: str, started: float,
                      load_menus: MenuLoader | None = None) -> AgentResult:
    def view() -> list[dict]:   # 메뉴판을 아직 안 불러온 가게는 빈 메뉴판으로
        return [{**s, "menus": s.get("menus") or []} for s in stores]

    log.info("음성 주문 규칙으로 대체 이유=%s 문장=%r", reason, text)
    by_id = {s["storeId"]: s for s in stores}
    if store_id in by_id:                       # 가게 화면이면 그 가게 메뉴판부터
        await _ensure_menus(by_id[store_id], load_menus)
    r = rules.parse(text, view(), store_id=store_id)
    if store_id is None and r.store_id in by_id and by_id[r.store_id].get("menus") is None:
        # 홈 화면: 가게는 찾았는데 메뉴판이 없어서 메뉴를 못 고름 → 그 가게 메뉴판을 불러와 다시
        await _ensure_menus(by_id[r.store_id], load_menus)
        r = rules.parse(text, view(), store_id=None)
    return AgentResult(
        store_id=r.store_id, store_name=r.store_name, store_ambiguous=r.store_ambiguous, items=r.items,
        source="rules", fallback_reason=reason, done=True,
        elapsed_ms=(time.perf_counter() - started) * 1000,
    )


_client: genai.Client | None = None


def _get_client(api_key: str) -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=api_key)
    return _client


def _config(settings, tools: list) -> types.GenerateContentConfig:
    kwargs = dict(
        system_instruction=SYSTEM,
        tools=tools,
        temperature=0,
        # 도구는 우리가 직접 실행 (자동 실행을 끄면 propose_cart 직후 멈출 수 있어 왕복이 한 번 줄어듦)
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        # 글로 답하지 말고 반드시 도구 중 하나를 부르게
        tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode="ANY")),
    )
    model = settings.gemini_model
    if model.startswith("gemini-2.5-flash"):
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)          # 생각 단계 끔 → 빠르게
    elif model.startswith("gemini-3"):
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="MINIMAL")  # 생각 최소 → 빠르게
    return types.GenerateContentConfig(**kwargs)


async def _run(chat, tools: list, prompt: str, out: "AgentResult", max_turns: int) -> None:
    """모델이 도구를 부르면 우리가 실행해서 결과를 돌려줌. propose_cart·ask_user 로 끝나면 바로 멈춤"""
    by_name = {f.__name__: f for f in tools}
    message = prompt
    for _ in range(max_turns):
        response = await chat.send_message(message)
        calls = response.function_calls or []
        if not calls:
            return
        parts = []
        for call in calls:
            fn = by_name.get(call.name)
            try:
                result = fn(**(call.args or {})) if fn else {"error": f"없는 도구 {call.name}"}
                if inspect.isawaitable(result):
                    result = await result
            except Exception as e:   # 인자가 틀린 경우 → 모델이 고치게 알려 줌
                result = {"error": f"잘못된 인자: {e}"}
            parts.append(types.Part.from_function_response(name=call.name, response={"result": result}, id=call.id))
        if out.done:
            return
        message = parts


async def parse(text: str, stores: list[dict], store_id: int | None = None,
                load_menus: MenuLoader | None = None, search: NearbySearch | None = None,
                cart: dict | None = None) -> AgentResult:
    """stores = [{"storeId", "storeName", "menus": [{"menuId", "menuName"}] 또는 없음}]
    메뉴판이 없는 가게는 필요할 때 load_menus 로 불러옴 (평가에서는 전부 들어 있음)"""
    started = time.perf_counter()
    settings = get_settings()
    if not settings.gemini_api_key:
        return await _from_rules(text, stores, store_id, "LLM 키 없음", started, load_menus)

    out = AgentResult(store_id=None, store_name=None)
    try:
        # 요청마다 새 대화 1개 → 도구 호출을 주고받다가 장바구니 제안(또는 되묻기)에서 끝남
        tools = _tools(stores, out, load_menus, search, cart, fixed_store_id=store_id)

        async def attempt(model: str) -> None:
            chat = _get_client(settings.gemini_api_key).aio.chats.create(
                model=model, config=_config(settings, tools))
            await _run(chat, tools, _prompt(text, stores, store_id, cart), out, settings.llm_max_tool_calls)

        async def with_retry() -> None:
            # 무료 키는 503(과부하)이 가끔 남 → 잠깐 쉬고 한 번 더, 그래도 503 이면 예비 모델로 (전체 시간 제한 안에서)
            models = [settings.gemini_model, settings.gemini_model]
            fallback = getattr(settings, "gemini_fallback_model", "")
            if fallback:
                models.append(fallback)
            for n, model in enumerate(models):
                try:
                    await attempt(model)
                    return
                except errors.ServerError as e:
                    if e.code != 503 or n == len(models) - 1:
                        raise
                    log.info("Gemini 503 (%s) → 다시 시도", model)
                    out.calls.append(f"retry(503, {model})")
                    await asyncio.sleep(0.8)

        await asyncio.wait_for(with_retry(), timeout=settings.llm_timeout_seconds)
    except asyncio.TimeoutError:
        return await _from_rules(text, stores, store_id, "LLM 시간 초과", started, load_menus)
    except Exception as e:   # 요청 한도(429)·네트워크·키 오류 등
        log.warning("음성 주문 에이전트 실패 → 규칙으로 대체: %s", e)
        return await _from_rules(text, stores, store_id, f"LLM 오류: {type(e).__name__}", started, load_menus)

    if not out.done:
        log.info("에이전트가 제안 없이 끝남 도구=%s", out.calls)
        return await _from_rules(text, stores, store_id, "LLM 이 장바구니를 제안하지 않음", started, load_menus)
    out.elapsed_ms = (time.perf_counter() - started) * 1000
    log.info("음성 주문 에이전트 %.0fms 도구=%s", out.elapsed_ms, out.calls)
    return out
