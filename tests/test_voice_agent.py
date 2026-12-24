import asyncio
from types import SimpleNamespace

from app.domains.voice import agent
from app.domains.voice.agent import AgentResult, _tools

STORES = [
    {"storeId": 1, "storeName": "BBQ치킨 을지로입구점", "menus": [
        {"menuId": 101, "menuName": "황금올리브치킨"}, {"menuId": 102, "menuName": "콜라"}]},
    {"storeId": 2, "storeName": "엽기떡볶이 명동점", "menus": [
        {"menuId": 201, "menuName": "엽기떡볶이"}]},
]


def tools():
    out = AgentResult(store_id=None, store_name=None)
    search_stores, _search_nearby, search_menus, propose_cart, ask_user, _cheap, _list = _tools(STORES, out)
    return out, search_stores, search_menus, propose_cart, ask_user


def test_search_tools_return_ids_from_our_data():
    out, search_stores, search_menus, *_ = tools()
    assert search_stores("비비큐")[0]["store_id"] == 1
    assert asyncio.run(search_menus(1, "황올"))[0]["menu_id"] == 101
    assert asyncio.run(search_menus(999, "콜라")) == [{"error": "없는 가게 번호"}]
    assert len(out.calls) == 3


def test_propose_cart_rejects_invented_or_other_store_menu():
    out, _, _, propose_cart, _ = tools()
    cart = lambda *a: asyncio.run(propose_cart(*a))
    assert cart(1, [201], [1])["ok"] is False          # 다른 가게 메뉴
    assert cart(1, [999], [1])["ok"] is False          # 지어낸 메뉴
    assert cart(1, [101], [21])["ok"] is False         # 수량 초과
    assert cart(1, [101, 102], [1])["ok"] is False     # 길이 불일치
    assert out.done is False


def test_propose_cart_accepts_valid_cart():
    out, _, _, propose_cart, _ = tools()
    assert asyncio.run(propose_cart(1, [101, 102], [2, 1])) == {"ok": True}
    assert out.done and out.store_id == 1
    assert [(i.menu_name, i.quantity) for i in out.items] == [("황금올리브치킨", 2), ("콜라", 1)]


def test_ask_user_marks_ambiguous():
    out, *_, ask_user = tools()
    ask_user("어느 가게에서 주문할까요?")
    assert out.done and out.store_ambiguous and out.question and out.store_id is None


def test_ask_user_keeps_store_when_only_menu_is_ambiguous():
    out, *_, ask_user = tools()
    ask_user("몇 인분으로 할까요?", 2)
    assert out.done and not out.store_ambiguous and out.store_id == 2


def test_falls_back_to_rules_without_key(monkeypatch):
    monkeypatch.setattr(agent, "get_settings", lambda: SimpleNamespace(gemini_api_key=""))
    r = asyncio.run(agent.parse("황올 두 마리", STORES, store_id=1))
    assert r.source == "rules" and r.fallback_reason == "LLM 키 없음"
    assert [(i.menu_name, i.quantity) for i in r.items] == [("황금올리브치킨", 2)]


class FakeChat:
    """Gemini 대신 정해진 도구 호출을 차례로 돌려주는 가짜 대화"""
    def __init__(self, turns):
        self.turns, self.sent = list(turns), []

    async def send_message(self, message):
        self.sent.append(message)
        calls = self.turns.pop(0) if self.turns else []
        return SimpleNamespace(function_calls=[SimpleNamespace(name=n, args=a, id=None) for n, a in calls])


def test_run_stops_right_after_valid_cart():
    out = AgentResult(store_id=None, store_name=None)
    tools_ = _tools(STORES, out)
    chat = FakeChat([[("propose_cart", {"store_id": 1.0, "menu_ids": [101.0], "quantities": [2.0]})],
                     [("ask_user", {"question": "안 불려야 함"})]])
    asyncio.run(agent._run(chat, tools_, "프롬프트", out, max_turns=5))
    assert out.done and len(chat.sent) == 1                    # 한 번 왕복으로 끝
    assert [(i.menu_id, i.quantity) for i in out.items] == [(101, 2)]


def test_run_sends_rejection_back_so_model_can_fix():
    out = AgentResult(store_id=None, store_name=None)
    tools_ = _tools(STORES, out)
    chat = FakeChat([[("propose_cart", {"store_id": 1, "menu_ids": [201], "quantities": [1]})],   # 다른 가게 메뉴 → 거절
                     [("propose_cart", {"store_id": 1, "menu_ids": [102], "quantities": [1]})]])  # 고쳐서 다시
    asyncio.run(agent._run(chat, tools_, "프롬프트", out, max_turns=5))
    assert out.done and len(chat.sent) == 2
    assert out.items[0].menu_name == "콜라"


def test_home_screen_loads_menus_only_for_chosen_store(monkeypatch):
    """홈 화면: Spring 은 가게 목록만 주고, 메뉴판은 고른 가게만 불러옴"""
    monkeypatch.setattr(agent, "get_settings", lambda: SimpleNamespace(gemini_api_key=""))
    loaded = []

    async def load(store_id):
        loaded.append(store_id)
        return next(s["menus"] for s in STORES if s["storeId"] == store_id)

    stores = [{"storeId": s["storeId"], "storeName": s["storeName"]} for s in STORES]   # 메뉴판 없음
    r = asyncio.run(agent.parse("엽기떡볶이 엽떡 두 개", stores, load_menus=load))
    assert loaded == [2]
    assert [(i.menu_name, i.quantity) for i in r.items] == [("엽기떡볶이", 2)]


def test_retries_once_on_503(monkeypatch):
    from google.genai import errors
    monkeypatch.setattr(agent, "get_settings", lambda: SimpleNamespace(
        gemini_api_key="k", gemini_model="gemini-3.5-flash-lite", llm_timeout_seconds=5, llm_max_tool_calls=4))
    tries = []

    class Chats:
        def create(self, model, config):
            tries.append(1)
            if len(tries) == 1:
                class Busy:
                    async def send_message(self, m):
                        raise errors.ServerError(503, {"error": {"message": "busy", "status": "UNAVAILABLE"}})
                return Busy()
            return FakeChat([[("propose_cart", {"store_id": 1, "menu_ids": [101], "quantities": [1]})]])

    monkeypatch.setattr(agent, "_get_client", lambda key: SimpleNamespace(aio=SimpleNamespace(chats=Chats())))
    real_sleep = asyncio.sleep
    monkeypatch.setattr(agent.asyncio, "sleep", lambda s: real_sleep(0))
    r = asyncio.run(agent.parse("황올 하나", STORES, store_id=1))
    assert r.source == "agent" and len(tries) == 2 and any(c.startswith("retry(503") for c in r.calls)


NEARBY = [   # 가게 목록(STORES)에 없는 근처 bhc 두 지점
    {"storeId": 31, "storeName": "bhc 오이도점", "distanceM": 350, "matchedMenus": ["뿌링클"]},
    {"storeId": 32, "storeName": "bhc 정왕점", "distanceM": 1200, "matchedMenus": ["뿌링클"]},
]
NEARBY_MENUS = {31: [{"menuId": 3101, "menuName": "뿌링클"}], 32: [{"menuId": 3201, "menuName": "뿌링클"}]}


async def fake_search(query):
    return NEARBY if "뿌링클" in query else []


async def fake_load(store_id):
    return NEARBY_MENUS[store_id]


def test_menu_only_with_many_branches_asks_which_store():
    """메뉴만 말했는데 근처에 같은 메뉴 파는 지점이 여러 곳 → 되묻기 + 후보 가게(이름·거리)"""
    stores = [dict(s) for s in STORES]
    out = AgentResult(store_id=None, store_name=None)
    tools_ = _tools(stores, out, fake_load, fake_search)
    chat = FakeChat([[("search_nearby", {"query": "뿌링클"})],
                     [("ask_user", {"question": "어느 bhc로 할까요?", "choice_store_ids": [31.0, 32.0]})]])
    asyncio.run(agent._run(chat, tools_, "프롬프트", out, max_turns=5))
    assert out.done and out.store_ambiguous and out.question == "어느 bhc로 할까요?"
    assert [(c["storeId"], c["storeName"], c["distanceM"]) for c in out.choices] == [
        (31, "bhc 오이도점", 350), (32, "bhc 정왕점", 1200)]


def test_store_found_by_nearby_search_can_be_ordered():
    """목록(상위 가게)에 없던 가게도 검색으로 찾으면 메뉴판 조회·장바구니 제안까지 됨"""
    stores = [dict(s) for s in STORES]
    out = AgentResult(store_id=None, store_name=None)
    tools_ = _tools(stores, out, fake_load, fake_search)
    chat = FakeChat([[("search_nearby", {"query": "뿌링클"})],
                     [("search_menus", {"store_id": 31, "query": "뿌링클"})],
                     [("propose_cart", {"store_id": 31, "menu_ids": [3101], "quantities": [1]})]])
    asyncio.run(agent._run(chat, tools_, "프롬프트", out, max_turns=5))
    assert out.done and out.store_id == 31 and out.store_name == "bhc 오이도점"
    assert [(i.menu_id, i.menu_name) for i in out.items] == [(3101, "뿌링클")]


def test_nearby_search_without_spring_tells_model():
    out = AgentResult(store_id=None, store_name=None)
    search_nearby = _tools([dict(s) for s in STORES], out)[1]
    assert "error" in asyncio.run(search_nearby("뿌링클"))[0]


# ---- 최소주문금액 ----
PRICED = [{"storeId": 1, "storeName": "BBQ치킨 을지로입구점", "minOrderAmount": 20000, "menus": [
    {"menuId": 101, "menuName": "황금올리브치킨", "price": 18000},
    {"menuId": 102, "menuName": "콜라", "price": 2000},
    {"menuId": 103, "menuName": "치즈볼", "price": 5000}]}]


def priced_tools(cart=None):
    out = AgentResult(store_id=None, store_name=None)
    t = {f.__name__: f for f in _tools([dict(s) for s in PRICED], out, cart=cart)}
    return out, t


def test_below_min_order_is_rejected_with_shortfall():
    out, t = priced_tools()
    r = asyncio.run(t["propose_cart"](1, [101], [1]))
    assert r["ok"] is False and "2,000원 모자람" in r["reason"]
    assert out.done is False


def test_filling_up_to_min_order_is_accepted():
    out, t = priced_tools()
    assert asyncio.run(t["cheap_menus"](1))[0] == {"menu_id": 102, "name": "콜라", "price": 2000}
    assert asyncio.run(t["propose_cart"](1, [101, 102], [1, 1]))["ok"] is True
    assert out.menu_amount == 20000


def test_below_min_ok_when_user_says_just_add():
    out, t = priced_tools()
    assert asyncio.run(t["propose_cart"](1, [101], [1], below_min_ok=True))["ok"] is True


def test_same_store_cart_counts_toward_min_order():
    _, t = priced_tools(cart={"storeId": 1, "menuAmount": 5000})
    assert asyncio.run(t["propose_cart"](1, [101], [1]))["ok"] is True
    _, t = priced_tools(cart={"storeId": 99, "menuAmount": 5000})   # 다른 가게 장바구니는 안 더함
    assert asyncio.run(t["propose_cart"](1, [101], [1]))["ok"] is False


def test_no_price_means_no_min_check():
    out = AgentResult(store_id=None, store_name=None)
    stores = [{**STORES[0], "minOrderAmount": 99999}]
    propose_cart = _tools(stores, out)[3]
    assert asyncio.run(propose_cart(1, [101], [1]))["ok"] is True


def test_prompt_shows_prices_and_min_order():
    p = agent._prompt("황올 하나", PRICED, 1, cart={"storeId": 1, "menuAmount": 3000})
    assert "최소주문 20,000원" in p and "18,000원" in p and "장바구니에 이미 3,000원" in p


def test_list_menus_shows_menu_board_in_order():
    # "무슨 메뉴 있어?" → 메뉴판 순서대로 보여 줌 (없는 가게는 에러)
    out, t = priced_tools()
    menus = asyncio.run(t["list_menus"](1))
    assert [m["menu_id"] for m in menus] == [m["menuId"] for m in PRICED[0]["menus"]][:15]
    assert asyncio.run(t["list_menus"](999)) == [{"error": "없는 가게 번호"}]
    assert "list_menus(1)" in out.calls


def test_fixed_store_blocks_nearby_search_and_store_question():
    # 되묻기에서 가게를 골랐으면 근처를 다시 찾거나 "어느 가게로?"를 다시 묻지 않음 (같은 질문 반복 방지)
    out = AgentResult(store_id=None, store_name=None)

    async def fake_search(q):
        return [{"storeId": 2, "storeName": "엽기떡볶이 명동점", "distanceM": 100}]

    t = {f.__name__: f for f in _tools([dict(s) for s in STORES], out, search=fake_search, fixed_store_id=1)}
    assert "error" in asyncio.run(t["search_nearby"]("치킨"))[0]
    t["ask_user"]("어떤 메뉴로 할까요?", 0, [2])
    assert out.choices == [] and out.store_id == 1 and out.store_ambiguous is False
