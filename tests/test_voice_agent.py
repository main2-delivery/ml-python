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
    search_stores, search_menus, propose_cart, ask_user = _tools(STORES, out)
    return out, search_stores, search_menus, propose_cart, ask_user


def test_search_tools_return_ids_from_our_data():
    out, search_stores, search_menus, *_ = tools()
    assert search_stores("비비큐")[0]["store_id"] == 1
    assert search_menus(1, "황올")[0]["menu_id"] == 101
    assert search_menus(999, "콜라") == [{"error": "없는 가게 번호"}]
    assert len(out.calls) == 3


def test_propose_cart_rejects_invented_or_other_store_menu():
    out, _, _, propose_cart, _ = tools()
    assert propose_cart(1, [201], [1])["ok"] is False          # 다른 가게 메뉴
    assert propose_cart(1, [999], [1])["ok"] is False          # 지어낸 메뉴
    assert propose_cart(1, [101], [21])["ok"] is False         # 수량 초과
    assert propose_cart(1, [101, 102], [1])["ok"] is False     # 길이 불일치
    assert out.done is False


def test_propose_cart_accepts_valid_cart():
    out, _, _, propose_cart, _ = tools()
    assert propose_cart(1, [101, 102], [2, 1]) == {"ok": True}
    assert out.done and out.store_id == 1
    assert [(i.menu_name, i.quantity) for i in out.items] == [("황금올리브치킨", 2), ("콜라", 1)]


def test_ask_user_marks_ambiguous():
    out, *_, ask_user = tools()
    ask_user("어느 가게에서 주문할까요?")
    assert out.done and out.store_ambiguous and out.question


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
