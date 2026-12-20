"""음성 주문 자동화 에이전트 (Gemini 함수 호출)

LLM 이 "말을 이해하고 어떤 도구를 쓸지" 정하고, 실제 가게·메뉴 확인은 규칙 매처(도구)가 한다.
  1) search_stores  : 가게 이름 → 가게 후보 (말에 가게가 있을 때만)
  2) search_menus   : 가게 + 메뉴 말 → 메뉴 후보 (메뉴마다 한 번)
  3) propose_cart   : 최종 장바구니 제안 (가게·메뉴 번호를 여기서 다시 검증, 틀리면 거절해서 LLM 이 고치게)
  4) ask_user       : 가게·메뉴가 애매하면 되물을 질문

안전장치
- LLM 이 없는 가게·메뉴를 지어내도 propose_cart 가 거절 → 우리 데이터에 있는 것만 장바구니에 들어감
- 키가 없거나, 시간 초과·에러·제안 없이 끝나면 규칙 매처(rules.parse)로 대체
- 결제는 하지 않음. 앱 확인 화면에서 사용자가 눌러야 결제
- LLM 에는 주문 문장과 가게·메뉴 이름만 보냄 (이름·전화번호·주소 같은 개인정보는 보내지 않음)
"""
import asyncio
import logging
import time
from dataclasses import dataclass, field

from google import genai
from google.genai import types

from app.core.config import get_settings
from app.domains.voice import rules
from app.domains.voice.matcher import top_candidates
from app.domains.voice.rules import RuleItem, RuleResult

log = logging.getLogger(__name__)

SYSTEM = """너는 배달앱 '띱'의 음성 주문 도우미다. 사용자가 말한 주문 문장을 장바구니로 바꾼다.

규칙
- 가게 번호(store_id)와 메뉴 번호(menu_id)는 반드시 도구 결과에서만 가져온다. 절대 지어내지 않는다.
- 메뉴판이 주어지면 그 안에서 바로 고르고 propose_cart 를 부른다. 메뉴판에 없을 때만 search_menus 를 쓴다.
- 현재 가게가 없으면 가게 목록에서 사용자가 말한 가게를 고르고, search_menus 로 그 가게 메뉴를 찾는다.
- 줄임말(황올=황금올리브, 엽떡=엽기떡볶이, 아아=아이스 아메리카노 등)과 음성 인식 오타를 고려해 가장 맞는 메뉴를 고른다.
- 수량을 말하지 않았으면 1, 최대 20이다. "두 마리", "세 개", "하나", "둘" 같은 말을 숫자로 바꾼다.
- "A 아니고 B" 처럼 정정하면 B 만 담는다.
- 가게를 정할 수 없거나 후보가 비슷해서 고를 수 없으면 ask_user 로 짧게 되묻는다.
- 장바구니가 정해지면 propose_cart 를 한 번 부른다. ok 가 false 면 이유를 보고 고쳐서 다시 부른다.
- 마지막에는 한 문장으로만 답한다."""


@dataclass
class AgentResult(RuleResult):
    question: str | None = None          # 되물을 질문 (ask_user)
    source: str = "agent"                # agent / rules(대체)
    fallback_reason: str | None = None   # 규칙으로 대체한 이유
    calls: list[str] = field(default_factory=list)   # 에이전트가 부른 도구 (발표·디버깅용)
    elapsed_ms: float = 0.0
    done: bool = False


def _tools(stores: list[dict], out: AgentResult) -> list:
    """요청마다 새로 만드는 도구들. 이 요청의 가게·메뉴 데이터와 결과(out)만 봄"""
    by_id = {s["storeId"]: s for s in stores}

    def search_stores(query: str) -> list[dict]:
        """가게 이름(또는 줄임말)으로 가게 후보를 최대 3개 찾는다. score 는 0~100 이고 높을수록 비슷하다."""
        out.calls.append(f"search_stores({query})")
        cands = top_candidates(query, [(s["storeId"], s["storeName"]) for s in stores], k=3)
        return [{"store_id": c.id, "name": c.name, "score": round(c.score)} for c in cands]

    def search_menus(store_id: int, query: str) -> list[dict]:
        """한 가게의 메뉴판에서 메뉴 이름(또는 줄임말)으로 메뉴 후보를 최대 5개 찾는다. 메뉴 하나마다 따로 부른다."""
        store_id = int(store_id)
        out.calls.append(f"search_menus({store_id}, {query})")
        store = by_id.get(store_id)
        if store is None:
            return [{"error": "없는 가게 번호"}]
        cands = top_candidates(query, [(m["menuId"], m["menuName"]) for m in store["menus"]], k=5)
        return [{"menu_id": c.id, "name": c.name, "score": round(c.score)} for c in cands]

    def propose_cart(store_id: int, menu_ids: list[int], quantities: list[int]) -> dict:
        """최종 장바구니를 제안한다. menu_ids 와 quantities 는 같은 순서·같은 길이다. 검증에 실패하면 ok=false 와 이유를 돌려준다."""
        store_id, menu_ids, quantities = int(store_id), [int(m) for m in menu_ids], [int(q) for q in quantities]
        out.calls.append(f"propose_cart({store_id}, {menu_ids}, {quantities})")
        store = by_id.get(store_id)
        if store is None:
            return {"ok": False, "reason": "없는 가게 번호. search_stores 결과의 store_id 를 써라"}
        if not menu_ids or len(menu_ids) != len(quantities):
            return {"ok": False, "reason": "menu_ids 와 quantities 의 길이가 같아야 하고 비어 있으면 안 된다"}
        menus = {m["menuId"]: m["menuName"] for m in store["menus"]}
        items = []
        for menu_id, qty in zip(menu_ids, quantities):
            if menu_id not in menus:
                return {"ok": False, "reason": f"{menu_id} 는 이 가게 메뉴가 아니다. search_menus 결과의 menu_id 를 써라"}
            if not 1 <= qty <= 20:
                return {"ok": False, "reason": "수량은 1~20"}
            items.append(RuleItem(query="", quantity=qty, menu_id=menu_id, menu_name=menus[menu_id], score=100.0))
        out.store_id, out.store_name, out.items = store_id, store["storeName"], items
        out.store_ambiguous, out.question, out.done = False, None, True
        return {"ok": True}

    def ask_user(question: str) -> dict:
        """가게나 메뉴가 애매해서 정할 수 없을 때, 사용자에게 되물을 짧은 질문을 남긴다."""
        out.calls.append(f"ask_user({question})")
        out.store_ambiguous, out.question, out.done = True, question, True
        return {"ok": True}

    return [search_stores, search_menus, propose_cart, ask_user]


def _prompt(text: str, stores: list[dict], store_id: int | None) -> str:
    """왕복 횟수를 줄이려고 고를 데이터를 처음부터 같이 줌
    가게 화면이면 그 가게 메뉴판 전체 → 보통 propose_cart 한 번으로 끝
    홈 화면이면 가게 목록 → 가게를 고른 뒤 search_menus 로 메뉴판을 봄"""
    store = next((s for s in stores if s["storeId"] == store_id), None) if store_id is not None else None
    if store:
        menus = "\n".join(f"- {m['menuId']} {m['menuName']}" for m in store["menus"])
        ctx = f"현재 가게: {store['storeName']} (store_id={store_id})\n메뉴판 (menu_id 이름):\n{menus}"
    else:
        names = "\n".join(f"- {s['storeId']} {s['storeName']}" for s in stores)
        ctx = f"현재 가게: 없음 (홈 화면에서 말함)\n주문 가능한 가게 (store_id 이름):\n{names}"
    return f"{ctx}\n\n사용자가 말한 주문: \"{text}\""


def _from_rules(text: str, stores: list[dict], store_id: int | None, reason: str, started: float) -> AgentResult:
    r = rules.parse(text, stores, store_id=store_id)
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
            except Exception as e:   # 인자가 틀린 경우 → 모델이 고치게 알려 줌
                result = {"error": f"잘못된 인자: {e}"}
            parts.append(types.Part.from_function_response(name=call.name, response={"result": result}, id=call.id))
        if out.done:
            return
        message = parts


async def parse(text: str, stores: list[dict], store_id: int | None = None) -> AgentResult:
    """stores = [{"storeId", "storeName", "menus": [{"menuId", "menuName"}]}] (rules.parse 와 같은 모양)"""
    started = time.perf_counter()
    settings = get_settings()
    if not settings.gemini_api_key:
        return _from_rules(text, stores, store_id, "LLM 키 없음", started)

    out = AgentResult(store_id=None, store_name=None)
    try:
        # 요청마다 새 대화 1개 → 도구 호출을 주고받다가 장바구니 제안(또는 되묻기)에서 끝남
        tools = _tools(stores, out)
        chat = _get_client(settings.gemini_api_key).aio.chats.create(
            model=settings.gemini_model, config=_config(settings, tools))
        await asyncio.wait_for(
            _run(chat, tools, _prompt(text, stores, store_id), out, settings.llm_max_tool_calls),
            timeout=settings.llm_timeout_seconds)
    except asyncio.TimeoutError:
        return _from_rules(text, stores, store_id, "LLM 시간 초과", started)
    except Exception as e:   # 요청 한도(429)·네트워크·키 오류 등
        log.warning("음성 주문 에이전트 실패 → 규칙으로 대체: %s", e)
        return _from_rules(text, stores, store_id, f"LLM 오류: {type(e).__name__}", started)

    if not out.done:
        return _from_rules(text, stores, store_id, "LLM 이 장바구니를 제안하지 않음", started)
    out.elapsed_ms = (time.perf_counter() - started) * 1000
    return out
