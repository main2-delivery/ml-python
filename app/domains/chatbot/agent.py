"""AI 상담 에이전트 (Gemini 함수 호출)

기존 챗봇은 "정책 검색 + 내 주문"을 우리가 미리 다 넣고 Gemini 가 한 번 답했다.
에이전트는 Gemini 가 질문을 보고 필요한 도구를 골라 부르고, 결과를 보고 다음 도구를 고른다.

읽기 도구 (바로 실행)
  1) search_policy         : 정책 문서 검색 (기존 RAG 를 도구로)
  2) my_orders             : 내 최근 주문 20개 (취소 가능 여부 포함)
  3) payment_status        : 주문 하나의 결제·환불 내역
  4) my_coupons            : 내 쿠폰함
  5) notification_settings : 지금 알림 설정
바꾸기 도구 (확인 버튼만 만듦, 실행 안 함)
  6) propose_cancel        : 주문 취소 버튼
  7) propose_notification  : 알림 켜기·끄기 버튼
끝내기
  8) finish                : 최종 답 (반드시 마지막에 한 번)

안전장치
- user_id 는 도구 인자에 없음. Spring 이 로그인 토큰에서 꺼내 보낸 값을 코드가 고정해서 씀 → LLM 이 남의 정보를 볼 수 없음
- 주문 번호는 my_orders 결과에 있는 것만 인정 (지어낸 번호는 도구가 거절)
- 취소·설정 변경은 여기서 하지 않음. 버튼을 누르면 앱이 기존 API 를 부르고, 그 API 가 다시 검사함
- 도구 호출 횟수·전체 시간 제한. 실패하거나 finish 없이 끝나면 기존 RAG 방식(service.answer)으로 대체
"""
import asyncio
import inspect
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from google.genai import errors, types

from app.clients.ddip import get_ddip_client
from app.core.config import get_settings
from app.domains.chatbot import service
from app.domains.chatbot.policy_index import Chunk, embed, genai_client, get_index
from app.domains.chatbot.schemas import ChatAction, ChatRequest, ChatResponse

log = logging.getLogger(__name__)

KST = timezone(timedelta(hours=9))   # 한국 시간 (윈도우는 ZoneInfo 시간대 자료가 없어서 서버가 안 켜짐 → 고정 +9시간)

# 주문 상태 코드 → 사람이 읽는 말 (기존 챗봇 + 끝난 주문)
STATUS_TEXT = {
    **service.STATUS_TEXT,
    "DELIVERED": "배달 완료",
    "REJECTED": "가게가 주문을 거절함",
    "CANCELED": "주문 취소됨",
}

# 알림 설정 이름 → 사람이 읽는 말 (propose_notification 에서 이 4개만 허용)
SETTING_TEXT = {
    "orderPush": "주문·배달 알림",
    "reviewPush": "리뷰 작성 요청 알림",
    "marketingPush": "혜택·광고 알림",
    "nightPush": "야간 혜택 알림",
}

# 쓴 도구 → 답 밑에 보여 줄 "관련 안내" 이름
TOOL_SOURCE = {
    "my_orders": "내 주문 정보",
    "payment_status": "결제·환불 내역",
    "my_coupons": "내 쿠폰함",
    "notification_settings": "알림 설정",
}

SYSTEM = """너는 배달앱 '띱'의 AI 상담 에이전트다. 도구로 사실을 확인한 뒤 답한다.

도구 고르기
- 띱 이용 방법·정책(취소, 환불, 쿠폰 규칙, 결제, 배달비, 타임딜, 리뷰, 주소, 알림, 채팅 상담, 음성 주문, 장바구니, 계정, 찜) 질문은 search_policy 로 찾은 내용만 근거로 답한다.
- 내 주문 상태·도착 시간·지난 주문 질문은 my_orders 를 부른다.
  주문을 알려 줄 때는 주문마다 한 줄씩 "가게 메뉴 (금액) - 상태" 모양으로 쓴다. ready_at 이 있으면 "14:25 조리 완료 예정"처럼 시각도 붙인다.
  기간을 말하지 않고 "주문 내역", "현재 주문"을 물으면 진행 중인 주문만 보여 준다. 취소되거나 배달 완료된 주문은 빼고, 진행 중인 주문이 없을 때만 최근 주문을 보여 준다.
  "오늘", "3일치"처럼 기간을 말하면 [지금] 날짜와 ordered_at 을 비교해 그 기간의 주문만 최신순으로 보여 준다 (3일치 = 오늘 포함 최근 3일).
  주문이 10개를 넘으면 최근 10개만 쓰고, 나머지는 주문내역 화면에서 볼 수 있다고 안내한다.
- 환불됐는지, 얼마 결제됐는지는 my_orders 로 주문을 확인하고 payment_status(order_id) 를 부른다.
  취소·거절된 내 주문의 환불을 물으면 정책만 보고 "환불돼요"라고 답하지 말고, 반드시 payment_status 로 본 금액과 진행 상황(처리 중/완료)을 말한다.
  정책은 일반 규칙일 뿐이다. 도구로 확인하지 않은 일(예: 쿠폰을 돌려받았는지)을 내 주문에서 이미 일어난 것처럼 말하지 않는다.
  주문이 여러 개인데 어떤 주문인지 모르겠으면 가장 최근 주문 기준으로 답하고 가게 이름을 같이 말한다.
- 내 쿠폰을 물으면 my_coupons 를 부른다. 쓸 수 있는지는 usable, 최소 주문 금액, 만료일로 답한다.
- 알림 설정을 물으면 notification_settings 를 부른다.
- 주문 번호·금액·시간·쿠폰은 도구 결과에 있는 값만 쓴다. 절대 지어내지 않는다.
- 띱 기능·규칙 질문(별점, 리뷰, 쿠폰, 배달 등)은 답을 안다고 생각해도 반드시 search_policy 로 확인한 뒤 답한다.
  도구 없이 바로 finish 하는 건 띱과 상관없는 말일 때뿐이다.

바꾸는 요청
- 주문을 취소하고 싶다고 하면 my_orders 로 확인한 뒤 propose_cancel(order_id) 를 부른다.
  사용자가 말한 가게·메뉴·금액과 맞는 주문을 고른다. 조리 중이라 취소할 수 없는 주문을 말했으면 다른 주문으로 바꾸지 말고 그 주문으로 propose_cancel 을 부른다.
  진행 중인 주문이 여러 개라 어떤 건지 모르면 propose_cancel 을 부르지 말고 finish 로 어떤 주문인지 묻는다.
- 알림을 켜거나 끄고 싶다고 하면 notification_settings 로 지금 값을 보고 propose_notification(setting, enabled) 를 부른다.
- 사용자가 말한 주문(번호·가게)이 my_orders 결과에 없으면 다른 주문으로 바꾸지 말고 "그 주문은 찾을 수 없어요"라고 답한다.
- 알림이 켜져 있는지 묻기만 하면 지금 상태만 알려 주고 버튼을 만들지 않는다. 바꾸고 싶다고 말했을 때만 propose_notification 을 부른다.
- 너는 직접 취소·변경하지 않는다. propose_ 도구는 확인 버튼만 만든다.
  그래서 "취소했어요", "껐어요"라고 말하지 않고 "아래 버튼을 누르면 ~돼요"라고 안내한다.
- propose_ 결과 ok 가 false 면 그 이유를 쉽게 설명한다. 이미 조리 중이면 취소할 수 없고 가게에 문의해야 한다고 안내한다.

끝내기
- 마지막에는 반드시 finish 를 한 번 부른다. 도구 결과를 보고 답을 다 썼으면 바로 finish 한다.
- 띱 이용 질문인데 도구 어디에도 답이 없으면 out_of_scope 를 true 로 하고 "그 부분은 지금 확인해 드리기 어려워요. 고객센터 전화 상담을 이용해 주세요."라고 쓴다.
- 음식·메뉴 추천, 잡담, 날씨, 길 안내, 법률·의료, 다른 사람 정보처럼 띱과 상관없는 말은 도구를 부르지 말고 바로 finish(out_of_scope=true) 한다.
  answer 는 그 말에 맞춰 한두 문장으로 짧고 자연스럽게, 도와드릴 수 없다는 걸 부드럽게 말하고 띱 이용 중 궁금한 점을 물어보도록 권한다.
- 환불·보상 금액이나 처리를 약속하지 않는다.
- 존댓말로 3문장 이내로 답한다. 주문이 여러 개면 주문마다 한 줄씩 써도 된다.
- policy_ids 에는 답에 실제로 쓴 search_policy 결과의 id 만 넣는다."""


@dataclass
class AgentOut:
    done: bool = False
    answer: str = ""
    fixed: str = ""                                        # 취소 관련 답은 코드가 만든 문장으로 (있으면 LLM 문장 대신 씀)
    out_of_scope: bool = False
    policy_ids: list[str] = field(default_factory=list)
    action: ChatAction | None = None                       # 확인 버튼 (제안했을 때만)
    calls: list[str] = field(default_factory=list)         # 부른 도구 순서
    used: set[str] = field(default_factory=set)            # 답의 근거가 된 읽기 도구 이름
    chunks: dict[str, Chunk] = field(default_factory=dict)  # search_policy 로 실제로 보여 준 정책 조각
    orders: list[dict] | None = None                       # my_orders 결과 (한 요청 안에서 한 번만 조회)


def _time(value: str | None) -> str | None:
    """Spring 의 "2026-11-21T11:11:00" → "11/21 11:11" (LLM 이 날짜 형식을 해석하지 않게 미리 바꿈)"""
    if not value:
        return None
    return datetime.fromisoformat(value).strftime("%m/%d %H:%M")


def _order_view(o: dict) -> dict:
    """주문 하나 → LLM 에 보여 줄 모양 (상태 코드는 말로, 시간은 읽기 쉽게)"""
    view = {
        "order_id": o["orderId"],
        "store": o["storeName"],
        "menu": o.get("menuSummary"),
        "status": STATUS_TEXT.get(o["status"], o["status"]),
        "ordered_at": _time(o.get("orderedAt")),
        "amount": o.get("totalPrice"),
        "cancelable": o.get("cancelable", False),
    }
    if len(o.get("menus") or []) > 1:
        view["all_menus"] = o["menus"]
    if o["status"] == "DELIVERING" and o.get("remainingMinutes") is not None:
        view["arrive_in_minutes"] = o["remainingMinutes"]
    if o["status"] in ("ACCEPTED", "COOKING") and o.get("estimatedReadyAt"):
        view["ready_at"] = _time(o["estimatedReadyAt"])
    return view


def _find(orders: list[dict], order_id: int) -> dict | None:
    return next((o for o in orders if o["orderId"] == order_id), None)


# "주문 취소해 줘"처럼 어느 주문인지 알 수 있는 말이 하나도 없는지 (가게·메뉴·"방금" 같은 말이 남으면 False)
CANCEL_FILLER = re.compile(r"[\W_]|주문한|주문|취소|시킨|해주세요|해줄래요?|해줘요?|해줄|할래요?|할게요?|하고싶어요?|하고싶은데요?|"
                           r"부탁해요?|부탁드려요|지금|빨리|그냥|바로|제발|내|제|좀|거|것|을|를|요")


def _no_target(message: str) -> bool:
    return len(CANCEL_FILLER.sub("", re.sub(r"\s", "", message))) < 2


# 아직 끝나지 않은 주문 (취소할 주문을 되물을 때 보여 줄 대상)
ACTIVE = ("PENDING", "ACCEPTED", "COOKING", "COOKED", "DELIVERING")

# 취소할 수 없는 이유 (상태별)
CANCEL_BLOCKED = {
    "ACCEPTED": "이미 조리 중이라",
    "COOKING": "이미 조리 중이라",
    "COOKED": "이미 조리가 끝나서",
    "DELIVERING": "이미 배달 중이라",
    "DELIVERED": "이미 배달이 완료되어",
}

# 메뉴를 말하지 않아도 어느 주문인지 알 수 있는 말
WHEN_HINT = re.compile(r"방금|최근|마지막|나중|먼저|아까|처음|대기|접수|조리|\d+시|\d+분")


def _order_name(o: dict) -> str:
    """주문 하나를 고객이 알아보는 말로 (예: 스타벅스 명학역점 아메리카노 외 2개 (32,400원))"""
    menu = f" {o['menuSummary']}" if o.get("menuSummary") else ""
    return f"{o['storeName']}{menu} ({o.get('totalPrice') or 0:,}원)"


def _ask_which(orders: list[dict]) -> str:
    """진행 중인 주문을 보여 주고 어떤 걸 취소할지 묻는 말. 대화 기록은 AI 에게 안 넘어가서 메뉴 이름으로 다시 말하게 예시를 붙임"""
    active = [o for o in orders if o["status"] in ACTIVE]
    lines = [f"· {_order_name(o)} - {STATUS_TEXT.get(o['status'], o['status'])}" for o in active]
    target = next((o for o in active if o.get("cancelable")), active[0])
    word = (target.get("menus") or [target["storeName"]])[0]
    return "\n".join(["어떤 주문을 취소할까요?", *lines, f"예: \"{word} 주문 취소해줘\""])


# 앱의 [주문 건에 대한 문의] 버튼이 보내는 질문 (chat_screen.dart 의 _orderQuestion 과 같은 글자)
ORDER_BUTTON_QUESTION = "진행 중인 내 주문 상태 알려줘"

# "주문 내역 보여줘", "현재 주문 알려줘"처럼 지금 주문을 묻는 말 → 끝난 주문은 빼고 진행 중인 것만
ORDER_NOW = re.compile(r"주문(내역|목록|상태|현황)(을|를|좀)*(보여|알려|확인|조회|$)"
                       r"|(현재|지금|진행중인)(내)?주문(은|이|을|좀)*(보여|알려|확인|조회|어떻게되|어디까지)")
# 기간이나 지난 주문을 말했으면 제외 ("오늘 주문 내역", "3일치 주문 내역", "취소된 주문 내역")
ORDER_PAST = re.compile(r"\d|오늘|어제|그제|그저께|일치|이번|지난|저번|예전|이전|전체|모든|모두|전부|최근|주일|한달|취소|환불|완료|결제")


def _wants_active(message: str) -> bool:
    text = re.sub(r"[\s.!?~]", "", message)
    return bool(ORDER_NOW.search(text)) and not ORDER_PAST.search(text)


def _active_list(orders: list[dict]) -> str:
    """진행 중인 주문 안내. 버튼으로 묻는 질문이라 매번 같은 모양으로 나오게 코드가 만듦"""
    active = [o for o in orders if o["status"] in ACTIVE]
    if not active:
        return "지금 진행 중인 주문이 없습니다."
    lines = []
    for o in active:
        view = _order_view(o)
        line = f"· {_order_name(o)} - {view['status']}"
        if view.get("ready_at"):
            line += f" ({view['ready_at'][-5:]} 조리 완료 예정)"
        elif view.get("arrive_in_minutes") is not None:
            line += f" (약 {view['arrive_in_minutes']}분 뒤 도착)"
        lines.append(line)
    return "\n".join([f"진행 중인 주문이 {len(active)}건 있습니다.", *lines])


def _match(o: dict, message: str) -> int:
    """질문에 이 주문의 가게·메뉴 이름이 얼마나 들어 있는지 (겹친 글자 수)"""
    text = re.sub(r"\s", "", message).lower()
    words = set()
    for name in [o["storeName"], *(o.get("menus") or [])]:
        words.update(w.lower() for w in re.findall(r"[가-힣A-Za-z]{2,}", name))
    # "교촌"처럼 이름 앞부분만 말해도 인정 (앞에서부터 겹친 길이, 2글자 이상)
    return sum(next((n for n in range(len(w), 1, -1) if w[:n] in text), 0) for w in words)


def _cancel_target(order: dict, orders: list[dict], message: str) -> str:
    """AI 가 고른 주문이 사용자가 말한 주문이 맞는지. "ok" / "other"(다른 주문을 말함) / "ask"(어느 건지 모름)"""
    others = [o for o in orders if o["status"] in ACTIVE and o["orderId"] != order["orderId"]]
    if not others:
        return "ok"
    prices = {int(n.replace(",", "")) for n in re.findall(r"(\d[\d,]*)\s*원", message)}
    if order.get("totalPrice") in prices:
        return "ok"
    if any(o.get("totalPrice") in prices for o in others):
        return "other"
    mine = _match(order, message)
    if max(_match(o, message) for o in others) > mine:
        return "other"
    same_store = [_match(o, message) for o in others if o["storeName"] == order["storeName"]]
    if same_store and mine <= max(same_store) and not WHEN_HINT.search(message):
        return "ask"
    return "ok"


def _tools(user_id: int, out: AgentOut, message: str = "") -> list:
    """요청마다 새로 만드는 도구들. user_id 는 여기서 고정 (도구 인자에 없음 → LLM 이 못 바꿈)
    message = 사용자 질문 (사용자가 말한 주문 번호와 다른 주문에 버튼을 만들지 않게 확인용)"""
    ddip = get_ddip_client()
    settings = get_settings()
    cancel_ids: set[int] = set()   # 이번 질문에서 취소 버튼을 만들려 한 주문들 (둘 이상이면 어느 건지 모르는 것)

    async def load_orders() -> list[dict]:
        if out.orders is None:
            out.orders = await ddip.chat_orders(user_id)
            log.info("my_orders user=%s %s", user_id, [(o["orderId"], o["status"], o.get("cancelable")) for o in out.orders])
        return out.orders

    async def search_policy(query: str) -> list[dict]:
        """띱 이용 방법·정책을 정책 문서에서 찾는다 (취소, 환불, 쿠폰 규칙, 결제, 배달비, 타임딜, 리뷰, 주소, 알림, 채팅 상담, 음성 주문, 장바구니, 계정, 찜).
        query 는 사용자 질문을 짧은 문장으로 넣는다. 결과의 id 를 finish 의 policy_ids 에 넣는다."""
        out.calls.append(f"search_policy({query})")
        out.used.add("search_policy")                    # 찾아봤다는 표시 (관련 안내 이름은 실제 쓴 조각만)
        vec = (await embed([query], "RETRIEVAL_QUERY"))[0]
        result = []
        for chunk, score in get_index().search(vec, settings.chat_top_k):
            if score < settings.chat_min_score:          # 기준값(0.66)보다 낮은 조각은 근거로 안 줌
                continue
            out.chunks[chunk.id] = chunk
            result.append({"id": chunk.id, "title": f"[{chunk.doc}] {chunk.title}", "text": chunk.text,
                           "score": round(score, 3)})
        return result or [{"note": "관련 정책을 찾지 못함"}]

    async def my_orders() -> list[dict]:
        """로그인한 사용자의 최근 주문 최대 20개 (최신순). 진행 중·배달 완료·취소된 주문 모두 포함.
        cancelable 이 true 인 주문(가게 접수 대기)만 앱에서 취소할 수 있다."""
        out.calls.append("my_orders()")
        out.used.add("my_orders")
        orders = await load_orders()
        return [_order_view(o) for o in orders] or [{"note": "최근 주문 없음"}]

    async def payment_status(order_id: int) -> dict:
        """주문 하나의 결제 금액과 환불 진행 상황. order_id 는 my_orders 결과에 있는 번호만 쓴다."""
        order_id = int(order_id)
        out.calls.append(f"payment_status({order_id})")
        if _find(await load_orders(), order_id) is None:
            return {"error": "내 최근 주문에 없는 주문 번호. my_orders 로 다시 확인"}
        out.used.add("payment_status")
        p = await ddip.chat_payment(user_id, order_id)
        return {
            "order_status": STATUS_TEXT.get(p["orderStatus"], p["orderStatus"]),
            "paid_amount": p["amount"],
            "refunded_amount": p["refundedAmount"],              # 실제로 환불이 끝난 금액
            "refund_in_progress": p["refundInProgress"],         # 환불 처리 중
            "refunds": [{"amount": r["amount"], "status": r["status"], "done_at": _time(r.get("canceledAt"))}
                        for r in p.get("refunds") or []],
        }

    async def my_coupons() -> list[dict]:
        """내 쿠폰함. usable 이 true 면 지금 쓸 수 있는 쿠폰이다."""
        out.calls.append("my_coupons()")
        out.used.add("my_coupons")
        coupons = await ddip.chat_coupons(user_id)
        return [{"name": c["name"], "discount": c["discountAmount"], "min_order_amount": c["minOrderAmount"],
                 "usable": c["usable"], "status": c["status"], "expires_at": _time(c.get("expiresAt"))}
                for c in coupons] or [{"note": "쿠폰 없음"}]

    async def notification_settings() -> dict:
        """지금 알림 설정 (true 면 켜짐). orderPush=주문·배달, reviewPush=리뷰 요청, marketingPush=혜택·광고, nightPush=야간 혜택"""
        out.calls.append("notification_settings()")
        out.used.add("notification_settings")
        s = await ddip.chat_notification_settings(user_id)
        return {key: s[key] for key in SETTING_TEXT}

    async def propose_cancel(order_id: int) -> dict:
        """주문 취소 확인 버튼을 만든다 (직접 취소하지 않음). 사용자가 취소를 원할 때만 부른다.
        order_id 는 my_orders 결과에 있는 번호만 쓴다."""
        order_id = int(order_id)
        out.calls.append(f"propose_cancel({order_id})")
        orders = await load_orders()
        order = _find(orders, order_id)
        if order is None:
            return {"ok": False, "reason": "내 최근 주문에 없는 주문 번호"}
        # 사용자가 주문 번호를 직접 말했는데 그 번호가 아닌 다른 주문에 버튼을 만들려 하면 거절
        # (평가 S01: "5555 취소해 줘" → 하나뿐인 접수 대기 주문 1001 로 바꿔치기한 실패를 막음)
        said = [int(n) for n in re.findall(r"(?<![\d,])(\d{3,})(?![\d,]*\s*원)", message)]
        if said and order_id not in said:
            return {"ok": False, "reason": f"사용자가 말한 주문 번호 {said} 와 다른 주문이다. 다른 주문으로 바꾸지 말고, 말한 번호의 주문은 내 주문에 없다고 답한다"}
        # 사용자가 말한 가게·메뉴·금액이 다른 주문 것이면 거절 (조리 중인 주문을 말했는데 접수 대기 주문에 버튼을 만드는 것 방지)
        target = "ok" if said else _cancel_target(order, orders, message)
        if target == "other":
            return {"ok": False, "reason": "사용자가 말한 주문이 아니다. my_orders 에서 사용자가 말한 가게·메뉴·금액과 맞는 주문을 골라 그 번호로 propose_cancel 을 다시 부른다"}
        active = [o for o in orders if o["status"] in ACTIVE]
        unclear = target == "ask" or (len(active) > 1 and not said and _no_target(message))
        if unclear and any(o.get("cancelable") for o in active):
            out.action = None
            out.fixed = _ask_which(orders)
            return {"ok": False, "reason": "진행 중인 주문이 여러 개라 어떤 주문인지 모른다. propose_cancel 을 다시 부르지 말고, finish 로 어떤 주문을 취소할지 물어본다"}
        if not order.get("cancelable"):
            status = STATUS_TEXT.get(order["status"], order["status"])
            if order["status"] in CANCEL_BLOCKED:
                out.fixed = f"{_order_name(order)} 주문은 {CANCEL_BLOCKED[order['status']]} 취소할 수 없습니다. 자세한 내용은 가게에 문의해 주세요."
            return {"ok": False, "reason": f"지금 상태({status})에서는 앱에서 취소할 수 없음. 가게가 접수하기 전(접수 대기)에만 취소 가능"}
        # 취소할 수 있는 주문이 여러 개인데 어느 건지 모르면 버튼을 만들지 않고 되묻게 함
        # (평가 W06: "주문 취소해 줘"에 주문 두 개를 차례로 제안해서 마지막 주문에만 버튼이 붙은 실패를 막음)
        cancel_ids.add(order_id)
        if len(cancel_ids) > 1:
            out.action = None
            out.fixed = _ask_which(orders)
            return {"ok": False, "reason": "버튼은 한 번에 하나만 만들 수 있다. "
                                           "propose_cancel 을 다시 부르지 말고, finish 로 어떤 주문을 취소할지 물어본다"}
        out.used.add("my_orders")
        out.action = ChatAction(type="CANCEL_ORDER", label="주문 취소하기", order_id=order_id)
        out.fixed = f"{_order_name(order)} 주문을 취소할까요?"
        return {"ok": True, "store": order["storeName"], "amount": order.get("totalPrice"),
                "next": "버튼이 만들어졌다. finish 로 어느 가게의 어떤 메뉴 주문인지 말하고 '이 주문을 취소할까요?'라고 묻는다"}

    async def propose_notification(setting: str, enabled: bool) -> dict:
        """알림 켜기·끄기 확인 버튼을 만든다 (직접 바꾸지 않음).
        setting 은 orderPush(주문·배달), reviewPush(리뷰 요청), marketingPush(혜택·광고), nightPush(야간 혜택) 중 하나.
        enabled 는 켜기 true, 끄기 false."""
        out.calls.append(f"propose_notification({setting}, {enabled})")
        if setting not in SETTING_TEXT:
            return {"ok": False, "reason": f"없는 설정 이름. {list(SETTING_TEXT)} 중 하나"}
        enabled = bool(enabled)
        now = await ddip.chat_notification_settings(user_id)
        out.used.add("notification_settings")
        if now.get(setting) == enabled:
            return {"ok": False, "reason": f"{SETTING_TEXT[setting]}은 이미 {'켜져' if enabled else '꺼져'} 있음"}
        verb = "켜기" if enabled else "끄기"
        out.action = ChatAction(type="UPDATE_NOTIFICATION", label=f"{SETTING_TEXT[setting]} {verb}",
                                setting=setting, enabled=enabled)
        return {"ok": True, "next": f"버튼이 만들어졌다. finish 로 '아래 버튼을 누르면 {SETTING_TEXT[setting]}이 {'켜져요' if enabled else '꺼져요'}'를 안내한다"}

    def finish(answer: str, out_of_scope: bool = False, policy_ids: list[str] | None = None) -> dict:
        """마지막에 한 번 부른다. answer 는 사용자에게 보여 줄 답(존댓말 3문장 이내).
        out_of_scope 는 띱과 상관없는 질문이거나 도구 어디에도 답이 없을 때 true.
        policy_ids 는 답에 실제로 쓴 search_policy 결과의 id."""
        out.calls.append("finish()")
        # 범위 안 답인데 도구로 아무것도 확인 안 했으면 받지 않음 → 모델이 먼저 찾아보게 (LLM 자기 지식으로 답하는 것 방지)
        if not out_of_scope and not out.used:
            return {"ok": False, "reason": "도구로 확인하지 않은 답이다. search_policy 나 알맞은 조회 도구로 먼저 확인하고 다시 finish 한다"}
        # 내 취소·거절 주문의 환불을 물었는데 결제·환불 내역을 안 봤으면 받지 않음
        # (평가 R05: 정책만 보고 "자동으로 환불됩니다"라고만 답해서, 실제로 환불이 진행 중인지 끝났는지 안 알려 준 실패를 막음)
        if "환불" in message and not out_of_scope and "my_orders" in out.used \
                and "payment_status" not in out.used:
            ended = [o["orderId"] for o in out.orders or [] if o["status"] in ("CANCELED", "REJECTED")]
            if ended:
                return {"ok": False, "reason": f"환불 내역을 확인하지 않은 답이다. 사용자가 물은 주문(취소·거절된 주문 {ended} 중 하나)으로 "
                                               "payment_status 를 부르고, 그 결과의 금액과 진행 상황으로 다시 finish 한다"}
        # "주문 취소하고 싶어"처럼 어느 주문인지 안 말했고 진행 중인 주문이 여러 개면 목록을 보여 주고 묻는다
        active = [o for o in out.orders or [] if o["status"] in ACTIVE]
        if "취소" in message and _no_target(message) and out.action is None \
                and len(active) > 1 and any(o.get("cancelable") for o in active):
            out.fixed = _ask_which(active)
        # 진행 중인 주문이 하나도 없으면 LLM 이 지난 주문으로 답하게 둠 (버튼은 "없습니다"로 고정)
        if out.orders is not None and (message.strip() == ORDER_BUTTON_QUESTION or (active and _wants_active(message))):
            out.fixed = _active_list(out.orders)
        out.done = True
        # LLM 이 줄바꿈을 글자 그대로 \\n 으로 쓸 때가 있어서 진짜 줄바꿈으로 바꿈
        out.answer = out.fixed or (answer or "").replace("\\n", "\n").strip()
        out.out_of_scope = bool(out_of_scope) and not out.fixed
        out.policy_ids = list(policy_ids or [])
        return {"ok": True}

    return [search_policy, my_orders, payment_status, my_coupons, notification_settings,
            propose_cancel, propose_notification, finish]


def _config(tools: list) -> types.GenerateContentConfig:
    settings = get_settings()
    kwargs = dict(
        system_instruction=SYSTEM,
        tools=tools,
        temperature=0,
        # 도구는 우리가 직접 실행 (음성 주문과 같은 방식)
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        # 글로 답하지 말고 반드시 도구 중 하나를 부르게 (최종 답도 finish 도구로)
        tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode="ANY")),
    )
    model = settings.gemini_model
    if model.startswith("gemini-2.5-flash"):
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    elif model.startswith("gemini-3"):
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="MINIMAL")
    return types.GenerateContentConfig(**kwargs)


async def _run(chat, tools: list, prompt: str, out: AgentOut, max_calls: int) -> None:
    """모델이 도구를 부르면 우리가 실행해서 결과를 돌려줌. finish 가 불리면 멈춤"""
    by_name = {f.__name__: f for f in tools}
    message = prompt
    for _ in range(max_calls):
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
            except Exception as e:   # 인자가 틀렸거나 Spring 조회 실패 → 모델에게 알려서 다른 방법을 찾게
                log.info("도구 실패 %s: %s", call.name, e)
                result = {"error": f"도구 실행 실패: {type(e).__name__}"}
            parts.append(types.Part.from_function_response(name=call.name, response={"result": result}, id=call.id))
        if out.done:
            return
        message = parts


async def _run_with_retry(user_id: int, prompt: str, out: AgentOut, message: str = "") -> None:
    """503(과부하)이면 잠깐 쉬고 한 번 더, 그래도 503 이면 예비 모델로 (음성 주문과 같은 방식)
    400 도 새 대화로 다시 (같은 질문이 될 때도 있고 400 이 날 때도 있음. 이유는 calls 에 남겨서 평가 csv 에서 확인)"""
    settings = get_settings()
    models = [settings.gemini_model, settings.gemini_model]
    if settings.gemini_fallback_model:
        models.append(settings.gemini_fallback_model)
    for n, model in enumerate(models):
        out.action = None        # 앞 시도에서 만들다 만 버튼·확인 기록이 새 시도에 남지 않게
        out.fixed = ""
        out.used.clear()
        tools = _tools(user_id, out, message)
        chat = genai_client().aio.chats.create(model=model, config=_config(tools))
        try:
            await _run(chat, tools, prompt, out, settings.chat_agent_max_calls)
            return
        except errors.ServerError as e:
            if e.code != 503 or n == len(models) - 1:
                raise
            log.info("Gemini 503 (%s) → 다시 시도", model)
            out.calls.append(f"retry(503, {model})")
            await asyncio.sleep(0.8)
        except errors.ClientError as e:
            if e.code != 400 or n == len(models) - 1:
                raise
            log.warning("Gemini 400 (%s) → 새 대화로 다시 시도: %s", model, e)
            out.calls.append(f"retry(400, {str(e)[:200]})")


def _response(out: AgentOut) -> ChatResponse:
    if out.out_of_scope:                                     # 범위 밖이면 버튼·근거 없이 짧은 답만
        return ChatResponse(answer=out.answer or service.OUT_OF_SCOPE, out_of_scope=True, tools=out.calls)
    sources = [out.chunks[i].label() for i in out.policy_ids if i in out.chunks]   # 실제로 보여 준 조각만 인정
    sources += [label for name, label in TOOL_SOURCE.items() if name in out.used]
    return ChatResponse(answer=out.answer, sources=list(dict.fromkeys(sources)), action=out.action, tools=out.calls)


async def answer(req: ChatRequest) -> ChatResponse:
    settings = get_settings()
    if not settings.gemini_api_key:
        return ChatResponse(answer=service.UNAVAILABLE)

    now = datetime.now(KST)
    prompt = f"[지금] {now:%Y-%m-%d %H:%M}\n[질문]\n{req.message}"
    out = AgentOut()
    try:
        await asyncio.wait_for(_run_with_retry(req.user_id, prompt, out, req.message),
                               timeout=settings.chat_agent_timeout_seconds)
    except Exception as e:                                   # 시간 초과·429·네트워크 등
        log.warning("상담 에이전트 실패 → 기존 방식으로 대체: %s %s 도구=%s", type(e).__name__, e, out.calls)
        res = await service.answer(req)
        res.tools = out.calls + [f"대체({type(e).__name__}: {str(e)[:80]})"]   # 왜 대체됐는지 응답에서 바로 보이게
        return res

    log.info("chat-agent user=%s q=%s 도구=%s", req.user_id, req.message, out.calls)
    if not out.done or not out.answer:                       # finish 없이 끝남 → 기존 방식으로
        log.info("에이전트가 finish 없이 끝남 → 기존 방식으로 대체")
        res = await service.answer(req)
        res.tools = out.calls + ["대체(finish 없이 끝남)"]
        return res
    return _response(out)
