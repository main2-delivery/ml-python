"""규칙 기반 음성 주문 해석 (LLM 없이). LLM 이 없거나 실패할 때의 대체 경로이자, 평가의 기준선(baseline)

순서: 말 끝 군더더기 제거 → 가게 찾기(가게를 말했으면) → "랑/하고/," 로 메뉴 나누기 → 수량 → 메뉴 후보 1등
"""
import re
from dataclasses import dataclass, field

from app.domains.voice.matcher import score, top_candidates
from app.domains.voice.normalize import clean, extract_quantity

STORE_MIN = 70.0     # 가게로 인정하는 최소 점수
STORE_GAP = 5.0      # 1등과 2등 가게 점수 차가 이보다 작으면 "어느 가게?" 되묻기
MENU_MIN = 60.0      # 메뉴로 인정하는 최소 점수

_SPLIT = re.compile(r"\s*(?:,|그리고\s|이랑\s|랑\s|하고\s)\s*")
_JOSA = re.compile(r"(에서|에게|으로|에|로|의)$")   # 가게 이름 뒤에 붙는 조사
_FILLER = re.compile(r"\s*(주문해\s*줘|시켜\s*줘|담아\s*줘|주세요|줘요|줘|좀|요)\s*$")


@dataclass
class RuleItem:
    query: str                 # 메뉴라고 본 말 조각
    quantity: int
    menu_id: int | None        # 못 찾으면 None
    menu_name: str | None
    score: float


@dataclass
class RuleResult:
    store_id: int | None
    store_name: str | None
    store_ambiguous: bool = False
    items: list[RuleItem] = field(default_factory=list)


def strip_filler(text: str) -> str:
    """말 끝의 "시켜 줘", "주세요" 같은 군더더기 제거 (여러 개 붙어 있어도)"""
    prev = None
    s = text.strip()
    while prev != s:
        prev = s
        s = _FILLER.sub("", s).strip()
    return s


def find_store(text: str, stores: list[dict]) -> tuple[dict | None, bool, str]:
    """말 안에서 가게를 찾음 → (가게, 애매한지, 가게 단어를 뺀 나머지 말)
    가게마다 "말의 단어 중 가장 비슷한 단어"의 점수를 매기고 1등 가게를 고름"""
    words = text.split()
    # 가게 이름 후보가 될 단어만: 조사("에서", "에") 떼고, 두 글자 이상, 수량·단위 말은 제외
    # ("개" 한 글자가 "조개루" 와 90점이 나와서 엉뚱한 가게를 고르던 문제)
    usable = []
    for i, w in enumerate(words):
        core = _JOSA.sub("", w)
        if len(clean(core)) >= 2 and not clean(extract_quantity(core)[1]) == "":
            usable.append((i, core))
    if not usable:
        return None, False, text
    ranked = []                                         # (점수, 단어 위치, 가게)
    for store in stores:
        best_score, best_idx = max((score(w, store["storeName"]), i) for i, w in usable)
        ranked.append((best_score, best_idx, store))
    ranked.sort(key=lambda r: -r[0])

    top_score, word_idx, store = ranked[0]
    if top_score < STORE_MIN:
        return None, False, text
    second_score = ranked[1][0] if len(ranked) > 1 else 0.0
    ambiguous = top_score - second_score < STORE_GAP    # "치킨" 처럼 여러 가게에 다 걸리는 말

    rest = " ".join(w for i, w in enumerate(words) if i != word_idx)
    if not clean(extract_quantity(rest)[1]):            # 수량 말고는 남은 게 없음 = "엽떡 두 개" 처럼
        rest = f"{words[word_idx]} {rest}".strip()      # 가게 이름이 곧 메뉴 이름 → 가게 단어를 메뉴로도 씀
    return store, ambiguous, rest


def parse(text: str, stores: list[dict], store_id: int | None = None) -> RuleResult:
    """stores = [{"storeId", "storeName", "menus": [{"menuId", "menuName"}]}]
    store_id 가 있으면(가게 화면에서 말함) 그 가게로 고정"""
    body = strip_filler(text)

    if store_id is not None:
        store = next((s for s in stores if s["storeId"] == store_id), None)
        ambiguous = False
    else:
        store, ambiguous, body = find_store(body, stores)

    result = RuleResult(
        store_id=store["storeId"] if store else None,
        store_name=store["storeName"] if store else None,
        store_ambiguous=ambiguous,
    )
    if store is None:
        return result

    menus = [(m["menuId"], m["menuName"]) for m in store["menus"]]
    for part in _SPLIT.split(body):
        if not clean(part):
            continue
        qty, query = extract_quantity(part)
        query = strip_filler(query)
        top = top_candidates(query, menus, k=1)
        if top and top[0].score >= MENU_MIN:
            result.items.append(RuleItem(query, qty, top[0].id, top[0].name, top[0].score))
        else:
            result.items.append(RuleItem(query, qty, None, None, top[0].score if top else 0.0))
    return result
