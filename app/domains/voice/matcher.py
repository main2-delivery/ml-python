from dataclasses import dataclass

from rapidfuzz import fuzz

from app.domains.voice.normalize import chosung, clean, is_chosung_only

# 줄임말 사전 (말할 때 자주 쓰는 것부터. 평가 돌리면서 보강)
ALIASES: dict[str, str] = {
    "황올": "황금올리브",
    "엽떡": "엽기떡볶이",
    "아아": "아이스아메리카노",
    "뜨아": "핫아메리카노",
    "비비큐": "bbq",
    "비에이치씨": "bhc",
    "뿌링": "뿌링클",
    "갈천": "갈비천왕",
}

MIN_SCORE = 50.0   # 이보다 낮으면 후보에서 뺌


@dataclass(frozen=True)
class Candidate:
    id: int
    name: str
    score: float   # 0~100


def expand_aliases(text: str) -> str:
    """정리한 말에서 줄임말을 원래 이름으로 바꿈 ("황올반반" → "황금올리브반반")"""
    s = clean(text)
    for short in sorted(ALIASES, key=len, reverse=True):   # 긴 줄임말부터
        full = clean(ALIASES[short])
        if short in s and full not in s:                    # "뿌링클" 은 이미 원래 이름 → "뿌링클클" 이 되지 않게
            s = s.replace(short, full)
    return s


def score(query: str, name: str) -> float:
    """말(query)과 이름(name)이 얼마나 비슷한지 0~100"""
    q = expand_aliases(query)
    n = clean(name)
    if not q or not n:
        return 0.0
    if q == n:
        return 100.0
    if is_chosung_only(q):                                  # "ㅎㄱㅇㄹㅂ" 처럼 초성으로 말한(쓴) 경우
        return float(fuzz.partial_ratio(q, chosung(n)))
    whole = fuzz.ratio(q, n)                                # 전체가 얼마나 같은지
    part = fuzz.partial_ratio(q, n)                         # 짧은 쪽이 긴 쪽 안에 들어 있는지 ("황금올리브" ⊂ "황금올리브치킨")
    return 0.8 * part + 0.2 * whole


def top_candidates(query: str, items: list[tuple[int, str]], k: int = 10) -> list[Candidate]:
    """items = [(id, 이름)] 중에서 query 와 비슷한 순으로 k 개
    점수가 같으면 이름이 짧은 쪽 먼저 ("콜라" 에는 "콜라 1.25L" 보다 "콜라")"""
    scored = [Candidate(i, name, score(query, name)) for i, name in items]
    scored = [c for c in scored if c.score >= MIN_SCORE]
    scored.sort(key=lambda c: (-c.score, len(clean(c.name))))
    return scored[:k]
