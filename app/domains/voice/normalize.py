import re
import unicodedata

# ── 비교용 이름 정리 ──
_TAG = re.compile(r"\[[^\]]*\]")                               # [NEW], [인기] 같은 꼬리표
_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]")
_NON_WORD = re.compile(r"[^0-9a-z가-힣ㄱ-ㅎ]")                 # 한글·영문·숫자·초성만 남김


def clean(text: str) -> str:
    """비교용 문자열: 꼬리표·이모지 제거, 소문자, 공백·기호 제거
    예) "[NEW] 황금올리브 치킨🍗" → "황금올리브치킨" """
    s = unicodedata.normalize("NFC", text)
    s = _TAG.sub("", s)
    s = _EMOJI.sub("", s)
    s = s.lower()
    return _NON_WORD.sub("", s)


# ── 수량 ──
_NUM_WORDS = {
    "한": 1, "하나": 1, "두": 2, "둘": 2, "세": 3, "셋": 3, "네": 4, "넷": 4,
    "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9, "열": 10,
}
_UNITS = "개|마리|인분|잔|판|그릇|줄|세트|병|캔|조각|팩|봉지"
_NUM = "|".join(sorted(_NUM_WORDS, key=len, reverse=True))        # 긴 것부터 ("하나"가 "한"보다 먼저)
_QTY = re.compile(rf"(\d+|{_NUM})\s*({_UNITS})")
_QTY_ALONE = re.compile(r"(?:^|\s)(하나|둘|셋|넷|다섯|여섯|일곱|여덟|아홉|열)\s*$")   # 단위 없이 "하나", "둘" 로 끝날 때

MAX_QUANTITY = 20


def extract_quantity(text: str) -> tuple[int, str]:
    """말에서 수량을 뽑고, 수량 부분을 뺀 나머지를 돌려줌 (없으면 1)
    예) "황금올리브 두 마리" → (2, "황금올리브") """
    m = _QTY.search(text) or _QTY_ALONE.search(text)
    if not m:
        return 1, text.strip()
    word = m.group(1)
    qty = int(word) if word.isdigit() else _NUM_WORDS[word]
    rest = (text[: m.start()] + text[m.end():]).strip()
    return max(1, min(MAX_QUANTITY, qty)), rest


# ── 초성 ──
_CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"


def chosung(text: str) -> str:
    """한글을 초성으로 ("황금올리브" → "ㅎㄱㅇㄹㅂ"). 한글이 아니면 그대로"""
    out = []
    for ch in text:
        if "가" <= ch <= "힣":
            out.append(_CHO[(ord(ch) - 0xAC00) // 588])
        else:
            out.append(ch)
    return "".join(out)


def is_chosung_only(text: str) -> bool:
    """초성으로만 이루어졌는지 ("ㅎㄱㅇㄹㅂ" → True)"""
    return bool(text) and all(ch in _CHO for ch in text)
