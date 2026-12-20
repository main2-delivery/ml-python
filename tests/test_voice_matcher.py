from app.domains.voice.matcher import expand_aliases, score, top_candidates
from app.domains.voice.normalize import chosung, clean, extract_quantity, is_chosung_only

BHC = [
    (1, "알싹킹"), (2, "알싹킹 콤보/윙/스틱"), (3, "양념킹"), (4, "뿌링클"),
    (5, "후라이드/양념킹 반반치킨"), (6, "콰삭모짜킹 하프(4조각)"), (7, "콜라 1.25L"), (8, "콜라"),
]
YEOP = [(11, "엽기떡볶이"), (12, "로제떡볶이"), (13, "마라떡볶이"), (14, "엽기닭볶음탕"), (15, "주먹김밥")]


# ── normalize ──
def test_clean_removes_tag_emoji_space():
    assert clean("[NEW] 황금올리브 치킨🍗") == "황금올리브치킨"


def test_extract_quantity_words_and_digits():
    assert extract_quantity("황금올리브 두 마리") == (2, "황금올리브")
    assert extract_quantity("콜라 3개") == (3, "콜라")
    assert extract_quantity("엽기떡볶이") == (1, "엽기떡볶이")
    assert extract_quantity("반반 하나") == (1, "반반")
    assert extract_quantity("양념킹 둘") == (2, "양념킹")


def test_extract_quantity_capped():
    assert extract_quantity("치킨 100마리")[0] == 20


def test_chosung():
    assert chosung("황금올리브") == "ㅎㄱㅇㄹㅂ"
    assert is_chosung_only("ㅎㄱㅇㄹㅂ")
    assert not is_chosung_only("황금")


# ── matcher ──
def test_alias_expanded():
    assert expand_aliases("엽떡") == "엽기떡볶이"


def test_exact_name_is_100():
    assert score("뿌링클", "뿌링클") == 100


def test_alias_finds_menu():
    assert top_candidates("엽떡", YEOP)[0].id == 11


def test_partial_name_finds_menu():
    assert top_candidates("마라떡볶이", YEOP)[0].id == 13
    assert top_candidates("반반치킨", BHC)[0].id == 5


def test_shorter_name_wins_tie():
    assert top_candidates("콜라", BHC)[0].id == 8


def test_typo_still_found():
    assert top_candidates("뿌링끌", BHC)[0].id == 4


def test_unrelated_word_has_no_candidate():
    assert top_candidates("짜장면", BHC) == []
