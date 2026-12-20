import json
from pathlib import Path

import pytest

from app.domains.voice import rules

FIXTURE = Path(__file__).resolve().parent.parent / "eval" / "fixtures" / "stores.json"
BHC, YEOP = 19931519, 33586041


@pytest.fixture(scope="module")
def stores():
    if not FIXTURE.exists():
        pytest.skip("eval/fixtures/stores.json 없음 (python eval/build_fixture.py 먼저)")
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_strip_filler():
    assert rules.strip_filler("뿌링클 하나 시켜 줘") == "뿌링클 하나"
    assert rules.strip_filler("돌솥비빔밥 하나 주세요") == "돌솥비빔밥 하나"


def test_store_in_utterance(stores):
    r = rules.parse("BHC 뿌링클 하나 시켜 줘", stores)
    assert r.store_id == BHC
    assert [(i.menu_name, i.quantity) for i in r.items] == [("뿌링클", 1)]


def test_store_name_is_also_menu(stores):
    r = rules.parse("엽떡 두 개", stores)
    assert r.store_id == YEOP
    assert [(i.menu_name, i.quantity) for i in r.items] == [("엽기떡볶이", 2)]


def test_multi_items_on_store_page(stores):
    r = rules.parse("엽기떡볶이 하나랑 주먹김밥 두 개", stores, store_id=YEOP)
    assert [(i.menu_name, i.quantity) for i in r.items] == [("엽기떡볶이", 1), ("주먹김밥(셀프)", 2)]


def test_unknown_store(stores):
    assert rules.parse("짜장면 하나", stores).store_id is None
