"""생성 데이터(CSV, store-server 매장 DB 와 같은 모양) → 모델 입력인 '실사 구간 표' (DUDU-65)

서비스에서는 store-server 가 매장 DB 에서 같은 표를 만들어 ml-python 에 보낸다. 여기서는 그 일을 흉내 낸다.
  구간 = 같은 재료의 실사(STOCKTAKE) ~ 다음 실사
  실제 사용량 = 앞 실사 + 입고 − 사유 있는 조정(폐기·분실·기타) − 뒤 실사
  메뉴별 판매 수 = 구간 안 주문의 메뉴 수량 (그 재료를 쓰는 메뉴만, order_deduction_item)
  앞뒤 실사 재고 = 실사 오차 크기 계산용
"""
import csv
import json
from collections import defaultdict
from datetime import date
from pathlib import Path


def load(base: Path) -> dict:
    """시나리오 폴더 하나 (CSV 6개 + truth.json) 읽기"""
    rd = lambda n: list(csv.DictReader(open(base / n, encoding="utf-8")))
    recipe = defaultdict(dict)                                   # 재료 → {메뉴: 양}
    for r in rd("recipe_item.csv"):
        recipe[int(r["ingredient_id"])][int(r["menu_id"])] = int(r["quantity"])
    items = defaultdict(list)                                    # 주문 → [(메뉴, 개수)]
    for r in rd("order_deduction_item.csv"):
        items[int(r["order_id"])].append((int(r["menu_id"]), int(r["quantity"])))
    truth = json.load(open(base / "truth.json", encoding="utf-8"))
    return dict(recipe=dict(recipe), items=items, ledger=rd("stock_ledger.csv"), truth=truth,
                menus={int(r["menu_id"]): r["name"] for r in rd("menu.csv")},
                ingredients={int(r["ingredient_id"]): r["name"] for r in rd("ingredient.csv")})


def build_intervals(d: dict) -> dict:
    """재료 → 실사 구간 목록"""
    start = date.fromisoformat(d["truth"]["start"])
    day_of = lambda s: (date.fromisoformat(s[:10]) - start).days
    out = defaultdict(list)
    state = {}                                                   # 재료 → 진행 중인 구간
    for r in d["ledger"]:
        ing, t = int(r["ingredient_id"]), r["type"]
        menus = d["recipe"].get(ing, {})
        if t == "ADJUST" and r["reason"] == "STOCKTAKE":
            counted, day = int(r["stock_after"]), day_of(r["created_at"])
            s = state.get(ing)
            if s is not None:
                out[ing].append(dict(start_day=s["day"], end_day=day, days=max(1, day - s["day"]),
                                     actual=s["count"] + s["inbound"] - s["explained"] - counted,
                                     start_stock=s["count"], end_stock=counted,
                                     sold=dict(s["sold"])))
            state[ing] = dict(day=day, count=counted, inbound=0, explained=0, sold=defaultdict(int))
            continue
        s = state.get(ing)
        if s is None:
            continue
        if t == "INBOUND":
            s["inbound"] += int(r["delta"])
        elif t == "ADJUST":                                      # 폐기·분실·기타 = 원인을 아는 감소
            s["explained"] += -int(r["delta"])
        elif t == "DEDUCT":
            for m, q in d["items"][int(r["order_id"])]:
                if m in menus:
                    s["sold"][m] += q
    return dict(out)


def truth_map(d: dict, day: int | None = None) -> dict:
    """(메뉴, 재료) → 정답 배수. drift 는 day 시점 값 (None 이면 기간 끝)"""
    t = {(x["menu_id"], x["ingredient_id"]): x["value"] for x in d["truth"]["multipliers"]}
    for x in d["truth"]["drift"]:
        if day is None or day >= x["from_day"]:
            t[(x["menu_id"], x["ingredient_id"])] = x["value"]
    return t
