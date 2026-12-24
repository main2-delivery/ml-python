"""자동 발주(DUDU-42) 실험용 가짜 데이터: 여러 업종 가게의 하루 재료 사용량 2년치

자동 발주 예측에 필요한 건 "가게·재료·날짜별 사용량"이라, 실사 보정 생성기(eval/stock_correction/simulate.py)처럼
주문을 한 건씩 만들지 않고 하루 단위로 만든다 (빠르고, 가게를 여러 개 만들 수 있다).

하루 사용량이 정해지는 순서
  주문 수 = 기본 × 요일 배수 × 추세 × 학기(대학가만) × 공휴일·명절 배수 × 그날 흔들림 × (가끔 행사)  → 포아송
  휴무일(정기 휴무·여름휴가)은 0
  메뉴 판매 = 주문 수를 메뉴 인기(더운 날·추운 날 선호 반영)대로 나눔
  재료 사용 = Σ 메뉴 판매 × 레시피 × (1 + 손 차이)
가게 성격(요일·공휴일·명절 반응)은 업종 6가지로 정하고, 세트마다 시드와 ±20% 흔들림을 줘서 "같은 업종의 다른 가게"를 만든다.
가정은 모두 우리가 정한 것이다 (실제 가게 데이터에서 잰 값이 아님). 보고서 한계에 적는다.

실행 (ml-python 폴더에서)
  python eval/auto_order/simulate.py          모든 세트 (튜닝 6 + 검증 6 + 시험 6)
결과: eval/results/auto_order/<세트>/<가게>/usage.csv, calendar.csv, meta.json (git 에 안 올라감)
"""
import json
import math
import sys
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "auto_order"
START = date(2025, 1, 1)
DAYS = 730                      # 2025-01-01 ~ 2026-12-31 (설·추석을 두 번씩 겪음)

# ── 메뉴·재료 ─────────────────────────────────────────────────────────────
# 메뉴: (이름, 기본 인기, 더위 선호 -1~+1, 레시피 {재료id: 양}, 출시 일차)
CAFE_MENUS = [
    ("아메리카노", 0.32, 0.0, {1: 18}, 0),
    ("카페 라떼", 0.16, -0.3, {1: 18, 2: 220}, 0),
    ("바닐라 라떼", 0.08, -0.1, {1: 18, 2: 200, 3: 25}, 0),
    ("카라멜 마키아또", 0.07, -0.2, {1: 18, 2: 200, 4: 25}, 0),
    ("카페 모카", 0.05, -0.5, {1: 18, 2: 180, 5: 30, 6: 15}, 0),
    ("콜드 브루", 0.08, 0.6, {7: 120}, 0),
    ("자몽 허니 티", 0.05, -0.4, {8: 40, 9: 1}, 0),
    ("망고 스무디", 0.04, 1.0, {10: 250}, 0),
    ("자바 칩 프라푸치노", 0.03, 1.0, {2: 150, 11: 60, 5: 20, 12: 15, 6: 15}, 0),
    ("딸기 라떼", 0.06, 0.2, {2: 200, 13: 60}, 400),          # 400일째 출시 → 13번 재료는 새 재료
]
CAFE_INGREDIENTS = {  # id: (이름, 단위, 포장 양)
    1: ("원두", "g", 1000), 2: ("우유", "ml", 12000), 3: ("바닐라 시럽", "ml", 1000), 4: ("카라멜 소스", "ml", 1000),
    5: ("모카 소스", "ml", 1000), 6: ("휘핑크림", "g", 1000), 7: ("콜드 브루 원액", "ml", 2000),
    8: ("자몽 청", "g", 2000), 9: ("티백", "개", 100), 10: ("망고 베이스", "ml", 2000),
    11: ("프라푸치노 베이스", "ml", 2000), 12: ("자바 칩", "g", 1000), 13: ("딸기 청", "g", 2000),
}
SNACK_MENUS = [
    ("떡볶이", 0.34, -0.2, {101: 250, 102: 60, 103: 80}, 0),
    ("순대", 0.14, -0.2, {104: 200}, 0),
    ("모둠 튀김", 0.14, 0.0, {105: 5}, 0),
    ("김밥", 0.20, 0.2, {106: 1, 107: 180, 108: 20, 109: 1}, 0),
    ("라면", 0.10, -0.6, {110: 1, 109: 1}, 0),
    ("쫄면", 0.04, 0.9, {111: 200, 103: 50, 109: 1}, 0),
    ("로제 떡볶이", 0.08, -0.1, {101: 250, 102: 60, 112: 120}, 400),   # 400일째 출시 → 112번 새 재료
]
SNACK_INGREDIENTS = {
    101: ("떡", "g", 2000), 102: ("어묵", "g", 1000), 103: ("고추장 소스", "ml", 2000), 104: ("순대", "g", 1000),
    105: ("튀김", "개", 50), 106: ("김", "장", 100), 107: ("밥", "g", 4000), 108: ("단무지", "g", 1000),
    109: ("계란", "개", 30), 110: ("라면", "개", 40), 111: ("쫄면 사리", "g", 2000), 112: ("로제 소스", "ml", 1000),
}


@dataclass(frozen=True)
class Profile:
    """업종 성격. 배수는 평소(=1) 대비"""
    kind: str
    menus: str                       # cafe / snack
    base_orders: float               # 평일 하루 평균 주문 수
    weekday: tuple                   # 월~일 배수
    holiday: float                   # 공휴일 배수
    seollal: float                   # 설·추석 연휴 배수
    trend: float                     # 1년 성장률
    season: float                    # 더운 날·추운 날 메뉴 선호 세기
    jitter: float                    # 그날그날 흔들림 (로그 정규 sd)
    closed_weekday: int | None = None   # 정기 휴무 요일 (0=월)
    semester: float = 0.0            # 대학가: 방학 때 줄어드는 비율
    items_per_order: float = 1.4


PROFILES = [
    Profile("역앞 카페", "cafe", 260, (1.0, 1.0, 1.0, 1.0, 1.05, 0.65, 0.55), 0.55, 0.40, 0.10, 1.2, 0.15),
    Profile("주거지 카페", "cafe", 150, (0.85, 0.85, 0.9, 0.9, 1.0, 1.35, 1.3), 1.25, 0.80, 0.05, 1.0, 0.18),
    Profile("오피스 분식", "snack", 180, (1.0, 1.0, 1.0, 1.0, 0.95, 0.45, 0.0), 0.30, 0.20, 0.0, 0.8, 0.15,
            closed_weekday=6),
    Profile("배달 분식", "snack", 120, (0.85, 0.85, 0.9, 0.95, 1.25, 1.35, 1.2), 1.30, 1.15, 0.15, 0.8, 0.22),
    Profile("대학가 카페", "cafe", 200, (1.05, 1.05, 1.05, 1.0, 0.9, 0.6, 0.6), 0.70, 0.50, 0.0, 1.1, 0.18,
            semester=0.45),
    Profile("동네 작은 분식", "snack", 35, (1.0, 1.0, 1.0, 1.0, 1.1, 1.2, 0.9), 1.0, 0.6, 0.0, 0.8, 0.30,
            closed_weekday=0),
]

# 세트: 이름 → 시드. 같은 업종 6개를 시드만 바꿔 다른 가게로
SETS = {"tune": 11, "val": 22, "test": 33}
PORTION_SD = 0.04                # 한 잔(한 그릇)마다 손 차이
PROMO_P = 0.03                   # 행사 날 확률 (그날 주문 1.6배)


def temperature_index(day: date) -> float:
    """-1(1월 중순) ~ +1(7월 중순)"""
    return -math.cos(2 * math.pi * (day.timetuple().tm_yday - 15) / 365)


def kr_holidays():
    """공휴일 날짜 → 이름. 설·추석 연휴(전날·당일·다음날·대체)는 '명절'로 따로 표시"""
    kr = holidays.KR(years=[START.year, START.year + 1, START.year + 2])
    out = {}
    for d, name in kr.items():
        big = any(k in name for k in ("Korean New Year", "Chuseok"))
        out[d] = ("명절" if big else "공휴일", name)
    return out


def perturb(p: Profile, rng: np.random.Generator) -> Profile:
    """같은 업종이라도 가게마다 조금씩 다르게: 배수·규모를 ±20% 안에서 흔듦"""
    f = lambda x, s=0.2: float(x * rng.uniform(1 - s, 1 + s))
    weekday = tuple(0.0 if w == 0 else round(f(w, 0.1), 3) for w in p.weekday)
    move = lambda x: round(1 + (x - 1) * rng.uniform(0.8, 1.2), 3)     # 1 에서 떨어진 정도를 흔듦
    return replace(p, base_orders=round(f(p.base_orders), 1), weekday=weekday, holiday=move(p.holiday),
                   seollal=move(p.seollal), trend=round(p.trend + rng.uniform(-0.05, 0.05), 3))


def vacation_days(rng: np.random.Generator) -> set[int]:
    """해마다 여름휴가 3~5일 (7월 말~8월 중순 사이 무작위)"""
    out = set()
    for year in range(2):
        start = 365 * year + int(rng.integers(205, 225))
        out |= set(range(start, start + int(rng.integers(3, 6))))
    return out


def simulate_store(p: Profile, seed: int):
    rng = np.random.default_rng(seed)
    menus = CAFE_MENUS if p.menus == "cafe" else SNACK_MENUS
    ingredients = CAFE_INGREDIENTS if p.menus == "cafe" else SNACK_INGREDIENTS
    hol = kr_holidays()
    vac = vacation_days(rng)
    rows, cal = [], []
    for n in range(DAYS):
        day = START + timedelta(days=n)
        kind = hol.get(day, (None, ""))[0]
        closed = n in vac or p.closed_weekday == day.weekday()
        mult = p.weekday[day.weekday()] * (1 + p.trend * n / 365)
        if p.semester and day.month in (1, 2, 7, 8):
            mult *= 1 - p.semester
        if kind == "명절":
            mult *= p.seollal
        elif kind == "공휴일":
            mult *= p.holiday
        mult *= math.exp(rng.normal(0, p.jitter))
        if rng.random() < PROMO_P:
            mult *= 1.6
        orders = 0 if closed or mult <= 0 else int(rng.poisson(p.base_orders * mult))
        cal.append(dict(date=day.isoformat(), holiday=kind or "", holiday_name=hol.get(day, ("", ""))[1],
                        closed=int(closed), orders=orders))
        t = temperature_index(day)
        live = [m for m in menus if m[4] <= n]
        w = np.array([base * math.exp(hot * p.season * t) for _, base, hot, _, _ in live])
        counts = rng.multinomial(int(round(orders * p.items_per_order)), w / w.sum()) if orders else np.zeros(len(live), int)
        usage = {i: 0.0 for i in ingredients}
        for (_, _, _, recipe, _), c in zip(live, counts):
            if c == 0:
                continue
            for ing, amount in recipe.items():
                noise = rng.normal(0, PORTION_SD / math.sqrt(c))
                usage[ing] += c * amount * max(0.0, 1 + noise)
        for ing, u in usage.items():
            launched = min((m[4] for m in menus if ing in m[3]), default=0)
            if n >= launched:                       # 출시 전 재료는 행이 없음 (등록 전)
                rows.append(dict(date=day.isoformat(), ingredient_id=ing, usage=round(u)))
    meta = dict(kind=p.kind, profile=p.__dict__, seed=seed,
                ingredients={i: dict(name=v[0], unit=v[1], pack=v[2]) for i, v in ingredients.items()})
    return pd.DataFrame(rows), pd.DataFrame(cal), meta


def store_path(set_name: str, idx: int) -> Path:
    return OUT / set_name / f"store{idx}"


def generate_all():
    for set_name, seed in SETS.items():
        rng = np.random.default_rng(seed)
        for idx, base in enumerate(PROFILES):
            p = perturb(base, rng)
            usage, cal, meta = simulate_store(p, seed * 100 + idx)
            path = store_path(set_name, idx)
            path.mkdir(parents=True, exist_ok=True)
            usage.to_csv(path / "usage.csv", index=False)
            cal.to_csv(path / "calendar.csv", index=False)
            (path / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"[{set_name}] store{idx} {p.kind}: 하루 평균 주문 {cal.orders.mean():.0f}건, 행 {len(usage)}")


if __name__ == "__main__":
    generate_all()
