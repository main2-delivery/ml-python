"""실사 보정(DUDU-65) 가짜 데이터 생성기: 스타벅스 명학역점 1년 영업 시뮬레이션

진짜 세계(정답)와 시스템이 보는 세계(장부)를 따로 굴린다.
  정답  : 메뉴별 실제 사용 배수(레시피 대비), 기록 안 되는 재료 로스, 실제 재고
  장부  : 레시피대로 차감한 원장, 점주가 센 실사(잡음·실수 섞임), 입고
모델은 장부만 보고 정답(배수)을 맞혀야 한다.

실행 (ml-python 폴더에서, 표준 라이브러리만 사용)
  python eval/stock_correction/simulate.py                         기본 시나리오(menu_overuse)
  python eval/stock_correction/simulate.py --scenario all          모든 시나리오
  python eval/stock_correction/simulate.py --scenario drift --days 365 --seed 7
결과: eval/results/stock_correction/<시나리오>/
  store-server 매장 DB 와 같은 모양: ingredient.csv, menu.csv, recipe_item.csv,
  stock_ledger.csv, order_deduction.csv, order_deduction_item.csv
  정답(모델 입력 아님): truth.json
시각은 모두 한국 시간(초 단위 문자열). 레시피·수치는 시연용 근사값(실제 매장 레시피 아님).
"""
import argparse
import csv
import json
import math
import random
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # eval/
OUT = ROOT / "results" / "stock_correction"

STORE_ID = 1818833105

# ── 가게 설정 ──────────────────────────────────────────────────────────────
# 메뉴: (menu_id, 이름, 가격, 기본 인기, 추위·더위 선호 -1=따뜻한 날 / +1=더운 날)
MENUS = [
    (42527, "카페 아메리카노", 4700, 0.30, 0.0),
    (42528, "카페 라떼", 5200, 0.15, -0.3),
    (42529, "스타벅스 돌체 라떼", 6100, 0.06, 0.0),
    (42530, "카라멜 마키아또", 6100, 0.08, -0.2),
    (42531, "카푸치노", 5200, 0.04, -0.8),
    (42532, "카페 모카", 5700, 0.05, -0.5),
    (42533, "화이트 초콜릿 모카", 6100, 0.04, -0.5),
    (42534, "콜드 브루", 5100, 0.07, 0.6),
    (42535, "자몽 허니 블랙 티", 5900, 0.03, -1.0),
    (42536, "아이스 자몽 허니 블랙 티", 5900, 0.04, 0.8),
    (42537, "망고 바나나 블렌디드", 6600, 0.03, 1.0),
    (42538, "에스프레소 프라푸치노", 5700, 0.03, 1.0),
    (42539, "자바 칩 프라푸치노", 6500, 0.04, 1.0),
]

# 재료: (ingredient_id, 이름, 단위, 포장 1개 양, 안전 재고, 처음 재고)
#   안전 재고 ≈ 성수기 하루 최대 사용량 × 2 (내일 아침 입고까지 버팀), 처음 재고 ≈ × 5
#   하루 최대 사용량(겨울/여름 중 큰 쪽): 원두 6.0kg, 우유 45L, 콜드 브루 5.8L, 망고 바나나 8.3L, 프라푸치노 베이스 4.7L …
INGREDIENTS = [
    (1, "에스프레소 원두", "g", 1000, 12000, 30000),
    (2, "우유", "ml", 12000, 90000, 230000),
    (3, "연유", "ml", 1000, 1500, 3500),
    (4, "카라멜 소스", "ml", 1000, 2000, 4500),
    (5, "모카 소스", "ml", 1000, 2500, 6000),
    (6, "화이트 모카 소스", "ml", 1000, 1600, 4000),
    (7, "휘핑크림", "g", 1000, 2000, 5000),
    (8, "콜드 브루 원액", "ml", 2000, 12000, 29000),
    (9, "자몽 허니 청", "g", 2000, 3500, 8000),
    (10, "블랙 티 티백", "개", 100, 100, 200),
    (11, "망고 바나나 베이스", "ml", 2000, 17000, 42000),
    (12, "프라푸치노 베이스", "ml", 2000, 10000, 23000),
    (13, "자바 칩", "g", 1000, 1400, 3500),
]

# 레시피 (1잔): menu_id → {ingredient_id: 양}
RECIPES = {
    42527: {1: 18},
    42528: {1: 18, 2: 220},
    42529: {1: 18, 2: 200, 3: 30},
    42530: {1: 18, 2: 200, 4: 25},
    42531: {1: 18, 2: 160},
    42532: {1: 18, 2: 180, 5: 30, 7: 15},
    42533: {1: 18, 2: 180, 6: 30, 7: 15},
    42534: {8: 120},
    42535: {9: 40, 10: 1},
    42536: {9: 40, 10: 1},
    42537: {11: 250},
    42538: {1: 18, 2: 120, 12: 60},
    42539: {2: 150, 12: 60, 5: 20, 13: 15, 7: 15},
}

# 기록 안 되는 재료 로스 (하루 평균): 우유 거품 내고 남은 것, 휘핑 짜고 남은 것 등
BASE_WASTE = {2: 300, 7: 20}

# ── 시나리오 ───────────────────────────────────────────────────────────────
# truth   : (menu_id, ingredient_id) → 레시피 대비 실제 배수 (없으면 1.0)
# drift   : (시작 일차, menu_id, ingredient_id, 배수) → 그날부터 배수가 바뀜
SCENARIOS = {
    "normal": dict(desc="모두 레시피대로 (제안이 나오면 안 됨)", truth={}),
    "ingredient_loss": dict(desc="우유를 모든 메뉴에서 6% 더 씀 (재료 전체 로스)",
                            truth={(m, 2): 1.06 for m, r in RECIPES.items() if 2 in r}),
    "menu_overuse": dict(desc="카페 라떼만 우유 12% 더, 카페 모카만 휘핑 30% 더 (특정 메뉴 과다)",
                         truth={(42528, 2): 1.12, (42532, 7): 1.30}),
    "stable_mix": dict(desc="menu_overuse 와 같은 정답, 판매 비율이 거의 일정 (메뉴 구분이 어려움)",
                       truth={(42528, 2): 1.12, (42532, 7): 1.30}, season=0.0, jitter=0.02, promo=0.0),
    "rare_count": dict(desc="menu_overuse 와 같은 정답, 실사는 한 달에 한 번만",
                       truth={(42528, 2): 1.12, (42532, 7): 1.30}, count_mode="monthly"),
    "noisy_count": dict(desc="menu_overuse 와 같은 정답, 실사 실수·입고 누락이 잦음",
                        truth={(42528, 2): 1.12, (42532, 7): 1.30}, count_error=0.05, missed_inbound=0.05),
    "drift": dict(desc="처음엔 레시피대로, 180일째부터 카페 라떼 우유 10% 더 (직원 교체)",
                  truth={}, drift=[(180, 42528, 2, 1.10)]),
}
DEFAULTS = dict(season=1.2, jitter=0.25, promo=0.05, count_mode="alert",
                count_error=0.01, missed_inbound=0.01, portion_sd=0.04, count_sd=0.01)


def poisson(rng: random.Random, lam: float) -> int:
    """평균 lam 인 포아송 (정규 근사, 하루 주문 수 정도엔 충분)"""
    return max(0, round(rng.gauss(lam, math.sqrt(lam))))


def temperature_index(day: date) -> float:
    """-1(한겨울 1월 중순) ~ +1(한여름 7월 중순)"""
    return -math.cos(2 * math.pi * (day.timetuple().tm_yday - 15) / 365)


class Simulator:
    def __init__(self, scenario: str, days: int, seed: int, start: date):
        self.name = scenario
        self.cfg = {**DEFAULTS, **SCENARIOS[scenario]}
        self.days = days
        self.start = start
        # 무작위 숫자를 용도별로 따로 뽑는다. 하나로 뽑으면 실사 횟수가 달라질 때 뒤의 주문까지 밀려서
        # 시나리오마다 손님 주문이 달라짐 → 주문용을 따로 두면 정답만 다르고 주문은 모든 시나리오가 똑같음
        self.rng_orders = random.Random(f"{seed}-orders")    # 주문 수, 메뉴 비율, 메뉴 선택
        self.rng_world = random.Random(f"{seed}-world")      # 잔마다 손 차이, 기록 안 되는 로스, 폐기
        self.rng_count = random.Random(f"{seed}-count")      # 실사 잡음·실수, 입고 누락
        self.seed = seed
        self.truth = dict(self.cfg["truth"])
        self.waste = dict(BASE_WASTE)

        self.book = {i[0]: i[5] for i in INGREDIENTS}      # 장부 재고 (ingredient.stock)
        self.actual = {i[0]: float(i[5]) for i in INGREDIENTS}  # 실제 재고
        self.meta = {i[0]: i for i in INGREDIENTS}

        self.ledger: list[dict] = []
        self.orders: list[dict] = []
        self.order_items: list[dict] = []
        self.events: list[dict] = []                       # 일부러 넣은 실수 (정답 확인용)
        self.pending_inbound: dict[int, int] = {}          # 내일 아침 도착할 양
        self.last_count_day = {i[0]: 0 for i in INGREDIENTS}
        self.usage_7d: dict[int, list[int]] = {i[0]: [] for i in INGREDIENTS}
        self.next_order_id = 300_000_000
        self.next_inbound_id = 1

    # ── 원장 ──
    def write(self, ing: int, type_: str, delta: int, at: datetime, reason=None, inbound_id=None, order_id=None):
        self.book[ing] += delta
        self.ledger.append(dict(ledger_id=len(self.ledger) + 1, ingredient_id=ing, type=type_, delta=delta,
                                stock_after=self.book[ing], reason=reason, inbound_id=inbound_id,
                                order_id=order_id, created_at=at.strftime("%Y-%m-%d %H:%M:%S")))

    def mult(self, day_no: int, menu: int, ing: int) -> float:
        m = self.truth.get((menu, ing), 1.0)
        for start_day, d_menu, d_ing, value in self.cfg.get("drift", []):
            if day_no >= start_day and (d_menu, d_ing) == (menu, ing):
                m = value
        return m

    # ── 하루 ──
    def menu_weights(self, day: date) -> list[float]:
        t = temperature_index(day)
        promo_menu = MENUS[self.rng_orders.randrange(len(MENUS))][0] if self.rng_orders.random() < self.cfg["promo"] else None
        weights = []
        for menu_id, _, _, base, cold in MENUS:
            w = base * math.exp(cold * self.cfg["season"] * t) * math.exp(self.rng_orders.gauss(0, self.cfg["jitter"]))
            weights.append(w * (2.0 if menu_id == promo_menu else 1.0))
        return weights

    def order_count(self, day: date, day_no: int) -> int:
        base = {5: 170, 6: 140}.get(day.weekday(), 260)        # 역 앞: 평일 출근 손님이 많음
        trend = 1 + 0.10 * day_no / 365
        return poisson(self.rng_orders, base * trend)

    def run_day(self, day_no: int):
        day = self.start + timedelta(days=day_no)
        opening = datetime.combine(day, datetime.min.time()) + timedelta(hours=7)

        # ① 아침: 어제 시킨 입고 도착
        for ing, qty in sorted(self.pending_inbound.items()):
            self.actual[ing] += qty
            at = opening - timedelta(minutes=30)
            if self.rng_count.random() < self.cfg["missed_inbound"]:
                self.events.append(dict(kind="missed_inbound", day=str(day), ingredient_id=ing, quantity=qty))
                continue                                    # 들어왔는데 장부에 안 적음
            self.write(ing, "INBOUND", qty, at, inbound_id=self.next_inbound_id)
            self.next_inbound_id += 1
        self.pending_inbound.clear()

        # ② 영업: 주문 → 장부는 레시피대로, 실제는 정답 배수대로
        weights = self.menu_weights(day)
        menu_ids = [m[0] for m in MENUS]
        used_today = {i[0]: 0 for i in INGREDIENTS}
        n_orders = self.order_count(day, day_no)
        times = sorted(self.rng_orders.uniform(0, 14 * 3600) for _ in range(n_orders))   # 07~21시
        for sec in times:
            at = opening + timedelta(seconds=sec)
            order_id = self.next_order_id
            self.next_order_id += 1
            n_items = self.rng_orders.choices([1, 2, 3], weights=[70, 22, 8])[0]
            counts: dict[int, int] = {}
            for menu in self.rng_orders.choices(menu_ids, weights=weights, k=n_items):
                counts[menu] = counts.get(menu, 0) + 1
            self.orders.append(dict(order_id=order_id, accepted_at=at.strftime("%Y-%m-%d %H:%M:%S")))
            needs: dict[int, int] = {}
            for menu, qty in sorted(counts.items()):
                self.order_items.append(dict(order_id=order_id, menu_id=menu, quantity=qty))
                for ing, amount in RECIPES[menu].items():
                    needs[ing] = needs.get(ing, 0) + amount * qty
                    for _ in range(qty):                      # 한 잔마다 손 차이
                        real = amount * self.mult(day_no, menu, ing) * (1 + self.rng_world.gauss(0, self.cfg["portion_sd"]))
                        self.actual[ing] -= max(0.0, real)
            for ing, amount in sorted(needs.items()):
                self.write(ing, "DEDUCT", -amount, at, order_id=order_id)
                used_today[ing] += amount

        closing = opening + timedelta(hours=14, minutes=20)

        # ③ 마감: 기록 안 되는 로스, 가끔 기록하는 폐기
        for ing, mean in self.waste.items():
            self.actual[ing] -= max(0.0, self.rng_world.gauss(mean, mean * 0.3))
        if self.rng_world.random() < 0.03:                          # 유통기한 지난 우유 한 팩 버리고 기록
            self.actual[2] -= 1000
            self.write(2, "ADJUST", -1000, closing, reason="DISPOSAL")

        for ing in used_today:
            self.usage_7d[ing] = (self.usage_7d[ing] + [used_today[ing]])[-7:]

        # ④ 실사: 부족 표시(장부 < 안전 재고)일 때 + 30일 넘게 안 셌을 때 / 또는 매달 1일만
        #   어느 방식이든 실제 재고가 눈에 띄게 적으면(안전 재고의 절반 미만) 직원이 알아채고 셈
        #   → 실사 실수로 장부가 부풀어도 바닥날 때까지 모르는 일은 없게
        for ing, meta in self.meta.items():
            if self.cfg["count_mode"] == "monthly":
                due = day.day == 1 and day_no > 0
            else:
                due = self.book[ing] < meta[4] or day_no - self.last_count_day[ing] >= 30
            if self.actual[ing] < meta[4] * 0.5:
                due = True
            if due:
                self.stocktake(ing, day, day_no, closing + timedelta(minutes=10))

        # ⑤ 발주: 장부가 안전 재고 아래면 5일치 + 안전 재고만큼 포장 단위로 (내일 아침 도착)
        for ing, meta in self.meta.items():
            if self.book[ing] < meta[4]:
                avg = sum(self.usage_7d[ing]) / max(1, len(self.usage_7d[ing]))
                want = avg * 5 + meta[4] - self.book[ing]
                packs = max(1, math.ceil(want / meta[3]))
                self.pending_inbound[ing] = packs * meta[3]

    def stocktake(self, ing: int, day: date, day_no: int, at: datetime):
        real = max(0.0, self.actual[ing])
        counted = round(real * (1 + self.rng_count.gauss(0, self.cfg["count_sd"])))
        if self.rng_count.random() < self.cfg["count_error"]:          # 큰 실수: 한 칸 빼먹고 셈 / 자릿수 오타
            wrong = round(counted * self.rng_count.choice([0.5, 0.1, 10]))
            self.events.append(dict(kind="count_error", day=str(day), ingredient_id=ing,
                                    actual=round(real), counted=counted, entered=wrong))
            counted = wrong
        self.write(ing, "ADJUST", counted - self.book[ing], at, reason="STOCKTAKE")
        self.last_count_day[ing] = day_no

    def run(self):
        first = datetime.combine(self.start, datetime.min.time()) + timedelta(hours=6)
        for ing, meta in self.meta.items():
            self.book[ing] = 0
            self.write(ing, "INITIAL", meta[5], first)
        for day_no in range(self.days):
            self.run_day(day_no)

    # ── 저장 ──
    def save(self) -> Path:
        out = OUT / self.name
        out.mkdir(parents=True, exist_ok=True)

        def dump(name, rows, fields):
            with open(out / name, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)

        dump("ingredient.csv", [dict(ingredient_id=i[0], name=i[1], unit=i[2], stock=self.book[i[0]], safety_stock=i[4])
                                for i in INGREDIENTS], ["ingredient_id", "name", "unit", "stock", "safety_stock"])
        dump("menu.csv", [dict(menu_id=m[0], name=m[1], price=m[2]) for m in MENUS], ["menu_id", "name", "price"])
        dump("recipe_item.csv", [dict(menu_id=m, ingredient_id=i, quantity=q) for m, r in RECIPES.items() for i, q in r.items()],
             ["menu_id", "ingredient_id", "quantity"])
        dump("stock_ledger.csv", self.ledger, ["ledger_id", "ingredient_id", "type", "delta", "stock_after", "reason",
                                               "inbound_id", "order_id", "created_at"])
        dump("order_deduction.csv", self.orders, ["order_id", "accepted_at"])
        dump("order_deduction_item.csv", self.order_items, ["order_id", "menu_id", "quantity"])

        truth = dict(
            scenario=self.name, description=self.cfg["desc"], store_id=STORE_ID, seed=self.seed,
            start=str(self.start), days=self.days,
            multipliers=[dict(menu_id=m, ingredient_id=i, value=v) for (m, i), v in sorted(self.truth.items())],
            drift=[dict(from_day=d, menu_id=m, ingredient_id=i, value=v) for d, m, i, v in self.cfg.get("drift", [])],
            unrecorded_waste_per_day=self.waste,
            actual_stock_end={ing: round(v) for ing, v in self.actual.items()},
            injected_errors=self.events,
            settings={k: self.cfg[k] for k in DEFAULTS},
        )
        (out / "truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=2), encoding="utf-8")
        return out

    def summary(self) -> str:
        counts = sum(1 for r in self.ledger if r["reason"] == "STOCKTAKE")
        negative = [i for i, v in self.actual.items() if v < 0]
        return (f"[{self.name}] {self.cfg['desc']}\n"
                f"  주문 {len(self.orders):,}건 · 품목 {len(self.order_items):,}줄 · 원장 {len(self.ledger):,}줄 · "
                f"실사 {counts}번 · 일부러 넣은 실수 {len(self.events)}건"
                + (f"\n  주의: 실제 재고가 마이너스로 끝난 재료 {negative}" if negative else ""))


def main():
    p = argparse.ArgumentParser(description="실사 보정 가짜 데이터 생성")
    p.add_argument("--scenario", default="menu_overuse", choices=[*SCENARIOS, "all"])
    p.add_argument("--days", type=int, default=365)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--start", default="2026-01-01")
    args = p.parse_args()

    names = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    for name in names:
        sim = Simulator(name, args.days, args.seed, date.fromisoformat(args.start))
        sim.run()
        out = sim.save()
        print(sim.summary())
        print(f"  → {out.relative_to(ROOT.parent)}")


if __name__ == "__main__":
    main()
