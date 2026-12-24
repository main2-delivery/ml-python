"""자동 발주(DUDU-42) 채점 두 가지

1) 예측 채점: origin 마다 다음 H일 사용량 합계를 예측하고 실제 합계와 비교
   WAPE = Σ|예측 합계 − 실제 합계| / Σ실제 합계 (가게·재료 규모가 달라도 비교되게 비율로)
   발주량은 'H일 합계'로 정해지므로 하루하루가 아니라 합계를 채점한다
2) 발주 채점: 지금 설계대로 1년 발주를 돌려 본다
   매일 밤 (재고 + 오는 중) < 안전재고 → 발주량 = H일 예측 합계 + 안전재고 − (재고 + 오는 중), 포장 단위 올림
   도착은 배송기간 뒤 아침. 실제 사용량만큼 쓰고, 모자라면 못 판 양(결품)으로 센다
   결과: 결품률(못 판 양 / 실제 사용량), 결품 난 날 수, 평균 재고(며칠치), 발주 횟수
"""
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from forecast import LgbmForecaster, Store, hw, recent, weekday

SIMPLE = {"recent": recent, "weekday": weekday, "hw": hw}


def make_predictor(store: Store, method: str, H: int, hp=None, retrain_every=28, drop=(), features=None):
    if method == "lgbm":
        f = LgbmForecaster(store, H, hp=hp, retrain_every=retrain_every, drop=drop, features=features)
        return lambda origin, h=H: f.predict(origin, h)
    fn = SIMPLE[method]
    return lambda origin, h=H: fn(store, origin, h)


def forecast_eval(store: Store, method: str, origins, H=7, hp=None, retrain_every=28, drop=(), predictor=None,
                  features=None):
    pred_fn = predictor or make_predictor(store, method, H, hp, retrain_every, drop, features)
    U = store.usage
    rows = []
    for t in origins:
        if t + H >= len(U):
            break
        pred = pred_fn(t)
        for ing in U.columns:
            actual = U[ing].iloc[t + 1: t + H + 1]
            if actual.isna().any() or U[ing].iloc[: t + 1].notna().sum() == 0:
                continue                                  # 아직 등록 안 된 재료
            p = np.asarray(pred[ing], dtype=float)
            rows.append(dict(origin=t, ing=ing, pred=float(np.sum(p)), actual=float(actual.sum()),
                             abs_daily=float(np.abs(p - actual.to_numpy()).sum()),     # 하루하루 오차 합
                             age=int(U[ing].iloc[: t + 1].notna().sum())))
    return pd.DataFrame(rows)


def wape(df: pd.DataFrame) -> float:
    return float((df["pred"] - df["actual"]).abs().sum() / df["actual"].sum())


def wape_daily(df: pd.DataFrame) -> float:
    """하루 단위 WAPE: Σ날마다|예측 − 실제| / Σ실제. 요일 차이가 합계에서 상쇄되지 않게 따로 본다"""
    return float(df["abs_daily"].sum() / df["actual"].sum())


def bias(df: pd.DataFrame) -> float:
    return float((df["pred"] - df["actual"]).sum() / df["actual"].sum())


# ── 발주 시뮬레이션 ────────────────────────────────────────────────────────
def order_sim(store: Store, pred_fn, H=7, ss_days=3.0, lead=2, start=56, end=None):
    """start 일부터 end 일까지. 안전재고 = 처음 8주 하루 평균 × ss_days (점주가 넣었다고 봄)"""
    U = store.usage.fillna(0).to_numpy()
    ings = list(store.usage.columns)
    packs = {int(k): v["pack"] for k, v in store.meta["ingredients"].items()}
    end = end or len(U)
    first = {j: int(np.argmax(store.usage[ing].notna().to_numpy())) for j, ing in enumerate(ings)}
    ss, stock, pending = {}, {}, {}
    total = dict(demand=0.0, lost=0.0, stockout_days=0, stock_days=0.0, orders=0, n=0)
    for d in range(start, end):
        # 아침: 도착
        for j in list(pending):
            arrived = [q for (day, q) in pending[j] if day == d]
            stock[j] = stock.get(j, 0.0) + sum(arrived)
            pending[j] = [(day, q) for (day, q) in pending[j] if day != d]
        want_pred = []
        for j, ing in enumerate(ings):
            reg = first[j]
            if d < reg + 56:                              # 등록 8주 전엔 채점 안 함 (안전재고를 정할 수 없음)
                continue
            if j not in ss:                               # 8주 평균으로 안전재고·시작 재고를 정함
                avg = U[reg:reg + 56, j].mean()
                ss[j] = max(1.0, avg * ss_days)
                stock[j] = ss[j] + avg * H                # 시작 재고: 안전재고 + H일치
                pending[j] = []
            dem = U[d, j]
            got = min(stock[j], dem)
            stock[j] -= got
            avg_recent = max(1e-9, U[max(reg, d - 27):d + 1, j].mean())
            total["demand"] += dem
            total["lost"] += dem - got
            total["stockout_days"] += int(dem - got > 1e-9)
            total["stock_days"] += stock[j] / avg_recent
            total["n"] += 1
            position = stock[j] + sum(q for _, q in pending[j])
            if position < ss[j]:
                want_pred.append(j)
        if want_pred:
            pred = pred_fn(d)
            for j in want_pred:
                ing = ings[j]
                position = stock[j] + sum(q for _, q in pending[j])
                want = float(np.sum(pred[ing])) + ss[j] - position
                if want <= 0:
                    continue
                pack = packs[int(ing)]
                pending[j].append((d + 1 + lead, math.ceil(want / pack) * pack))
                total["orders"] += 1
    return dict(결품률=total["lost"] / max(total["demand"], 1e-9), 결품일=total["stockout_days"],
                평균재고_일=total["stock_days"] / max(total["n"], 1), 발주=total["orders"])


def run_parallel(fn, jobs, workers=14):
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, jobs))
