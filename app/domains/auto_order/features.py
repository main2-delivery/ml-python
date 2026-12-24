"""자동 발주 LightGBM 입력 특징 (DUDU-42). eval/auto_order/forecast.py 의 FEATURES 와 같은 계산

특징 선택 근거: eval/auto_order/auto_order_experiments.ipynb E2
  최근 며칠 값(최근 7·14일 평균, 지난주 같은 요일)은 넣으면 평범한 주에 흔들림을 따라가서 더 틀렸다 → 뺌
  달력(요일·월·공휴일·명절·휴무·전날/다음날 공휴일)과 천천히 변하는 값(요일 패턴 8주, 28일 추세)만 쓴다
목표 = 그날 사용량 / origin 날의 '평범한 날 최근 28일 평균' (가게·재료마다 규모가 달라도 같은 눈금으로)
  평범한 날 = 휴무·공휴일·명절이 아닌 날. 공휴일을 넣으면 지난 명절에 덜 팔린 것이 다음 발주를 끌어내린다 (노트북 E1·E2)
재료는 ingredient_id 를 그대로 범주 값으로 쓴다 (요청마다 재료 순서가 달라도 같은 재료는 같은 값)
"""
from datetime import date, timedelta
from functools import lru_cache

import holidays
import numpy as np
import pandas as pd

FEATURES = ["ing", "h", "dow", "month", "hol", "closed", "hol_prev", "hol_next", "dow_profile", "trend28"]
CATEGORICAL = ["ing", "dow", "hol"]
HOL_CODE = {"공휴일": 1, "명절": 2}


@lru_cache(maxsize=8)
def _kr_holidays(year_from: int, year_to: int) -> dict[date, int]:
    out = {}
    for d, name in holidays.KR(years=range(year_from, year_to + 1)).items():
        out[d] = HOL_CODE["명절"] if any(k in name for k in ("Korean New Year", "Chuseok")) else HOL_CODE["공휴일"]
    return out


def calendar(start: date, days: int, closures) -> pd.DataFrame:
    """start 부터 days 일: dow, month, hol(0/1/2), closed"""
    dates = [start + timedelta(days=i) for i in range(days)]
    hol = _kr_holidays(start.year, dates[-1].year)
    closed = set()
    for c in closures:
        d = c.start
        while d <= c.end:
            closed.add(d)
            d += timedelta(days=1)
    return pd.DataFrame(dict(dow=[d.weekday() for d in dates], month=[d.month for d in dates],
                             hol=[hol.get(d, 0) for d in dates], closed=[int(d in closed) for d in dates]))


def origin_features(usage: pd.DataFrame, cal: pd.DataFrame) -> dict:
    """날짜(origin)마다 재료별로 그날까지 알 수 있는 값 (wide 표)"""
    shape = usage.shape[1]
    open_ = np.repeat((cal["closed"] == 0).to_numpy()[:, None], shape, axis=1)
    u_open = usage.where(open_)
    level = u_open.rolling(28, min_periods=7).mean()
    trend = level / level.shift(28)
    dow_prof = {}
    for d in range(7):
        mask = np.repeat((cal["dow"] == d).to_numpy()[:, None], shape, axis=1)
        dow_prof[d] = u_open.where(mask).rolling(56, min_periods=7).mean().ffill() / level
    normal_ = np.repeat(((cal["closed"] == 0) & (cal["hol"] == 0)).to_numpy()[:, None], shape, axis=1)
    base = usage.where(normal_).rolling(28, min_periods=7).mean()      # 목표의 눈금 (평범한 날 28일 평균)
    return dict(level=level, base=base, trend=trend, dow_prof=dow_prof)


def build_rows(usage: pd.DataFrame, cal: pd.DataFrame, origins, H: int, feats: dict, with_target=True,
               only: set | None = None) -> pd.DataFrame:
    """origin × 재료 × h 행. only 가 있으면 그 재료만"""
    n_days = len(cal)
    hol = cal["hol"].to_numpy()
    dows = cal["dow"].to_numpy()
    months = cal["month"].to_numpy()
    closed = cal["closed"].to_numpy()
    U = usage.to_numpy()
    lv = feats["base"].to_numpy()
    tr = feats["trend"].to_numpy()
    dp = {d: v.to_numpy() for d, v in feats["dow_prof"].items()}
    rows = []
    for t in origins:
        for j, ing in enumerate(usage.columns):
            if only is not None and ing not in only:
                continue
            L = lv[t, j]
            if not np.isfinite(L) or L <= 0:
                continue
            for h in range(1, H + 1):
                d = t + h
                if d >= n_days:
                    break
                if with_target and not np.isfinite(U[d, j]):
                    continue
                dow = int(dows[d])
                row = dict(ing=int(ing), h=h, dow=dow, month=int(months[d]), hol=int(hol[d]), closed=int(closed[d]),
                           hol_prev=int(d > 0 and hol[d - 1] > 0), hol_next=int(d + 1 < n_days and hol[d + 1] > 0),
                           dow_profile=dp[dow][t, j], trend28=tr[t, j], _t=t, _d=d, _ing=ing, _level=L)
                if with_target:
                    row["y"] = U[d, j] / L
                rows.append(row)
    return pd.DataFrame(rows)
