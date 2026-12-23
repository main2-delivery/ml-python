"""자동 발주(DUDU-42) 예측 후보 4개 + LightGBM 입력 특징

모든 후보는 같은 모양으로 부른다:
  predict(hist, cal, origin, H) → {재료id: 길이 H 배열}  (origin 날 장사가 끝난 뒤, 다음 날부터 H일 하루 사용량)
  hist : 가게의 usage 표 (date, ingredient_id, usage) 중 origin 이하
  cal  : 달력 (date, holiday, closed). 공휴일·휴무는 미래 것도 미리 안다 (공휴일 달력, store_closure)

후보
  recent  : 쓴 만큼 시키기 — 최근 14일 하루 평균 × H (지금 설계의 처음 8주 방식)
  weekday : 요일 평균 — 같은 요일 최근 4주 평균
  hw      : 통계 모델 — Holt-Winters (감쇠 추세 + 7일 계절), 재료마다 최근 1년으로 맞춤
  lgbm    : 트리 모델 — 가게 하나에 모델 하나, 재료는 입력으로 구분, 목표는 '최근 28일 평균 대비 배수'
"""
import warnings
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

HOL_CODE = {"": 0, "공휴일": 1, "명절": 2}


# ── 데이터 모양 ────────────────────────────────────────────────────────────
@dataclass
class Store:
    """가게 하나: 날짜 × 재료 사용량 표(wide)와 달력. 재료가 등록되기 전 날짜는 NaN"""
    usage: pd.DataFrame        # index=날짜 번호(0..), columns=재료id
    cal: pd.DataFrame          # index=날짜 번호: dow, month, doy, hol, closed
    meta: dict

    @classmethod
    def load(cls, path):
        import json
        u = pd.read_csv(path / "usage.csv")
        c = pd.read_csv(path / "calendar.csv", keep_default_na=False)
        dates = pd.to_datetime(c["date"])
        day_no = {d: i for i, d in enumerate(c["date"])}
        u["n"] = u["date"].map(day_no)
        wide = u.pivot(index="n", columns="ingredient_id", values="usage").reindex(range(len(c))).astype(float)
        cal = pd.DataFrame(dict(dow=dates.dt.dayofweek, month=dates.dt.month, doy=dates.dt.dayofyear,
                                hol=c["holiday"].map(HOL_CODE).astype(int), closed=c["closed"].astype(int)))
        return cls(wide, cal, json.loads((path / "meta.json").read_text(encoding="utf-8")))


# ── 단순 후보 ──────────────────────────────────────────────────────────────
def recent(store: Store, origin: int, H: int, days: int = 14):
    out = {}
    for ing in store.usage.columns:
        x = store.usage[ing].iloc[max(0, origin - days + 1): origin + 1].dropna()
        out[ing] = np.full(H, x.mean() if len(x) else 0.0)
    return out


def weekday(store: Store, origin: int, H: int, weeks: int = 4):
    out = {}
    for ing in store.usage.columns:
        s = store.usage[ing]
        pred = []
        for h in range(1, H + 1):
            same = [origin + h - 7 * k for k in range(1, weeks + 1) if origin + h - 7 * k >= 0]
            v = s.iloc[same].dropna() if same else pd.Series(dtype=float)
            pred.append(v.mean() if len(v) else np.nan)
        pred = np.array(pred)
        if np.isnan(pred).any():
            pred = np.where(np.isnan(pred), recent(store, origin, H)[ing], pred)
        out[ing] = pred
    return out


def hw(store: Store, origin: int, H: int, window: int = 365):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    out = {}
    for ing in store.usage.columns:
        x = store.usage[ing].iloc[max(0, origin - window + 1): origin + 1].dropna().to_numpy()
        if len(x) < 21:                               # 3주 미만이면 계절을 못 잡음 → 쓴 만큼
            out[ing] = recent(store, origin, H)[ing]
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                m = ExponentialSmoothing(x, trend="add", damped_trend=True, seasonal="add",
                                         seasonal_periods=7, initialization_method="estimated").fit()
                out[ing] = np.maximum(m.forecast(H), 0)
            except Exception:
                out[ing] = recent(store, origin, H)[ing]
    return out


# ── LightGBM ──────────────────────────────────────────────────────────────
# 처음 만든 특징 전부. 최근 며칠 값(r7, r14, 지난주 같은 요일)처럼 하루하루 흔들리는 값이 들어 있으면
# 평범한 주에 모델이 그 흔들림을 따라가서 쓴 만큼 시키기보다 더 틀렸다 (실험 노트북 E2)
FEATURES_ALL = ["ing", "h", "dow", "month", "doy_sin", "doy_cos", "hol", "closed", "hol_prev", "hol_next",
                "r7", "r14", "same_dow_last", "dow_profile", "trend28", "closed_frac28", "age"]
# 채택: 달력(요일·월·공휴일·휴무)과 천천히 변하는 값(요일 패턴 8주, 추세 28일)만
FEATURES = ["ing", "h", "dow", "month", "hol", "closed", "hol_prev", "hol_next", "dow_profile", "trend28"]
CATEGORICAL = ["ing", "dow", "hol"]


def _origin_features(store: Store):
    """날짜(origin)마다 재료별로 '그날까지 알 수 있는 값' 미리 계산 (wide 표 여러 개)"""
    u = store.usage
    open_ = np.repeat((store.cal["closed"] == 0).to_numpy()[:, None], u.shape[1], axis=1)
    u_open = u.where(open_)                                  # 휴무일은 평균에서 뺌
    level = u_open.rolling(28, min_periods=7).mean()          # 최근 28일 (영업일) 평균 = 눈금
    r7 = u_open.rolling(7, min_periods=3).mean() / level
    r14 = u.rolling(14, min_periods=5).mean() / level         # 휴무 포함 14일 평균 (= 쓴 만큼 시키기 값) / 눈금
    trend = level / level.shift(28)
    closed_frac = pd.Series(store.cal["closed"].rolling(28, min_periods=1).mean().to_numpy(), index=u.index)
    age = u.notna().cumsum()
    # 요일 패턴: 같은 요일 최근 8주 평균 / 눈금 → dow_prof[요일][origin]
    dow_prof = {}
    for d in range(7):
        mask = np.repeat((store.cal["dow"] == d).to_numpy()[:, None], u.shape[1], axis=1)
        same = u_open.where(mask)
        dow_prof[d] = same.rolling(56, min_periods=7).mean().ffill() / level
    base14 = u.rolling(14, min_periods=5).mean()              # 쓴 만큼 시키기 값 (휴무 포함 14일 평균)
    # 평소 수준: 휴무·공휴일·명절을 뺀 평범한 날만의 최근 28일 평균 (지난 공휴일이 다음 발주에 새지 않게)
    normal_ = np.repeat(((store.cal["closed"] == 0) & (store.cal["hol"] == 0)).to_numpy()[:, None], u.shape[1], axis=1)
    normal28 = u.where(normal_).rolling(28, min_periods=7).mean()
    normal14 = u.where(normal_).rolling(14, min_periods=5).mean()
    u_norm = u.where(normal_)
    rn14 = normal14 / normal28                                # 최근 2주가 4주보다 얼마나 변했나 (평범한 날끼리라 공휴일에 안 흔들림)
    trend_n = normal28 / normal28.shift(28)
    dow_prof_n = {}
    for d in range(7):
        mask = np.repeat((store.cal["dow"] == d).to_numpy()[:, None], u.shape[1], axis=1)
        dow_prof_n[d] = u_norm.where(mask).rolling(56, min_periods=4).mean().ffill() / normal28
    return dict(level=level, base14=base14, normal28=normal28, normal14=normal14, r7=r7, r14=r14, trend=trend,
                closed_frac=closed_frac, age=age, dow_prof=dow_prof, rn14=rn14, trend_n=trend_n, dow_prof_n=dow_prof_n)


def build_rows(store: Store, origins, H: int, feats=None, with_target=True, base="level28"):
    """origin × 재료 × h 행. 목표 = 그날 사용량 / origin 의 눈금
    base: normal28 = 휴무·공휴일·명절을 뺀 평범한 날의 최근 28일 평균 (채택, 지난 공휴일이 다음 발주에 새지 않게)
          level28 = 최근 28일 영업일 평균 (공휴일 포함), recent14 = 쓴 만큼 시키기 값, normal14 = 평범한 날 14일"""
    feats = feats or _origin_features(store)
    cal = store.cal
    n_days = len(cal)
    hol = cal["hol"].to_numpy()
    rows = []
    ings = list(store.usage.columns)
    ing_code = {ing: k for k, ing in enumerate(ings)}
    U = store.usage.to_numpy()
    lv = feats[{"recent14": "base14", "normal28": "normal28", "normal14": "normal14"}.get(base, "level")].to_numpy()
    r7 = feats["r7"].to_numpy()
    r14 = feats["r14"].to_numpy()
    tr = feats["trend"].to_numpy()
    age = feats["age"].to_numpy()
    cf = feats["closed_frac"].to_numpy()
    dp = {d: v.to_numpy() for d, v in feats["dow_prof"].items()}
    dpn = {d: v.to_numpy() for d, v in feats["dow_prof_n"].items()}
    rn = feats["rn14"].to_numpy()
    trn = feats["trend_n"].to_numpy()
    for t in origins:
        for j, ing in enumerate(ings):
            L = lv[t, j]
            if not np.isfinite(L) or L <= 0:
                continue
            for h in range(1, H + 1):
                d = t + h
                if d >= n_days:
                    break
                if with_target and not np.isfinite(U[d, j]):
                    continue
                dow = int(cal["dow"].iat[d])
                last = d - 7
                while last > t:
                    last -= 7
                same_last = U[last, j] / L if last >= 0 and np.isfinite(U[last, j]) else np.nan
                row = dict(ing=ing_code[ing], h=h, dow=dow, month=int(cal["month"].iat[d]),
                           doy_sin=np.sin(2 * np.pi * cal["doy"].iat[d] / 365),
                           doy_cos=np.cos(2 * np.pi * cal["doy"].iat[d] / 365),
                           hol=int(hol[d]), closed=int(cal["closed"].iat[d]),
                           hol_prev=int(hol[d - 1] > 0), hol_next=int(d + 1 < n_days and hol[d + 1] > 0),
                           r7=r7[t, j], r14=r14[t, j], same_dow_last=same_last, dow_profile=dp[dow][t, j],
                           trend28=tr[t, j], closed_frac28=cf[t], age=age[t, j],
                           rn14=rn[t, j], trend_n=trn[t, j], dow_profile_n=dpn[dow][t, j],
                           _t=t, _d=d, _ing=ing, _level=L)
                if with_target:
                    row["y"] = U[d, j] / L
                rows.append(row)
    return pd.DataFrame(rows)


DEFAULT_HP = dict(base="normal28", objective="regression", num_leaves=15, learning_rate=0.05, rounds=300, min_data_in_leaf=50, window=365,
                  feature_fraction=0.9, lambda_l2=1.0)


class LgbmForecaster:
    """가게 하나의 LightGBM. retrain_every 일마다 그날까지의 데이터로 다시 학습 (실험용: 매 트리거마다 대신)"""

    def __init__(self, store: Store, H: int, hp=None, retrain_every: int = 28, train_H: int | None = None,
                 drop: tuple = (), features=None):
        self.store, self.H, self.hp = store, H, {**DEFAULT_HP, **(hp or {})}
        self.retrain_every = retrain_every
        self.train_H = train_H or H
        self.features = [f for f in (features or FEATURES) if f not in drop]
        self.feats = _origin_features(store)
        self.model, self.trained_at = None, None
        self.all_rows = None

    def _rows_until(self, T):
        """T 까지 목표가 확정된 학습 행 (origin ≤ T - h)"""
        if self.all_rows is None:
            self.all_rows = build_rows(self.store, range(len(self.store.cal)), self.train_H, self.feats,
                                       base=self.hp["base"])
        r = self.all_rows
        lo = T - self.hp["window"] if self.hp["window"] else -1
        return r[(r["_d"] <= T) & (r["_t"] > lo)]

    def fit(self, T, init_model=None, rounds=None):
        rows = self._rows_until(T)
        if len(rows) < 200:
            self.model = None
            return None
        p = dict(objective=self.hp["objective"], num_leaves=self.hp["num_leaves"], learning_rate=self.hp["learning_rate"],
                 min_data_in_leaf=self.hp["min_data_in_leaf"], feature_fraction=self.hp["feature_fraction"],
                 lambda_l2=self.hp["lambda_l2"], verbosity=-1, num_threads=1, seed=42, deterministic=True,
                 force_col_wise=True)
        data = lgb.Dataset(rows[self.features], label=rows["y"],
                           categorical_feature=[c for c in CATEGORICAL if c in self.features], free_raw_data=False)
        self.model = lgb.train(p, data, num_boost_round=rounds or self.hp["rounds"], init_model=init_model)
        self.trained_at = T
        return self.model

    def predict(self, origin, H=None):
        H = H or self.H
        if self.model is None or self.trained_at is None or origin - self.trained_at >= self.retrain_every:
            self.fit(origin)
        if self.model is None:
            return recent(self.store, origin, H)
        rows = build_rows(self.store, [origin], H, self.feats, with_target=False, base=self.hp["base"])
        out = recent(self.store, origin, H)              # 눈금이 없는 재료(새 재료 등)는 쓴 만큼
        if len(rows):
            rows["pred"] = np.maximum(self.model.predict(rows[self.features]), 0) * rows["_level"]
            for ing, g in rows.groupby("_ing"):
                v = np.zeros(H)
                v[(g["h"] - 1).to_numpy()] = g["pred"].to_numpy()
                out[ing] = v
        return out
