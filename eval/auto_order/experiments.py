"""자동 발주(DUDU-42) 실험 작업 단위. 노트북이 여러 프로세스로 나눠 돌린다 (가게 하나 = 작업 하나)

모든 작업은 (세트, 가게 번호, 설정)을 받아 숫자 dict 를 돌려준다. 같은 입력이면 같은 결과 (시드 고정, LightGBM deterministic).
"""
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from evaluate import bias, forecast_eval, make_predictor, order_sim, wape, wape_daily
from forecast import FEATURES, LgbmForecaster, Store, build_rows, recent

DATA = Path(__file__).resolve().parent.parent / "results" / "auto_order"
ORIGINS = list(range(56, 723, 7))          # 8주째부터 1주 간격 (약 95번)
_CACHE = {}


def store(set_name, idx) -> Store:
    key = (set_name, idx)
    if key not in _CACHE:
        _CACHE[key] = Store.load(DATA / set_name / f"store{idx}")
    return _CACHE[key]


def week_type(s: Store, t: int, H: int) -> str:
    """예측할 H일과 그 직전 14일을 보고 주 유형을 나눔. 정기 휴무(매주 같은 요일)는 평소로 봄
      명절 낀 주 / 공휴일 낀 주 / 휴무 낀 주(여름휴가 등) : 예측할 기간 안에 있음
      공휴일 다음 평범한 주 : 예측 기간은 평범한데 직전 14일에 공휴일·휴무가 있었음 (지난 공휴일이 새는지 보는 곳)
      평범한 주 : 앞뒤로 다 평범"""
    regular = s.meta["profile"].get("closed_weekday")
    def special(win):
        extra = ((s.cal["closed"].iloc[win] > 0) & (s.cal["dow"].iloc[win] != regular)).any()
        return extra, (s.cal["hol"].iloc[win] == 2).any(), (s.cal["hol"].iloc[win] == 1).any()
    extra, big, hol = special(slice(t + 1, t + H + 1))
    if extra:
        return "휴무 낀 주"
    if big:
        return "명절 낀 주"
    if hol:
        return "공휴일 낀 주"
    if any(special(slice(max(0, t - 13), t + 1))):
        return "공휴일 다음 평범한 주"
    return "평범한 주"


def job_wape(args):
    """예측 채점 한 번: args = dict(set, idx, method, hp, H, features, retrain_every, origins)"""
    s = store(args["set"], args["idx"])
    H = args.get("H", 7)
    t0 = time.time()
    if args.get("blend") is not None:                    # E2-1 원인 찾기: LightGBM 과 쓴 만큼 시키기를 섞어 봄
        w = args["blend"]
        lg = make_predictor(s, "lgbm", H, hp=args.get("hp"))
        def mix(t, h=H):
            p, q = lg(t, h), recent(s, t, h)
            return {ing: w * np.asarray(p[ing]) + (1 - w) * q[ing] for ing in q}
        df = forecast_eval(s, "lgbm", args.get("origins", ORIGINS), H, predictor=mix)
    else:
        pred = None
        if args.get("train_H"):
            from forecast import LgbmForecaster
            f = LgbmForecaster(s, H, hp=args.get("hp"), train_H=args["train_H"])
            pred = lambda t, h=H: f.predict(t, h)
        df = forecast_eval(s, args["method"], args.get("origins", ORIGINS), H, hp=args.get("hp"),
                           retrain_every=args.get("retrain_every", 28), features=args.get("features"), predictor=pred)
    df["type"] = [week_type(s, t, H) for t in df["origin"]]
    out = dict(set=args["set"], idx=args["idx"], kind=s.meta["kind"], method=args["method"], tag=args.get("tag", ""),
               wape=wape(df), daily=wape_daily(df), bias=bias(df), sec=time.time() - t0)
    for k, g in df.groupby("type"):
        out[f"wape_{k}"] = wape(g)
        out[f"daily_{k}"] = wape_daily(g)
    return out


def job_order(args):
    """발주 채점: args = dict(set, idx, method, hp, H, ss_days, lead)"""
    s = store(args["set"], args["idx"])
    H = args.get("H", 7)
    pred = make_predictor(s, args["method"], H, hp=args.get("hp"))
    r = order_sim(s, pred, H, ss_days=args.get("ss_days", 3.0), lead=args.get("lead", 2))
    return dict(set=args["set"], idx=args["idx"], kind=s.meta["kind"], method=args["method"], tag=args.get("tag", ""),
                **{k: float(v) for k, v in r.items()})


def job_age(args):
    """가게가 문을 연 지 k주째부터 4주 동안의 예측 오차 (그때까지의 데이터로만 학습, 7일마다 다시 학습)
    open_day 일에 문을 연 가게로 본다: 그 전 기록을 지움. 여는 날을 계절마다 바꿔야 '가게 나이'와 '계절'이 섞이지 않는다
    (처음엔 모두 1월 1일에 열어서 16주 = 4~5월 공휴일 철이라 나이 효과처럼 보였다)"""
    import copy
    s0 = store(args["set"], args["idx"])
    off, k, H = args.get("open_day", 0), args["weeks"], 7
    s = copy.copy(s0)
    u = s0.usage.copy()
    u.iloc[:off] = np.nan
    s.usage = u
    origins = list(range(off + 7 * k, off + 7 * k + 28, 2))
    out = dict(set=args["set"], idx=args["idx"], kind=s.meta["kind"], open_day=off, weeks=k)
    for method in ("recent", "lgbm"):
        df = forecast_eval(s, method, origins, H, hp=args.get("hp"), retrain_every=7)
        out[f"wape_{method}"] = wape(df)
        out[f"daily_{method}"] = wape_daily(df)
    return out


# ── 추가 학습 방식 비교 ────────────────────────────────────────────────────
class UpdatingForecaster(LgbmForecaster):
    """mode
      full28 : 28일마다 처음부터 다시 학습 (실험 기본)
      full7  : 7일마다 처음부터 (트리거 때마다 다시 학습하는 것과 비슷, 가장 비쌈)
      cont7  : 28일마다 처음부터 + 그 사이 7일마다 새 데이터로 나무 20개를 이어 붙임 (init_model)
      resid  : 처음 한 번(120일째) 학습한 모델은 그대로 두고, 28일마다 '그 모델 예측과 실제의 차이'를 배우는 보정층을 새로 학습
    """

    def __init__(self, s, H, hp, mode):
        super().__init__(s, H, hp=hp, retrain_every=10 ** 9)
        self.mode, self.base, self.layer, self.last_full, self.last_update = mode, None, None, None, None
        self.train_sec = 0.0

    def _params(self):
        return dict(objective=self.hp["objective"], num_leaves=self.hp["num_leaves"], learning_rate=self.hp["learning_rate"],
                    min_data_in_leaf=self.hp["min_data_in_leaf"], feature_fraction=self.hp["feature_fraction"],
                    lambda_l2=self.hp["lambda_l2"], verbosity=-1, num_threads=1, seed=42, deterministic=True,
                    force_col_wise=True)

    def _data(self, rows, label):
        return lgb.Dataset(rows[self.features], label=label, categorical_feature=["ing", "dow", "hol"], free_raw_data=False)

    def update(self, T):
        t0 = time.time()
        m = self.mode
        if m in ("full28", "full7"):
            step = 28 if m == "full28" else 7
            if self.last_full is None or T - self.last_full >= step:
                self.fit(T)
                self.last_full = T
        elif m == "cont7":
            if self.last_full is None or T - self.last_full >= 28:
                self.fit(T)
                self.last_full = self.last_update = T
            elif self.model is not None and T - self.last_update >= 7:
                r = self.all_rows
                new = r[(r["_d"] > self.last_update) & (r["_d"] <= T)]
                if len(new) >= 50:
                    self.model = lgb.train(self._params(), self._data(new, new["y"]), num_boost_round=20,
                                           init_model=self.model, keep_training_booster=True)
                self.last_update = T
        elif m == "resid":
            if self.base is None:
                if T >= 120:
                    self.fit(T)
                    self.base, self.last_full = self.model, T
            elif T - self.last_full >= 28:
                rows = self._rows_until(T)
                rows = rows[rows["_d"] > rows["_d"].max() - 365]
                resid = rows["y"] - self.base.predict(rows[self.features])
                p = dict(self._params(), num_leaves=7, min_data_in_leaf=50)
                self.layer = lgb.train(p, self._data(rows, resid), num_boost_round=60)
                self.last_full = T
        self.train_sec += time.time() - t0

    def predict(self, origin, H=None):
        H = H or self.H
        if self.all_rows is None:
            self._rows_until(origin)
        self.update(origin)
        model = self.base if self.mode == "resid" else self.model
        if model is None:
            return recent(self.store, origin, H)
        rows = build_rows(self.store, [origin], H, self.feats, with_target=False, base=self.hp["base"])
        out = recent(self.store, origin, H)
        if len(rows):
            y = model.predict(rows[self.features])
            if self.mode == "resid" and self.layer is not None:
                y = y + self.layer.predict(rows[self.features])
            rows["pred"] = np.maximum(y, 0) * rows["_level"]
            for ing, g in rows.groupby("_ing"):
                v = np.zeros(H)
                v[(g["h"] - 1).to_numpy()] = g["pred"].to_numpy()
                out[ing] = v
        return out


def job_update(args):
    s = store(args["set"], args["idx"])
    f = UpdatingForecaster(s, 7, args.get("hp"), args["mode"])
    origins = list(range(56, 723, 7))
    df = forecast_eval(s, "lgbm", origins, 7, predictor=lambda t, h=7: f.predict(t, h))
    late = df[df["origin"] >= 365]                      # 2년째만 따로 (보정층이 오래 버티는지)
    return dict(set=args["set"], idx=args["idx"], kind=s.meta["kind"], mode=args["mode"], wape=wape(df),
                daily=wape_daily(df), wape_2년째=wape(late), train_sec=f.train_sec)


def job_newing(args):
    """400일째 출시한 메뉴의 새 재료: 등록 후 주차별 오차 (recent vs lgbm)"""
    s = store(args["set"], args["idx"])
    new = [c for c in s.usage.columns if s.usage[c].iloc[:400].isna().all()]
    rows = []
    for method in ("recent", "lgbm"):
        df = forecast_eval(s, method, list(range(400, 723, 2)), 7, hp=args.get("hp"), retrain_every=7)
        df = df[df["ing"].isin(new)]
        df["week"] = df["age"] // 7
        for wk, g in df.groupby("week"):
            rows.append(dict(set=args["set"], idx=args["idx"], kind=s.meta["kind"], method=method, week=int(wk),
                             abs_err=float((g["pred"] - g["actual"]).abs().sum()), actual=float(g["actual"].sum())))
    return rows


def job_importance(args):
    """최종 설정으로 2년 데이터 전체를 학습했을 때 특징별 기여(gain) 비율"""
    s = store(args["set"], args["idx"])
    f = LgbmForecaster(s, 7, hp=args.get("hp"))
    f.fit(len(s.cal) - 1)
    gain = f.model.feature_importance("gain")
    return dict(zip(f.features, gain / gain.sum()), set=args["set"], idx=args["idx"], kind=s.meta["kind"])
