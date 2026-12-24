"""자동 재학습 검증 실험 (DUDU-116). 운영 파일을 쓰지 않음.

정답을 아는 가짜 가게를 만들어, 서버와 같은 재학습 경로(continue_pair → 검증 → promotable)가
① 실제로 차이를 찾아 오차를 줄이는지, ② 바꿀 이유가 없을 때 바꾸지 않는지, ③ 재학습 주기(10·20·30·50건)별로 어떤지 본다.

가짜 가게의 실제 조리 시간 = 원본 모델 P50 + 차이(shift) + 잡음
  잡음은 정규분포, 크기는 원본 모델의 테스트 1만 5천 건 평균 오차 3.7626분에 맞춤 (E|잡음| = 3.76 → 표준편차 4.72)
  → shift=0 이면 원본 모델이 "평소 실력대로 맞는" 가게
  잡음이 있으니 어떤 모델도 MAE 를 "잡음 하한"(= E|잡음|) 밑으로는 못 내림 → 결과가 하한보다 낮으면 실험이 잘못된 것

실행 (ml-python 루트): python -I -B -X utf8 eval/cooking/retrain_experiment.py [--seeds 20] [--json out.json]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.domains.cooking.evaluation import evaluate_frame
from app.domains.cooking.online_retraining import continue_pair, promotable
from app.domains.cooking.predictor import ModelPair

NOISE_SD = 3.7626 / np.sqrt(2 / np.pi)   # 정규분포 E|X| = σ·√(2/π) → 테스트 MAE 3.7626분과 같은 잡음
GATE_RATIO = 0.3                  # 서버 CookingRetrainService.GATE_RATIO 와 같음
HOLDOUT = 300                     # 재학습에 안 쓰는 평가 주문
TOTAL = 150                       # 가게 하나에 들어오는 완료 주문 수 (모든 주기에서 같게)
INTERVALS = (10, 20, 30, 50)
SCENARIOS = {"slow": 6.0, "same": 0.0}   # slow: 늘 6분 느린 가게, same: 원본이 맞는 가게(대조군)

# 학습 데이터 범위 안에서 (모델 파일 feature_infos: 메뉴 1~6, 조리 중 0~8, 대기 0~3, 최근 10분 0~6, 9~21시)
CATEGORY_MEDIAN = {1: 21.80, 2: 15.57, 3: 18.92, 4: 23.63, 5: 9.02, 6: 18.43, 7: 15.23, 8: 20.12,
                   9: 21.37, 10: 24.23, 11: 25.85, 12: 8.47, 13: 11.73, 14: 16.40}
PEAK = {11, 12, 13, 17, 18, 19, 20}


def store_orders(rng, count, category):
    median = CATEGORY_MEDIAN[category] * rng.uniform(0.9, 1.1)
    rows = []
    for _ in range(count):
        menu = int(rng.integers(1, 4))
        hour = int(rng.integers(9, 22))
        dow = int(rng.integers(0, 7))
        cooking = int(rng.integers(0, 9))
        rows.append(dict(
            category_id=category, menu_count=menu, total_quantity=menu + int(rng.integers(0, 3)),
            cooking_order_count=cooking, pending_order_count=int(rng.integers(0, 4)),
            hour=hour, day_of_week=dow, is_weekend=int(dow >= 5), is_peak_time=int(hour in PEAK),
            recent_order_count_10m=float(min(6, cooking + int(rng.integers(0, 2)))),
            store_median_30=round(median, 4), store_p75_30=round(median * 1.3, 4),
            category_median_100=CATEGORY_MEDIAN[category],
        ))
    return pd.DataFrame(rows)


def actual_minutes(base, frame, shift, rng):
    pred = base.predict(frame)
    noise = rng.normal(0.0, NOISE_SD, len(frame))
    return np.maximum(pred[:, 0] + shift + noise, 1.0), float(np.mean(np.abs(noise)))


def run_store(base, interval, shift, seed):
    """가게 하나: 완료 TOTAL 건을 interval 건씩 받으며 서버처럼 재학습. 매 회차 평가 주문으로 MAE 측정."""
    rng = np.random.default_rng(seed)
    category = int(rng.integers(1, 15))
    stream = store_orders(rng, TOTAL, category)
    stream_y, _ = actual_minutes(base, stream, shift, rng)
    holdout = store_orders(rng, HOLDOUT, category)
    holdout_y, floor = actual_minutes(base, holdout, shift, rng)

    current = base
    start_mae = evaluate_frame(base, holdout, holdout_y).mae
    curve, promotions = [], 0
    for i in range(0, TOTAL - interval + 1, interval):
        batch, y = stream.iloc[i:i + interval].reset_index(drop=True), stream_y[i:i + interval]
        cut = interval - max(1, round(interval * GATE_RATIO))   # 시간순 앞 70% 학습, 뒤 30% 검증
        candidate = continue_pair(current, batch.iloc[:cut], y[:cut], f"exp-{seed}-{i}")
        gate, gate_y = batch.iloc[cut:], y[cut:]
        if promotable(evaluate_frame(current, gate, gate_y), evaluate_frame(candidate, gate, gate_y)):
            current, promotions = candidate, promotions + 1
        curve.append((i + interval, evaluate_frame(current, holdout, holdout_y).mae))
    return start_mae, floor, curve, promotions


def summarize(base, seeds):
    result = {}
    for name, shift in SCENARIOS.items():
        for interval in INTERVALS:
            starts, floors, finals, promos, reach = [], [], [], [], []
            for s in range(seeds):
                start, floor, curve, promotions = run_store(base, interval, shift, 1000 + s)
                starts.append(start)
                floors.append(floor)
                finals.append(curve[-1][1])
                promos.append(promotions / len(curve))
                # 개선 폭의 80% 를 처음 달성한 완료 건수 (못 하면 None)
                goal = start - 0.8 * (start - floor)
                reach.append(next((n for n, mae in curve if mae <= goal), None))
            reached = [r for r in reach if r is not None]
            result[f"{name}/{interval}"] = dict(
                scenario=name, shift=shift, interval=interval, seeds=seeds,
                start_mae=round(float(np.mean(starts)), 2), final_mae=round(float(np.mean(finals)), 2),
                noise_floor=round(float(np.mean(floors)), 2),
                improve_pct=round(float((np.mean(starts) - np.mean(finals)) / np.mean(starts) * 100), 1),
                promote_rate=round(float(np.mean(promos)) * 100, 1),
                worse_rate=round(float(np.mean([f > s + 0.05 for f, s in zip(finals, starts)])) * 100, 1),
                reach_80=round(float(np.mean(reached)), 1) if reached else None,
                reach_ok=round(len(reached) / seeds * 100, 1),
            )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--json")
    args = parser.parse_args()
    base = ModelPair.original()
    t = time.perf_counter()
    result = summarize(base, args.seeds)
    print(f"가게 {args.seeds}곳 × 주기 {len(INTERVALS)} × 상황 {len(SCENARIOS)} · {time.perf_counter() - t:.1f}초")
    print("상황  주기 | 처음 MAE → 끝 MAE (잡음 하한) | 개선 | 교체율 | 나빠진 가게 | 80% 개선까지(성공 가게)")
    for r in result.values():
        print(f"{r['scenario']:5} {r['interval']:3}건 | {r['start_mae']:5.2f} → {r['final_mae']:5.2f} ({r['noise_floor']:.2f}) "
              f"| {r['improve_pct']:5.1f}% | {r['promote_rate']:5.1f}% | {r['worse_rate']:5.1f}% "
              f"| {r['reach_80'] if r['reach_80'] is not None else '-'}건 ({r['reach_ok']}%)")
    if args.json:
        Path(args.json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
