"""08-2 원본 CSV, 08-3 P50·P75 모델, 08-4~06 주문 85001 전처리·추론·Colab 비교."""

import sys
import time
from statistics import mean, median, quantiles
from math import isfinite
from pathlib import Path

import lightgbm as lgb
import pandas as pd


# 터미널의 현재 위치와 관계없이 이 파일 옆의 data 폴더를 찾는다.
CSV_PATH = Path(__file__).resolve().parent / "data" / "order_85001.csv"
# -I로 직접 실행해도 이 프로젝트의 모듈만 찾도록 루트를 지정한다.
if __package__ in (None, ""):
    sys.path.insert(0, str(CSV_PATH.parents[3]))

from app.domains.cooking.predictor import MODEL_DIR, ModelPair, load_model
from app.domains.cooking.preprocessing import CATEGORY_COLUMNS, CATEGORY_IDS, preprocess

# 딕셔너리에 적힌 순서가 CSV의 열 순서이며, 값은 주문 85001의 기준값이다.
EXPECTED = {
    "category_id": 6,
    "menu_count": 1,
    "total_quantity": 1,
    "cooking_order_count": 0,
    "pending_order_count": 0,
    "hour": 9,
    "day_of_week": 0,
    "is_weekend": 0,
    "is_peak_time": 0,
    "recent_order_count_10m": 0.0,
    "store_median_30": 17.85,
    "store_p75_30": 23.050025,
    "category_median_100": 18.34165,
}


def read_alpha(model, path):
    alpha = model.params.get("alpha")
    if alpha is not None:
        return float(alpha), "Booster.params"

    # 라이브러리가 alpha를 노출하지 않으면 저장된 파라미터 구간만 확인한다.
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip() == "parameters:":
                break
        for line in file:
            line = line.strip()
            if line == "end of parameters":
                break
            if line.startswith("[alpha:") and line.endswith("]"):
                return float(line[len("[alpha:"):-1]), "model txt"
    raise ValueError(f"{path.name}에서 저장된 alpha를 찾지 못했습니다.")


def check_model(model, path, expected_alpha):
    trees = model.num_trees()
    features = model.num_feature()
    names = model.feature_name()
    objective = model.params.get("objective")
    if not objective:
        objective = model.dump_model(num_iteration=1).get("objective")
    alpha, source = read_alpha(model, path)

    print(f"\n[{path.stem}]")
    print("LightGBM:", lgb.__version__)
    print("Type:", type(model))
    print("num_trees():", trees)
    print("num_feature():", features)
    print("current_iteration():", model.current_iteration())
    print("feature_name():", names)
    print("objective:", objective)
    print(f"alpha: {alpha} ({source})")

    # 파일명으로 추정하지 않고 실제 모델의 값과 검증 기준을 비교한다.
    for field, actual, expected in [
        ("num_trees", trees, 293),
        ("num_feature", features, 26),
        ("objective", objective, "quantile"),
        ("alpha", alpha, expected_alpha),
    ]:
        if actual != expected:
            raise ValueError(f"{path.name} {field} 불일치: 기대값 {expected}, 실제값 {actual}")
    return names


def check_models():
    p50_path = MODEL_DIR / "lightgbm_p50.txt"
    p75_path = MODEL_DIR / "lightgbm_p75.txt"
    def timed_load(path):
        model, elapsed = load_model(path)
        print(f"{path.name}: {path.stat().st_size:,} bytes")
        print(f"Load time: {elapsed * 1000:.3f} ms")
        return model, elapsed

    p50, p50_time = timed_load(p50_path)
    p75, p75_time = timed_load(p75_path)
    print(f"Total load time: {(p50_time + p75_time) * 1000:.3f} ms")

    p50_names = check_model(p50, p50_path, 0.5)
    p75_names = check_model(p75, p75_path, 0.75)
    # 리스트 비교는 변수명이 같아도 순서가 다르면 실패한다.
    if p50_names != p75_names:
        raise ValueError("P50과 P75의 입력 변수명 또는 순서가 다릅니다.")
    print("Feature names and order: PASS")
    print("08-3: PASS")
    return ModelPair("original", p50, p75)


def check_preprocessing_cases(df, feature_names):
    # 카테고리별 단일 주문과 14건을 한 번에 변환한 결과를 비교한다.
    orders = pd.concat([df] * len(CATEGORY_IDS), ignore_index=True)
    orders["category_id"] = CATEGORY_IDS
    batch = preprocess(orders, feature_names)
    if batch.shape != (14, 26):
        raise ValueError(f"14건 일괄 전처리 크기 오류: {batch.shape}")
    for row, category_id in enumerate(CATEGORY_IDS):
        single = preprocess(df.assign(category_id=category_id), feature_names)
        expected = [int(i == category_id) for i in CATEGORY_IDS]
        if single[CATEGORY_COLUMNS].iloc[0].tolist() != expected:
            raise ValueError(f"category_id={category_id} 단건 인코딩 오류")
        if not single.reset_index(drop=True).equals(batch.iloc[[row]].reset_index(drop=True)):
            raise ValueError(f"category_id={category_id} 단건과 일괄 전처리 결과 불일치")
    print("Single categories: 14/14 | Batch:", batch.shape)

    # 열을 역순으로 입력해도 모델 기준으로 정렬하면 값까지 동일해야 한다.
    if not preprocess(orders.iloc[:, ::-1], feature_names).equals(batch):
        raise ValueError("입력 컬럼 순서를 바꾸면 전처리 결과가 달라집니다.")
    print("Reversed input columns: PASS")

    # 잘못된 입력은 의도한 이유로 거부되어야 통과한다.
    bad_ids = [None, 0, 15, -1, 6.5, 6.0, True, "6"]
    cases = [(df.assign(category_id=value), "category_id") for value in bad_ids]
    cases.extend([
        (df.drop(columns="menu_count"), "누락=['menu_count']"),
        (df.assign(unexpected=1), "추가=['unexpected']"),
        (pd.concat([df, df[["menu_count"]]], axis=1), "중복 컬럼"),
    ])
    for data, reason in cases:
        try:
            preprocess(data, feature_names)
        except ValueError as error:
            if reason not in str(error):
                raise
        else:
            raise ValueError(f"잘못된 입력을 차단하지 못했습니다: {reason}, {data.to_dict('list')}")
    print(f"Invalid category IDs rejected: {len(bad_ids)}/{len(bad_ids)}")
    print("Missing, extra and duplicate columns rejected: PASS")


def check_preprocessing(df, p50_names, p75_names):
    original = df.copy()
    encoded = preprocess(df, p50_names)
    print("\n[08-4] Shape:", df.shape, "->", encoded.shape)
    if df.shape != (1, 13) or encoded.shape != (1, 26):
        raise ValueError("주문 85001의 전처리 전후 크기가 올바르지 않습니다.")
    for label, names in [("P50", p50_names), ("P75", p75_names)]:
        if list(encoded.columns) != names:
            raise ValueError(f"{label} 모델의 입력 변수명 또는 순서가 다릅니다.")
    print("P50 and P75 feature names and order: PASS")

    # 열 이름으로 비교해 수치형 12개의 값과 자료형이 유지됐는지 확인한다.
    numeric = original.drop(columns="category_id")
    if numeric.select_dtypes(include="number").shape[1] != 12 or not encoded[numeric.columns].equals(numeric):
        raise ValueError("기존 수치형 12개 컬럼의 값 또는 자료형이 변경되었습니다.")
    print("Numeric columns preserved: 12/12")
    one_hot = encoded[CATEGORY_COLUMNS]
    values = one_hot.iloc[0].tolist()
    print("category_id_1 .. category_id_14:", values)
    if values != [int(i == EXPECTED["category_id"]) for i in CATEGORY_IDS] or sum(values) != 1:
        raise ValueError("주문 85001은 category_id_6만 1이고 나머지는 0이어야 합니다.")
    print("One-Hot sum:", sum(values))

    missing = encoded.isna().sum().sum()
    infinite = encoded.isin([float("inf"), float("-inf")]).sum().sum()
    duplicates = encoded.columns.duplicated().sum()
    print(f"Missing: {missing} | Infinite: {infinite} | Duplicate columns: {duplicates}")
    if missing or infinite or duplicates:
        raise ValueError("전처리 결과에 결측치, 무한대 또는 중복 컬럼이 있습니다.")

    check_preprocessing_cases(df, p50_names)
    if not df.equals(original):
        raise ValueError("원본 DataFrame이 변경되었습니다.")
    print("Original DataFrame unchanged: PASS")
    print("08-4: PASS")


def check_prediction(df, pair):
    # 원본 13열부터 두 모델의 출력까지 측정한다. CSV 읽기와 로딩은 제외한다.
    start = time.perf_counter()
    raw = pair.predict_one(df)
    first = (time.perf_counter() - start) * 1000
    print(f"85001: P50={raw[0]:.10f}, P75={raw[1]:.10f}, first={first:.3f} ms")
    samples = []
    for _ in range(100):
        start = time.perf_counter()
        result = pair.predict_one(df)
        samples.append((time.perf_counter() - start) * 1000)
        if result != raw:
            raise ValueError("동일 입력의 반복 예측값이 달라졌습니다.")
    p95 = quantiles(samples, n=100, method="inclusive")[94]
    print(f"100 runs (ms): mean={mean(samples):.3f}, median={median(samples):.3f}, P95={p95:.3f}")
    print("08-5: PASS")
    # Colab이 공개한 정밀도까지만 비교한다. 이 값은 추론에 사용하지 않는다.
    if tuple(round(value, 2) for value in raw) != (15.42, 18.32):
        raise ValueError(f"Colab과 로컬 예측 불일치: {raw}, 입력={df.dtypes}")
    print("08-6: PASS")


def main():
    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
    print("Loaded:", CSV_PATH.name)
    print("Shape:", df.shape)

    if "actual_cooking_minutes" in df.columns:
        raise ValueError("입력에 정답 열 actual_cooking_minutes가 포함되어 있습니다.")
    # 행에 값이 더 있으면 pandas가 첫 값을 행 인덱스로 해석할 수 있다.
    if df.shape != (1, len(EXPECTED)) or not isinstance(df.index, pd.RangeIndex):
        raise ValueError("주문 한 건에 13개의 값이 필요합니다.")
    if list(df.columns) != list(EXPECTED):
        raise ValueError(f"입력 변수명 또는 순서가 다릅니다: {list(df.columns)}")

    missing = df.isna().sum().sum()
    print("Missing:", missing)
    if missing:
        raise ValueError("결측치가 있습니다.")
    if df.select_dtypes(include="number").shape[1] != len(EXPECTED):
        raise ValueError("수치형이 아닌 입력값이 있습니다.")

    for name, expected in EXPECTED.items():
        value = df.at[0, name]
        if not isfinite(value):
            raise ValueError(f"{name}에 유한하지 않은 값이 있습니다: {value}")
        if value != expected:
            raise ValueError(f"{name} 값 불일치: 기대값 {expected}, 실제값 {value}")

    print("Columns and order: PASS")
    print("actual_cooking_minutes: absent")
    print("Numeric and finite: 13/13")
    print("Expected values: 13/13")
    print("08-2: PASS")
    pair = check_models()
    check_preprocessing(df, pair.p50.feature_name(), pair.p75.feature_name())
    check_prediction(df, pair)


if __name__ == "__main__":
    main()
