import numpy as np
import pandas as pd


CATEGORY_IDS = list(range(1, 15))
CATEGORY_COLUMNS = [f"category_id_{i}" for i in CATEGORY_IDS]
NUMERIC_COLUMNS = [
    "menu_count", "total_quantity", "cooking_order_count", "pending_order_count",
    "hour", "day_of_week", "is_weekend", "is_peak_time", "recent_order_count_10m",
    "store_median_30", "store_p75_30", "category_median_100",
]
FEATURES = NUMERIC_COLUMNS + CATEGORY_COLUMNS


def preprocess(df, feature_names):
    # 원본 주문은 그대로 두고 복사본의 카테고리만 변환한다.
    data = df.copy()
    if data.columns.has_duplicates:
        raise ValueError("원본에 중복 컬럼이 있습니다.")
    if "category_id" not in data.columns:
        raise ValueError("category_id 컬럼이 누락되었습니다.")
    ids = data["category_id"]
    if ids.isna().any():
        raise ValueError("category_id에 결측값이 있습니다.")
    if not pd.api.types.is_integer_dtype(ids.dtype):
        raise ValueError(f"category_id는 정수형이어야 합니다. 현재 자료형: {ids.dtype}")
    invalid = ids[~ids.isin(CATEGORY_IDS)]
    if not invalid.empty:
        raise ValueError(f"category_id 범위(1~14) 초과: {invalid.tolist()}")

    # 한 종류의 주문만 들어와도 학습 당시의 14개 열을 모두 만든다.
    data["category_id"] = pd.Categorical(ids, categories=CATEGORY_IDS)
    encoded = pd.get_dummies(data, columns=["category_id"], dtype=int)
    if encoded.columns.has_duplicates or pd.Index(feature_names).has_duplicates:
        raise ValueError("전처리 결과 또는 모델 입력에 중복 컬럼이 있습니다.")
    if "category_id" in encoded or not set(CATEGORY_COLUMNS).issubset(encoded.columns):
        raise ValueError("category_id를 14개 One-Hot 컬럼으로 변환하지 못했습니다.")

    # reindex는 없는 열을 생성하거나 추가 열을 버릴 수 있으므로 먼저 검사한다.
    missing = [name for name in feature_names if name not in encoded]
    extra = [name for name in encoded if name not in feature_names]
    if missing or extra:
        raise ValueError(f"모델 입력 컬럼 불일치: 누락={missing}, 추가={extra}")
    if encoded.empty or set(feature_names) != set(FEATURES):
        raise ValueError("입력 행 또는 모델의 26개 컬럼을 확인하세요.")
    numbers = encoded[NUMERIC_COLUMNS]
    if numbers.select_dtypes(include="number").shape[1] != len(NUMERIC_COLUMNS):
        raise ValueError("수치형 입력에 숫자가 아닌 값이 있습니다.")
    if not np.isfinite(numbers.to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError("수치형 입력에 결측치 또는 무한대가 있습니다.")
    return encoded.reindex(columns=feature_names)
