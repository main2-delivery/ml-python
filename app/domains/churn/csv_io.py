import io

import pandas as pd

from .model import FEATURES

TRAIN_COLUMNS = ["user_id", *FEATURES, "churned"]
PREDICT_COLUMNS = ["user_id", *FEATURES]


def keys(run_key: str) -> dict[str, str]:
    base = f"churn/{run_key}"
    return {
        "train": f"{base}/train.csv",
        "predict": f"{base}/predict.csv",
        "predictions": f"{base}/predictions.csv",
        "model": f"{base}/model.pkl",
        "metrics": f"{base}/metrics.json",
    }


def read(text: str, columns: list[str]) -> pd.DataFrame:
    """CSV 글자 → DataFrame. 칸 이름이 다르거나 숫자가 아니거나 음수면 ValueError"""
    df = pd.read_csv(io.StringIO(text.lstrip("\ufeff")))   # 엑셀로 저장한 BOM 도 허용
    if set(df.columns) != set(columns):
        raise ValueError("CSV_HEADER")   # owner-server SQL 칸 이름과 FEATURES 가 어긋난 것
    df = df[columns]                      # 칸 순서를 FEATURES 순서로 고정 (학습·예측이 같은 순서)
    numbers = df.apply(pd.to_numeric, errors="coerce")
    if numbers.isnull().any().any() or (numbers < 0).any().any():
        raise ValueError("CSV_VALUE")    # 빈칸·문자·음수 (결측치 확인)
    return numbers


def write_predictions(user_ids, probabilities, reasons) -> str:
    out = pd.DataFrame({
        "user_id": user_ids,
        "probability": [round(float(p), 4) for p in probabilities],
        "reasons": ["|".join(r) for r in reasons],
    })
    return out.to_csv(index=False, lineterminator="\n")
