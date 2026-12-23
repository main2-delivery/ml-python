import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# 특성 23개 (owner-server ChurnFeatureRepository SQL 의 칸 이름과 같음)
FEATURES = [
    # 주문
    "orders", "orders_recent14", "days_since_last_order", "order_cancel", "reorder",
    # 둘러보기
    "days_since_last_activity", "active_days", "activity_recent14", "activity_total", "app_open",
    "store_view", "search", "cart_add", "cart_clear", "coupon_issue", "favorite_add", "favorite_remove", "review_write",
    # 불만·이탈 신호
    "tracking_view", "order_rejected", "payment_fail", "address_delete", "notification_change",
]


# 1) 비교할 모델 3개 (분류 → XXXClassifier)
#   class_weight 는 안 씀: 이탈 비율이 30% 안팎이라 불균형이 심하지 않고,
#   화면의 "이탈 확률 %"가 실제 이탈 비율과 맞아야 함 (balanced 는 확률을 부풀림)
def make_models() -> dict:
    return {
        # 선형 모델 → 특성 단위(회·일)가 달라서 스케일링 필요 → 파이프라인
        "logistic": Pipeline([
            ("ss", StandardScaler()),
            ("model", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
        ]),
        # 배깅 앙상블: 트리 여러 개를 병렬로 (트리는 스케일링 필요 없음)
        "random_forest": RandomForestClassifier(
            n_estimators=200,        # 트리 개수
            max_depth=6,             # 트리 깊이 제한 (과적합 억제)
            min_samples_leaf=10,     # 리프 노드 최소 샘플 수
            max_features="sqrt",     # 노드마다 특성 √23 ≈ 4개만 무작위로
            random_state=42, n_jobs=-1,
        ),
        # 부스팅 앙상블: 앞 트리의 오차를 다음 트리가 보정 → 넉넉히 넣고 조기 종료
        "lightgbm": LGBMClassifier(
            n_estimators=1000, learning_rate=0.05, num_leaves=15, max_depth=6,
            min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=42, n_jobs=-1, verbose=-1,
        ),
    }


def top_precision(y, score, ratio: float = 0.1) -> float:
    """위험 상위 ratio 안에 실제 이탈이 몇 % 인지 (운영자가 상위 10%에 쿠폰을 보낸다면 얼마나 맞나)"""
    n = max(1, int(len(score) * ratio))
    top = np.argsort(-np.asarray(score), kind="mergesort")[:n]
    return float(np.asarray(y)[top].mean())


def fit_one(name: str, model, X_train, Y_train):
    """LightGBM 만 조기 종료: 학습 데이터 안에서 검증용 20%를 다시 떼어 씀 (테스트 데이터는 평가에만)"""
    if name == "lightgbm":
        X_tr, X_val, Y_tr, Y_val = train_test_split(X_train, Y_train, test_size=0.2, random_state=42, stratify=Y_train)
        model.fit(X_tr, Y_tr, eval_set=[(X_val, Y_val)],
                  callbacks=[early_stopping(stopping_rounds=50, verbose=False)])
        best = model.best_iteration_ or model.n_estimators
        model.set_params(n_estimators=best)   # 최적 트리 개수로 학습용 전체에 다시 학습
        model.fit(X_train, Y_train)
    else:
        model.fit(X_train, Y_train)
    return model


# 2) 분할 → 모델 3개 학습·평가 → 테스트 AUC 가 가장 높은 모델 선택
def compare(X: pd.DataFrame, Y: pd.Series) -> tuple[str, list[dict], int, int]:
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42, stratify=Y)
    scores = []
    for name, model in make_models().items():
        start = time.time()
        fit_one(name, model, X_train, Y_train)
        seconds = time.time() - start
        prob = model.predict_proba(X_test)[:, 1]   # 이탈(1) 확률
        Y_pred = model.predict(X_test)
        scores.append(dict(
            name=name,
            train_acc=round(model.score(X_train, Y_train), 4),
            test_acc=round(model.score(X_test, Y_test), 4),
            f1=round(f1_score(Y_test, Y_pred), 4),
            auc=round(roc_auc_score(Y_test, prob), 4),
            top10_precision=round(top_precision(Y_test, prob), 4),
            seconds=round(seconds, 3),
        ))
    best = max(scores, key=lambda s: s["auc"])
    return best["name"], scores, len(X_train), len(X_test)


# 3) 뽑힌 모델을 전체 데이터로 다시 학습 (평가가 끝났으니 20%도 학습에 씀)
def train_final(name: str, X: pd.DataFrame, Y: pd.Series):
    return fit_one(name, make_models()[name], X, Y)


# 4) 특성 중요도 (합 1, 큰 순)
def importance(name: str, model) -> dict[str, float]:
    if name == "logistic":
        raw = np.abs(model.named_steps["model"].coef_[0])   # 표준화된 특성의 계수 크기
    else:
        raw = np.asarray(model.feature_importances_, dtype=float)
    total = float(raw.sum()) or 1.0
    pairs = sorted(zip(FEATURES, raw), key=lambda p: -p[1])
    return {f: round(float(v) / total, 4) for f, v in pairs if v > 0}


# 5) 고객별 이유: 그 고객의 이탈 확률을 가장 많이 올린 특성 3개 (뽑힌 모델에 맞춰)
#   lightgbm      : 고객별 기여도 (SHAP, pred_contrib)
#   logistic      : 계수 × 표준화한 값
#   random_forest : 중요도 × 평균에서 이탈 쪽으로 벗어난 정도 (방향은 학습 데이터의 상관 부호)
def reasons(name: str, model, X_train: pd.DataFrame, Y_train: pd.Series, X: pd.DataFrame, top: int = 3) -> list[list[str]]:
    if name == "lightgbm":
        contrib = model.predict(X, pred_contrib=True)[:, :-1]   # 마지막 열은 기본값(bias)
    elif name == "logistic":
        scaled = model.named_steps["ss"].transform(X)
        contrib = scaled * model.named_steps["model"].coef_[0]
    else:
        mean, std = X_train.mean(), X_train.std().replace(0, 1)
        direction = np.sign(X_train.corrwith(Y_train).fillna(0)).to_numpy()
        z = ((X - mean) / std).to_numpy()
        contrib = z * direction * model.feature_importances_
    result = []
    for row in np.asarray(contrib):
        order = np.argsort(-row, kind="mergesort")[:top]
        result.append([FEATURES[i] for i in order if row[i] > 0])
    return result
