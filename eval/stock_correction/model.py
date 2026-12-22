"""실사 보정 모델 (DUDU-65): 계층형 베이지안 회귀 + Huber IRLS

노트북 stock_correction_colab.ipynb 의 '모델 내보내기' 셀이 만든 파일과 같은 내용.
나중에 ml-python API(app/domains/...)로 옮길 때 이 파일을 그대로 가져간다. (numpy 필요)

입력 (재료 하나, store-server 가 매장 DB 에서 만들어 보냄)
  intervals: 실사 구간 목록. 구간 = 같은 재료를 센 날 ~ 다음 센 날
    start_day, end_day, days : 구간 시작·끝 날(일 번호), 일수
    actual                   : 실제 사용량 = 앞 실사 + 입고 − 사유 있는 폐기 − 뒤 실사
    start_stock, end_stock   : 앞뒤 실사 때 센 재고 (실사 오차 크기 계산용)
    sold                     : {menu_id: 그 구간 판매 수}
  recipe: {menu_id: 지금 레시피 양}  (그 재료를 쓰는 메뉴만)
  now_day: 지금(마지막 실사) 날 번호

출력
  menus: 메뉴마다 k(지금 레시피 대비 배수), sd(흔들림), new_qty(제안 레시피), suggest(제안 여부)

모델
  실제 사용량 ≈ Σ 판매 수 × 지금 레시피 × (K + δ메뉴) + 일수 × w
  K ~ N(1, σ_K²), δ ~ N(0, τ²), w ≥ 0
  구간 오차 ∝ √((usage_err × 사용량)² + (count_err × 앞뒤 재고)²), 크기(배율)는 잔차에서 추정
  Huber(2.5) 로 튀는 구간 덜 믿음, 반감기로 오래된 구간 덜 믿음
제안 규칙
  |k − 1| − z × sd > 허용 오차 max(3%, 1단위) 이고 새 레시피가 지금과 다를 때
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HP:
    # 튜닝으로 고른 값 (튜닝 5벌 → 검증 4벌 → 시험 2벌, 근거는 tuning_results/README.md)
    sigma_k: float = 0.05       # 재료 전체가 레시피에서 벗어날 수 있는 정도 (±5%)
    tau: float = 0.05           # 메뉴끼리 다를 수 있는 정도 (±5%)
    half_life: float = 365.0    # 이 일수만큼 지난 구간은 무게 절반
    z: float = 1.5              # 제안할 확신: 허용 오차 밖일 확률 약 93% 이상
    # 정한 값 (요구사항·관례)
    tol_pct: float = 0.03       # 허용 오차: 레시피 양의 3%
    tol_abs: float = 1.0        # 허용 오차: 최소 1 단위(1g·1ml·1개) → 둘 중 큰 쪽
    huber_c: float = 2.5        # 오차가 평소의 몇 배를 넘으면 덜 믿나 (통계 관례)
    # 오차 모양 (크기는 데이터에서 추정)
    usage_err: float = 0.02     # 사용량에 비례하는 부분 (손 차이 등)
    count_err: float = 0.01     # 센 재고에 비례하는 부분 (실사 오차)
    waste_sd: float = 0.05      # 하루 로스 사전분포 = 하루 사용량의 5%
    scale_floor: float = 0.3    # 오차 배율 하한 (잔차가 아주 작아도 이 아래로는 안 믿음)
    k_min: float = 0.7
    k_max: float = 1.5


def load_params(path=None) -> HP:
    """params.json (노트북 ⑩이 내보낸 확정 숫자) 을 읽어 HP 로. 서비스는 이 값을 쓴다 (위 기본값과 같아야 함)"""
    import json
    from pathlib import Path
    path = Path(path) if path else Path(__file__).with_name("params.json")
    p = json.loads(path.read_text(encoding="utf-8"))
    return HP(**p["hyperparameters"], **p["fixed"])


def tolerance(q, hp=HP()):
    """레시피 양 q 에서 '맞았다'고 볼 차이: max(3%, 1단위)"""
    return max(hp.tol_pct * q, hp.tol_abs)


def fit(intervals, recipe, now_day, hp=HP(), iters=200):
    """재료 하나의 실사 구간으로 메뉴별 배수 k, 흔들림 sd, 제안을 계산. 구간이 3개 미만이면 None"""
    menus = sorted(recipe)
    if len(intervals) < 3:
        return None
    E = np.array([[iv['sold'].get(m, 0) * recipe[m] for m in menus] for iv in intervals], float)
    days = np.array([iv['days'] for iv in intervals], float)
    y = np.array([iv['actual'] for iv in intervals], float)
    stock = np.array([max(iv['start_stock'], 0) + max(iv['end_stock'], 0) for iv in intervals], float)
    expected = E.sum(1)
    X = np.column_stack([expected, E, days])                       # [K, δ..., w]
    p = X.shape[1]
    daily = max(1.0, expected.sum() / days.sum())
    mu = np.zeros(p); mu[0] = 1.0
    prior_sd = np.r_[hp.sigma_k, np.full(len(menus), hp.tau), hp.waste_sd * daily]
    Lam = np.diag(1 / prior_sd ** 2)
    shape = np.maximum(np.sqrt((hp.usage_err * expected) ** 2 + (hp.count_err * stock) ** 2), 1.0)
    age = now_day - np.array([iv['end_day'] for iv in intervals], float)
    rec = 0.5 ** (age / hp.half_life)
    huber = lambda z: np.where(np.abs(z) <= hp.huber_c, 1.0, hp.huber_c / np.maximum(np.abs(z), 1e-9))
    # 출발점 = 사전분포(레시피대로, k=1)
    theta = mu.copy()
    u = (y - X @ theta) / shape
    scale = max(1.4826 * np.median(np.abs(u)), hp.scale_floor)                # 오차 배율: 잔차에서 추정 (중앙 절대 편차)
    h = huber(u / scale)
    for _ in range(iters):
        sigma = scale * shape
        W = rec * h / sigma ** 2
        A = X.T @ (X * W[:, None]) + Lam
        new = np.linalg.solve(A, X.T @ (W * y) + Lam @ mu)
        if new[-1] < 0 and Lam[-1, -1] < 1e12:                      # 로스는 음수가 될 수 없음 → 0 으로 고정하고 다시 풂
            Lam[-1, -1] = 1e12; mu[-1] = 0.0
            A = X.T @ (X * W[:, None]) + Lam
            new = np.linalg.solve(A, X.T @ (W * y) + Lam @ mu)
        new[-1] = max(new[-1], 0.0)
        done = np.max(np.abs(new - theta)[:-1]) < 1e-6
        theta = new
        u = (y - X @ theta) / shape
        scale = max(1.4826 * np.median(np.abs(u)), hp.scale_floor)
        h = huber(u / scale)
        if done:
            break
    sigma = scale * shape
    A = X.T @ (X * (rec * h / sigma ** 2)[:, None]) + Lam
    cov = np.linalg.inv(A)
    z = u / scale
    rows = []
    for j, m in enumerate(menus, start=1):
        k = theta[0] + theta[j]
        sd = float(np.sqrt(max(cov[0, 0] + cov[j, j] + 2 * cov[0, j], 0)))
        k = float(np.clip(k, hp.k_min, hp.k_max))
        q = recipe[m]
        new_q = round(q * k)                                       # 레시피는 정수 단위
        sure_gap = (abs(k - 1) - hp.z * sd) * q                    # 흔들림을 빼고도 남는 차이 (단위)
        rows.append(dict(menu_id=m, k=k, sd=sd, qty=q, new_qty=new_q,
                         suggest=new_q != q and sure_gap > tolerance(q, hp)))
    return dict(K=float(theta[0]), waste_per_day=float(max(theta[-1], 0)), noise_scale=float(scale), menus=rows,
                outliers=[i for i in range(len(y)) if h[i] < 1 and abs(z[i]) > hp.huber_c * 2])
