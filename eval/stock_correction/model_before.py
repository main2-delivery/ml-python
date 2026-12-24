"""예전 모델 (실험 비교용, 서비스에서 쓰지 않음) — DUDU-65 작업 중 오차 모양을 바꾸기 전 버전

지금 model.py 와 다른 점 3가지
  1. 구간 오차 = rel_noise × 레시피대로라면 쓸 양 (사용량 비례). 센 재고량은 보지 않음
  2. 오차 크기를 사람이 정함 (rel_noise). 데이터에서 계산하지 않음
  3. 제안 규칙 = sd ≤ max_sd 이고 |새 레시피 − 지금| > 허용 오차  (z × sd 를 빼는 방식이 아님)
구간이 2개부터 계산. 나머지(계층형 K + δ, Huber, 반감기, w ≥ 0)는 같음
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HPBefore:
    sigma_k: float = 0.05
    tau: float = 0.02
    half_life: float = 365.0
    huber_c: float = 2.5
    rel_noise: float = 0.01     # 구간 사용량 대비 평소 오차 (사람이 정함)
    waste_sd: float = 0.05
    k_min: float = 0.7
    k_max: float = 1.5
    tol_pct: float = 0.03
    tol_abs: float = 1.0
    max_sd: float = 0.03        # 흔들림이 이 이하일 때만 제안


def tolerance(q, hp):
    return max(hp.tol_pct * q, hp.tol_abs)


def fit(intervals, recipe, now_day, hp=HPBefore(), iters=200):
    menus = sorted(recipe)
    if len(intervals) < 2:
        return None
    E = np.array([[iv["sold"].get(m, 0) * recipe[m] for m in menus] for iv in intervals], float)
    days = np.array([iv["days"] for iv in intervals], float)
    y = np.array([iv["actual"] for iv in intervals], float)
    expected = E.sum(1)
    X = np.column_stack([expected, E, days])
    p = X.shape[1]
    daily = max(1.0, expected.sum() / days.sum())
    mu = np.zeros(p); mu[0] = 1.0
    prior_sd = np.r_[hp.sigma_k, np.full(len(menus), hp.tau), hp.waste_sd * daily]
    Lam = np.diag(1 / prior_sd ** 2)
    sigma = np.maximum(hp.rel_noise * expected, 1.0)
    age = now_day - np.array([iv["end_day"] for iv in intervals], float)
    rec = 0.5 ** (age / hp.half_life)
    huber = lambda z: np.where(np.abs(z) <= hp.huber_c, 1.0, hp.huber_c / np.maximum(np.abs(z), 1e-9))
    theta = mu.copy()
    h = huber((y - X @ theta) / sigma)
    for _ in range(iters):
        W = rec * h / sigma ** 2
        A = X.T @ (X * W[:, None]) + Lam
        new = np.linalg.solve(A, X.T @ (W * y) + Lam @ mu)
        if new[-1] < 0 and Lam[-1, -1] < 1e12:
            Lam[-1, -1] = 1e12; mu[-1] = 0.0
            A = X.T @ (X * W[:, None]) + Lam
            new = np.linalg.solve(A, X.T @ (W * y) + Lam @ mu)
        new[-1] = max(new[-1], 0.0)
        done = np.max(np.abs(new - theta)[:-1]) < 1e-6
        theta = new
        h = huber((y - X @ theta) / sigma)
        if done:
            break
    cov = np.linalg.inv(A)
    rows = []
    for j, m in enumerate(menus, start=1):
        k = theta[0] + theta[j]
        sd = float(np.sqrt(max(cov[0, 0] + cov[j, j] + 2 * cov[0, j], 0)))
        k = float(np.clip(k, hp.k_min, hp.k_max))
        q = recipe[m]
        new_q = round(q * k)
        rows.append(dict(menu_id=m, k=k, sd=sd, qty=q, new_qty=new_q,
                         suggest=sd <= hp.max_sd and abs(new_q - q) > tolerance(q, hp)))
    return dict(K=float(theta[0]), menus=rows)
