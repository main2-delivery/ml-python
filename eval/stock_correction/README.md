# 실사 보정 모델 (DUDU-65)

점주가 재고를 실제로 셀 때마다, 레시피대로 빠진 양과 실제로 빠진 양을 비교해 메뉴별 레시피를 얼마나 고칠지 제안하는 모델.
데이터는 스타벅스 명학역점 1년 영업 시뮬레이션(레시피·수치는 시연용 근사값)이다.

## 파일

| 파일 | 내용 |
| --- | --- |
| `stock_correction_colab.ipynb` | 모델을 만드는 노트북. 데이터 → 모델 → 튜닝 → 검증 → 시험 → sd 보정 → 내보내기 |
| `model.py` | **결과물: 모델 코드** (노트북 ④가 씀). 나중에 ml-python API 로 옮길 파일 |
| `params.json` | **결과물: 확정 숫자와 근거** (노트북 ⑩이 씀) |
| `simulate.py` | 가짜 데이터 생성기 (시나리오 7개, 표준 라이브러리만) |
| `datasets.py` | 튜닝 5 · 검증 4 · 시험 2 세트 정의와 생성 (시드 고정 → 항상 같은 데이터) |
| `intervals.py` | 생성 CSV → 모델 입력 '실사 구간 표' (서비스에서는 store-server 가 할 일) |
| `fixtures/` | 시험 세트(2벌 × 시나리오 7)의 실사 구간 표 JSON. API 단위 테스트용 |
| `tuning_results/` | 튜닝 108개 조합, 검증, 시험, sd 보정 결과표 (CSV) |
| `stock_correction_experiments.ipynb` | 튜닝 근거 실험 E1~E6: 예전 오차 모델 비교, 후보 범위 밖 민감도, 비용 가중치, 오차 하한, 최소 구간, 3년 |
| `tuning_results/experiments/` | E1~E6 결과표 (CSV) |
| `figures/` | 두 노트북이 실행하면서 저장한 그래프 (PNG) |
| `scoring.py` | 1년 서비스 흐름 채점 (메인 노트북 ⑤와 같은 규칙, 실험 노트북이 씀) |
| `model_before.py` | E1 비교용 예전 모델 (사용량 비례 오차). 서비스에서 안 씀 |
| `figstyle.py` | 그래프 공통 모양 |

원본 CSV 는 세트당 약 17MB 라 저장소에 넣지 않는다 (`eval/results/`, git 제외). `datasets.py` 로 똑같이 다시 만든다.

## 실행

이 PC (ml-python 폴더에서, numpy·pandas·matplotlib 필요)
```
python eval/stock_correction/datasets.py        # 데이터 11벌 (약 3분, 노트북이 없으면 알아서 만듦)
jupyter notebook eval/stock_correction/stock_correction_colab.ipynb
```
Colab: 노트북을 올리고 ① 셀에서 `simulate.py`, `datasets.py`, `intervals.py` 를 올린다. 튜닝은 2코어라 20~30분.

## 시나리오 (세트마다 7개, 같은 세트 안에서는 손님 주문이 모두 같음)

| 이름 | 정답 |
| --- | --- |
| normal | 모두 레시피대로 (제안이 나오면 안 됨) |
| ingredient_loss | 우유를 모든 메뉴에서 6% 더 씀 |
| menu_overuse | 카페 라떼만 우유 12% 더, 카페 모카만 휘핑 30% 더 |
| stable_mix | menu_overuse + 판매 비율이 거의 일정 (메뉴 구분이 어려움) |
| rare_count | menu_overuse + 실사는 매달 1일만 |
| noisy_count | menu_overuse + 실사 실수·입고 누락 5% |
| drift | 180일째부터 카페 라떼 우유 10% 더 (직원 교체) |

## 결과 요약 (2026-12-22)

- 확정: σ_K 0.05, τ 0.05, 반감기 365일, z 1.5 (허용 오차 3% · 1단위, Huber 2.5 고정)
- 검증 평균 비용 12.25 (튜닝 1위 τ 0.03·z 1.0 은 검증 17.6 → 과적합으로 제외)
- 시험: 보통 가게 제안 14 · 망침 0 · 왕복 0 · 놓침 10 / 거친 가게 제안 22 · 망침 4 · 왕복 4 · 놓침 12 (진짜 로스 17개 중)
- sd 보정: 로스 없는 메뉴는 sd 가 실제보다 큼(조심스러움), 로스 있는 메뉴는 추정이 레시피 쪽으로 약 1.1 sd 치우침(사전 믿음 때문) → 놓침의 주원인
