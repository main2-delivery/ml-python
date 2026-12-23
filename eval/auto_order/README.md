# 자동 발주 예측 실험 (DUDU-42)

자동 발주는 재료가 안전재고 밑으로 내려가면 앞으로 N일 쓸 양을 예측해 발주 초안을 만든다.
이 폴더는 그 예측 모델(LightGBM)을 왜 쓰는지, 설정값을 왜 그렇게 정했는지를 실제로 돌려 보는 곳이다.
서비스 코드는 `app/domains/auto_order/`, 확정 값은 `params.json` (노트북 마지막 셀이 쓰고, 서비스 폴더로 복사한다).

## 파일

| 파일 | 내용 |
|---|---|
| `auto_order_experiments.ipynb` | 실험 노트북 E0~E10 (실행 출력 포함). 근거는 전부 여기 |
| `simulate.py` | 실험 데이터 생성: 업종 6가지 × 튜닝·검증·시험 3세트 × 2년 하루 재료 사용량 |
| `forecast.py` | 예측 후보 4개(쓴 만큼 시키기, 요일 평균, Holt-Winters, LightGBM)와 LightGBM 입력 특징 |
| `evaluate.py` | 채점: 7일 합계 WAPE, 하루 단위 WAPE, 치우침, 발주 시뮬레이션(결품률·평균 재고) |
| `experiments.py` | 노트북이 여러 프로세스로 나눠 돌리는 작업 단위 |
| `figstyle.py` | 그래프 공통 모양 |
| `params.json` | 확정 설정 |
| `tuning_results/*.csv` | 실험 결과 표 (노트북이 씀) |
| `figures/*.png` | 그래프 (노트북이 씀) |
| `requirements.txt` | 실험 전용 의존성 (statsmodels, matplotlib 등. 서비스 requirements 와 별개) |

## 실행

```bash
pip install -r eval/auto_order/requirements.txt
python eval/auto_order/simulate.py          # 데이터 (노트북이 없으면 알아서 만듦, eval/results/ 는 git 에 안 올라감)
jupyter nbconvert --to notebook --execute --inplace eval/auto_order/auto_order_experiments.ipynb
```

16코어 PC 에서 약 23분. 같은 시드라 다시 돌려도 같은 숫자가 나온다.
