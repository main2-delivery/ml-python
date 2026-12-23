# ml-python — 띱(DDIP) ML / AX 서버 (FastAPI)

- 음성 주문(voice): 말 → 가게·메뉴·수량 → customer-server 가 검증 후 장바구니·주문
- AI 상담(chat): customer-server 가 호출
- 실사 보정(stock-correction): store-server 가 호출
- 조리시간 예측(cooking): owner-server 가 주문 접수 때 호출 — LightGBM P50·P75 (`eval/cooking/COOKING_MODEL_GUIDE.md`)
- 고객 이탈 예측(churn): owner-server 가 매일 학습 CSV 를 S3(개발은 폴더)에 올리고 호출 → 결과 CSV 를 다시 올림 — LightGBM
- 운영 인사이트(insight): owner-server 가 오늘 숫자를 보내면 할 일 3가지 (Gemini, 실패 시 규칙)

## 실행
```
python -m venv .venv && .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # 값 채우기, .env 는 커밋 금지
uvicorn app.main:app --reload --port 8090
```
- 문서: http://localhost:8090/docs
- 테스트: `pytest`

## 규칙
- 외부(앱)에서 직접 호출 금지. 우리 Spring 서버(customer·owner·store)만 `X-Internal-Api-Key` 로 호출
- DB 직접 접속 금지. 데이터는 부르는 서버가 요청에 담아 보내거나, 그 서버의 내부 API 로만, 또는 그 서버가 올린 CSV(S3 / 개발 폴더, `app/core/ml_data.py`)로만
- 기능은 `app/domains/<기능>/` 에 router·schemas·service 로 나눔