# ml-python — 띱(DDIP) ML / AX 서버 (FastAPI)

- 음성 주문(voice): 말 → 가게·메뉴·수량 → customer-server 가 검증 후 장바구니·주문
- (예정) 리뷰 요약, 조리 시간 예측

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
- 외부(앱)에서 직접 호출 금지. customer-server 만 `X-Internal-Api-Key` 로 호출
- DB 직접 접속 금지. 데이터는 customer-server 내부 API 로만
- 기능은 `app/domains/<기능>/` 에 router·schemas·service 로 나눔