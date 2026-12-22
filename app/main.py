import logging

from fastapi import FastAPI

from app.domains.chatbot.router import router as chatbot_router
from app.domains.stock_correction.router import router as stock_correction_router
from app.domains.voice.router import router as voice_router

# 우리 코드(app.*) 로그를 INFO 부터 콘솔에 (에이전트가 어떤 도구를 불렀는지 보려고)
logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("app").setLevel(logging.INFO)


app = FastAPI(title="ddip ml-python", version="0.1.0")

# 기능별 라우터 등록 (리뷰 요약·조리 시간 예측 등은 domains/ 아래에 추가해서 여기 한 줄씩)
app.include_router(voice_router)
app.include_router(chatbot_router)   # AI 상담 챗봇 (/chat)
app.include_router(stock_correction_router)   # 실사 보정 (/stock-correction, store-server 만 호출)


# 헬스 체크: 배포·Spring 연결 확인용 (키 없이 열림)
@app.get("/health")
async def health() -> dict:
    return {"status": "UP"}
