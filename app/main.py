from fastapi import FastAPI

from app.domains.voice.router import router as voice_router

app = FastAPI(title="ddip ml-python", version="0.1.0")

# 기능별 라우터 등록 (리뷰 요약·조리 시간 예측 등은 domains/ 아래에 추가해서 여기 한 줄씩)
app.include_router(voice_router)


# 헬스 체크: 배포·Spring 연결 확인용 (키 없이 열림)
@app.get("/health")
async def health() -> dict:
    return {"status": "UP"}