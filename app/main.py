import logging

from fastapi import FastAPI

from app.domains.chatbot.router import router as chatbot_router
from app.domains.insight.router import router as insight_router
from app.domains.stock_correction.router import router as stock_correction_router
from app.domains.voice.router import router as voice_router

logger = logging.getLogger("app.main")

# 우리 코드(app.*) 로그를 INFO 부터 콘솔에 (에이전트가 어떤 도구를 불렀는지 보려고)
logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("app").setLevel(logging.INFO)


app = FastAPI(title="ddip ml-python", version="0.1.0")

# 기능별 라우터 등록 (리뷰 요약·조리 시간 예측 등은 domains/ 아래에 추가해서 여기 한 줄씩)
app.include_router(voice_router)
app.include_router(chatbot_router)   # AI 상담 챗봇 (/chat)
app.include_router(stock_correction_router)   # 실사 보정 (/stock-correction, store-server 만 호출)
app.include_router(insight_router)   # 운영 인사이트 카드 (/insight, owner-server 만 호출). Gemini 키가 없으면 규칙 문구

# 조리시간 예측 (/cooking, owner-server 가 주문 접수 때 호출)
# lightgbm(Linux 는 libgomp1 도)이 없으면 import 에서 실패 → 이 기능만 빼고 나머지는 정상 기동
try:
    from app.domains.cooking.router import router as cooking_router
    app.include_router(cooking_router)
except ImportError as error:
    logger.warning("조리시간 예측(/cooking) 비활성: %s", error)

# 고객 이탈 예측 (/churn, owner-server 가 매일 07시·관리자 요청 때 호출). lightgbm 이 없으면 이 기능만 빠짐
try:
    from app.domains.churn.router import router as churn_router
    app.include_router(churn_router)
except ImportError as error:
    logger.warning("이탈 예측(/churn) 비활성: %s", error)

# 자동 발주 (/auto-order, store-server 만 호출). 조리시간과 같은 이유로 lightgbm·holidays 가 없으면 이 기능만 뺌
try:
    from app.domains.auto_order.router import router as auto_order_router
    app.include_router(auto_order_router)
except ImportError as error:
    logger.warning("자동 발주(/auto-order) 비활성: %s", error)


# 헬스 체크: 배포·Spring 연결 확인용 (키 없이 열림)
@app.get("/health")
async def health() -> dict:
    return {"status": "UP"}
