from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


# .env 와 환경변수에서 설정을 읽음 (키 이름은 대소문자 무시)
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: str = "local"
    internal_api_key: str = "local-internal-key"   # Spring 과 같은 값 (backend .env 의 INTERNAL_API_KEY)
    ddip_base_url: str = "http://localhost:8081"   # customer-server 주소 (내부 API 호출용)

    # 음성 주문 에이전트 LLM (Gemini). 키가 비어 있으면 LLM 없이 규칙만으로 동작
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"         # 모델 이름은 자주 바뀌어서 .env 로 바꿀 수 있게
    gemini_fallback_model: str = ""                     # 503(과부하)이 두 번 나면 이 모델로 한 번 더 (비우면 안 씀)
    llm_timeout_seconds: float = 10.0              # 이보다 오래 걸리면 규칙으로 대체
    llm_max_tool_calls: int = 8                    # 에이전트가 도구를 부를 수 있는 최대 횟수 (무한 반복 방지)

    # AI 상담 챗봇
    gemini_embed_model: str = "gemini-embedding-001"   # 문장 → 숫자 768개(벡터)로 바꾸는 모델
    chat_top_k: int = 4                                 # 질문과 가장 비슷한 정책 조각 몇 개를 LLM 에 넣을지
    chat_min_score: float = 0.66                        # 1등 조각 점수가 이보다 낮으면 LLM 안 부르고 바로 "범위 밖" (55문항 측정: 범위 안 최저 0.701)
    chat_agent_enabled: bool = True                     # 상담 에이전트(도구 호출) 사용. False 면 기존 RAG 한 번 답하기
    chat_agent_max_calls: int = 6                       # 에이전트가 도구를 부를 수 있는 최대 횟수 (무한 반복 방지)
    chat_agent_timeout_seconds: float = 15.0            # 에이전트 전체 제한 시간 (넘으면 기존 RAG 방식으로 대체, Spring 대기는 20초)

    # 운영 인사이트 카드 (DUDU-131)
    insight_timeout_seconds: float = 20.0               # 넘으면 규칙 기반 문구로 대체 (owner-server 대기는 30초)

    # 학습 데이터 CSV 저장소 (DUDU-130). owner-server 가 올리고 여기서 읽음 (DB 직접 접속 대신)
    ml_data_store: str = "local"                        # local = 같은 PC 폴더 (개발), s3 = S3 버킷 (배포)
    ml_data_dir: str = "~/ddip-ml-data"                 # local 일 때 폴더 (owner-server ML_DATA_DIR 과 같은 곳)
    ml_data_bucket: str = ""                            # s3 일 때 버킷 이름 (키는 안 씀 → EC2 IAM 역할)
    aws_region: str = "ap-northeast-2"


# 설정은 한 번만 읽어서 계속 재사용
@lru_cache
def get_settings() -> Settings:
    return Settings()
