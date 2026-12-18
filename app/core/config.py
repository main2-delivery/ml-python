from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


# .env 와 환경변수에서 설정을 읽음 (키 이름은 대소문자 무시)
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: str = "local"
    internal_api_key: str = "local-internal-key"   # Spring 과 같은 값 (backend .env 의 INTERNAL_API_KEY)
    ddip_base_url: str = "http://localhost:8081"   # customer-server 주소 (내부 API 호출용)
    llm_api_key: str = ""                          # 비어 있으면 LLM 없이 규칙만으로 동작
    llm_timeout_seconds: float = 2.0


# 설정은 한 번만 읽어서 계속 재사용
@lru_cache
def get_settings() -> Settings:
    return Settings()