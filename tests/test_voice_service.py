import asyncio
from types import SimpleNamespace

import httpx

from app.domains.voice import agent, service
from app.domains.voice.schemas import ParseRequest

REQ = ParseRequest.model_validate({
    "userId": 1,
    "text": "황올 두 마리",
    "stores": [{"storeId": 1, "storeName": "BBQ치킨 을지로입구점"}],   # 메뉴판 없음 → Spring에서 불러와야 함
})


class DownClient:
    """Spring 내부 API가 꺼진 상황 (연결 실패)"""
    async def store_menus(self, store_id):
        raise httpx.ConnectError("connection refused")

    async def search_nearby(self, user_id, query):
        raise httpx.ConnectError("connection refused")


def test_menu_lookup_connection_failure_is_not_500(monkeypatch):
    # LLM 없이 규칙 대체 경로: 메뉴판 조회가 연결 실패해도 예외 대신 "못 알아들었어요"
    monkeypatch.setattr(agent, "get_settings", lambda: SimpleNamespace(gemini_api_key=""))
    r = asyncio.run(service.parse(REQ, DownClient()))
    assert r.status in ("NOT_UNDERSTOOD", "NEED_ANSWER")


def test_any_spring_http_error_becomes_not_understood(monkeypatch):
    async def boom(*args, **kwargs):
        raise httpx.ReadTimeout("timeout")
    monkeypatch.setattr(agent, "parse", boom)
    r = asyncio.run(service.parse(REQ, DownClient()))
    assert r.status == "NOT_UNDERSTOOD" and r.question
