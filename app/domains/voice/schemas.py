from enum import Enum

from pydantic import BaseModel, Field


class Intent(str, Enum):
    ADD = "ADD"
    REMOVE = "REMOVE"
    CLEAR = "CLEAR"
    REORDER = "REORDER"
    CHECKOUT = "CHECKOUT"
    UNKNOWN = "UNKNOWN"


# Spring → Python 요청
class ParseRequest(BaseModel):
    user_id: int = Field(alias="userId")
    text: str = Field(min_length=1, max_length=200)
    store_id: int | None = Field(default=None, alias="storeId")   # 가게 화면에서 말했으면 그 가게

    model_config = {"populate_by_name": True}


class ParsedItem(BaseModel):
    menu_id: int = Field(serialization_alias="menuId")
    quantity: int = Field(ge=1, le=20)


# Python → Spring 응답 (Spring 이 다시 검증)
class ParseResult(BaseModel):
    status: str                                   # PROPOSAL / NEED_ANSWER / NOT_UNDERSTOOD
    intent: Intent = Intent.UNKNOWN
    store_id: int | None = Field(default=None, serialization_alias="storeId")
    items: list[ParsedItem] = []
    memo: str | None = None
    confidence: float = 0.0
    question: str | None = None