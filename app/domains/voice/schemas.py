from pydantic import BaseModel, Field

# Spring ↔ Python 음성 주문 해석. 이름은 JSON(camelCase) 으로 주고받음


class MenuIn(BaseModel):
    menu_id: int = Field(alias="menuId")
    menu_name: str = Field(alias="menuName")


class StoreIn(BaseModel):
    store_id: int = Field(alias="storeId")
    store_name: str = Field(alias="storeName")
    menus: list[MenuIn] | None = None   # 없으면 필요할 때 Python 이 내부 API 로 불러옴


# Spring → Python 요청. 가게 목록은 Spring 이 "이 고객에게 배달 가능한 가게"로 골라서 줌
class ParseRequest(BaseModel):
    user_id: int = Field(alias="userId")
    text: str = Field(min_length=1, max_length=200)
    store_id: int | None = Field(default=None, alias="storeId")   # 가게 화면에서 말했으면 그 가게 (메뉴판 포함)
    stores: list[StoreIn] = []

    model_config = {"populate_by_name": True}


class ParsedItem(BaseModel):
    menu_id: int = Field(serialization_alias="menuId")
    quantity: int = Field(ge=1, le=20)


# Python → Spring 응답 (Spring 이 가게·메뉴·가격을 DB 로 한 번 더 검증)
class ParseResult(BaseModel):
    status: str                                    # PROPOSAL(장바구니 초안) / NEED_ANSWER(되묻기) / NOT_UNDERSTOOD
    store_id: int | None = Field(default=None, serialization_alias="storeId")
    items: list[ParsedItem] = []
    unmatched: list[str] = []                      # 메뉴를 못 찾은 말 조각 (규칙 대체일 때)
    question: str | None = None                    # NEED_ANSWER·NOT_UNDERSTOOD 일 때 앱에 보여 줄 말
    source: str = "rules"                          # agent / rules
    fallback_reason: str | None = Field(default=None, serialization_alias="fallbackReason")
    elapsed_ms: int = Field(default=0, serialization_alias="elapsedMs")
