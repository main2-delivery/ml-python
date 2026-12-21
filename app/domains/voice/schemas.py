from pydantic import BaseModel, Field

# Spring ↔ Python 음성 주문 해석. 이름은 JSON(camelCase) 으로 주고받음


class MenuIn(BaseModel):
    menu_id: int = Field(alias="menuId")
    menu_name: str = Field(alias="menuName")
    price: int | None = None   # 최소주문금액 계산용


class StoreIn(BaseModel):
    store_id: int = Field(alias="storeId")
    store_name: str = Field(alias="storeName")
    min_order_amount: int | None = Field(default=None, alias="minOrderAmount")
    menus: list[MenuIn] | None = None   # 없으면 필요할 때 Python 이 내부 API 로 불러옴


# 이 고객의 지금 장바구니 (같은 가게에 더 담으면 이 금액에 더해짐)
class CartIn(BaseModel):
    store_id: int = Field(alias="storeId")
    menu_amount: int = Field(default=0, alias="menuAmount")


# Spring → Python 요청. 가게 목록은 Spring 이 "이 고객에게 배달 가능한 가게"로 골라서 줌
class ParseRequest(BaseModel):
    user_id: int = Field(alias="userId")
    text: str = Field(min_length=1, max_length=200)
    store_id: int | None = Field(default=None, alias="storeId")   # 가게 화면에서 말했으면 그 가게 (메뉴판 포함)
    stores: list[StoreIn] = []
    cart: CartIn | None = None   # 장바구니가 비었으면 없음

    model_config = {"populate_by_name": True}


class ParsedItem(BaseModel):
    menu_id: int = Field(serialization_alias="menuId")
    quantity: int = Field(ge=1, le=20)


# 되묻기 때 앱이 버튼으로 보여 줄 후보 가게 (예: 근처 bhc 여러 지점)
class Choice(BaseModel):
    store_id: int = Field(serialization_alias="storeId")
    store_name: str = Field(serialization_alias="storeName")
    distance_m: int | None = Field(default=None, serialization_alias="distanceM")


# Python → Spring 응답 (Spring 이 가게·메뉴·가격을 DB 로 한 번 더 검증)
class ParseResult(BaseModel):
    status: str                                    # PROPOSAL(장바구니 초안) / NEED_ANSWER(되묻기) / NOT_UNDERSTOOD
    store_id: int | None = Field(default=None, serialization_alias="storeId")
    items: list[ParsedItem] = []
    unmatched: list[str] = []                      # 메뉴를 못 찾은 말 조각 (규칙 대체일 때)
    question: str | None = None                    # NEED_ANSWER·NOT_UNDERSTOOD 일 때 앱에 보여 줄 말
    choices: list[Choice] = []                     # NEED_ANSWER 일 때 고를 수 있는 가게 (없으면 빈 목록)
    source: str = "rules"                          # agent / rules
    fallback_reason: str | None = Field(default=None, serialization_alias="fallbackReason")
    elapsed_ms: int = Field(default=0, serialization_alias="elapsedMs")
