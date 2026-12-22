"""DUDU-58 점주 서버 계약 예시. Python 서비스에는 배속 계산을 추가하지 않는다."""
from datetime import datetime, timedelta, timezone
from math import floor

import pytest

from app.domains.cooking.predictor import ModelManager
from app.domains.cooking.schemas import PredictRequest
from app.domains.cooking.service import CookingService


@pytest.mark.parametrize("speed,seconds", [(1, 900), (5, 180), (10, 90), (20, 45), (30, 30), (60, 15)])
def test_owner_clock_contract(speed, seconds, pair, payload):
    result = CookingService(ModelManager(pair)).predict(PredictRequest(**payload))
    assert result.unit == "virtual_minutes" and result.display_minutes == 15
    accepted = datetime(2026, 1, 1, 9, tzinfo=timezone.utc)
    # OwnerOrderResponseDto.readyAt의 양수 Math.round를 모사한다.
    wait = floor(result.display_minutes * 60 / speed + 0.5)
    estimated = accepted + timedelta(seconds=wait)
    assert estimated - accepted == timedelta(seconds=seconds)
    assert wait * speed / 60 == 15
    assert result.completion == "owner_button"
