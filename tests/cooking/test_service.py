import pytest

from app.domains.cooking.predictor import ModelManager
from app.domains.cooking.schemas import PredictRequest
from app.domains.cooking.service import CookingService, decide


@pytest.mark.parametrize("minutes,expected", [
    (0, 5), (7.49, 5), (7.5, 10), (17.5, 20), (70, 60),
])
def test_normal(minutes, expected):
    assert decide("normal", 10, minutes, 80) == ("manual", expected)


@pytest.mark.parametrize("minutes,count,decision,shown", [
    (18.32, 0, "auto_eligible", 20), (60, 9, "auto_eligible", 60),
    (60.01, 0, "review", 65), (64.99, 0, "review", 65),
    (65, 0, "restricted", 65), (66, 0, "restricted", 70),
    (20, 10, "restricted", 20), (61, 11, "restricted", 65),
])
def test_busy(minutes, count, decision, shown):
    assert decide("busy", count, 10, minutes) == (decision, shown)


def test_crossing(pair, payload, monkeypatch):
    monkeypatch.setattr(type(pair), "predict_one", lambda self, data: (62, 58))
    service = CookingService(ModelManager(pair))
    result = service.predict(PredictRequest(**dict(payload, mode="busy")))
    assert result.raw_p75 == 58 and result.adjusted_p75 == 62
    assert result.decision == "review"
    assert result.completion == "owner_button"
