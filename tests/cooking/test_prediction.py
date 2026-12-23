from pathlib import Path

import numpy as np
import pytest

from app.domains.cooking.predictor import ModelPair


def test_reference(pair, order):
    cwd = Path.cwd()
    assert [round(x, 2) for x in pair.predict_one(order)] == [15.42, 18.32]
    assert Path.cwd() == cwd
    assert pair.p50.num_trees() == pair.p75.num_trees() == 293


def test_missing_model():
    with pytest.raises(FileNotFoundError):
        ModelPair.original(Path(__file__).parent / "absent")


@pytest.mark.parametrize("bad", [-1.0, np.nan, np.inf])
def test_invalid_prediction(pair, order, monkeypatch, bad):
    monkeypatch.setattr(pair.p75, "predict", lambda *a, **kw: np.array([bad]))
    with pytest.raises(ValueError):
        pair.predict_one(order)
