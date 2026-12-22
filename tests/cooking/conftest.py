import pandas as pd
import pytest

from app.domains.cooking.predictor import ModelPair
from eval.cooking.cooking_test import CSV_PATH


@pytest.fixture(scope="session")
def pair():
    return ModelPair.original()


@pytest.fixture
def order():
    return pd.read_csv(CSV_PATH)


@pytest.fixture
def payload(order):
    return dict(order_id=85001, store_id=59, mode="normal", source="demo",
                features=order.iloc[0:1].to_dict("records")[0])
