import numpy as np
import pandas as pd
import pytest

from app.domains.cooking.preprocessing import CATEGORY_COLUMNS, FEATURES, preprocess


def test_all_categories(order):
    rows = pd.concat([order] * 14, ignore_index=True).assign(category_id=range(1, 15))
    saved = rows.copy()
    data = preprocess(rows, FEATURES)
    assert data.shape == (14, 26)
    np.testing.assert_array_equal(data[CATEGORY_COLUMNS], np.eye(14, dtype=int))
    pd.testing.assert_frame_equal(preprocess(rows.iloc[:, ::-1], FEATURES), data)
    pd.testing.assert_frame_equal(rows, saved)


@pytest.mark.parametrize("value", [0, 15, -1, None, 3.1, True, "6"])
def test_invalid_category(order, value):
    with pytest.raises(ValueError, match="category_id"):
        preprocess(order.assign(category_id=value), FEATURES)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, "x"])
def test_invalid_number(order, value):
    with pytest.raises(ValueError):
        preprocess(order.assign(store_median_30=value), FEATURES)


def test_missing_duplicate_extra(order):
    for invalid in [order.drop(columns="hour"), order.assign(extra=0),
                    pd.concat([order, order[["hour"]]], axis=1)]:
        with pytest.raises(ValueError):
            preprocess(invalid, FEATURES)
