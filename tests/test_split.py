import pandas as pd
import pytest

from tinsel.split import split_for_tabpfn

TABLE = pd.DataFrame(
    {
        "week_start": ["2026-12-07", "2026-12-14", "2026-12-21"],
        "toy": ["drum", "drum", "drum"],
        "units_planned": [21, 17, 13],
        "units_sold": [20.0, None, None],
    }
)


def test_known_target_rows_fit_and_blank_rows_predict_in_file_order():
    x_train, y_train, x_test = split_for_tabpfn(TABLE, "units_sold", ["week_start", "units_planned"])
    assert x_train.values.tolist() == [["2026-12-07", 21]]
    assert y_train["units_sold"].tolist() == [20.0]
    assert x_test["week_start"].tolist() == ["2026-12-14", "2026-12-21"]


def test_target_column_is_not_in_the_features():
    x_train, _, x_test = split_for_tabpfn(TABLE, "units_sold", ["week_start", "units_planned"])
    assert "units_sold" not in x_train.columns and "units_sold" not in x_test.columns


def test_nothing_to_predict_is_refused():
    full = TABLE.assign(units_sold=[20.0, 19.0, 15.0])
    with pytest.raises(ValueError, match="nothing to predict"):
        split_for_tabpfn(full, "units_sold", ["week_start", "units_planned"])


def test_blank_feature_on_predict_rows_is_refused():
    table = TABLE.assign(units_planned=[21, None, 13])
    with pytest.raises(ValueError, match="units_planned"):
        split_for_tabpfn(table, "units_sold", ["week_start", "units_planned"])
