import numpy as np
import pandas as pd

from tinsel.fit_checks import check_fit
from tinsel.limits import FitLimits

LIMITS = FitLimits(min_train_rows=2, max_train_rows=1000, max_cols=10, max_classes=10)


def table(n_known=20, n_blank=3):
    known = pd.DataFrame(
        {
            "x": np.arange(n_known, dtype=float),
            "label": [["a", "b"][i % 2] for i in range(n_known)],
            "y": np.arange(n_known) * 2.0,
        }
    )
    blank = pd.DataFrame(
        {"x": [1.0] * n_blank, "label": ["a"] * n_blank, "y": [np.nan] * n_blank}
    )
    return pd.concat([known, blank], ignore_index=True)


def test_fit_ok_regression_and_blank_target_rows_counted():
    report = check_fit(table(), "y", LIMITS)
    assert report.ok, report.problems
    assert report.task == "regression"
    assert (report.n_train, report.n_predict) == (20, 3)
    assert report.features == ["x", "label"]


def test_missing_target_column_is_refused():
    report = check_fit(table(), "stock", LIMITS)
    assert not report.ok
    assert "not in the table" in report.problems[0]


def test_nothing_to_predict_is_refused():
    report = check_fit(table(n_blank=0), "y", LIMITS)
    assert any("no rows to predict" in p for p in report.problems)


def test_too_few_known_rows_is_refused():
    report = check_fit(table(n_known=1, n_blank=2), "y", LIMITS)
    assert any("at least 2 needed" in p for p in report.problems)


def test_row_and_column_limits_are_enforced():
    rows = check_fit(table(), "y", FitLimits(2, 10, 10, 10))
    assert any("exceed the model limit of 10" in p for p in rows.problems)
    cols = check_fit(table(), "y", FitLimits(2, 1000, 1, 10))
    assert any("feature columns exceed" in p for p in cols.problems)


def test_column_blank_on_prediction_rows_is_dropped_not_used():
    df = table()
    df["stock_end"] = list(range(20)) + [None] * 3
    report = check_fit(df, "y", LIMITS)
    assert "stock_end" not in report.features
    assert report.dropped["stock_end"] == "blank on the rows to predict"


def test_text_target_is_classification_and_class_limit_applies():
    df = table()
    df["y"] = [f"c{i}" for i in range(20)] + [None] * 3
    report = check_fit(df, "y", FitLimits(2, 1000, 10, max_classes=5))
    assert report.task == "classification"
    assert any("20 classes exceed" in p for p in report.problems)


def test_few_distinct_numbers_are_classification():
    df = table()
    df["y"] = [0.0, 1.0] * 10 + [None] * 3
    report = check_fit(df, "y", LIMITS)
    assert report.task == "classification"
    assert report.ok
