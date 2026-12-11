import pandas as pd

from tinsel.features import prepare_features


def test_numeric_passes_through_and_text_becomes_ordered_codes():
    df = pd.DataFrame(
        {
            "week_start": ["2026-02-02", "2026-01-05", "2026-01-12"],
            "toy": ["b", "a", "b"],
            "units_planned": [3, 5, 4],
        }
    )
    X = prepare_features(df, ["week_start", "toy", "units_planned"])
    assert list(X["week_start"]) == [2.0, 0.0, 1.0]  # sorted ISO dates keep their order
    assert list(X["toy"]) == [1.0, 0.0, 1.0]
    assert list(X["units_planned"]) == [3.0, 5.0, 4.0]


def test_missing_text_stays_missing():
    df = pd.DataFrame({"toy": ["a", None, "b"]})
    X = prepare_features(df, ["toy"])
    assert X["toy"].isna().tolist() == [False, True, False]
