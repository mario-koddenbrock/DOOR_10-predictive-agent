import json
from datetime import date, timedelta

import pandas as pd

from tinsel.agent import answer
from tinsel.limits import FitLimits
from tinsel.predict import PredictionResult
from tests.fakes import FakeAsk

LIMITS = FitLimits(min_train_rows=2, max_train_rows=1000, max_cols=10, max_classes=10)
WEEKS = [(date(2026, 1, 5) + timedelta(days=7 * i)).isoformat() for i in range(13)]
TABLE = pd.DataFrame(
    {
        "week_start": WEEKS,
        "toy": ["spinning top"] * 13,
        "units_sold": [30, 25, 28, 41, 22, 19, 35, 27, 33, 24, 38, 29, None],
        "units_planned": [33, 27, 30, 31, 28, 26, 36, 30, 34, 27, 39, 31, 31],
    }
)


def route_json(**fields):
    return json.dumps(fields)


def test_lookup_question_is_answered_from_the_table_without_tabpfn():
    ask = FakeAsk(
        route_json(
            route="lookup",
            target=None,
            reason="recorded value",
            code="result = int(df['units_planned'].sum())",
        )
    )
    predicted = []

    result = answer(
        "How many did we plan in total?",
        TABLE,
        ask,
        limits_fn=lambda: LIMITS,
        predict_fn=lambda df, report: predicted.append(report),
    )
    assert result.route == "lookup"
    assert result.text == str(int(TABLE["units_planned"].sum()))
    assert predicted == []


def test_prediction_question_calls_tabpfn_and_explains_the_result():
    ask = FakeAsk(
        route_json(route="prediction", target="units_sold", reason="future week", code=None),
        "Expect about 29 sold in the week of 2 February.",
    )
    fake_table = TABLE.iloc[[12]].assign(units_sold_predicted=29.0)

    def fake_predict(df, report):
        assert report.task == "regression"
        return PredictionResult(table=fake_table, task="regression")

    result = answer(
        "How many spinning tops will sell in early February?",
        TABLE,
        ask,
        limits_fn=lambda: LIMITS,
        predict_fn=fake_predict,
    )
    assert result.route == "prediction"
    assert result.text.startswith("Expect about 29")
    assert len(ask.calls) == 2
    explain_prompt = ask.calls[1]["user"]
    assert "Most recent recorded rows" in explain_prompt
    recent_section = explain_prompt.split("Predictions:")[0]
    assert "2026-03-23" in recent_section  # last recorded week
    assert "2026-03-30" not in recent_section  # the week to predict is not a recorded row


def test_prediction_that_does_not_fit_is_refused_without_calling_tabpfn():
    ask = FakeAsk(route_json(route="prediction", target="units_sold", reason="future", code=None))
    too_small = FitLimits(min_train_rows=2, max_train_rows=2, max_cols=10, max_classes=10)

    result = answer(
        "What will sell?",
        TABLE,
        ask,
        limits_fn=lambda: too_small,
        predict_fn=lambda df, report: 1 / 0,
    )
    assert result.text.startswith("TabPFN was not run")
    assert "exceed the model limit" in result.text


def test_run_out_explanation_input_changes_when_stock_changes():
    def explanation_prompt(stock_value):
        table = TABLE.copy()
        table["toy"] = "spinning top"
        # last recorded week (index 11) carries the stock; the week to predict (index 12) is blank
        table["stock_end_of_week"] = [None] * 11 + [stock_value, None]
        ask = FakeAsk(
            route_json(route="prediction", target="units_sold", reason="demand", code=None),
            "explanation",
        )
        answer(
            "Which toys will run out before the 24th?",
            table,
            ask,
            limits_fn=lambda: LIMITS,
            predict_fn=lambda df, report: PredictionResult(
                table=df[df["units_sold"].isna()].assign(units_sold_predicted=30.0),
                task="regression",
            ),
        )
        return ask.calls[1]["user"]

    low = explanation_prompt(0)
    high = explanation_prompt(87)
    assert "Latest recorded stock per toy" in low
    assert low != high
    assert "spinning top,2026-03-23,0.0" in low
    assert "Projected stock" in low
    assert "spinning top,2026-03-23,87.0" in high
