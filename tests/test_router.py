import json

import pandas as pd
import pytest

from tinsel.router import build_user_message, parse_route, route_question
from tests.fakes import FakeAsk

TABLE = pd.DataFrame(
    {"week_start": ["2026-11-02"], "toy": ["plush bear"], "units_sold": [12]}
)
PREDICTION_QUESTION = "Which toys will run out before the 24th?"
LOOKUP_QUESTION = "How many wooden trains did we make in November?"


def reply(**fields):
    return json.dumps(fields)


def test_parse_prediction_route():
    route = parse_route(
        reply(route="prediction", target="units_sold", reason="future weeks", code=None)
    )
    assert (route.route, route.target) == ("prediction", "units_sold")


def test_parse_lookup_route():
    route = parse_route(
        reply(route="lookup", target=None, reason="already recorded", code="result = 1")
    )
    assert route.code == "result = 1"


@pytest.mark.parametrize(
    "fields",
    [
        {"route": "guess", "target": None, "reason": "", "code": None},
        {"route": "prediction", "target": None, "reason": "", "code": None},
        {"route": "lookup", "target": None, "reason": "", "code": None},
    ],
)
def test_invalid_route_is_an_error(fields):
    with pytest.raises(ValueError):
        parse_route(json.dumps(fields))


def test_non_json_reply_is_an_error():
    with pytest.raises(json.JSONDecodeError):
        parse_route("Sure! The route is prediction.")


def test_user_message_lists_columns_and_question():
    message = build_user_message(LOOKUP_QUESTION, TABLE)
    assert "- units_sold (int64)" in message
    assert LOOKUP_QUESTION in message


def test_route_question_sends_the_question_and_returns_route():
    ask = FakeAsk(reply(route="prediction", target="units_sold", reason="future", code=None))
    route = route_question(ask, PREDICTION_QUESTION, TABLE)
    assert route.target == "units_sold"
    sent = ask.calls[0]
    assert PREDICTION_QUESTION in sent["user"]
    assert sent["json_mode"] is True
