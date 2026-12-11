"""Tinsel: route one question about one table, then answer it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd

from tinsel.fit_checks import FitReport, check_fit
from tinsel.limits import FitLimits, live_limits
from tinsel.llm import complete
from tinsel.lookup import run_lookup
from tinsel.predict import PredictionResult, run_prediction
from tinsel.runout import project_runout
from tinsel.stock import latest_stock
from tinsel.router import Ask, route_question

EXPLAIN_SYSTEM = """You explain TabPFN predictions to a workshop elf in plain language.
Use only the predictions table you are given. Give the answer first, then one or two sentences on
the uncertainty (the p10 to p90 range where given). Do not invent numbers. Plain text, no lists."""


@dataclass
class Answer:
    route: str
    reason: str
    text: str
    code: str | None = None
    table: pd.DataFrame | None = None
    report: FitReport | None = None


RECENT_ROWS = 24  # most recent recorded rows given to the explanation, for context


# Stock columns of the inventory table: the group is the toy, the time is the week.
# Tables without these columns get no stock context.
STOCK_GROUP, STOCK_COL, STOCK_TIME = "toy", "stock_end_of_week", "week_start"


def explain_prediction(
    ask: Ask,
    question: str,
    result: PredictionResult,
    recent: pd.DataFrame,
    stock: pd.DataFrame | None,
    projection: pd.DataFrame | None,
) -> str:
    stock_part = (
        f"Latest recorded stock per toy:\n{stock.to_csv(index=False)}\n"
        if stock is not None
        else ""
    )
    projection_part = (
        f"Projected stock (computed in code: stock + planned - forecast, per week):\n"
        f"{projection.to_csv(index=False)}\n"
        if projection is not None
        else ""
    )
    user = (
        f"Question: {question}\n\n"
        f"{stock_part}"
        f"{projection_part}"
        f"Most recent recorded rows:\n{recent.to_csv(index=False)}\n"
        f"Predictions:\n{result.table.to_csv(index=False)}"
    )
    return ask(EXPLAIN_SYSTEM, user, max_tokens=600, json_mode=False)


def answer(
    question: str,
    df: pd.DataFrame,
    ask: Ask = complete,
    limits_fn: Callable[[], FitLimits] = live_limits,
    predict_fn: Callable = run_prediction,
    schema: str | None = None,
) -> Answer:
    route = route_question(ask, question, df, schema)

    if route.route == "lookup":
        value = run_lookup(df, route.code)
        return Answer(route="lookup", reason=route.reason, text=str(value), code=route.code)

    report = check_fit(df, route.target, limits_fn())
    if not report.ok:
        return Answer(
            route="prediction",
            reason=route.reason,
            text="TabPFN was not run: " + "; ".join(report.problems),
            report=report,
        )
    result = predict_fn(df, report)
    known = df[df[route.target].notna()]
    has_stock = {STOCK_GROUP, STOCK_COL, STOCK_TIME} <= set(df.columns)
    stock = latest_stock(df, STOCK_GROUP, STOCK_COL, STOCK_TIME) if has_stock else None
    projection = None
    if stock is not None and {"units_planned", route.target + "_predicted"} <= set(result.table.columns):
        projection = project_runout(
            stock,
            result.table,
            STOCK_GROUP,
            STOCK_COL,
            STOCK_TIME,
            "units_planned",
            route.target + "_predicted",
        )
    text = explain_prediction(ask, question, result, known.tail(RECENT_ROWS), stock, projection)
    return Answer(
        route="prediction",
        reason=route.reason,
        text=text,
        table=result.table,
        report=report,
    )
