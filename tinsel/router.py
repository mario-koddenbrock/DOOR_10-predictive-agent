"""Route a question to prediction or lookup with one LLM call."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

import pandas as pd

ROUTES = ("prediction", "lookup")

# ask(system, user, max_tokens, json_mode) -> reply text
Ask = Callable[..., str]

SYSTEM_PROMPT = """You route a question about one CSV table to one of two routes.

- "prediction": the question asks for a value that is not yet in the rows, such as a future
  event, a forecast, or anything "will" or "before <date>" that the data cannot answer directly.
- "lookup": the question asks about something already recorded in the rows, such as a total,
  a count, or which items match a condition in the data.

For "prediction": set "target" to the exact column name of the value to predict. The column must
be in the table. Pick the column that records the quantity the question is about (for example a
count of sales or demand), not a derived or stock-level column. Set "code" to null.

For "lookup": set "target" to null. Set "code" to Python that uses pandas on a DataFrame named
`df` and stores the final answer in a variable named `result`. Do not import modules, read files,
or write files. Dates in the table are ISO text (YYYY-MM-DD); filter them with string methods such
as str.startswith, or convert them with pd.to_datetime first. Match names with a case-insensitive
str.contains when the question's wording may differ from the table's values.

Always give "reason": one or two sentences that explain the choice and mention any ambiguity.

Reply with only a JSON object with the keys "route", "target", "reason" and "code"."""


@dataclass(frozen=True)
class Route:
    route: str
    target: str | None
    reason: str
    code: str | None


def build_user_message(question: str, df: pd.DataFrame, schema: str | None = None) -> str:
    columns = "\n".join(f"- {name} ({dtype})" for name, dtype in df.dtypes.astype(str).items())
    sample = df.head(5).to_csv(index=False)
    described = f"Column descriptions:\n{schema.strip()}\n\n" if schema else ""
    return f"{described}Columns:\n{columns}\n\nFirst rows:\n{sample}\nQuestion: {question}"


def parse_route(text: str) -> Route:
    data = json.loads(text)
    route = data["route"]
    if route not in ROUTES:
        raise ValueError(f"router returned unknown route {route!r}")
    if route == "prediction" and not data.get("target"):
        raise ValueError("prediction route without a target column")
    if route == "lookup" and not data.get("code"):
        raise ValueError("lookup route without code")
    return Route(
        route=route,
        target=data.get("target"),
        reason=data["reason"],
        code=data.get("code"),
    )


def route_question(ask: Ask, question: str, df: pd.DataFrame, schema: str | None = None) -> Route:
    user = build_user_message(question, df, schema)
    reply = ask(SYSTEM_PROMPT, user, max_tokens=1024, json_mode=True)
    return parse_route(reply)
