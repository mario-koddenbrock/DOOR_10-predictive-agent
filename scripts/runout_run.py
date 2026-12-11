"""Run-out projection from TabPFN predictions: the arithmetic runs in code, not in the model.

usage: python scripts/runout_run.py <table.csv> <predictions.json>

predictions.json is the TabPFN regression output for the rows with a blank units_sold, in file
order (a JSON array of floats, as the predict tool's prediction_uri returns it).
"""

from __future__ import annotations

import json
import sys

import pandas as pd

from tinsel.runout import attach_forecast, project_runout, runout_summary
from tinsel.stock import latest_stock

TARGET = "units_sold"
GROUP = "toy"
TIME = "week_start"
STOCK = "stock_end_of_week"
PLANNED = "units_planned"
FORECAST = "units_sold_predicted"


def main(csv_path: str, predictions_path: str) -> None:
    df = pd.read_csv(csv_path)
    with open(predictions_path) as f:
        values = json.load(f)
    stock = latest_stock(df, GROUP, STOCK, TIME)
    future = attach_forecast(df, TARGET, FORECAST, values)
    projection = project_runout(stock, future, GROUP, STOCK, TIME, PLANNED, FORECAST)
    summary = runout_summary(projection, GROUP, TIME)

    print("latest recorded stock:")
    print(stock.to_string(index=False))
    print()
    print("projection:")
    print(projection.to_string(index=False))
    print()
    print("summary:")
    print(summary.to_string(index=False))
    run_out = summary["first_run_out_week"].notna().sum()
    print()
    print(f"groups: {len(summary)}, running out in the forecast: {run_out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
