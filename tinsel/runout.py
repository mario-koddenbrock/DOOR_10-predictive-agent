"""Project stock per group over the forecast weeks, in code.

For each group (a toy), the projection starts at the latest recorded stock and adds planned
production and subtracts forecast sales week by week. A negative end-of-week stock means the group
runs out in that week. The projection is arithmetic only; it does not model lost sales or timing
within a week.
"""

from __future__ import annotations

import pandas as pd


def project_runout(
    stock: pd.DataFrame,
    future: pd.DataFrame,
    group_col: str,
    stock_col: str,
    time_col: str,
    planned_col: str,
    forecast_col: str,
) -> pd.DataFrame:
    """One row per group and forecast week, with projected stock and the first run-out week.

    `stock` has one row per group with the latest recorded stock, as `latest_stock` returns it.
    `future` has the rows to predict, with planned production and the forecast sales.
    """
    rows = []
    for group, start in zip(stock[group_col], stock[stock_col]):
        plan = future[future[group_col] == group].sort_values(time_col)
        level = float(start)
        for _, row in plan.iterrows():
            begin = level
            level = begin + float(row[planned_col]) - float(row[forecast_col])
            rows.append(
                {
                    group_col: group,
                    time_col: row[time_col],
                    "stock_start": begin,
                    "planned": float(row[planned_col]),
                    "forecast_sales": float(row[forecast_col]),
                    "stock_end": level,
                }
            )
    out = pd.DataFrame(rows)
    negative = out[out["stock_end"] < 0].groupby(group_col)[time_col].min()
    out["first_run_out_week"] = out[group_col].map(negative)
    return out


def attach_forecast(df: pd.DataFrame, target: str, forecast_col: str, values) -> pd.DataFrame:
    """Rows with a blank target, in file order, with the TabPFN predictions as `forecast_col`.

    `values` must be in the same order as those rows, which is the order the test file was uploaded in.
    """
    future = df[df[target].isna()].copy()
    if len(future) != len(values):
        raise ValueError(f"{len(future)} rows to predict, {len(values)} predictions")
    future[forecast_col] = [float(v) for v in values]
    return future.reset_index(drop=True)


def runout_summary(projection: pd.DataFrame, group_col: str, time_col: str) -> pd.DataFrame:
    """One row per group: first run-out week (blank if none) and lowest projected stock."""
    summary = projection.groupby(group_col, sort=True).agg(
        lowest_stock_end=("stock_end", "min"),
        first_run_out_week=("first_run_out_week", "first"),
    )
    return summary.reset_index()
