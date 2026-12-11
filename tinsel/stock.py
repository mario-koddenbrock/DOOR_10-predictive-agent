"""Latest recorded stock per group, for the run-out explanation."""

from __future__ import annotations

import pandas as pd


def latest_stock(df: pd.DataFrame, group_col: str, stock_col: str, time_col: str) -> pd.DataFrame:
    """Last recorded row per group that has a stock value, in time order.

    Rows where the stock is blank (future weeks) are ignored. Returns group, time and stock columns.
    """
    recorded = df[df[stock_col].notna()].sort_values(time_col)
    last = recorded.groupby(group_col, sort=True).tail(1)
    return last[[group_col, time_col, stock_col]].reset_index(drop=True)
