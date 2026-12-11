"""Split one table into the three TabPFN upload files: fit features, fit target, predict features."""

from __future__ import annotations

import pandas as pd


def split_for_tabpfn(
    df: pd.DataFrame, target: str, features: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Rows with a known target fit the model; rows with a blank target are predicted.

    Returns (x_train, y_train, x_test). x_test keeps file order, which is the order the
    predictions come back in.
    """
    known = df[target].notna()
    x_test = df.loc[~known, features]
    if x_test.empty:
        raise ValueError(f"no rows with a blank {target}: nothing to predict")
    blank = x_test.columns[x_test.isna().any()].tolist()
    if blank:
        raise ValueError(f"feature columns blank on the rows to predict: {blank}")
    return df.loc[known, features], df.loc[known, [target]], x_test
