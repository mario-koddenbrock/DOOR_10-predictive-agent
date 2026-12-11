"""Turn table columns into the numeric matrix TabPFN takes."""

from __future__ import annotations

import pandas as pd


def prepare_features(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Numeric columns pass through. Other columns become integer codes.

    Codes come from sorted unique values, so ISO dates such as "2026-11-16" keep their order.
    Missing values stay missing; TabPFN handles NaN in the features.
    """
    out = pd.DataFrame(index=df.index)
    for col in feature_cols:
        series = df[col]
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            out[col] = series.astype(float)
        else:
            codes, _ = pd.factorize(series, sort=True)
            out[col] = pd.Series(codes, index=df.index).where(series.notna()).astype(float)
    return out
