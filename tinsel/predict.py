"""Fit TabPFN on the rows with a known target and predict the rest."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from tabpfn_client import TabPFNClassifier, TabPFNRegressor

from tinsel.features import prepare_features
from tinsel.fit_checks import FitReport

QUANTILES = (0.1, 0.9)


@dataclass
class PredictionResult:
    table: pd.DataFrame
    task: str


def run_prediction(df: pd.DataFrame, report: FitReport) -> PredictionResult:
    """Assumes `report` came from `check_fit` and is ok."""
    known = df[report.target].notna()
    X_all = prepare_features(df, report.features)
    X_train, y_train = X_all[known], df.loc[known, report.target]
    X_pred = X_all[~known]
    out = df.loc[~known].copy()

    if report.task == "regression":
        model = TabPFNRegressor()
        model.fit(X_train, y_train)
        out[f"{report.target}_predicted"] = model.predict(X_pred, output_type="mean")
        low, high = model.predict(X_pred, output_type="quantiles", quantiles=list(QUANTILES))
        out[f"{report.target}_low_p10"] = low
        out[f"{report.target}_high_p90"] = high
    else:
        model = TabPFNClassifier()
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_pred)
        out[f"{report.target}_predicted"] = model.classes_[proba.argmax(axis=1)]
        out[f"{report.target}_probability"] = proba.max(axis=1)
    return PredictionResult(table=out, task=report.task)
