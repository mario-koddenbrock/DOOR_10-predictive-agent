"""Check that a prediction request fits TabPFN before anything is uploaded."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from tinsel.limits import FitLimits

# A numeric target with more distinct values than this is regression; otherwise classification.
REGRESSION_MIN_UNIQUE = 11


@dataclass
class FitReport:
    target: str
    task: str | None = None
    features: list[str] = field(default_factory=list)
    dropped: dict[str, str] = field(default_factory=dict)
    n_train: int = 0
    n_predict: int = 0
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def check_fit(df: pd.DataFrame, target: str, limits: FitLimits) -> FitReport:
    report = FitReport(target=target)
    if target not in df.columns:
        report.problems.append(f"target column {target!r} is not in the table")
        return report

    known = df[target].notna()
    report.n_train = int(known.sum())
    report.n_predict = int((~known).sum())
    if report.n_predict == 0:
        report.problems.append("no rows to predict: every target value is filled")
    if report.n_train < limits.min_train_rows:
        report.problems.append(
            f"{report.n_train} rows with known {target!r}; at least {limits.min_train_rows} needed"
        )
    if report.n_train > limits.max_train_rows:
        report.problems.append(
            f"{report.n_train} training rows exceed the model limit of {limits.max_train_rows}"
        )

    for col in df.columns:
        if col == target:
            continue
        if df[col].isna().all():
            report.dropped[col] = "empty column"
        elif report.n_predict and df.loc[~known, col].isna().any():
            report.dropped[col] = "blank on the rows to predict"
        else:
            report.features.append(col)
    if not report.features:
        report.problems.append("no usable feature columns")
    if len(report.features) > limits.max_cols:
        report.problems.append(
            f"{len(report.features)} feature columns exceed the model limit of {limits.max_cols}"
        )

    y = df.loc[known, target]
    numeric = pd.api.types.is_numeric_dtype(y)
    if numeric and y.nunique() >= REGRESSION_MIN_UNIQUE:
        report.task = "regression"
    else:
        report.task = "classification"
        if y.nunique() < 2:
            report.problems.append(f"target {target!r} has one distinct value; nothing to learn")
        if y.nunique() > limits.max_classes:
            report.problems.append(
                f"{y.nunique()} classes exceed the model limit of {limits.max_classes}"
            )
    return report
