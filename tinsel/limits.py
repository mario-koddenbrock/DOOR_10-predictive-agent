"""Row, column and class limits for the TabPFN model the client will use."""

from __future__ import annotations

from dataclasses import dataclass

from tabpfn_client.constants import MIN_TRAIN_ROWS
from tabpfn_client.client import ServiceClient
from tabpfn_client.service_wrapper import UserAuthenticationClient


@dataclass(frozen=True)
class FitLimits:
    min_train_rows: int
    max_train_rows: int
    max_cols: int
    max_classes: int


def live_limits() -> FitLimits:
    """Read the limits of the default model from the TabPFN server. Needs a token."""
    # get_settings() sends no auth header until the token is validated, so do that first.
    valid, _ = UserAuthenticationClient.try_reuse_existing_token()
    if not valid:
        raise RuntimeError("no valid TabPFN token: set TABPFN_TOKEN or log in first")
    settings = ServiceClient.get_settings()
    if settings is None:
        raise RuntimeError("TabPFN settings are unavailable; set TABPFN_TOKEN or log in first")
    limit = settings.model_limits[settings.default_model_version]
    return FitLimits(
        min_train_rows=MIN_TRAIN_ROWS,
        max_train_rows=limit.train_set_max_rows,
        max_cols=limit.max_cols,
        max_classes=limit.max_classes,
    )
