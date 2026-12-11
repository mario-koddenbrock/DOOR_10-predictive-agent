"""Answer a lookup question by running the pandas code the router wrote."""

from __future__ import annotations

import pandas as pd


def run_lookup(df: pd.DataFrame, code: str) -> object:
    """Run router-written code on a copy of the table and return its `result`.

    The code comes from the LLM and runs with full Python `exec`. This is a local tool for a
    table you chose yourself, not a sandbox.
    """
    namespace: dict[str, object] = {"df": df.copy(), "pd": pd}
    exec(code, namespace)
    if "result" not in namespace:
        raise ValueError("lookup code did not set `result`")
    return namespace["result"]
