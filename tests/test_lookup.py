import pandas as pd
import pytest

from tinsel.lookup import run_lookup

TABLE = pd.DataFrame(
    {
        "week_start": ["2026-11-02", "2026-11-09", "2026-10-26"],
        "toy": ["wooden train set", "wooden train set", "wooden train set"],
        "units_planned": [15, 16, 9],
    }
)


def test_lookup_runs_code_and_returns_result():
    code = (
        "result = int(df[df['week_start'].str.startswith('2026-11')]['units_planned'].sum())"
    )
    assert run_lookup(TABLE, code) == 31


def test_lookup_does_not_change_the_table():
    run_lookup(TABLE, "df['units_planned'] = 0\nresult = 1")
    assert TABLE["units_planned"].tolist() == [15, 16, 9]


def test_code_without_result_is_an_error():
    with pytest.raises(ValueError, match="result"):
        run_lookup(TABLE, "x = 1")
