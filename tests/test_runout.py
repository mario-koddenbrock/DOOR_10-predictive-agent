import pandas as pd
import pytest

from tinsel.runout import attach_forecast, project_runout, runout_summary

STOCK = pd.DataFrame({"toy": ["drum", "horse"], "week_start": ["2026-12-07"] * 2,
                      "stock_end_of_week": [9.0, 87.0]})
FUTURE = pd.DataFrame(
    {
        "toy": ["drum", "drum", "drum", "horse", "horse", "horse"],
        "week_start": ["2026-12-14", "2026-12-21", "2026-12-28"] * 2,
        "units_planned": [21, 17, 13, 9, 7, 5],
        "units_sold_predicted": [24.0, 19.0, 15.0, 8.0, 6.0, 4.0],
    }
)


def run(stock=STOCK, future=FUTURE):
    return project_runout(stock, future, "toy", "stock_end_of_week", "week_start",
                          "units_planned", "units_sold_predicted")


def test_projection_adds_planned_and_subtracts_forecast_each_week():
    p = run()
    drum = p[p["toy"] == "drum"].reset_index(drop=True)
    # 9 + 21 - 24 = 6;  6 + 17 - 19 = 4;  4 + 13 - 15 = 2
    assert drum["stock_end"].tolist() == [6.0, 4.0, 2.0]
    assert drum["stock_start"].tolist() == [9.0, 6.0, 4.0]


def test_first_run_out_week_is_the_first_negative_week():
    tight = FUTURE.copy()
    tight.loc[tight["toy"] == "drum", "units_sold_predicted"] = [30.0, 19.0, 15.0]
    p = run(future=tight)
    drum = p[p["toy"] == "drum"].reset_index(drop=True)
    # 9 + 21 - 30 = 0 (not below zero); 0 + 17 - 19 = -2 -> first run-out week 2026-12-21
    assert drum["stock_end"].tolist() == [0.0, -2.0, -4.0]
    assert drum["first_run_out_week"].iloc[0] == "2026-12-21"


def test_group_that_never_runs_out_has_no_run_out_week():
    p = run()
    horse = p[p["toy"] == "horse"]
    assert horse["first_run_out_week"].isna().all()


def test_changing_the_latest_stock_changes_the_run_out():
    low = STOCK.assign(stock_end_of_week=[1.0, 87.0])
    base = run()
    changed = run(stock=low)
    assert base.loc[base["toy"] == "drum", "stock_end"].iloc[0] == 6.0
    assert changed.loc[changed["toy"] == "drum", "stock_end"].iloc[0] == -2.0
    assert changed.loc[changed["toy"] == "drum", "first_run_out_week"].iloc[0] == "2026-12-14"


def test_summary_has_lowest_stock_and_run_out_week_per_group():
    s = runout_summary(run(), "toy", "week_start").set_index("toy")
    assert s.loc["drum", "lowest_stock_end"] == 2.0
    assert pd.isna(s.loc["horse", "first_run_out_week"])


def test_attach_forecast_pairs_blank_target_rows_in_file_order():
    table = pd.DataFrame(
        {
            "toy": ["drum", "drum", "drum", "horse"],
            "week_start": ["2026-12-07", "2026-12-14", "2026-12-21", "2026-12-14"],
            "units_sold": [20.0, None, None, None],
        }
    )
    future = attach_forecast(table, "units_sold", "units_sold_predicted", [24, 19.5, 8])
    assert future[["toy", "week_start"]].values.tolist() == [
        ["drum", "2026-12-14"], ["drum", "2026-12-21"], ["horse", "2026-12-14"]]
    assert future["units_sold_predicted"].tolist() == [24.0, 19.5, 8.0]


def test_attach_forecast_refuses_a_count_mismatch():
    table = pd.DataFrame({"toy": ["drum", "drum"], "units_sold": [None, None]})
    with pytest.raises(ValueError, match="2 rows to predict, 1 predictions"):
        attach_forecast(table, "units_sold", "units_sold_predicted", [5.0])
