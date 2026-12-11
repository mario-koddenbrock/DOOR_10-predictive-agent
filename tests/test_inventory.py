import pandas as pd

from scripts.make_inventory import LAST_ACTUAL_WEEK, TOYS, build


def test_rows_cover_every_toy_every_week():
    df = build()
    assert df["toy"].nunique() == len(TOYS)
    assert len(df) == 8 * 52


def test_future_weeks_have_plan_but_no_sales():
    df = build()
    future = df[df["week_start"] > LAST_ACTUAL_WEEK.isoformat()]
    assert len(future["week_start"].unique()) == 3
    assert future["units_sold"].isna().all()
    assert future["stock_end_of_week"].isna().all()
    assert future["units_planned"].notna().all()


def test_actual_weeks_have_sales_and_consistent_stock():
    df = build()
    actual = df[df["week_start"] <= LAST_ACTUAL_WEEK.isoformat()].sort_values(["toy", "week_start"])
    assert actual["units_sold"].notna().all()
    assert (actual["units_sold"] >= 0).all()
    assert (actual["stock_end_of_week"] >= 0).all()


def test_same_seed_gives_same_table():
    pd.testing.assert_frame_equal(build(seed=1), build(seed=1))
