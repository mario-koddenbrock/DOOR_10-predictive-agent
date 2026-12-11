import pandas as pd

from tinsel.stock import latest_stock


def test_latest_recorded_stock_per_toy_ignores_blank_future_rows():
    df = pd.DataFrame(
        {
            "week_start": ["2026-12-07", "2026-11-30", "2026-12-14", "2026-12-07"],
            "toy": ["drum", "drum", "drum", "horse"],
            "stock_end_of_week": [9, 4, None, 87],
        }
    )
    out = latest_stock(df, "toy", "stock_end_of_week", "week_start")
    got = dict(zip(out["toy"], out["stock_end_of_week"]))
    assert got == {"drum": 9, "horse": 87}
