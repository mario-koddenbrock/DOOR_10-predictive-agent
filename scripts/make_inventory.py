"""Generate the synthetic workshop inventory CSV used by Tinsel.

One row per toy per week, 2026-01-05 to 2026-12-28. Weeks up to and including
2026-12-07 carry actual sales and end-of-week stock. The last three weeks are
future: units_sold and stock_end_of_week are blank, units_planned is known.

Run from the repo root:

    python scripts/make_inventory.py

The output is deterministic (fixed seed), so the same file is rebuilt each time.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2026
FIRST_WEEK = date(2026, 1, 5)
LAST_ACTUAL_WEEK = date(2026, 12, 7)
LAST_WEEK = date(2026, 12, 28)
OPENING_STOCK = 40
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "workshop_inventory.csv"

SCHEMA = """Column descriptions for workshop_inventory.csv (one row per toy per week):
- week_start: Monday of the week, ISO date (YYYY-MM-DD).
- toy: toy name.
- category: wooden, soft, games or music.
- unit_price_eur: price per unit in euro.
- units_planned: units the workshop planned to produce that week.
- promo: 1 if the week had a sales promotion, else 0.
- units_sold: units sold that week. This is the sales and demand quantity. Blank for future weeks.
- stock_end_of_week: units left in stock at the end of the week. Derived from production and
  sales. Blank for future weeks.

Forecasting rule: questions about running out of stock are answered by forecasting units_sold
(demand) and comparing it with the latest stock_end_of_week and the planned production. Stock is
not the forecast target, because it is derived and blank in the future rows.
"""


@dataclass(frozen=True)
class Toy:
    name: str
    category: str
    unit_price_eur: float
    base_weekly_demand: float


TOYS = [
    Toy("wooden train set", "wooden", 39.90, 14),
    Toy("rocking horse", "wooden", 89.00, 3),
    Toy("spinning top", "wooden", 6.50, 30),
    Toy("plush bear", "soft", 24.50, 18),
    Toy("glitter unicorn", "soft", 19.90, 15),
    Toy("jigsaw puzzle 1000 pieces", "games", 16.90, 9),
    Toy("building blocks 100 pieces", "games", 34.00, 12),
    Toy("toy drum", "music", 27.00, 7),
]


def weeks() -> list[date]:
    out = []
    week = FIRST_WEEK
    while week <= LAST_WEEK:
        out.append(week)
        week += timedelta(days=7)
    return out


def seasonal_factor(week: date) -> float:
    """Christmas peak in weeks 50 and 51, a smaller November bump, a summer dip."""
    week_of_year = week.isocalendar().week
    christmas = 1.8 * np.exp(-(((week_of_year - 50.5) / 2.5) ** 2))
    november = 0.4 * np.exp(-(((week_of_year - 47) / 1.5) ** 2))
    summer = -0.25 * np.exp(-(((week_of_year - 30) / 4) ** 2))
    return 1.0 + christmas + november + summer


def is_promo(week: date) -> int:
    """Black Friday week and the week before Christmas Eve sales."""
    return int(week.isocalendar().week in (47, 51))


def build(seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for toy in TOYS:
        stock = OPENING_STOCK
        for week in weeks():
            promo = is_promo(week)
            planned = int(round(toy.base_weekly_demand * seasonal_factor(week) * 1.1))
            is_future = week > LAST_ACTUAL_WEEK
            if is_future:
                rows.append(
                    {
                        "week_start": week.isoformat(),
                        "toy": toy.name,
                        "category": toy.category,
                        "unit_price_eur": toy.unit_price_eur,
                        "units_planned": planned,
                        "promo": promo,
                        "units_sold": None,
                        "stock_end_of_week": None,
                    }
                )
                continue
            demand = (
                toy.base_weekly_demand
                * seasonal_factor(week)
                * (1.5 if promo else 1.0)
                * rng.lognormal(mean=0.0, sigma=0.15)
            )
            # Higher price, lower demand.
            demand *= (39.90 / toy.unit_price_eur) ** 0.4
            produced = planned
            available = stock + produced
            sold = min(int(round(demand)), available)
            stock = available - sold
            rows.append(
                {
                    "week_start": week.isoformat(),
                    "toy": toy.name,
                    "category": toy.category,
                    "unit_price_eur": toy.unit_price_eur,
                    "units_planned": planned,
                    "promo": promo,
                    "units_sold": sold,
                    "stock_end_of_week": stock,
                }
            )
    df = pd.DataFrame(rows)
    for col in ("units_sold", "stock_end_of_week"):
        df[col] = df[col].astype("Int64")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    df = build()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    schema_path = args.out.with_suffix(".schema.txt")
    schema_path.write_text(SCHEMA)

    actual = df["units_sold"].notna()
    print(f"wrote {len(df)} rows to {args.out} and {schema_path.name}", flush=True)
    print(f"  actual weeks: {df.loc[actual, 'week_start'].nunique()}", flush=True)
    print(f"  future weeks: {df.loc[~actual, 'week_start'].nunique()}", flush=True)
    print(f"  toys: {df['toy'].nunique()}", flush=True)
    print(f"  stock-outs in actual weeks: {int((df.loc[actual, 'stock_end_of_week'] == 0).sum())}", flush=True)


if __name__ == "__main__":
    main()
