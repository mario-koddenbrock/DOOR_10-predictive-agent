"""Write the three TabPFN upload files for the run-out question.

usage: python scripts/prepare_tabpfn_files.py [table.csv] [out_dir]

Defaults: data/workshop_inventory.csv and reports/tinsel/tabpfn_run/. The upload goes to the
TabPFN MCP server (prepare_train_set_upload, fit, prepare_test_set_upload, predict).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from tinsel.split import split_for_tabpfn

REPO = Path(__file__).resolve().parents[1]
TARGET = "units_sold"
FEATURES = ["week_start", "toy", "category", "unit_price_eur", "units_planned", "promo"]


def main(csv_path: Path, out_dir: Path) -> None:
    df = pd.read_csv(csv_path)
    x_train, y_train, x_test = split_for_tabpfn(df, TARGET, FEATURES)
    out_dir.mkdir(parents=True, exist_ok=True)
    x_train.to_csv(out_dir / "x_train.csv", index=False)
    y_train.to_csv(out_dir / "y_train.csv", index=False)
    x_test.to_csv(out_dir / "x_test.csv", index=False)
    print(f"fit rows: {len(x_train)}, predict rows: {len(x_test)}, features: {len(FEATURES)}")
    print(f"written to {out_dir}")


if __name__ == "__main__":
    csv = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "data" / "workshop_inventory.csv"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "reports" / "tinsel" / "tabpfn_run"
    main(csv, out)
