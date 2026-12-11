"""Command line: python -m tinsel --csv data/workshop_inventory.csv "question"."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from tinsel.agent import answer

def main() -> None:
    parser = argparse.ArgumentParser(description="Ask one question about one CSV table.")
    parser.add_argument("question")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument(
        "--schema",
        type=Path,
        default=None,
        help="column descriptions; defaults to <csv stem>.schema.txt next to the CSV if it exists",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    schema_path = args.schema or args.csv.with_suffix(".schema.txt")
    schema = schema_path.read_text() if schema_path.exists() else None
    result = answer(args.question, df, schema=schema)

    print(f"route: {result.route}", flush=True)
    print(f"reason: {result.reason}", flush=True)
    if result.code:
        print(f"code:\n{result.code}", flush=True)
    if result.report:
        print(
            f"fit: task={result.report.task} target={result.report.target} "
            f"train={result.report.n_train} predict={result.report.n_predict} "
            f"features={len(result.report.features)}",
            flush=True,
        )
    if result.table is not None:
        print(result.table.to_string(index=False), flush=True)
    print(f"answer: {result.text}", flush=True)


if __name__ == "__main__":
    main()
