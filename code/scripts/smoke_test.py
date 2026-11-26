"""End-to-end check: SQL in DuckDB calls the small model as a native UDF.

Run from code/:  uv run python scripts/smoke_test.py [--n 100]
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # make `src` importable

import duckdb
import pandas as pd

from src.config import DB_PATH, N_ROWS
from src.models import get_device, predict_small

calls = 0


def sentiment(text: str) -> str:
    """Native UDF: DuckDB calls this once per row."""
    global calls
    calls += 1
    return predict_small([text])[0][0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100, help="rows to score")
    n = parser.parse_args().n

    con = duckdb.connect(str(DB_PATH), read_only=True)
    total = con.execute("SELECT count(*) FROM reviews").fetchall()[0][0]
    print(f"reviews table: {total:,} rows (expected {N_ROWS:,})")

    con.create_function("sentiment", sentiment, ["VARCHAR"], "VARCHAR")
    predict_small(["warm-up"])  # load the model before timing

    t0 = time.perf_counter()
    df = con.execute(
        """
        SELECT id, rating, sentiment(text) AS label, left(text, 70) AS text
        FROM (SELECT * FROM reviews ORDER BY id LIMIT ?)
        """,
        [n],
    ).df()
    elapsed = time.perf_counter() - t0

    with pd.option_context("display.max_rows", None, "display.width", 140):
        print(df.to_string(index=False))
    print(f"\n{len(df)} rows, {calls} UDF calls, {elapsed:.2f}s on {get_device()}")
    print(df.groupby("rating")["label"].value_counts().unstack(fill_value=0))

    assert len(df) == n and calls == n, "expected one UDF call per row"
    assert total == N_ROWS, f"reviews has {total} rows, expected {N_ROWS}"
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
