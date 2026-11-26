"""Raw Amazon reviews file -> seeded 100K-row sample -> table `reviews` in reviews.duckdb.

Run from code/:  uv run python -m src.load_data
"""

import duckdb

from src.config import DB_PATH, N_ROWS, RAW_FILE, SEED


def load_reviews(n_rows: int = N_ROWS, seed: int = SEED) -> int:
    """Build the `reviews` table and return its row count.

    Sampling is deterministic: rows are ordered by a seeded hash of their content
    and the first n_rows are kept. Unlike USING SAMPLE ... REPEATABLE, this gives
    the same rows regardless of thread count or file read order.
    """
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Missing {RAW_FILE}; see docs/PLAN.tex, Phase 1.")

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(DB_PATH)) as con:
        con.execute(
            """
            CREATE OR REPLACE TABLE reviews AS
            WITH src AS (
                SELECT CAST(rating AS TINYINT) AS rating, title, text,
                       hash(concat_ws('|', user_id, asin, timestamp, text, $seed)) AS k
                FROM read_json_auto($path)
                WHERE text IS NOT NULL AND length(trim(text)) > 0
            ),
            sample AS (SELECT * FROM src ORDER BY k LIMIT $n)
            SELECT CAST(row_number() OVER (ORDER BY k) AS INTEGER) AS id, rating, title, text
            FROM sample
            ORDER BY id
            """,
            {"path": str(RAW_FILE), "seed": seed, "n": n_rows},
        )
        return con.execute("SELECT count(*) FROM reviews").fetchall()[0][0]


if __name__ == "__main__":
    n = load_reviews()
    print(f"reviews: {n:,} rows -> {DB_PATH}")
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        print(con.sql("SELECT rating, count(*) AS n FROM reviews GROUP BY rating ORDER BY rating"))
