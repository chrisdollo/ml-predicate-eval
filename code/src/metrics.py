"""Grade a query's returned ids against the reference (large-model) labels."""

from pathlib import Path

import duckdb


def prf1(returned: set[int], truth: set[int]) -> dict[str, float]:
    """Precision, recall and F1 of returned ids vs. true ids.

    Edge cases: returning nothing has precision 1.0 (nothing wrong was returned);
    an empty truth set has recall 1.0 (nothing was missed).
    """
    tp = len(returned & truth)
    precision = tp / len(returned) if returned else 1.0
    recall = tp / len(truth) if truth else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def true_ids(
    con: duckdb.DuckDBPyConnection, query: dict, n_rows: int, reference_path: Path
) -> set[int]:
    """Ids where the query is true if the large model's label is used as the predicate."""
    covered = con.execute(
        "SELECT count(*) FROM read_parquet(?) WHERE id <= ?", [str(reference_path), n_rows]
    ).fetchall()[0][0]
    if covered < n_rows:
        raise ValueError(
            f"{reference_path.name} covers {covered:,} of ids 1..{n_rows:,}; "
            f"run scripts/make_reference_labels.py --n {n_rows}"
        )
    cheap = f"AND {query['filter']}" if query["filter"] else ""
    rows = con.execute(
        f"""
        SELECT r.id FROM reviews r JOIN read_parquet(?) ref USING (id)
        WHERE r.id <= ? {cheap} AND ref.large_label = ?
        """,
        [str(reference_path), n_rows, query["label"]],
    ).fetchall()
    return {r[0] for r in rows}
