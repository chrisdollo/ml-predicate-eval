"""One-time labeling of every review by both models -> data/labels/reference.parquet.

The large model's label is the "truth" every experiment is graded against. The small
model's label and confidence are saved too, so Phase 4 can replay cascades offline.

Run from code/:
    uv run python scripts/make_reference_labels.py            # all 100K rows (GPU recommended)
    uv run python scripts/make_reference_labels.py --n 2000   # first 2000 ids, for local dev

Rows are ids 1..n. Because ids were assigned in random (hash) order, any prefix is
itself a random sample, so experiments with n_rows <= n can use this file.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # make `src` importable

import duckdb
import pandas as pd

from src.config import DB_PATH, N_ROWS, REFERENCE_PATH
from src.models import device_name, predict_large, predict_small, sync


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=N_ROWS, help="label ids 1..n")
    parser.add_argument("--chunk", type=int, default=2048, help="rows per progress step")
    args = parser.parse_args()

    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        df = con.execute("SELECT id, text FROM reviews WHERE id <= ? ORDER BY id", [args.n]).df()
    print(f"labeling {len(df):,} rows on {device_name()}")

    # Sort by length so each GPU batch holds similar-length texts (less padding = faster).
    # This only changes the processing order; results are re-sorted by id at the end.
    df = df.assign(_len=df["text"].str.len()).sort_values("_len", kind="stable")
    ids, texts = df["id"].tolist(), df["text"].tolist()

    small_labels, small_confs, large_labels = [], [], []
    t0 = time.perf_counter()
    for start in range(0, len(texts), args.chunk):
        batch = texts[start : start + args.chunk]
        labels, confs = predict_small(batch)
        small_labels += labels
        small_confs += confs
        large_labels += predict_large(batch)
        done = start + len(batch)
        elapsed = time.perf_counter() - t0
        eta = elapsed / done * (len(texts) - done)
        print(f"  {done:>7,}/{len(texts):,}  {done / elapsed:6.0f} rows/s  eta {eta / 60:5.1f} min", flush=True)
    sync()

    out = pd.DataFrame(
        {"id": ids, "large_label": large_labels, "small_label": small_labels, "small_conf": small_confs}
    ).sort_values("id", ignore_index=True)
    out["id"] = out["id"].astype("int32")

    REFERENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = REFERENCE_PATH.with_suffix(".tmp.parquet")
    out.to_parquet(tmp, index=False)
    tmp.replace(REFERENCE_PATH)  # atomic: a crash never leaves a half-written file

    agree = (out["large_label"] == out["small_label"]).mean()
    print(f"\nwrote {len(out):,} rows -> {REFERENCE_PATH}  ({(time.perf_counter() - t0) / 60:.1f} min)")
    print(f"small/large agreement: {agree:.1%}")
    print(out["large_label"].value_counts().to_string())


if __name__ == "__main__":
    main()
