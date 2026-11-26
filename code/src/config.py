"""Single source of truth for paths, models and experiment constants."""

from pathlib import Path

# Paths (all relative to the code/ folder, wherever it is run from)
CODE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = CODE_DIR / "data"
RAW_FILE = DATA_DIR / "raw" / "All_Beauty.jsonl.gz"
DB_PATH = DATA_DIR / "reviews.duckdb"
REFERENCE_PATH = DATA_DIR / "labels" / "reference.parquet"
CONFIGS_DIR = CODE_DIR / "configs"
RESULTS_DIR = CODE_DIR / "results"
RUNS_CSV = RESULTS_DIR / "runs.csv"

# Data
N_ROWS = 100_000
SEED = 42

# Queries: an optional cheap SQL filter AND sentiment(text) = label.
# Configs refer to these by name, so every run of "Q2" means exactly the same thing.
QUERIES = {
    "Q1": {"filter": "rating <= 2", "label": "NEGATIVE"},  # correlated: model passes most rows
    "Q2": {"filter": "rating >= 4", "label": "NEGATIVE"},  # anti-correlated: model passes few rows
    "Q3": {"filter": None, "label": "NEGATIVE"},           # no cheap filter
}

# Models
SMALL_MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
LARGE_MODEL = "siebert/sentiment-roberta-large-english"
MAX_LENGTH = 256   # tokens; longer reviews are truncated so per-row cost is bounded
BATCH_SIZE = 64    # GPU mini-batch size for pipeline calls
