# Project Plan: Phases and Architecture

Each phase builds on the one before it. Times assume about 4–5 focused hours per day and a free Colab T4 GPU (or the UMD cluster).

| Phase | Headline | Time |
|---|---|---|
| 1 | Set up the engine, the data and the two models | 4–6 h |
| 2 | Measure the baseline and save reference labels | 6–8 h |
| 3 | Add the exact strategies: ordering, caching, batching | 8–10 h |
| 4 | Add the approximate strategies: cascade + sample-based planner + sweeps | 10–12 h |
| 5 | Analyze the results and write the final report | 12–16 h |
| | **Total** | **~40–52 h (about 2 weeks part-time; due Dec 14)** |

Read the cheat sheet at the bottom of this file before Phase 1.

**Repo layout rule:** `README.md`, `docs/` and `.gitignore` live at the repo root. **Everything else** (the uv project, `src/`, `scripts/`, `configs/`, `tests/`, `data/`, `results/`) lives under `code/`. All code paths in this plan (e.g. `data/reviews.duckdb`, `scripts/smoke_test.py`) are relative to `code/`, and every command is run from inside `code/` with `uv run ...`. The LaTeX paper (`report/`) is the one exception and sits at the root, next to `docs/`.

**Environment (uv):** `code/pyproject.toml` lists the dependencies and `code/uv.lock` pins every version. `code/requirements.txt` is exported from the lock (`uv export --no-hashes --no-dev --no-emit-project -o requirements.txt`) so Colab can `pip install -r requirements.txt`. Re-export it whenever you `uv add` something.

---

## Phase 1: Set up the engine, the data and the two models (4–6 h)

**Goal:** SQL in DuckDB can call a sentiment model on a real review table.

**Process**
1. ✅ Create the uv project in `code/` (Python 3.12, `uv init --bare` + `uv add duckdb pyarrow transformers torch scikit-learn pandas pyyaml matplotlib`). Versions are pinned in `uv.lock` and exported to `requirements.txt` (duckdb 2.0.1, torch 2.15.0, transformers 5.24.0, pyarrow 26.0.1, pandas 3.1.1, scikit-learn 1.9.1).
2. ✅ Download one Amazon Reviews 2023 category file: **`All_Beauty`** → `code/data/raw/All_Beauty.jsonl.gz` (94 MB, 701,528 reviews, 701,421 with non-empty text). URL: `https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/All_Beauty.jsonl.gz`. The file has no `id` column (fields: `rating, title, text, images, asin, parent_asin, user_id, timestamp, helpful_vote, verified_purchase`), so `id` is generated with `row_number()`.
3. `src/load_data.py`: read the file with DuckDB `read_json`. Keep `id, rating, title, text`. Drop empty texts. Take a **seeded** random sample of 100K rows. Save it as table `reviews` in `data/reviews.duckdb`.
4. `src/models.py`: load both models with the Hugging Face `pipeline`, using `truncation=True` and `max_length=256`. Expose two functions: `predict_small(texts) -> (labels, confidences)` and `predict_large(texts) -> labels`.
5. `scripts/smoke_test.py`: register the small model as a native UDF and run the query on 100 rows.

**Setup required:** uv + Python 3.12 (`cd code && uv sync` recreates `.venv`), about 5 GB of disk for the data and models. Develop locally (Apple MPS or CPU works for the smoke test); use a GPU runtime for timed runs (Colab: Runtime → change runtime type → T4, then `pip install -r requirements.txt`).

**Concepts to understand**
- **DuckDB is in-process:** the database runs inside your Python program. There's no server, and `duckdb.connect("file.duckdb")` is the whole setup.
- **Python UDF:** a Python function registered with `create_function` that SQL can call like a built-in.
- **HF pipeline:** wraps the tokenizer, the model and the output labels in one call. It returns `{'label': 'NEGATIVE', 'score': 0.98}` per text.
- **Truncation:** long reviews are cut to 256 tokens, so the cost per row is bounded.
- **Seeded sampling:** the same seed gives the same 100K rows, so every run is comparable.

**Done when:** `smoke_test.py` prints 100 rows with model labels, and `reviews` has 100K rows.

```
project/
├── README.md                   # one-page project overview (problem, RQs, positioning)
├── .gitignore                  # keeps code/data/, code/.venv, model caches and large outputs out of git
├── docs/
│   ├── PLAN.md                 # this file: phases, concepts and folder layout
│   ├── REFERENCES.md           # papers, datasets, models and tool docs with links
│   └── PROGRESS_CHECK_PROMPT.md  # prompt for Claude Code to audit progress and repo hygiene
└── code/                       # all code + data; run everything from here with `uv run`
    ├── pyproject.toml          # ✅ uv project: dependencies
    ├── uv.lock                 # ✅ exact pinned versions (source of truth)
    ├── requirements.txt        # ✅ exported from uv.lock, for Colab `pip install -r`
    ├── .venv/                  # ✅ (git-ignored) uv virtual environment
    ├── data/                   # (git-ignored) everything downloaded or generated
    │   ├── raw/
    │   │   └── All_Beauty.jsonl.gz   # ✅ original review file, never modified
    │   └── reviews.duckdb      # DuckDB database holding the 100K-row `reviews` table
    ├── src/
    │   ├── __init__.py         # makes src importable as a package
    │   ├── config.py           # one place for paths, model names, N rows, seed, batch size
    │   ├── load_data.py        # raw file -> cleaned, seeded sample -> reviews.duckdb
    │   └── models.py           # loads the small/large models; predict_small / predict_large
    └── scripts/
        └── smoke_test.py       # end-to-end check: SQL calls the model on 100 rows
```

---

## Phase 2: Measure the baseline and save reference labels (6–8 h)

**Goal:** a measurement harness, the naive baseline numbers, and a saved "answer key."

**Process**
1. `scripts/make_reference_labels.py`: run **both** models, batched, on all 100K rows **once**. Save `id, large_label, small_label, small_conf` to `data/labels/reference.parquet`. This is the most expensive step of the project, so it's done only once (~10–15 min on a T4).
2. `src/udf.py`: wrap each model as a DuckDB UDF that counts its calls and the time spent inside it.
3. `src/metrics.py`: compare a query's returned ids with the ids where the reference says the predicate is true. Compute precision, recall and F1.
4. `src/runner.py`: takes one config (query, strategy settings), opens the database, registers the UDFs, runs the query, and appends one row to `results/runs.csv`.
5. `configs/baseline.yaml` + run it 3 times: native UDF, small model on every row (forced with the `LIMIT` subquery from the cheat sheet, because DuckDB would otherwise apply the cheap filter first).

**Setup required:** none beyond Phase 1.

**Concepts to understand**
- **Reference labels:** we treat the large model's answer as "truth." Accuracy means agreement with the large model, not with humans.
- **Instrumenting a UDF:** a call counter plus a timer inside the wrapper. It's the only way to see what the engine actually did, because `EXPLAIN` does not show UDF costs.
- **GPU timing:** GPU calls run asynchronously, so call `torch.cuda.synchronize()` before stopping the timer. Do one warm-up run before timing, because the first call loads CUDA kernels.
- **Precision / recall / F1:** precision is how many returned rows were right. Recall is how many of the right rows were returned. F1 combines the two.
- **Repeats + median:** run each config 3× and report the median, because timings are noisy.

**Done when:** `reference.parquet` exists, and `runs.csv` has 3 baseline rows with F1 = 1.0 when the large model is the predicate.

```
project/
├── README.md, .gitignore, docs/      # (from Phase 1)
└── code/
    ├── pyproject.toml, uv.lock, requirements.txt   # (from Phase 1; `uv add pytest --dev`)
    ├── configs/                      # [+] one YAML file per experiment, so runs are declared, not hard-coded
    │   └── baseline.yaml             # [+] naive plan: model on every row, row-at-a-time
    ├── data/
    │   ├── raw/, reviews.duckdb      # (from Phase 1)
    │   └── labels/
    │       └── reference.parquet     # [+] answer key: large label + small label/confidence per row
    ├── results/
    │   └── runs.csv                  # [+] append-only log: one row per run with all metrics
    ├── src/
    │   ├── config.py, load_data.py, models.py   # (from Phase 1)
    │   ├── udf.py                    # [+] model -> DuckDB UDF wrappers with call counter + timer
    │   ├── metrics.py                # [+] precision / recall / F1 vs reference labels
    │   └── runner.py                 # [+] runs one config end to end and logs it to runs.csv
    ├── scripts/
    │   ├── smoke_test.py             # (from Phase 1)
    │   └── make_reference_labels.py  # [+] one-time batched labeling of all rows by both models
    └── tests/
        └── test_metrics.py           # [+] checks F1 math on tiny hand-made examples
```

**`runs.csv` columns:** `run_id, timestamp, git_commit, query, config, n_rows, repeat, wall_s, model_s, small_calls, large_calls, cache_hits, batch_size, threshold, precision, recall, f1, gpu`

---

## Phase 3: Add the exact strategies: ordering, caching, batching (8–10 h)

**Goal:** three toggles that give the **same answer** as the baseline, faster. Each is measured alone and in combination.

**Process**
1. **Ordering** (`src/strategies/ordering.py`): compare "model first" with "cheap filter first." In a quick test on DuckDB 2.0.1, DuckDB already ran the cheap filter first whichever way the `AND` was written: the UDF was called only on rows with `rating >= 4`. So the naive "model first" plan has to be **forced**. In the same test, even a `MATERIALIZED` CTE still got the filter pushed into it. What worked was wrapping the scored table in a subquery with a huge `LIMIT`, which blocks filter pushdown (see the cheat sheet). Verify both plans with the call counter. This behavior is itself worth a sentence in the report.
2. **Caching** (`src/strategies/caching.py`): a dict from text (or a hash of it) to label in front of the model. Log cache hits. Measure the duplicate rate of the texts first, because short Amazon reviews ("Great product!") repeat.
3. **Batching** (`src/strategies/batching.py`): register the UDF with `type='arrow'`. DuckDB then passes up to 2048 rows per call, and the wrapper sends them to the GPU in mini-batches (try 32/64/128).
4. Configs for each strategy alone plus `combos.yaml` (all 2^3 = 8 on/off combinations). `scripts/run_experiments.py` runs every config × 3 repeats.
5. `tests/test_strategies.py`: every exact strategy must return **exactly** the baseline's ids on a 2K-row sample.

**Setup required:** none.

**Concepts to understand**
- **Predicate ordering rule:** for filters with cost `c` and selectivity `s`, run them in increasing order of `c / (1 − s)` (Hellerstein's rank). A cheap filter that removes many rows goes first.
- **How DuckDB evaluates `AND`:** it filters in vectors of up to 2048 rows, and a later predicate only sees rows that passed the earlier ones. DuckDB reorders predicates and pushes filters down by itself, so cheap ones run before function calls. That's why the "bad" plan must be forced, and why you verify with the call counter instead of assuming. `LIMIT` blocks pushdown because filtering before a limit would change which rows the limit keeps. This connects to the CTE inlining vs. materialization questions in Assignment 1.
- **Memoization / cache hit rate:** the saving equals the fraction of repeated inputs. With no duplicates, caching only adds hashing overhead.
- **Batching:** a GPU processes 64 rows in almost the same time as 1, so per-row overhead is amortized. A native UDF gets one row per call. An Arrow UDF gets a whole vector.
- **Exact vs approximate:** these three strategies must not change the answer. That's what the test checks.

**Done when:** all 8 combos are in `runs.csv`, the tests pass, and you can say which strategy gives the biggest gain. Expect batching to give the biggest single gain.

```
project/
├── README.md, .gitignore, docs/      # (from earlier phases)
└── code/
    ├── pyproject.toml, uv.lock, requirements.txt, data/   # (from earlier phases)
    ├── configs/
    │   ├── baseline.yaml             # (from Phase 2)
    │   ├── ordering.yaml             # [+] cheap filter first, native UDF
    │   ├── caching.yaml              # [+] memoized UDF, logs cache hits
    │   ├── batching.yaml             # [+] Arrow UDF + GPU mini-batch size sweep
    │   └── combos.yaml               # [+] all 8 on/off combinations of the three strategies
    ├── results/
    │   └── runs.csv                  # (grows: ~24+ new rows)
    ├── src/
    │   ├── config.py, load_data.py, models.py, udf.py, metrics.py, runner.py   # (from earlier)
    │   └── strategies/
    │       ├── __init__.py           # [+] registry: strategy name -> function the runner calls
    │       ├── ordering.py           # [+] builds the SQL so the cheap filter runs before the UDF
    │       ├── caching.py            # [+] text -> label memo layer in front of any model
    │       └── batching.py           # [+] Arrow UDF that sends vectors to the GPU in mini-batches
    ├── scripts/
    │   ├── smoke_test.py, make_reference_labels.py   # (from earlier)
    │   └── run_experiments.py        # [+] runs a list of configs × N repeats, writes to runs.csv
    └── tests/
        ├── test_metrics.py           # (from Phase 2)
        └── test_strategies.py        # [+] exact strategies must return exactly the baseline's ids
```

---

## Phase 4: Add the approximate strategies: cascade, planner and sweeps (10–12 h)

**Goal:** trade accuracy for speed in a controlled way, and let a rule choose the plan.

**Process**
1. **Cascade** (`src/strategies/cascade.py`): the small model scores every row that reaches the model. If its confidence ≥ `t_high`, keep its label. Otherwise send the row to the large model. Use one threshold (or two: accept-negative / accept-positive).
2. **Offline threshold sweep** (`scripts/sweep_thresholds.py`): `reference.parquet` already has the small model's confidence and the large model's label for every row, so you can replay 50 thresholds in seconds without the GPU. Output: large-model calls vs F1 for each threshold.
3. Run 3–4 thresholds from the sweep **for real** in DuckDB, to confirm that the replayed numbers match measured time.
4. **Planner** (`src/planner.py`): on a 5% seeded sample, measure per-row cost (small and large, batched), the selectivity of the cheap filter and of the model predicate, the duplicate rate, and the fraction of uncertain rows at each threshold. Plug these into a simple cost formula for each candidate plan, and pick the cheapest one that meets a target F1 (e.g. ≥ 0.95). Report the **regret** of its pick: chosen time / best measured time.
5. **Selectivity and correlation sweep** (`configs/selectivity_sweep.yaml`): three queries:
   - Q1 `rating <= 2 AND neg`: correlated, the model passes most rows
   - Q2 `rating >= 4 AND neg`: anti-correlated, the model passes few rows
   - Q3 `neg` only: no cheap filter

   Run the main strategies on each.

**Setup required:** none.

**Concepts to understand**
- **Confidence score:** the model's softmax probability for its chosen label. A high score usually means it's right, but not always. A small model can be confidently wrong.
- **Cascade trade-off curve:** lower threshold → fewer large-model calls → lower F1. The plot of calls vs F1 is the main result for RQ2.
- **Offline replay:** with saved scores, an experiment becomes a pandas computation. Measure for real only to validate.
- **Sample-based estimation:** estimate selectivity and cost from 5% of the data and assume the rest looks the same. It fails on skewed data (Larch's point).
- **Cost model:** e.g. `time ≈ N · s_filter · (1 − dup) · (c_small + u · c_large) / batch_speedup`. It's only a rough formula, and testing it is part of the experiment.
- **Independence assumption:** classic optimizers multiply selectivities as if predicates were independent. Rating and sentiment are strongly correlated, so that estimate is wrong, the same as the join misestimation exercise in Assignment 1.

**Done when:** the threshold-sweep CSV and a measured cascade row exist, the planner picks a plan for Q1–Q3 with regret reported, and the selectivity-sweep rows are in `runs.csv`.

```
project/
├── README.md, .gitignore, docs/      # (from earlier phases)
└── code/
    ├── pyproject.toml, uv.lock, requirements.txt, data/, tests/   # (from earlier phases)
    ├── configs/
    │   ├── baseline.yaml, ordering.yaml, caching.yaml, batching.yaml, combos.yaml   # (from earlier)
    │   ├── cascade.yaml              # [+] 3–4 real cascade runs at thresholds picked from the sweep
    │   ├── planner.yaml              # [+] sample fraction, target F1, candidate plans
    │   └── selectivity_sweep.yaml    # [+] Q1/Q2/Q3 × main strategies
    ├── results/
    │   ├── runs.csv                  # (grows)
    │   ├── threshold_sweep.csv       # [+] offline replay: threshold -> large calls, precision, recall, F1
    │   └── planner_choices.csv       # [+] per query: estimated costs, chosen plan, true best, regret
    ├── src/
    │   ├── (earlier files)           # config, load_data, models, udf, metrics, runner
    │   ├── planner.py                # [+] sample -> cost/selectivity estimates -> chosen plan
    │   └── strategies/
    │       ├── ordering.py, caching.py, batching.py   # (from Phase 3)
    │       └── cascade.py            # [+] small model first; low-confidence rows go to the large model
    └── scripts/
        ├── (earlier scripts)         # smoke_test, make_reference_labels, run_experiments
        └── sweep_thresholds.py       # [+] replays saved scores at many thresholds, no GPU needed
```

---

## Phase 5: Analyze the results and write the final report (12–16 h)

**Goal:** turn `runs.csv` into figures and a 10–15 page research-paper report.

**Process**
1. `scripts/make_figures.py`: one figure per research question. Read only from `results/`, never hand-copy numbers.
   - RQ1: speedup bars per strategy and per combo
   - RQ2: large-model calls vs F1 curve
   - RQ3: planner regret table
   - RQ4: speedup per query (Q1–Q3)
2. `report/`: LaTeX paper. Sections: Introduction, Background, Related Work (from the survey + iPDB, Cortex AISQL), System/Method, Experimental Setup, Results (one subsection per RQ), Discussion and Threats to Validity, Conclusion.
3. Run `docs/PROGRESS_CHECK_PROMPT.md` in Claude Code. Fix what it flags and clean up the repo.
4. Final pass: every number in the report should trace back to a row in `results/`.

**Setup required:** LaTeX (Overleaf or local), matplotlib.

**Concepts to understand**
- **Threats to validity:** the reference = large model (not humans), one dataset, one GPU type, small N, and Colab timing noise. Say so in the report.
- **Experiment → claim mapping:** each claim in the paper cites one figure or table, and each figure answers one RQ.

**Done when:** the report compiles, the figures regenerate from one command, and the repo passes the progress check.

```
project/
├── README.md, .gitignore, docs/      # (from earlier phases)
├── code/
│   ├── pyproject.toml, uv.lock, requirements.txt, configs/, data/, src/, tests/   # (from earlier phases)
│   ├── results/
│   │   ├── runs.csv, threshold_sweep.csv, planner_choices.csv   # (from earlier)
│   │   └── figures/                  # [+] generated PNG/PDF figures, one per RQ (never edited by hand)
│   └── scripts/
│       ├── (earlier scripts)
│       └── make_figures.py           # [+] results/*.csv -> results/figures/*, the only plotting code
└── report/
    ├── main.tex                      # [+] the final 10–15 page paper
    ├── refs.bib                      # [+] BibTeX for every cited paper (from docs/REFERENCES.md)
    └── figures/                      # [+] copies or links of code/results/figures used in the paper
```

---

## Cheat sheet (read before Phase 1)

### DuckDB (Python)
```python
import duckdb
con = duckdb.connect("data/reviews.duckdb")          # file-backed DB (":memory:" for scratch)
con.sql("SELECT count(*) FROM reviews").fetchall()   # run SQL -> list of tuples
df  = con.sql("SELECT * FROM reviews LIMIT 5").df()  # -> pandas DataFrame
con.execute("SELECT * FROM reviews WHERE rating >= ?", [4])   # parameters

# load raw JSON lines (gzip OK) straight into a table, seeded sample
con.sql("""
  CREATE OR REPLACE TABLE reviews AS
  SELECT row_number() OVER () AS id, rating, title, text
  FROM (SELECT * FROM read_json_auto('data/raw/All_Beauty.jsonl.gz')
        WHERE text IS NOT NULL AND length(text) > 0)
  USING SAMPLE reservoir(100000 ROWS) REPEATABLE (42)
""")

# see what the engine actually did
print(con.sql("EXPLAIN ANALYZE SELECT ...").fetchall()[0][1])
```

### Registering a model as a UDF
```python
import pyarrow as pa
# Type names as strings work in every version. (In DuckDB 2.x, the old
# `duckdb.typing` module is now `duckdb.sqltypes`.)

# native: called once per row with a Python str
def sent_native(text: str) -> str:
    return predict_small([text])[0][0]
con.create_function("sentiment", sent_native, ["VARCHAR"], "VARCHAR")

# arrow: called once per vector (≤ 2048 rows) with a pyarrow array
def sent_arrow(texts: pa.Array) -> pa.Array:
    labels, _ = predict_small(texts.to_pylist())
    return pa.array(labels)
con.create_function("sentiment_b", sent_arrow, ["VARCHAR"], "VARCHAR", type="arrow")

con.remove_function("sentiment")   # needed before re-registering the same name
```
Leave `side_effects=False` (the default) for deterministic models. Set it to `True` only if the function is random.

### Controlling filter order
```sql
-- naive plan (model on every row): the huge LIMIT blocks filter pushdown
-- (tested on DuckDB 2.0.1: 10,000 of 10,000 rows scored; a MATERIALIZED CTE did NOT block it)
SELECT id FROM (
  SELECT id, rating, sentiment(text) AS s FROM reviews LIMIT 1000000000
) WHERE rating >= 4 AND s = 'NEGATIVE';

-- ordered plan (cheap filter first): DuckDB does this by itself
SELECT id FROM reviews WHERE rating >= 4 AND sentiment(text) = 'NEGATIVE';
```
Always confirm with the call counter, because optimizer behavior can change between DuckDB versions.

### Hugging Face pipeline
```python
from transformers import pipeline
clf = pipeline("sentiment-analysis",
               model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
               device=0)                       # 0 = first GPU, -1 = CPU
out = clf(list_of_texts, batch_size=64, truncation=True, max_length=256)
# out = [{'label': 'NEGATIVE', 'score': 0.997}, ...]
```

### Timing on GPU
```python
import time, torch
torch.cuda.synchronize(); t0 = time.perf_counter()
...  # model call
torch.cuda.synchronize(); elapsed = time.perf_counter() - t0
```

### Metrics
```python
from sklearn.metrics import precision_recall_fscore_support
p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary")
```

### Appending a result row
```python
import pandas as pd, os
row = pd.DataFrame([metrics_dict])
row.to_csv("results/runs.csv", mode="a", header=not os.path.exists("results/runs.csv"), index=False)
```
