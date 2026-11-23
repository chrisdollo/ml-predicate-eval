# Progress Check + Repo Cleanup Prompt (for Claude Code)

**How to use:** from the repo root, run `claude` and paste everything below the line. Or save it as a slash command with `cp docs/PROGRESS_CHECK_PROMPT.md .claude/commands/check.md` and run `/check`. Run it at the end of every phase and before each report deadline.

---

You are reviewing my CMSC 724 semester project: an experimental comparison of strategies for SQL queries that call ML models (ordering, caching, batching, cascades, sample-based planner) in DuckDB with Python UDFs. Your job is to tell me **where the project stands against the plan**, **what is broken or missing**, and **what to clean up**. Be blunt and specific, and cite file paths and line numbers.

## Step 0: Read the plan
Read `README.md`, `docs/PLAN.md` and `docs/PROGRESS_LOG.md` (if it exists). The plan defines 5 phases, each with a "Done when" criterion and an expected folder layout. Today's date matters: the final report is due **Mon Dec 14, 2026**.

## Step 1: Work out the current phase
For each phase 1–5, check its "Done when" criterion against the actual repo. **Verify by running things, not by reading file names:**
- Phase 1: `data/reviews.duckdb` exists, and `SELECT count(*) FROM reviews` returns the configured N. `python scripts/smoke_test.py` runs. If there's no GPU, use a CPU fallback and ≤ 50 rows.
- Phase 2: `data/labels/reference.parquet` has one row per review id with columns `id, large_label, small_label, small_conf`. `results/runs.csv` has the agreed columns (see PLAN.md) and ≥ 3 baseline rows. `pytest tests/test_metrics.py` passes.
- Phase 3: configs exist for ordering, caching, batching and all 8 combos. `pytest tests/test_strategies.py` passes, so the exact strategies return **identical ids** to the baseline. The naive baseline's small-model call count equals N, which confirms the forced model-first plan really scores every row. The ordered plan's call count equals the number of rows passing the cheap filter.
- Phase 4: `results/threshold_sweep.csv` exists. At least one real cascade run is in `runs.csv`, and its call counts and F1 roughly match the replayed sweep at the same threshold. `results/planner_choices.csv` has Q1–Q3 with regret. The selectivity-sweep rows exist.
- Phase 5: `python scripts/make_figures.py` regenerates every figure from `results/` alone, and `report/main.tex` compiles. Spot-check 5 numbers in the report against `results/*.csv`.

Report the highest fully completed phase, plus partial progress on the next one.

## Step 2: Correctness checks (flag anything suspicious)
- **Measurement integrity:** GPU timings use `torch.cuda.synchronize()`, there's a warm-up before timed runs, every config runs ≥ 3 times, and results report the median.
- **Fair comparisons:** the same N, seed, models, truncation length and hardware across the runs being compared. Flag rows in `runs.csv` with mismatched `n_rows`, `gpu` or `git_commit` that are being compared in figures.
- **Exact strategies must not change answers:** any F1 < 1.0 for ordering, caching or batching (vs. the same model alone) is a bug.
- **Call counter sanity:** cached runs have `small_calls + cache_hits` = rows reaching the model. The cascade's `large_calls` ≤ rows reaching the model.
- **Leakage:** the planner must estimate only from its sample, never from `reference.parquet` labels outside the sample.
- **Hard-coded numbers:** no metric values typed into the report or the plotting code by hand.

## Step 3: Repo hygiene audit
List each item as **KEEP / FIX / REMOVE?** with a one-line reason:
- Files not in the expected layout from `docs/PLAN.md` (stray notebooks, `test2.py`, `old_*.py`, `untitled*`, scratch CSVs, copies of the same function).
- Dead code: unused functions/imports, commented-out blocks > 5 lines, debugging `print`s left in `src/`.
- Large or generated files tracked by git (`git ls-files` + sizes): anything in `data/`, model weights, `.duckdb`, `.parquet` > 1 MB, `__pycache__`, `.ipynb_checkpoints`. Check that `.gitignore` covers them.
- Secrets: API keys or tokens anywhere (`grep -rniE "api[_-]?key|token|secret"`).
- `requirements.txt` is pinned, and every import in `src/` and `scripts/` is listed in it.
- Duplicated config values: paths, model names or seeds hard-coded outside `src/config.py`.
- Any TODO/FIXME list, with file:line.

**Do not delete or rewrite anything on your own.** Make safe, mechanical fixes only (add `.gitignore` entries, remove unused imports, delete `__pycache__`), and list what you changed. For everything else, show the proposed change and wait for my yes.

## Step 4: Update the log
Append an entry to `docs/PROGRESS_LOG.md` (create it if missing). Keep at most 10 entries, and collapse older ones into a one-paragraph summary at the top:
```
## YYYY-MM-DD: Phase X (n% done)
- Done since last check: ...
- Broken/missing: ...
- Cleanup done: ...
- Next 3 actions: ...
```

## Step 5: Reply format
1. **Status:** current phase, % of the whole project, days left until Dec 14, and whether that's on track. Assume Phase 5 needs ≥ 4 days.
2. **Blockers:** anything that invalidates results, ranked.
3. **Cleanup:** the KEEP/FIX/REMOVE? table, plus what you already fixed.
4. **Next 3 actions:** small, concrete, in order, each ≤ 2 hours.

Keep the reply short. No praise, no restating the plan.
