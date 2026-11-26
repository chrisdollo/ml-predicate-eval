# Optimizing SQL Queries That Call ML Models

CMSC 724 (Database Management Systems), UMD, Fall 2026: semester project.
Final report due **Mon Dec 14, 2026** (10–15 pages, research-paper format).

## 1. The problem in one paragraph

SQL queries increasingly call ML models as filters, for example:

```sql
SELECT id, text
FROM reviews
WHERE rating >= 4 AND sentiment(text) = 'NEGATIVE';
```

`sentiment(...)` is a Python user-defined function (UDF) that runs a neural network. One call costs milliseconds, which is about a million times more than `rating >= 4`. The optimizer treats the UDF as a black box with **unknown cost** and **unknown selectivity** (the fraction of rows that pass), so it may call the model on every row. In these queries, the plan choice decides whether a query takes hours or minutes.

## 2. What this project does

We build a small test bench on **stock DuckDB** with **Python UDFs**. We run the same ML-filter queries under different execution strategies and measure which one is fastest and cheapest, and how much accuracy each one costs.

| Strategy | Idea | Exact or approximate? |
|---|---|---|
| Baseline | Model on every row, one row at a time | Exact |
| Ordering | Run the cheap SQL filter first, so fewer rows reach the model | Exact |
| Caching | Never score the same text twice (memoize by text) | Exact |
| Batching | Send rows to the GPU in batches (Arrow UDF) instead of one by one | Exact |
| Cascade | Small model decides confident rows, and only uncertain rows go to the large model | **Approximate** |
| Planner | Run both models on a ~5% sample, estimate cost and selectivity, then pick the strategy combination | Depends on what it picks |

**Models**
- Small, fast model: `distilbert/distilbert-base-uncased-finetuned-sst-2-english`
- Large, accurate model (its labels are the reference): `siebert/sentiment-roberta-large-english`

**Data:** Amazon Reviews 2023 (McAuley Lab), one category, sampled to 100K rows (up to 1M if time allows).

**Metrics:** wall-clock time, model time, number of model calls (small and large), cache hits, GPU time, and precision/recall/F1 against the large model's labels.

## 3. Research questions

1. How much do ordering, caching, batching and cascades reduce runtime and model calls versus the naive plan, alone and combined?
2. In a cascade, how does the confidence threshold trade speed against accuracy?
3. Can a simple sample-based cost rule pick the best plan automatically? How far is its choice from the true best (regret)?
4. How do results change with predicate selectivity and correlation (e.g. `rating >= 4` vs `rating <= 2` vs no cheap filter)?

## 4. Positioning (what is new and what is not)

Each strategy already exists in prior work:
- **Ordering:** Hellerstein & Stonebraker 1993; Aero 2025
- **Caching and deduplication:** EVA 2022; Liu et al. 2025; FlockMTL 2025; iPDB 2026
- **Batching:** IMBridge 2025; FlockMTL; iPDB
- **Cascades:** Probabilistic Predicates 2018; LOTUS 2025; BARGAIN 2025; Cortex AISQL 2025
- **Sample-based estimation:** Abacus 2025; Larch 2026

The closest system is **iPDB** (Purdue, 2026). It is built on DuckDB and tests deduplication, batching and predicate pull-up with LLMs, but it has no cascades and no sample-based planner.

**This project is an experimental comparison, not a new technique.** Its contribution:
1. All four strategies plus a sample-based planner, side by side, in one stock engine (DuckDB + Python UDFs).
2. Small local encoder models on a GPU, not LLM APIs. Here "batching" means GPU batch inference, not packing rows into one prompt.
3. How the strategies interact, e.g. caching changes the per-row cost that ordering depends on, and correlated predicates break the independence assumption.

See `docs/REFERENCES.md` for the papers.

## 5. Deliverables

| Deliverable | Due | Contents |
|---|---|---|
| Literature survey | Oct 30 (done late) | 6 core papers, organized by execution vs. estimation |
| Intermediate report | Nov 20 | Setup, baseline, ordering/caching/batching |
| Final report | **Dec 14** | All strategies, planner, selectivity sweeps, full results |

## 6. Repo map

`README.md` and `docs/` sit at the root; all code and data live under `code/` (a uv project: `cd code && uv sync`, then `uv run ...`).
See `docs/PLAN.pdf` (source: `docs/PLAN.tex`) for the design choices, the phases and the folder layout after each phase.
`docs/PROGRESS_CHECK_PROMPT.txt` is a prompt to run in Claude Code to check progress and keep the repo clean.
