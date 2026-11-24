# References and Background

★ = core paper for the report. The first 6 ★ are the literature survey's papers. iPDB and Cortex AISQL were added because they are the closest prior work.

## 1. Foundations: expensive predicates and adaptive ordering
- ★ **[1] J. M. Hellerstein, M. Stonebraker.** *Predicate Migration: Optimizing Queries with Expensive Predicates.* SIGMOD 1993. https://doi.org/10.1145/170035.170078
  Rank predicates by cost and selectivity, and place expensive ones accordingly. This is the basis of the ordering strategy.
- **S. Chaudhuri, K. Shim.** *Optimization of Queries with User-Defined Predicates.* ACM TODS 24(2), 1999. https://doi.org/10.1145/320248.320249
- **R. Avnur, J. M. Hellerstein.** *Eddies: Continuously Adaptive Query Processing.* SIGMOD 2000. https://doi.org/10.1145/342009.335420
  Reorders operators at runtime instead of planning once. The origin of Aero's approach.

## 2. ML inference queries (proxies, cascades, reuse, batching)
- ★ **[2] Y. Lu, A. Chowdhery, S. Kandula, S. Chaudhuri.** *Accelerating Machine Learning Inference with Probabilistic Predicates.* SIGMOD 2018. https://www.microsoft.com/en-us/research/?p=451668
  Cheap learned filters in front of the expensive model. An early cascade with tunable accuracy.
- **CORE.** *Optimizing Machine Learning Inference Queries with Correlative Proxy Models.* https://yao.lu/core.pdf
  Drops PP's independence assumption across predicates, which matters because rating and sentiment are correlated.
- **D. Kang et al.** *Accelerating Approximate Aggregation Queries with Expensive Predicates (ABae).* PVLDB 14(11), 2021. https://doi.org/10.14778/3476249.3476285
- **NoScope** (PVLDB 2017) and **BlazeIt** (PVLDB 2019), Kang et al.: specialized cascades and proxy models for video queries. Classic background; no links verified here.
- **Z. Xu, G. T. Kakkar, J. Arulraj, U. Ramachandran.** *EVA: A Symbolic Approach to Accelerating Exploratory Video Analytics with Materialized Views.* SIGMOD 2022. https://doi.org/10.1145/3514221.3526142
  Reuses UDF results across queries and accounts for reuse in predicate ordering, i.e. caching interacting with ordering.
- **G. T. Kakkar, J. Cao, A. Sengupta, J. Arulraj, H. Kim.** *Aero: Adaptive Query Processing of ML Queries.* SIGMOD 2025. https://doi.org/10.1145/3725408 (preprint "Hydro": https://arxiv.org/abs/2403.14902)
  Picks the predicate order at runtime from observed UDF stats, and notes that caching skews those stats.
- **C. Zhang, J. Peng, C. Xu, et al.** *Mitigating the Impedance Mismatch between Prediction Query Execution and Database Engine (IMBridge).* SIGMOD 2025. Code: https://www.github.com/AhoyDM4AI/IMBridge
  Matches the UDF evaluation batch size to the model's ideal inference batch size. The closest prior work for batching.

## 3. LLM / semantic operators in SQL
- ★ **[3] S. Liu et al.** *Optimizing LLM Queries in Relational Data Analytics Workloads.* MLSys 2025. https://arxiv.org/abs/2403.05821
  Deduplication and row reordering for KV-cache reuse, with sentiment over reviews in Spark + vLLM.
- ★ **[4] L. Patel et al.** *Semantic Operators and Their Optimization (LOTUS).* PVLDB 18(11), 2025. https://doi.org/10.14778/3749646.3749685
  Cascades with statistical accuracy guarantees.
- ★ **[5] M. Russo et al.** *Abacus: A Cost-Based Optimizer for Semantic Operator Systems.* arXiv 2025. https://arxiv.org/abs/2505.14661
  Estimates cost and quality from a small sample. The model for the planner.
- ★ **[6] Larch: Learned Query Optimization for Semantic Predicates.** arXiv 2026. https://arxiv.org/pdf/2606.07923
  Shows that one global sample-based selectivity estimate falls short, especially with skew.
- ★ **U. Kumarasinghe, C. Liu, T. Liu, W. G. Aref.** *iPDB: Optimizing SQL Queries with ML and LLM Predicates.* arXiv 2026. https://arxiv.org/abs/2601.16432 (code: https://github.com/purduedb/iPDB)
  **The closest prior work.** Built on DuckDB, with deduplication, multi-row batching, predicate pull-up, and an F1 evaluation that includes negative movie reviews. No cascades and no sample-based planner.
- ★ **Snowflake.** *Cortex AISQL: A Production SQL Engine for Unstructured Data.* arXiv 2025. https://arxiv.org/abs/2511.07663 (blog: https://www.snowflake.com/en/blog/engineering/cortex-aisql-query-optimization/)
  AI-aware predicate ordering plus adaptive model cascades in production.
- **A. Dorbani et al.** *Beyond Quacking: Deep Integration of Language Models and RAG into DuckDB (FlockMTL).* 2025. https://arxiv.org/abs/2504.01157
  A DuckDB extension that batches, caches and deduplicates LLM calls.
- **S. Zeighami, S. Shankar, A. Parameswaran.** *Cut Costs, Not Accuracy: LLM-Powered Data Processing with Guarantees (BARGAIN).* 2025. https://arxiv.org/abs/2509.02896
  How to set cascade thresholds with accuracy, precision or recall guarantees.
- **S. Shankar, S. Zeighami, A. Parameswaran.** *Task Cascades for Efficient Unstructured Data Processing.* SIGMOD 2026. https://arxiv.org/abs/2601.05536
- **S. Jo, I. Trummer.** *ThalamusDB: Approximate Query Processing on Multi-Modal Data.* SIGMOD 2024. https://doi.org/10.1145/3654989
- **D. Satriani et al.** *Logical and Physical Optimizations for SQL Query Execution over LLMs (Galois).* SIGMOD 2025. https://doi.org/10.1145/3725411
- **Sema: A High-performance System for LLM-based Semantic Query Processing.** 2026. https://arxiv.org/abs/2603.11622
  Adaptive reordering, operator fusion and prompt batching.

## 4. Benchmarks and empirical studies (how others compare strategies)
- **J. Lao et al.** *SemBench: A Benchmark for Semantic Query Processing Engines.* PVLDB 19(8), 2026. https://arxiv.org/abs/2511.01716 · https://sembench.org
- **N. Hou, K. Zhao, J. Xie, J. X. Yu.** *Cascadeability and the Realization Gap: An Empirical Study of LLM-Powered Semantic Filtering.* arXiv, Nov 2026. https://arxiv.org/abs/2611.23898
  A unified benchmark of 4 cascade systems (LOTUS, BARGAIN, ScaleDoc, Task Cascade). Cascades only.
- **K. Kim.** *When Plans Change Answers: Formalizing Cost–Accuracy Optimization for Semantic Queries.* arXiv 2026. https://arxiv.org/abs/2610.08089
  Pushdown vs. pull-up and cascade bands, with simulation only. Useful for framing accuracy-aware plan choice.
- **J. Tandel, D. Oscarson, J. Zou.** *OptBench: An Interactive Workbench for AI/ML-SQL Co-Optimization.* 2026. https://arxiv.org/abs/2603.08880
  Side-by-side SQL+ML optimizer comparison on DuckDB, but with different rewrites (no ordering, caching or cascades).
- **UDFBench: The UDFBench Benchmark for General-purpose UDF Queries.** PVLDB 18, 2025. http://www.vldb.org/pvldb/vol18/p2804-foufoulas.pdf
  Includes DuckDB Python-UDF behavior (GIL contention, batching).
- **H. Wang, J. Xu, G. Y.-Y. Chan.** *Query-Centric Optimization of AI Workflows via Approximate Query Processing and Proxy Models.* arXiv 2026. https://arxiv.org/abs/2607.00254

## 5. Tools, models, data
- DuckDB Python Function API (`create_function`, native vs. arrow UDFs): https://duckdb.org/docs/current/clients/python/function
- DuckDB blog: *Quickly Expanding DuckDB's Functionality with Scalar Python UDFs*: https://duckdb.org/2023/07/07/python-udf
- DuckDB blog: *Machine Learning Prototyping with DuckDB and scikit-learn* (row-by-row vs. batch UDF inference): https://duckdb.org/2025/05/16/scikit-learn-duckdb
- Small model: https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english
- Large model (SiEBERT, RoBERTa-large sentiment; cite Hartmann et al. 2023, IJRM): https://huggingface.co/siebert/sentiment-roberta-large-english
- Amazon Reviews 2023 (McAuley Lab): https://amazon-reviews-2023.github.io/. The HF `datasets` loading script no longer works, so download the raw per-category `.jsonl.gz` files from the links on that page.

## BibTeX
Generate `report/refs.bib` from this list in Phase 5. Use the DOI or arXiv "Export BibTeX" button for each entry rather than typing entries by hand.
