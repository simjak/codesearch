
# Local, In-Memory Code Search

This is a **working prototype** of the symbol-aware, hybrid retrieval approach.
It runs **entirely in memory** (no vector DB, no Redis) and supports **near real-time** updates
by polling the filesystem for changes.

## Features

- Parses **Python** accurately via `ast` and does **heuristic JS/TS** symbol extraction.
- Builds **multi-view** documents per symbol: `code`, `identifiers`, and a light **summary** (docstring or heuristic).
- Indexes views with:
  - **Embeddings** (Sentence-Transformers, default `all-MiniLM-L6-v2`)
  - **BM25** (identifiers + short literals + summary)
- **Hybrid retrieval** = weighted fusion of (code, summary, idents, BM25) + a **simple re-ranker**.
- **Neighborhood assembly**: show previous/next symbols for context.
- **Near real-time updates**: polling-based watcher (`--watch`) that re-indexes only changed files/symbols.
- **No external services required** beyond installing Python packages.

## Install

```bash
uv sync
```

> The first run will download the embedding model (~90MB). CPU is fine.

## Run against a public repo

Example with the `psf/requests` repository (Python):

```bash
# 1) Clone + build + query
uv run codesearch_local.py --git https://github.com/psf/requests.git --build --query "where do we validate SSL certs?" --show-code -k 5

# 2) Run several queries
uv run codesearch_local.py --repo ./_repos/requests --query "retry strategy backoff" -k 5
uv run codesearch_local.py --repo ./_repos/requests --query "mount adapters" -k 5

# 3) Watch for local edits in the repo (near real-time indexing)
uv run codesearch_local.py --repo ./_repos/requests --watch
```

You can also try `pallets/flask` or any JS/TS repo for the heuristic extractor.

## Notes

- This prototype intentionally avoids vector databases; all embeddings live in **NumPy arrays** and maps in memory.
- BM25 is a small, **from-scratch** implementation suitable for prototypes.
- Summaries are **heuristic** (docstring or a one-line fallback). You can wire in your favorite LLM later.
- JS/TS parsing is heuristic; for production, swap in **Tree-sitter** or a proper language server.

## Architecture Overview

```text
[CLI / args]
     │
     ▼
[RepoIndexer] ── scans repo → extract symbols (Python / JS / TS)
     │
     ▼
[InMemoryIndex]
     │        ┌───────────────┐
     │        │   Retrieval   │
     │        │  - Embeddings │
     │        │  - BM25       │
     │        └───────────────┘
     │                 │
     ▼                 ▼
[Fusion + Re-rank] → [Formatted Results]
```

- `codesearch/utils`: tokenization, hashing, file IO helpers.
- `codesearch/extractors`: language-specific symbol extraction.
- `codesearch/index`: in-memory index + hybrid scoring logic.
- `codesearch/retrieval`: BM25 and embedding backends.
- `codesearch/repo`: filesystem discovery, incremental reindexing, git sync.
- `codesearch/cli`: argument parsing and result rendering.

## Design choices (brief)

- **Symbol-aware chunking** keeps documents semantically bounded and small.
- **Multi-view embeddings** help match natural language to code (`summary`), exact names to code (`idents`), and structural similarity (`code`).
- **Hybrid + re-rank** offers a great accuracy/latency trade-off without heavyweight infrastructure.
- **Incremental updates** re-embed only **changed** symbols and update BM25 in place.

## Evaluation Harness

The repo includes a built-in evaluation framework (`codesearch/eval/`) that measures both **accuracy** and **speed** entirely in-memory—no external services required.

### What It Measures

#### Accuracy

- **Success@K**: Hit rate (does any relevant doc appear in top-K?)
- **Recall@K**: Coverage of relevant docs in top-K results
- **nDCG@K**: Ranking quality (normalized discounted cumulative gain)
- **MRR**: Mean reciprocal rank (position of first relevant result)

#### Speed

- Index build time (seconds)
- Query latency: mean, p50, p90, p95, max (milliseconds)
- Memory usage: RSS in MB (best-effort via `psutil` or OS fallback)

### Dataset Types

1. **`auto-ident`**: Synthetic queries from symbol names (identifier tokens)
   - Tests lexical/identifier matching quality
   - Automatically sampled from indexed symbols
   - No manual labeling needed

2. **`auto-summary`**: Queries from docstrings/summaries
   - Tests natural language → code retrieval
   - Uses first ~24 words of each symbol's summary
   - Measures NL understanding quality

3. **Custom datasets** (JSON/YAML): Regex-based relevance matching
   - Define your own queries with flexible relevance patterns
   - Match against: `path_regex`, `name_regex`, `signature_regex`, `summary_regex`, `lang_regex`
   - See `datasets/template.json` for examples

### Quick Start

#### 1. Evaluate on a public repo (auto-generated datasets)

```bash
# Test identifier-based retrieval
uv run python -m codesearch.eval.run \
  --git https://github.com/psf/requests.git \
  --dataset auto-ident -n 200 \
  --k 1 3 5 10 \
  --runs 2 --warmup 10 \
  --save out/requests_auto-ident.json

# Test natural language retrieval
uv run python -m codesearch.eval.run \
  --repo ./_repos/requests \
  --dataset auto-summary -n 200 \
  --k 1 3 5 10 \
  --save out/requests_auto-summary.json
```

#### 2. Compare two runs (e.g., before/after model changes)

```bash
uv run python -m codesearch.eval.run \
  --compare out/baseline.json out/new_approach.json
```

You'll see deltas for all metrics (Success@K, Recall@K, nDCG@K, MRR) and latency changes.

#### 3. Use a custom dataset

Create a dataset file (JSON or YAML) with your queries and regex patterns:

```json
{
  "name": "my-custom-dataset",
  "queries": [
    {
      "id": "ssl-verify",
      "query": "Where are SSL certificates verified?",
      "relevant": [
        {
          "path_regex": "adapters\\.py",
          "summary_regex": "verify|SSL|cert"
        }
      ],
      "k": 10
    }
  ]
}
```

Then run:

```bash
uv run python -m codesearch.eval.run \
  --git https://github.com/psf/requests.git \
  --dataset datasets/my-custom.json \
  --k 1 3 5 10 \
  --save out/requests_custom.json
```

The harness resolves regex patterns against the current index, so you don't need to maintain doc IDs manually.

### Workflow: Guard Against Regressions

1. **Establish baselines** on your target repo(s):

   ```bash
   uv run python -m codesearch.eval.run \
     --repo ./_repos/requests \
     --dataset auto-ident -n 300 --runs 2 --warmup 20 \
     --save out/baseline_ident.json
   
   uv run python -m codesearch.eval.run \
     --repo ./_repos/requests \
     --dataset auto-summary -n 300 --runs 2 --warmup 20 \
     --save out/baseline_summary.json
   ```

2. **Make changes** (e.g., adjust fusion weights, add new extractors, tune re-ranker)

3. **Re-evaluate**:

   ```bash
   uv run python -m codesearch.eval.run \
     --repo ./_repos/requests \
     --dataset auto-ident -n 300 --runs 2 --warmup 20 \
     --save out/new_ident.json
   
   uv run python -m codesearch.eval.run \
     --repo ./_repos/requests \
     --dataset auto-summary -n 300 --runs 2 --warmup 20 \
     --save out/new_summary.json
   ```

4. **Compare**:

   ```bash
   uv run python -m codesearch.eval.run \
     --compare out/baseline_ident.json out/new_ident.json
   
   uv run python -m codesearch.eval.run \
     --compare out/baseline_summary.json out/new_summary.json
   ```

This gives you concrete numbers for both accuracy and speed impacts.

### CLI Options

```text
Source:
  --repo PATH           Local repository path
  --git URL             Git URL to clone (stored under ./_repos)

Dataset:
  --dataset NAME        'auto-ident' | 'auto-summary' | path/to/dataset.json|yaml
  -n N                  Number of queries to sample (for auto-* datasets)
  --k K [K ...]         K values to report metrics for (default: 1 3 5 10)
  --runs N              Repeat query set N times for latency sampling (default: 1)
  --warmup N            Warmup queries before timing (default: 5)
  --seed SEED           Random seed (default: 42)

Model:
  --model NAME          Embedding model (default: sentence-transformers/all-MiniLM-L6-v2)

Output:
  --save PATH           Write results JSON to this path
  --show-samples N      Show N sample queries in output (default: 5)

Compare:
  --compare A.json B.json   Compare two saved results
```

### Implementation Notes

- **Auto-ident** avoids duplicate symbol names to reduce ambiguity
- **Auto-summary** truncates long docstrings to ~24 words to mimic real queries
- **Custom datasets**: Regex patterns are compiled case-insensitively; all fields in a pattern must match for a doc to be relevant
- **Latency**: Uses `time.perf_counter()` with warmup to avoid cold-start noise
- **Memory**: Best-effort via `psutil` if available, falls back to OS `resource` module
- **Results JSON**: Includes per-query timings and top doc IDs for deeper offline analysis

### Example Output

```text
=== Accuracy ===
Metric  | @1    | @3    | @5    | @10
Success | 0.745 | 0.890 | 0.935 | 0.970
Recall  | 0.745 | 0.863 | 0.901 | 0.941
nDCG    | 0.745 | 0.842 | 0.878 | 0.903
MRR: 0.812  |  Queries: 200  |  K=[1, 3, 5, 10]

=== Speed ===
Index build: 12.34s   Symbols: 847   RSS: 342.1 MB
Latency: mean 8.2 ms, p50 7.1 ms, p90 12.5 ms, p95 15.3 ms, max 28.4 ms

=== Samples ===
- 3f2a1b...: request session
- 7c9e5d...: SSL certificate verification
...
```

### Future Enhancements

- **Graded relevance**: Track primary vs. secondary relevant docs for finer-grained nDCG
- **Per-channel metrics**: Measure contribution of each retrieval channel (code/summary/idents/BM25)
- **CI integration**: Add a pre-commit hook or CI job that runs `auto-ident` with `-n 50` to catch regressions
- **Structural queries**: Once NL→DSL routing is added, evaluate pattern-based queries (e.g., Semgrep-style)
