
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

```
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

