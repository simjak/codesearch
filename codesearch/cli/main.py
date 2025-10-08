"""
CLI entrypoint for the in-memory code search prototype.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from ..index import InMemoryIndex
from ..repo import RepoIndexer, clone_or_update
from ..retrieval import Embedder, is_available
from .formatting import format_result

__all__ = ["build_parser", "run", "main"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Local in-memory code search (hybrid BM25 + embeddings)"
    )
    parser.add_argument("--repo", type=str, help="Path to local repo")
    parser.add_argument(
        "--git", type=str, help="Git URL to clone (clones to ./_repos/<name>)"
    )
    parser.add_argument("--build", action="store_true", help="Build initial index")
    parser.add_argument(
        "--watch", action="store_true", help="Watch for changes and reindex"
    )
    parser.add_argument("--query", type=str, help="Search query")
    parser.add_argument("-k", type=int, default=10, help="Top-k results")
    parser.add_argument(
        "--model",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="SentenceTransformer model",
    )
    parser.add_argument(
        "--show-code", action="store_true", help="Print code snippets in results"
    )
    return parser


def run(args: argparse.Namespace) -> int:
    if not args.repo and not args.git:
        print("Provide --repo PATH or --git URL (e.g., https://github.com/psf/requests.git)")
        return 1

    if args.git:
        repo_path = clone_or_update(args.git, Path("./_repos"))
        print(f"[git] using repo at {repo_path}")
    else:
        repo_path = Path(args.repo).resolve()
        if not repo_path.exists():
            print(f"Repo path not found: {repo_path}")
            return 1

    if not is_available():
        print(
            "ERROR: sentence-transformers is not installed. Install with:\n"
            "  pip install sentence-transformers numpy tqdm\n"
        )
        return 2

    try:
        embedder = Embedder(args.model)
    except RuntimeError as exc:
        print(f"Failed to load embeddings model: {exc}")
        return 2

    index = InMemoryIndex(embedder)
    indexer = RepoIndexer(repo_path, index)

    if args.build or args.query or args.watch:
        print("[build] indexing...")
        indexer.initial_index()
        print(f"[build] indexed {len(index.docs)} symbols from {repo_path}")

    if args.query:
        results = index.search(args.query, k=args.k)
        print(f"\nTop {args.k} results for: {args.query!r}\n" + "-" * 80)
        for idx, (doc, score, parts) in enumerate(results, 1):
            print(
                f"[{idx}] "
                + format_result(
                    doc,
                    score,
                    parts,
                    index=index,
                    show_code=args.show_code,
                )
            )
            print("-" * 80)

    if args.watch:
        indexer.watch()

    return 0


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    sys.exit(run(args))


if __name__ == "__main__":
    main()
