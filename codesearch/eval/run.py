from __future__ import annotations

import argparse
import json
import os
import platform
import random
import statistics
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..index import InMemoryIndex
from ..repo import RepoIndexer, clone_or_update
from ..retrieval import Embedder, is_available
from ..models import SymbolDoc
from ..utils import tokenize
from .dataset import Dataset, DatasetItem, build_auto_dataset, load_dataset, resolve_relevant_doc_ids
from .metrics import compute_metrics

# Optional memory measurement
def _get_rss_mb() -> Optional[float]:
    try:
        import psutil  # type: ignore
        return psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:
        pass
    try:
        if platform.system() != "Windows":
            import resource  # type: ignore
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # ru_maxrss is in KB on Linux, bytes on macOS; normalize best-effort
            if rss > 10**9:
                return rss / (1024*1024)  # assume bytes -> MB
            else:
                return rss / 1024.0       # assume KB -> MB
    except Exception:
        pass
    return None


def _format_table(rows: List[List[str]]) -> str:
    # Simple ASCII table formatting without extra deps
    widths = [max(len(str(cell)) for cell in col) for col in zip(*rows)]
    lines = []
    for r, row in enumerate(rows):
        line = " | ".join(str(cell).ljust(widths[i]) for i, cell in enumerate(row))
        lines.append(line)
        if r == 0:
            lines.append("-+-".join("-"*w for w in widths))
    return "\n".join(lines)


def eval_run(
    git: Optional[str],
    repo: Optional[str],
    model: str,
    dataset: str,
    n: int,
    k_list: Sequence[int],
    runs: int,
    warmup: int,
    seed: int,
    show_samples: int,
) -> Dict:
    if not repo and not git:
        raise SystemExit("Provide --repo PATH or --git URL")
    if not is_available():
        raise SystemExit("sentence-transformers not installed. `pip install sentence-transformers numpy tqdm`")

    # Prepare repo path
    if git:
        repo_path = clone_or_update(git, Path("./_repos"))
    else:
        repo_path = Path(repo).resolve()
        if not repo_path.exists():
            raise SystemExit(f"Repo path not found: {repo_path}")

    # Build index and time it
    t0 = time.perf_counter()
    embedder = Embedder(model)
    index = InMemoryIndex(embedder)
    indexer = RepoIndexer(repo_path, index)
    indexer.initial_index()
    build_s = time.perf_counter() - t0

    rss_mb = _get_rss_mb()
    num_symbols = len(index.docs)

    # Prepare dataset
    if dataset in ("auto-ident", "auto-summary"):
        ds = build_auto_dataset(dataset, index.docs, n=n, seed=seed)
    else:
        ds = load_dataset(dataset)
        # Resolve regex patterns into concrete doc ids using current index
        resolve_relevant_doc_ids(ds.items, index.docs)

    # Warmup
    rnd = random.Random(seed)
    warm_items = rnd.sample(ds.items, k=min(len(ds.items), warmup)) if warmup > 0 else []
    for it in warm_items:
        index.search(it.query, k=max(k_list))

    # Actual evaluation
    per_query_lat_ms: List[float] = []
    all_ranked_ids: List[List[str]] = []
    all_relevant_sets: List[set] = []

    for _r in range(max(1, runs)):
        for it in ds.items:
            t1 = time.perf_counter()
            hits = index.search(it.query, k=max(k_list))
            dt_ms = (time.perf_counter() - t1) * 1000.0
            per_query_lat_ms.append(dt_ms)
            ranked_ids = [doc.doc_id for (doc, _s, _parts) in hits]
            all_ranked_ids.append(ranked_ids)
            rel_ids = set(it.relevant_doc_ids or [])
            all_relevant_sets.append(rel_ids)

    metrics = compute_metrics(all_ranked_ids, all_relevant_sets, k_list=k_list)

    lat = {
        "mean_ms": statistics.fmean(per_query_lat_ms) if per_query_lat_ms else None,
        "p50_ms": statistics.median(per_query_lat_ms) if per_query_lat_ms else None,
        "p90_ms": (statistics.quantiles(per_query_lat_ms, n=10)[8] if len(per_query_lat_ms) >= 10 else None),
        "p95_ms": (statistics.quantiles(per_query_lat_ms, n=20)[18] if len(per_query_lat_ms) >= 20 else None),
        "max_ms": max(per_query_lat_ms) if per_query_lat_ms else None,
        "count": len(per_query_lat_ms),
    }

    result = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "env": {"python": sys.version.split()[0], "platform": platform.platform()},
        "repo": {"git": git, "path": str(repo_path)},
        "model": model,
        "index": {"build_time_s": build_s, "num_symbols": num_symbols, "rss_mb": rss_mb},
        "dataset": {"name": ds.name, "size": len(ds.items), "spec": dataset, "n": n},
        "k_list": list(k_list),
        "metrics": metrics.as_dict(),
        "latency_ms": lat,
        "per_query": [
            {"id": it.id, "query": it.query, "latency_ms": per_query_lat_ms[i], "top_ids": all_ranked_ids[i], "relevant_ids": list(all_relevant_sets[i])}
            for i, it in enumerate(ds.items * max(1, runs))
        ],
    }
    # Pretty print summary
    header = [["Metric"] + [f"@{k}" for k in k_list]]
    rows = []
    rows.append(["Success"] + [f"{metrics.success_at_k[k]:.3f}" for k in k_list])
    rows.append(["Recall"] + [f"{metrics.recall_at_k[k]:.3f}" for k in k_list])
    rows.append(["nDCG"] + [f"{metrics.ndcg_at_k[k]:.3f}" for k in k_list])
    table = _format_table([header[0]] + rows)
    print("\n=== Accuracy ===")
    print(table)
    print(f"MRR: {metrics.mrr:.3f}  |  Queries: {metrics.num_queries}  |  K={k_list}")
    print("\n=== Speed ===")
    print(f"Index build: {build_s:.2f}s   Symbols: {num_symbols}   RSS: {rss_mb:.1f} MB" if rss_mb is not None else f"Index build: {build_s:.2f}s   Symbols: {num_symbols}")
    print(f"Latency: mean {lat['mean_ms']:.1f} ms, p50 {lat['p50_ms']:.1f} ms, p90 {lat['p90_ms'] if lat['p90_ms'] else 'n/a'} ms, p95 {lat['p95_ms'] if lat['p95_ms'] else 'n/a'} ms, max {lat['max_ms']:.1f} ms")

    # Print a few sample queries
    if show_samples > 0:
        print("\n=== Samples ===")
        for i in range(min(show_samples, len(ds.items))):
            it = ds.items[i]
            print(f"- {it.id}: {it.query}")

    return result


def compare(a_path: str, b_path: str) -> None:
    with open(a_path, "r", encoding="utf-8") as fa, open(b_path, "r", encoding="utf-8") as fb:
        A = json.load(fa); B = json.load(fb)
    print(f"Comparing:\n A: {a_path}  (model={A.get('model')}, dataset={A.get('dataset')})\n B: {b_path}  (model={B.get('model')}, dataset={B.get('dataset')})")
    def line(label, ka, kb):
        va = A["metrics"].get(label) if label != "mrr" else A["metrics"]["mrr"]
        vb = B["metrics"].get(label) if label != "mrr" else B["metrics"]["mrr"]
        if label == "mrr":
            print(f"MRR: {va:.3f} → {vb:.3f}  (Δ {vb - va:+.3f})")
        else:
            ks = A["k_list"]
            cells = []
            for i, k in enumerate(ks):
                a = va[str(k)] if isinstance(va, dict) and str(k) in va else va[k]
                b = vb[str(k)] if isinstance(vb, dict) and str(k) in vb else vb[k]
                cells.append(f"@{k}: {a:.3f} → {b:.3f} (Δ {b - a:+.3f})")
            print(f"{label}: " + " | ".join(cells))
    line("success_at_k", None, None)
    line("recall_at_k", None, None)
    line("ndcg_at_k", None, None)
    line("mrr", None, None)
    la, lb = A["latency_ms"], B["latency_ms"]
    def fmt(lat): 
        return f"mean {lat['mean_ms']:.1f} ms, p50 {lat['p50_ms']:.1f}, p95 {lat['p95_ms'] if lat['p95_ms'] else 'n/a'}"
    print(f"Latency: {fmt(la)} → {fmt(lb)}  (Δ mean {lb['mean_ms'] - la['mean_ms']:+.1f} ms)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate local in-memory code search (speed + accuracy).")
    src = p.add_argument_group("Source")
    src.add_argument("--repo", type=str, help="Path to local repo")
    src.add_argument("--git", type=str, help="Git URL to clone (cloned under ./_repos)")

    ds = p.add_argument_group("Dataset")
    ds.add_argument("--dataset", type=str, default="auto-ident", help="auto-ident | auto-summary | path/to/dataset.json|yaml")
    ds.add_argument("-n", type=int, default=200, help="For auto-* datasets: number of queries to sample")
    ds.add_argument("--k", type=int, nargs="+", default=[1,3,5,10], help="K values to report metrics for")
    ds.add_argument("--runs", type=int, default=1, help="Repeat the query set N times (for latency sampling)")
    ds.add_argument("--warmup", type=int, default=5, help="Warmup queries before timing")
    ds.add_argument("--seed", type=int, default=42)

    mdl = p.add_argument_group("Model")
    mdl.add_argument("--model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")

    out = p.add_argument_group("Output")
    out.add_argument("--save", type=str, help="Write results JSON to this path")
    out.add_argument("--show-samples", type=int, default=5)

    cmpg = p.add_argument_group("Compare")
    cmpg.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"), help="Compare two saved results")

    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.compare:
        compare(args.compare[0], args.compare[1])
        return

    result = eval_run(
        git=args.git,
        repo=args.repo,
        model=args.model,
        dataset=args.dataset,
        n=args.n,
        k_list=tuple(args.k),
        runs=args.runs,
        warmup=args.warmup,
        seed=args.seed,
        show_samples=args.show_samples,
    )

    if args.save:
        out_path = Path(args.save)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
