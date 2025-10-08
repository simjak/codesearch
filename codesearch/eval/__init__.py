"""
Evaluation harness for the in-memory code-search prototype.

It supports:
- Speed: index build time, query latency (p50/p90/p95/mean), and memory RSS (best effort).
- Accuracy: Success@K, Recall@K, MRR, nDCG@K.
- Datasets:
    * auto-ident   : queries synthesized from symbol identifiers (name tokens)
    * auto-summary : queries from docstrings/heuristic summaries
    * custom (JSON/YAML): user-curated queries with regex-based relevant matching
"""
from .dataset import load_dataset, build_auto_dataset, DatasetItem, Dataset
from .metrics import Metrics, compute_metrics

__all__ = [
    "load_dataset",
    "build_auto_dataset",
    "DatasetItem",
    "Dataset",
    "Metrics",
    "compute_metrics",
]
