from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence


@dataclass
class Metrics:
    k_list: Sequence[int]
    success_at_k: Dict[int, float] = field(default_factory=dict)
    recall_at_k: Dict[int, float] = field(default_factory=dict)
    ndcg_at_k: Dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0
    num_queries: int = 0

    def as_dict(self) -> dict:
        return {
            "k_list": list(self.k_list),
            "success_at_k": self.success_at_k,
            "recall_at_k": self.recall_at_k,
            "ndcg_at_k": self.ndcg_at_k,
            "mrr": self.mrr,
            "num_queries": self.num_queries,
        }


def _dcg(rels: List[int]) -> float:
    return sum((rel / math.log2(idx + 2) for idx, rel in enumerate(rels)), 0.0)


def compute_metrics(
    results: List[List[str]],  # per-query ranked doc_ids
    relevant_sets: List[set],  # per-query set of relevant doc_ids
    k_list: Sequence[int] = (1, 3, 5, 10),
) -> Metrics:
    assert len(results) == len(relevant_sets)
    N = len(results)
    mrr = 0.0
    success = {k: 0 for k in k_list}
    recall = {k: 0.0 for k in k_list}
    ndcg = {k: 0.0 for k in k_list}

    for q_idx, (ranked, relset) in enumerate(zip(results, relevant_sets)):
        # Success@K, Recall@K, nDCG@K
        for k in k_list:
            topk = ranked[:k]
            hits = [1 if doc_id in relset else 0 for doc_id in topk]
            success[k] += 1 if any(hits) else 0
            if len(relset) > 0:
                recall[k] += sum(hits) / min(k, len(relset))
            # nDCG@K
            ideal = [1] * min(k, len(relset))
            ndcg[k] += (_dcg(hits) / _dcg(ideal)) if ideal else 0.0

        # MRR
        rank = 0
        for idx, doc_id in enumerate(ranked, 1):
            if doc_id in relset:
                rank = idx
                break
        mrr += (1.0 / rank) if rank > 0 else 0.0

    metrics = Metrics(k_list=k_list, num_queries=N)
    metrics.mrr = mrr / N if N else 0.0
    metrics.success_at_k = {k: success[k] / N for k in k_list}
    metrics.recall_at_k = {k: recall[k] / N for k in k_list}
    metrics.ndcg_at_k = {k: ndcg[k] / N for k in k_list}
    return metrics
