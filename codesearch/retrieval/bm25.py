"""
Lightweight BM25 implementation for identifier/docstring search.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

from ..utils import tokenize

__all__ = ["BM25"]


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_freq: Dict[str, int] = {}
        self.postings: Dict[str, Dict[str, int]] = {}
        self.doc_len: Dict[str, int] = {}
        self.N = 0
        self.avgdl = 0.0

    def add(self, doc_id: str, terms: List[str]) -> None:
        self.N += 1
        dl = len(terms)
        self.doc_len[doc_id] = dl
        for term in terms:
            posting = self.postings.setdefault(term, {})
            posting[doc_id] = posting.get(doc_id, 0) + 1

    def remove(self, doc_id: str) -> None:
        if doc_id in self.doc_len:
            del self.doc_len[doc_id]
            self.N = max(0, self.N - 1)
        for term, posting in list(self.postings.items()):
            if doc_id in posting:
                del posting[doc_id]
            if not posting:
                del self.postings[term]

    def finalize(self) -> None:
        self.doc_freq = {term: len(posting) for term, posting in self.postings.items()}
        self.avgdl = (
            sum(self.doc_len.values()) / len(self.doc_len) if self.doc_len else 0.0
        )

    def score_query(self, query: str, top_k: int = 200) -> List[Tuple[str, float]]:
        terms = tokenize(query)
        scores: Dict[str, float] = {}
        for term in terms:
            if term not in self.postings:
                continue
            df = self.doc_freq.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1 + (self.N - df + 0.5) / (df + 0.5))
            posting = self.postings[term]
            for doc_id, tf in posting.items():
                dl = self.doc_len.get(doc_id, 1)
                denom = tf + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1.0))
                score = idf * (tf * (self.k1 + 1)) / (denom or 1.0)
                scores[doc_id] = scores.get(doc_id, 0.0) + score
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
