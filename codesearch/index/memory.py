"""
In-memory symbol index with hybrid BM25 + embedding retrieval.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from ..models import SymbolDoc
from ..retrieval import BM25, Embedder
from ..utils import tokenize

__all__ = ["InMemoryIndex"]


class InMemoryIndex:
    def __init__(self, embedder: Embedder, weights: Optional[Dict[str, float]] = None):
        self.embedder = embedder
        self.docs: Dict[str, SymbolDoc] = {}
        self.symbol_latest: Dict[str, str] = {}
        self.path_to_docs: Dict[str, List[str]] = {}
        self.generation = 0

        self.code_vecs: Dict[str, np.ndarray] = {}
        self.summary_vecs: Dict[str, np.ndarray] = {}
        self.ident_vecs: Dict[str, np.ndarray] = {}

        self.bm25 = BM25()
        self.weights = weights or {
            "code": 0.35,
            "summary": 0.35,
            "idents": 0.15,
            "bm25": 0.15,
        }

    # ----------------------------- Internal helpers -----------------------------

    def _add_doc(self, doc: SymbolDoc) -> None:
        self.docs[doc.doc_id] = doc
        self.symbol_latest[doc.symbol_key] = doc.doc_id
        self.path_to_docs.setdefault(doc.path, []).append(doc.doc_id)
        terms = doc.identifiers + tokenize(doc.summary)
        self.bm25.add(doc.doc_id, terms)

    def _remove_doc(self, doc_id: str) -> None:
        if doc_id not in self.docs:
            return
        doc = self.docs[doc_id]
        self.bm25.remove(doc_id)
        self.docs.pop(doc_id, None)
        self.code_vecs.pop(doc_id, None)
        self.summary_vecs.pop(doc_id, None)
        self.ident_vecs.pop(doc_id, None)
        if doc.path in self.path_to_docs and doc_id in self.path_to_docs[doc.path]:
            self.path_to_docs[doc.path].remove(doc_id)

    # ----------------------------- Lifecycle ------------------------------------

    def finalize(self) -> None:
        doc_ids = list(self.docs.keys())
        code_texts = [self.docs[d].code for d in doc_ids]
        sum_texts = [self.docs[d].summary for d in doc_ids]
        ident_texts = [" ".join(self.docs[d].identifiers) for d in doc_ids]
        if doc_ids:
            code_vec = self.embedder.encode(code_texts)
            sum_vec = self.embedder.encode(sum_texts)
            id_vec = self.embedder.encode(ident_texts)
            for idx, doc_id in enumerate(doc_ids):
                self.code_vecs[doc_id] = code_vec[idx]
                self.summary_vecs[doc_id] = sum_vec[idx]
                self.ident_vecs[doc_id] = id_vec[idx]
        self.bm25.finalize()

    def upsert_symbols(self, symbols: List[SymbolDoc]) -> None:
        self.generation += 1
        current_generation = self.generation
        for symbol in symbols:
            symbol.generation = current_generation

        existing_by_key = {}
        for symbol in symbols:
            old_id = self.symbol_latest.get(symbol.symbol_key)
            if old_id:
                existing_by_key[symbol.symbol_key] = old_id

        for old_id in existing_by_key.values():
            self._remove_doc(old_id)

        for symbol in symbols:
            self._add_doc(symbol)

        changed_ids = [symbol.doc_id for symbol in symbols]
        if changed_ids:
            code_vec = self.embedder.encode([self.docs[d].code for d in changed_ids])
            sum_vec = self.embedder.encode([self.docs[d].summary for d in changed_ids])
            id_vec = self.embedder.encode(
                [" ".join(self.docs[d].identifiers) for d in changed_ids]
            )
            for idx, doc_id in enumerate(changed_ids):
                self.code_vecs[doc_id] = code_vec[idx]
                self.summary_vecs[doc_id] = sum_vec[idx]
                self.ident_vecs[doc_id] = id_vec[idx]

        self.bm25.finalize()

    def remove_path(self, rel_path: str) -> None:
        doc_ids = list(self.path_to_docs.get(rel_path, []))
        for doc_id in doc_ids:
            self._remove_doc(doc_id)
        self.bm25.finalize()

    # ----------------------------- Query ---------------------------------------

    def _cosine_scores(
        self, q_vec: np.ndarray, vecs: Dict[str, np.ndarray], top_k: int = 200
    ) -> List[Tuple[str, float]]:
        if q_vec.ndim == 1:
            q_vec = q_vec.reshape(1, -1)
        if not vecs:
            return []
        doc_ids = list(vecs.keys())
        matrix = np.vstack([vecs[d] for d in doc_ids])
        sims = (q_vec @ matrix.T).ravel()
        idx = np.argsort(-sims)[:top_k]
        return [(doc_ids[i], float(sims[i])) for i in idx]

    def search(
        self, query: str, k: int = 10
    ) -> List[Tuple[SymbolDoc, float, Dict[str, float]]]:
        q_vec = self.embedder.encode([query])[0].reshape(1, -1)
        code_hits = self._cosine_scores(q_vec, self.code_vecs, top_k=200)
        sum_hits = self._cosine_scores(q_vec, self.summary_vecs, top_k=200)
        id_hits = self._cosine_scores(q_vec, self.ident_vecs, top_k=200)
        bm_hits = self.bm25.score_query(query, top_k=200)

        def normalize(hits: List[Tuple[str, float]]) -> Dict[str, float]:
            if not hits:
                return {}
            values = [score for _, score in hits]
            lo, hi = min(values), max(values)
            span = (hi - lo) if hi > lo else 1.0
            return {doc_id: (score - lo) / span for doc_id, score in hits}

        n_code = normalize(code_hits)
        n_sum = normalize(sum_hits)
        n_id = normalize(id_hits)
        n_bm = normalize(bm_hits)

        scores: Dict[str, float] = {}
        for doc_id in set(
            list(n_code.keys())
            + list(n_sum.keys())
            + list(n_id.keys())
            + list(n_bm.keys())
        ):
            total = 0.0
            total += self.weights["code"] * n_code.get(doc_id, 0.0)
            total += self.weights["summary"] * n_sum.get(doc_id, 0.0)
            total += self.weights["idents"] * n_id.get(doc_id, 0.0)
            total += self.weights["bm25"] * n_bm.get(doc_id, 0.0)
            scores[doc_id] = total

        q_terms = set(tokenize(query))
        for doc_id in scores.keys():
            doc = self.docs[doc_id]
            id_terms = set(doc.identifiers)
            overlap = len(q_terms & id_terms)
            if overlap:
                scores[doc_id] += 0.05 * min(5, overlap)
            if any(term in doc.path.lower() for term in q_terms):
                scores[doc_id] += 0.03

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[
            : max(k * 3, 30)
        ]
        results = []
        for doc_id, score in ranked[:k]:
            doc = self.docs[doc_id]
            results.append(
                (
                    doc,
                    score,
                    {
                        "code": n_code.get(doc_id, 0.0),
                        "summary": n_sum.get(doc_id, 0.0),
                        "idents": n_id.get(doc_id, 0.0),
                        "bm25": n_bm.get(doc_id, 0.0),
                        "rerank_bonus": score
                        - (
                            self.weights["code"] * n_code.get(doc_id, 0.0)
                            + self.weights["summary"] * n_sum.get(doc_id, 0.0)
                            + self.weights["idents"] * n_id.get(doc_id, 0.0)
                            + self.weights["bm25"] * n_bm.get(doc_id, 0.0)
                        ),
                    },
                )
            )
        return results
