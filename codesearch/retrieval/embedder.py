"""
SentenceTransformers wrapper used for embedding code/search queries.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    SentenceTransformer = None  # type: ignore

__all__ = ["Embedder", "is_available", "SentenceTransformer"]


def is_available() -> bool:
    return SentenceTransformer is not None


class Embedder:
    def __init__(self, model_name: str, device: Optional[str] = None):
        if not is_available():
            raise RuntimeError(
                "sentence-transformers is not installed. Install with: "
                "pip install sentence-transformers"
            )
        self.model = SentenceTransformer(model_name, device=device)

    def encode(self, texts: List[str]) -> np.ndarray:
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)
