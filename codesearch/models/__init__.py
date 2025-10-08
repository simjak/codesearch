"""
Domain models for code-search entities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

__all__ = ["SymbolDoc", "attach_neighbors"]


@dataclass
class SymbolDoc:
    doc_id: str
    symbol_key: str
    path: str
    lang: str
    name: str
    signature: str
    start_line: int
    end_line: int
    code: str
    identifiers: List[str]
    summary: str
    generation: int
    prev_doc_id: Optional[str] = None
    next_doc_id: Optional[str] = None


def attach_neighbors(docs: List[SymbolDoc]) -> None:
    """Populate prev/next relationships for sequential symbol docs."""
    for i, doc in enumerate(docs):
        doc.prev_doc_id = docs[i - 1].doc_id if i > 0 else None
        doc.next_doc_id = docs[i + 1].doc_id if i < len(docs) - 1 else None
