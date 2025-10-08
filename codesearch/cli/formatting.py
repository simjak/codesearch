"""
Utilities for rendering search results in the CLI.
"""

from __future__ import annotations

from typing import Dict, Optional

from ..index import InMemoryIndex
from ..models import SymbolDoc

__all__ = ["format_result"]


def format_result(
    doc: SymbolDoc,
    score: float,
    parts: Dict[str, float],
    index: InMemoryIndex,
    repo_root: Optional[str] = None,
    show_code: bool = False,
    code_lines: int = 40,
) -> str:
    head = (
        f"{doc.lang.upper():>6}  {doc.signature}  \n"
        f"  ↳ {doc.path}:{doc.start_line}-{doc.end_line}  "
        f"score={score:.3f}  "
        f"[code:{parts['code']:.2f} sum:{parts['summary']:.2f} "
        f"id:{parts['idents']:.2f} bm25:{parts['bm25']:.2f}]"
    )
    summary = f"  summary: {doc.summary}"
    neighbors = []
    if doc.prev_doc_id and doc.prev_doc_id in index.docs:
        prev = index.docs[doc.prev_doc_id]
        neighbors.append(
            f"prev: {prev.signature} ({prev.path}:{prev.start_line}-{prev.end_line})"
        )
    if doc.next_doc_id and doc.next_doc_id in index.docs:
        nxt = index.docs[doc.next_doc_id]
        neighbors.append(
            f"next: {nxt.signature} ({nxt.path}:{nxt.start_line}-{nxt.end_line})"
        )
    neighbor_str = ("  " + " | ".join(neighbors)) if neighbors else ""
    code_block = ""
    if show_code:
        lines = doc.code.splitlines()
        if len(lines) > code_lines:
            lines = lines[:code_lines] + ["    ... (truncated) ..."]
        code_text = "\n".join("    " + line for line in lines)
        code_block = f"\n  code:\n{code_text}"
    return "\n".join(part for part in [head, summary, neighbor_str, code_block] if part)
