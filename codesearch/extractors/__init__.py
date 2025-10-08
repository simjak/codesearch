"""
Language-specific symbol extractors.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from ..models import SymbolDoc
from .javascript import JSExtractor
from .python import PythonExtractor

__all__ = ["extract_symbols"]

_EXTRACTORS: Dict[str, object] = {
    ".py": PythonExtractor(),
    ".js": JSExtractor(),
    ".ts": JSExtractor(),
}


def extract_symbols(path: Path, repo_root: Path) -> List[SymbolDoc]:
    extractor = _EXTRACTORS.get(path.suffix)
    if extractor is None:
        return []
    return extractor.extract(path, repo_root)
