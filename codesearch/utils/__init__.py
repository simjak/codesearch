"""
Text and hashing utilities shared across the code-search prototype.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import List

__all__ = [
    "STOPWORDS",
    "split_camel_snake",
    "tokenize",
    "sha1",
    "sha256",
    "read_text_lines",
]

_WORD_RE = re.compile(r"[A-Za-z0-9_]+")


def split_camel_snake(s: str) -> List[str]:
    """Split camelCase / snake_case / kebab-case identifiers into tokens."""
    s = s.replace("-", "_")
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s)
    s = s.replace("_", " ")
    tokens = [t.lower() for t in _WORD_RE.findall(s)]
    return [t for t in tokens if t]


STOPWORDS = set(
    """a an and the to in on for of by with is are be or if else when from this that as it at into out
over under then while return true false none null not no yes do does did done can could should would may might
let var const new class def function lambda pass break continue try except finally raise import export package
public private protected static final void int float double string bool boolean bytes byte char null self cls
""".split()
)


def tokenize(text: str) -> List[str]:
    """Tokenize text, removing stopwords and splitting camel/snake case."""
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    text = text.replace("_", " ")
    tokens = [t.lower() for t in _WORD_RE.findall(text)]
    return [t for t in tokens if t and t not in STOPWORDS]


def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def read_text_lines(path: Path) -> List[str]:
    """Read file contents as UTF-8, tolerant of decoding issues."""
    try:
        return path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return []
