from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None  # type: ignore

from ..models import SymbolDoc
from ..utils import tokenize


@dataclass
class DatasetItem:
    id: str
    query: str
    # For custom datasets we match relevance via regexes on doc fields.
    relevant_patterns: Optional[List[Dict[str, str]]] = None
    # For auto datasets we know the exact doc ids that are relevant.
    relevant_doc_ids: Optional[List[str]] = None
    k_override: Optional[int] = None


@dataclass
class Dataset:
    name: str
    items: List[DatasetItem]


def _compile_pattern(pat: Dict[str, str]):
    compiled = {}
    for key, val in pat.items():
        compiled[key] = re.compile(val, re.IGNORECASE)
    return compiled


def _match_doc_by_patterns(doc: SymbolDoc, compiled_patterns: List[Dict[str, "re.Pattern[str]"]]) -> bool:
    for pat in compiled_patterns:
        ok = True
        for field, regex in pat.items():
            if field == "path_regex":
                if not regex.search(doc.path):
                    ok = False; break
            elif field == "signature_regex":
                if not regex.search(doc.signature):
                    ok = False; break
            elif field == "name_regex":
                if not regex.search(doc.name):
                    ok = False; break
            elif field == "summary_regex":
                if not regex.search(doc.summary):
                    ok = False; break
            elif field == "lang_regex":
                if not regex.search(doc.lang):
                    ok = False; break
            else:
                ok = False; break
        if ok:
            return True
    return False


def resolve_relevant_doc_ids(items: List[DatasetItem], docs: Dict[str, SymbolDoc]) -> None:
    """For items that specify regex patterns, resolve to concrete doc_ids using current index."""
    # Precompute lists for traversal
    all_docs = list(docs.values())
    for it in items:
        if it.relevant_doc_ids is not None:
            continue
        if not it.relevant_patterns:
            continue
        compiled = [_compile_pattern(p) for p in it.relevant_patterns]
        matches = []
        for d in all_docs:
            if _match_doc_by_patterns(d, compiled):
                matches.append(d.doc_id)
        it.relevant_doc_ids = matches


def load_dataset(path: str) -> Dataset:
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        if yaml is None:
            raise RuntimeError("Install PyYAML to load YAML datasets, or provide a .json file.")
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    name = data.get("name", "dataset")
    items = []
    for row in data["queries"]:
        items.append(DatasetItem(
            id=row.get("id") or row["query"][:48],
            query=row["query"],
            relevant_patterns=row.get("relevant"),
            relevant_doc_ids=row.get("relevant_doc_ids"),
            k_override=row.get("k"),
        ))
    return Dataset(name=name, items=items)


def build_auto_dataset(mode: str, docs: Dict[str, SymbolDoc], n: int = 200, seed: int = 42) -> Dataset:
    """Build a synthetic dataset from the current index.
    Modes:
      - auto-ident:  query is symbol name tokens (camel/snake split)
      - auto-summary: query is the (trimmed) summary/docstring
    """
    rnd = random.Random(seed)
    pool = list(docs.values())
    # Prefer unique names for ident-mode to avoid ambiguity
    if mode == "auto-ident":
        name_counts: Dict[str, int] = {}
        for d in pool:
            name_counts[d.name] = name_counts.get(d.name, 0) + 1
        pool = [d for d in pool if name_counts[d.name] == 1]
    rnd.shuffle(pool)
    chosen = pool[:n] if n and n < len(pool) else pool

    items: List[DatasetItem] = []
    for d in chosen:
        if mode == "auto-ident":
            q = " ".join(tokenize(d.name))
            if not q.strip():
                q = d.name
        elif mode == "auto-summary":
            q = d.summary.strip()
            # Keep it reasonably short to mimic NL queries
            q = " ".join(q.split()[:24]) if q else f"{d.name} function"
        else:
            raise ValueError("mode must be 'auto-ident' or 'auto-summary'")
        items.append(DatasetItem(
            id=d.doc_id[:12],
            query=q,
            relevant_doc_ids=[d.doc_id],
        ))
    return Dataset(name=mode, items=items)
