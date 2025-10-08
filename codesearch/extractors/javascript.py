"""
Heuristic JavaScript / TypeScript symbol extraction using regexes.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List

from ..models import SymbolDoc, attach_neighbors
from ..utils import sha1, sha256, tokenize, read_text_lines

__all__ = ["JSExtractor"]


class JSExtractor:
    FUNC_PAT = re.compile(
        r"^\s*(export\s+)?(async\s+)?function\s+([A-Za-z0-9_]+)\s*\(",
        re.MULTILINE,
    )
    CLASS_PAT = re.compile(
        r"^\s*(export\s+)?class\s+([A-Za-z0-9_]+)\s*", re.MULTILINE
    )
    ARROW_PAT = re.compile(
        r"^\s*(export\s+)?(const|let|var)\s+([A-Za-z0-9_]+)\s*=\s*\([^)]*\)\s*=>",
        re.MULTILINE,
    )

    def extract(self, path: Path, repo_root: Path) -> List[SymbolDoc]:
        lines = read_text_lines(path)
        src = "\n".join(lines)

        starts = []
        for match in self.CLASS_PAT.finditer(src):
            starts.append((match.start(), "class", match.group(2)))
        for match in self.FUNC_PAT.finditer(src):
            starts.append((match.start(), "func", match.group(3)))
        for match in self.ARROW_PAT.finditer(src):
            starts.append((match.start(), "arrow", match.group(3)))
        starts.sort(key=lambda x: x[0])

        docs: List[SymbolDoc] = []
        rel = str(path.relative_to(repo_root))
        for idx, (pos, kind, name) in enumerate(starts):
            start_line = src.count("\n", 0, pos) + 1
            end_pos = starts[idx + 1][0] if idx + 1 < len(starts) else len(src)
            end_line = src.count("\n", 0, end_pos) + 1
            code = "\n".join(lines[start_line - 1 : end_line])
            lang = "javascript" if path.suffix == ".js" else "typescript"
            symbol_key = sha1(f"{lang}|{rel}|{name}")
            content_hash = sha256(code)
            doc_id = sha256(symbol_key + "|" + content_hash)
            signature = f"{'class' if kind == 'class' else 'function'} {name}(...)"
            identifiers = tokenize(name)
            summary = f"{name} {('class' if kind == 'class' else 'function')} in {rel}."
            docs.append(
                SymbolDoc(
                    doc_id=doc_id,
                    symbol_key=symbol_key,
                    path=rel,
                    lang=lang,
                    name=name,
                    signature=signature,
                    start_line=start_line,
                    end_line=end_line,
                    code=code,
                    identifiers=identifiers,
                    summary=summary,
                    generation=0,
                )
            )

        attach_neighbors(docs)
        return docs
