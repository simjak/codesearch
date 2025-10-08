"""
Python symbol extraction via AST.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import List, Tuple

from ..models import SymbolDoc, attach_neighbors
from ..utils import read_text_lines, sha1, sha256, tokenize

__all__ = ["PythonExtractor"]


class PythonExtractor:
    def extract(self, path: Path, repo_root: Path) -> List[SymbolDoc]:
        lines = read_text_lines(path)
        src = "\n".join(lines)
        try:
            tree = ast.parse(src)
        except Exception:
            return []

        results: List[
            Tuple[int, int, str, str, str, List[str], str]
        ] = []  # (start, end, name, signature, code, identifiers, summary)

        def extract_signature(args: ast.arguments) -> str:
            parts = []
            for a in args.posonlyargs:
                parts.append(a.arg)
            if args.posonlyargs:
                parts.append("/")
            for a in args.args:
                parts.append(a.arg)
            if args.vararg:
                parts.append("*" + args.vararg.arg)
            for a in args.kwonlyargs:
                parts.append(a.arg + "=" + ("..." if True else ""))
            if args.kwarg:
                parts.append("**" + args.kwarg.arg)
            return "(" + ", ".join(parts) + ")"

        imports: List[str] = []

        class Stack:
            def __init__(self) -> None:
                self.names: List[str] = []

            def push(self, name: str) -> None:
                self.names.append(name)

            def pop(self) -> None:
                self.names.pop()

            def qual(self) -> str:
                return ".".join(self.names)

        stack = Stack()
        string_literals: List[str] = []

        class Visitor(ast.NodeVisitor):
            def visit_Import(self, node: ast.Import) -> None:
                for alias in node.names:
                    imports.append(alias.name)

            def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
                mod = node.module or ""
                for alias in node.names:
                    imports.append(f"{mod}.{alias.name}")

            def visit_Constant(self, node: ast.Constant) -> None:
                if isinstance(node.value, str) and len(node.value) <= 120:
                    string_literals.append(node.value)

            def visit_ClassDef(self, node: ast.ClassDef) -> None:
                stack.push(node.name)
                qual = stack.qual()
                start = getattr(node, "lineno", 1)
                end = getattr(node, "end_lineno", start)
                code = "\n".join(lines[start - 1 : end])
                identifiers = tokenize(node.name) + [
                    tok for imp in imports for tok in tokenize(imp)
                ]
                summary = (ast.get_docstring(node) or "").strip()
                results.append(
                    (start, end, qual, f"class {node.name}", code, identifiers, summary)
                )
                self.generic_visit(node)
                stack.pop()

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                qual = f"{stack.qual() + '.' if stack.names else ''}{node.name}"
                start = getattr(node, "lineno", 1)
                end = getattr(node, "end_lineno", start)
                code = "\n".join(lines[start - 1 : end])
                signature = f"def {node.name}{extract_signature(node.args)}"
                identifiers = tokenize(node.name) + [
                    tok for imp in imports for tok in tokenize(imp)
                ]
                summary = (ast.get_docstring(node) or "").strip()
                results.append(
                    (start, end, qual, signature, code, identifiers, summary)
                )
                self.generic_visit(node)

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
                qual = f"{stack.qual() + '.' if stack.names else ''}{node.name}"
                start = getattr(node, "lineno", 1)
                end = getattr(node, "end_lineno", start)
                code = "\n".join(lines[start - 1 : end])
                signature = f"async def {node.name}{extract_signature(node.args)}"
                identifiers = tokenize(node.name) + [
                    tok for imp in imports for tok in tokenize(imp)
                ]
                summary = (ast.get_docstring(node) or "").strip()
                results.append(
                    (start, end, qual, signature, code, identifiers, summary)
                )
                self.generic_visit(node)

        Visitor().visit(tree)

        docs: List[SymbolDoc] = []
        rel = str(path.relative_to(repo_root))
        short_literals = [tok for lit in string_literals for tok in tokenize(lit)]
        for start, end, name, signature, code, identifiers, summary in results:
            lang = "python"
            symbol_key = sha1(f"{lang}|{rel}|{name}")
            content_hash = sha256(code)
            doc_id = sha256(symbol_key + "|" + content_hash)
            if not summary:
                summary = (
                    f"{name} "
                    f"{'function' if signature.startswith(('def', 'async def')) else 'class'}"
                    f" in {rel}."
                )
            identifiers_full = identifiers + short_literals
            docs.append(
                SymbolDoc(
                    doc_id=doc_id,
                    symbol_key=symbol_key,
                    path=rel,
                    lang=lang,
                    name=name,
                    signature=signature,
                    start_line=start,
                    end_line=end,
                    code=code,
                    identifiers=identifiers_full,
                    summary=summary,
                    generation=0,
                )
            )

        attach_neighbors(docs)
        return docs
