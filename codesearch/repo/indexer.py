"""
Repository traversal, indexing, and optional git clone helpers.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Dict, List

from tqdm import tqdm

from ..extractors import extract_symbols
from ..index import InMemoryIndex

__all__ = ["RepoIndexer", "clone_or_update"]


class RepoIndexer:
    def __init__(self, repo_path: Path, index: InMemoryIndex):
        self.repo_path = repo_path
        self.index = index
        self._file_mtime: Dict[str, float] = {}

    def discover_files(self) -> List[Path]:
        exts = {".py", ".js", ".ts"}
        files: List[Path] = []
        for root, _dirs, filenames in os.walk(self.repo_path):
            parts = Path(root).parts
            if any(segment.startswith(".") for segment in parts):
                continue
            if (
                "node_modules" in parts
                or "venv" in parts
                or "__pycache__" in parts
            ):
                continue
            for filename in filenames:
                path = Path(root) / filename
                if path.suffix in exts:
                    files.append(path)
        return files

    def initial_index(self) -> None:
        files = self.discover_files()
        symbols = []
        for path in tqdm(files, desc="Extracting symbols"):
            symbols.extend(extract_symbols(path, self.repo_path))
            self._file_mtime[str(path)] = os.path.getmtime(path)
        for symbol in symbols:
            self.index._add_doc(symbol)
        self.index.finalize()

    def reindex_changed(self) -> int:
        changed_symbols = []
        seen_paths = set()

        for path in self.discover_files():
            seen_paths.add(str(path))
            mtime = os.path.getmtime(path)
            if str(path) not in self._file_mtime or mtime > self._file_mtime[str(path)]:
                docs = extract_symbols(path, self.repo_path)
                changed_symbols.extend(docs)
                self._file_mtime[str(path)] = mtime

        for old_path in list(self._file_mtime.keys()):
            if old_path not in seen_paths:
                rel = str(Path(old_path).relative_to(self.repo_path))
                self.index.remove_path(rel)
                del self._file_mtime[old_path]

        if changed_symbols:
            self.index.upsert_symbols(changed_symbols)
        return len(changed_symbols)

    def watch(self, interval: float = 2.0) -> None:
        print(f"[watch] polling every {interval}s for changes... Ctrl+C to stop.")
        try:
            while True:
                changed = self.reindex_changed()
                if changed:
                    print(f"[watch] reindexed {changed} changed symbols")
                time.sleep(interval)
        except KeyboardInterrupt:
            print("[watch] stopped.")


def clone_or_update(git_url: str, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    name = git_url.strip("/").split("/")[-1]
    if name.endswith(".git"):
        name = name[:-4]
    target = dest_dir / name
    if target.exists():
        try:
            subprocess.check_call(
                ["git", "-C", str(target), "pull", "--rebase"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except subprocess.CalledProcessError:
            print("[git] pull failed; continuing with existing checkout")
    else:
        subprocess.check_call(["git", "clone", "--depth", "1", git_url, str(target)])
    return target
