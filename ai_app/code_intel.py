"""Repository-aware codebase intelligence, AST symbol indexing, and impact analysis."""
from __future__ import annotations

import ast
import os
import re
import sqlite3
from pathlib import Path
from typing import Any

EXCLUDE_DIRS = {
    ".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build",
    ".next", ".turbo", "coverage", "DockerDesktopWSL", "ThinkFrame-AI", "data",
}
CODE_EXTS = {".py", ".js", ".mjs", ".ts", ".tsx", ".jsx", ".html", ".css", ".sql", ".ps1", ".json", ".md"}

_JS_SYMBOL_RE = re.compile(
    r"^\s*(?:export\s+)?(?:async\s+)?(?:function\s+([A-Za-z_]\w*)|class\s+([A-Za-z_]\w*)|const\s+([A-Za-z_]\w*)\s*=\s*(?:async\s*)?\()",
    re.MULTILINE,
)
_IMPORT_RE = re.compile(r"^\s*(?:import\s+.*?from\s+['\"]([^'\"]+)['\"]|from\s+([.\w]+)\s+import|import\s+([\w.]+))", re.MULTILINE)


class CodebaseIndex:
    def __init__(self, repo_root: Path, index_db_path: Path | None = None):
        self.repo_root = Path(repo_root).resolve()
        self.index_db = index_db_path or (self.repo_root / "data" / "code_index.sqlite3")
        self.index_db.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.index_db, timeout=10)
        c.row_factory = sqlite3.Row
        return c

    def _init_db(self) -> None:
        with self._conn() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS indexed_files (
                    rel_path TEXT PRIMARY KEY,
                    mtime REAL NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    imports_json TEXT DEFAULT '[]'
                );
                CREATE TABLE IF NOT EXISTS symbols (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    rel_path TEXT NOT NULL,
                    name TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    line INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_symbols_name ON symbols(name);
                CREATE VIRTUAL TABLE IF NOT EXISTS fts_code USING fts5(
                    rel_path UNINDEXED,
                    content
                );
            """)

    def index_repository(self, incremental: bool = True) -> dict[str, int]:
        indexed = 0
        skipped = 0
        symbol_count = 0

        with self._conn() as db:
            existing = {
                r["rel_path"]: r["mtime"]
                for r in db.execute("SELECT rel_path, mtime FROM indexed_files").fetchall()
            }
            seen: set[str] = set()

            for root, dirs, files in os.walk(self.repo_root):
                dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS and not d.startswith(".")]
                for fname in files:
                    p = Path(root) / fname
                    if p.suffix.lower() not in CODE_EXTS:
                        continue
                    rel = p.relative_to(self.repo_root).as_posix()
                    seen.add(rel)
                    stat = p.stat()
                    if stat.st_size > 512_000:
                        continue
                    if incremental and rel in existing and abs(existing[rel] - stat.st_mtime) < 0.01:
                        skipped += 1
                        continue

                    text = p.read_text(encoding="utf-8", errors="ignore")
                    symbols, imports = self._extract_symbols_and_imports(p.suffix.lower(), text)

                    db.execute("DELETE FROM symbols WHERE rel_path=?", (rel,))
                    db.execute("DELETE FROM fts_code WHERE rel_path=?", (rel,))
                    db.execute(
                        "INSERT OR REPLACE INTO indexed_files(rel_path, mtime, size_bytes, imports_json) VALUES (?, ?, ?, ?)",
                        (rel, stat.st_mtime, stat.st_size, str(imports)),
                    )
                    db.execute("INSERT INTO fts_code(rel_path, content) VALUES (?, ?)", (rel, text))
                    for name, kind, line in symbols:
                        db.execute(
                            "INSERT INTO symbols(rel_path, name, kind, line) VALUES (?, ?, ?, ?)",
                            (rel, name, kind, line),
                        )
                        symbol_count += 1
                    indexed += 1

            # Prune deleted files
            for old_rel in set(existing.keys()) - seen:
                db.execute("DELETE FROM indexed_files WHERE rel_path=?", (old_rel,))
                db.execute("DELETE FROM symbols WHERE rel_path=?", (old_rel,))
                db.execute("DELETE FROM fts_code WHERE rel_path=?", (old_rel,))

        return {"indexed_files": indexed, "skipped_files": skipped, "symbols_added": symbol_count}

    @staticmethod
    def _extract_symbols_and_imports(ext: str, text: str) -> tuple[list[tuple[str, str, int]], list[str]]:
        symbols: list[tuple[str, str, int]] = []
        imports: list[str] = []
        if ext == ".py":
            try:
                tree = ast.parse(text)
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        symbols.append((node.name, "function", node.lineno))
                    elif isinstance(node, ast.ClassDef):
                        symbols.append((node.name, "class", node.lineno))
                    elif isinstance(node, ast.Import):
                        for alias in node.names:
                            imports.append(alias.name)
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        imports.append(node.module)
                return symbols, imports
            except SyntaxError:
                pass

        for m in _JS_SYMBOL_RE.finditer(text):
            name = m.group(1) or m.group(2) or m.group(3)
            if name:
                line = text[:m.start()].count("\n") + 1
                kind = "class" if m.group(2) else "function"
                symbols.append((name, kind, line))
        for m in _IMPORT_RE.finditer(text):
            imp = m.group(1) or m.group(2) or m.group(3)
            if imp:
                imports.append(imp)
        return symbols, imports

    def find_symbol(self, name: str, limit: int = 20) -> list[dict[str, Any]]:
        with self._conn() as db:
            rows = db.execute(
                "SELECT rel_path, name, kind, line FROM symbols WHERE name LIKE ? ORDER BY name LIMIT ?",
                (f"%{name}%", limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def search_code(self, query: str, limit: int = 12) -> list[dict[str, Any]]:
        safe_q = " ".join(w for w in query.replace('"', " ").split() if w)
        if not safe_q:
            return []
        with self._conn() as db:
            try:
                rows = db.execute(
                    "SELECT rel_path, snippet(fts_code, 1, '>>>', '<<<', '...', 24) AS snippet FROM fts_code WHERE fts_code MATCH ? LIMIT ?",
                    (safe_q, limit),
                ).fetchall()
                return [dict(r) for r in rows]
            except sqlite3.OperationalError:
                return []

    def list_files(self, prefix: str = "", limit: int = 200) -> list[str]:
        with self._conn() as db:
            rows = db.execute(
                "SELECT rel_path FROM indexed_files WHERE rel_path LIKE ? ORDER BY rel_path LIMIT ?",
                (f"{prefix}%", limit),
            ).fetchall()
        return [r["rel_path"] for r in rows]

    def get_dependents(self, rel_path: str) -> list[str]:
        """Return files whose imports reference the module stem of rel_path."""
        stem = Path(rel_path).stem
        if not stem or stem == "__init__":
            return []
        with self._conn() as db:
            rows = db.execute("SELECT rel_path, imports_json FROM indexed_files").fetchall()
        dependents: list[str] = []
        for r in rows:
            if r["rel_path"] == rel_path:
                continue
            if stem in (r["imports_json"] or ""):
                dependents.append(r["rel_path"])
        return dependents

    def get_dependency_graph(self) -> dict[str, list[str]]:
        import ast as _ast
        with self._conn() as db:
            rows = db.execute("SELECT rel_path, imports_json FROM indexed_files").fetchall()
        graph: dict[str, list[str]] = {}
        for r in rows:
            try:
                graph[r["rel_path"]] = _ast.literal_eval(r["imports_json"] or "[]")
            except Exception:
                graph[r["rel_path"]] = []
        return graph
