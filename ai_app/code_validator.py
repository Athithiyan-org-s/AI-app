"""Static analysis, completeness checking, and isolated sandbox execution for generated code."""
from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

_CODE_BLOCK_RE = re.compile(r"```([A-Za-z0-9_+-]*)\n([\s\S]*?)```")
_TODO_RE = re.compile(r"\b(?:TODO|FIXME|PLACEHOLDER|pass\s*#\s*implement)\b", re.IGNORECASE)


def extract_code_blocks(text: str) -> list[tuple[str, str]]:
    return [(lang.strip().lower(), body) for lang, body in _CODE_BLOCK_RE.findall(text or "")]


def analyze_python_code(code: str, required_symbols: list[str] | None = None) -> dict[str, Any]:
    issues: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {
            "ok": False,
            "syntax_error": f"Line {exc.lineno}: {exc.msg}",
            "issues": [f"python_syntax_error: {exc.msg} (line {exc.lineno})"],
            "defined_symbols": [],
        }

    defined_symbols: list[str] = []
    placeholder_funcs: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined_symbols.append(node.name)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                body = [n for n in node.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))]
                if len(body) == 1:
                    stmt = body[0]
                    if isinstance(stmt, ast.Pass):
                        placeholder_funcs.append(node.name)
                    elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and stmt.value.value is Ellipsis:
                        placeholder_funcs.append(node.name)
                    elif isinstance(stmt, ast.Raise) and isinstance(stmt.exc, ast.Call):
                        fn = getattr(stmt.exc.func, "id", "")
                        if fn == "NotImplementedError":
                            placeholder_funcs.append(node.name)

    if placeholder_funcs:
        issues.append(f"placeholder_implementation: {', '.join(placeholder_funcs[:4])}")
    if _TODO_RE.search(code):
        issues.append("todo_placeholder_comment")

    missing_syms = [s for s in (required_symbols or []) if s not in defined_symbols]
    if missing_syms:
        issues.append(f"missing_requested_symbols: {', '.join(missing_syms)}")

    return {
        "ok": len(issues) == 0,
        "syntax_error": "",
        "issues": issues,
        "defined_symbols": defined_symbols,
        "placeholder_functions": placeholder_funcs,
        "missing_symbols": missing_syms,
    }


def run_python_sandboxed(code: str, timeout_s: float = 3.0) -> dict[str, Any]:
    """Execute Python code in an isolated temp dir with -I and stripped environment."""
    parsed = analyze_python_code(code)
    if parsed.get("syntax_error"):
        return {"ok": False, "executed": False, "error": parsed["syntax_error"], "stdout": "", "stderr": ""}

    safe_env = {
        "PATH": os.environ.get("PATH", ""),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
        "PYTHONIOENCODING": "utf-8",
    }
    with tempfile.TemporaryDirectory(prefix="tf_sandbox_") as tmpdir:
        script_path = Path(tmpdir) / "snippet.py"
        script_path.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmpdir,
                env=safe_env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            return {
                "ok": proc.returncode == 0,
                "executed": True,
                "returncode": proc.returncode,
                "stdout": (proc.stdout or "")[:4000],
                "stderr": (proc.stderr or "")[:4000],
            }
        except subprocess.TimeoutExpired:
            return {"ok": False, "executed": True, "error": f"Execution timed out after {timeout_s}s", "stdout": "", "stderr": ""}
