"""Structured JSON-schema tool execution framework with permissions and audit logging."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .browser_agent import BrowserAgent
from .code_intel import CodebaseIndex
from .config import AppConfig, CONFIG, PROJECT_ROOT
from .database import DatabaseManager
from .documents import KnowledgeManager
from .github_integration import GitHubClient
from .image_gen import ImageGenerator
from .math_engine import evaluate_math
from .vision import analyze_image_with_engine
from .web_research import WebResearchEngine

_SECRET_RE = re.compile(r"(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sb_secret_[A-Za-z0-9_]+|Bearer\s+[A-Za-z0-9\-._~+/]+=*)")


def redact_secrets(text: str) -> str:
    return _SECRET_RE.sub("[REDACTED_SECRET]", text or "")


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    permission: str  # read | write | exec | network | git_write
    handler: Callable[[dict[str, Any]], dict[str, Any]]


class ToolRegistry:
    def __init__(
        self,
        db: DatabaseManager,
        knowledge: KnowledgeManager,
        web: WebResearchEngine,
        browser: BrowserAgent,
        github: GitHubClient,
        image_gen: ImageGenerator,
        engine: Any,
        workspace_root: Path = PROJECT_ROOT,
        config: AppConfig = CONFIG,
        connector_registry: Any = None,
    ):
        self.db = db
        self.knowledge = knowledge
        self.web = web
        self.browser = browser
        self.github = github
        self.image_gen = image_gen
        self.engine = engine
        self.workspace_root = Path(workspace_root).resolve()
        self.config = config
        if connector_registry is None:
            from .connectors import ConnectorRegistry
            connector_registry = ConnectorRegistry(config)
        self.connectors = connector_registry
        from .connectors.workflows import CrossAppWorkflowEngine
        self.workflow_engine = CrossAppWorkflowEngine(self.connectors, db=db)
        self.code_index = CodebaseIndex(self.workspace_root)
        self._tools: dict[str, ToolSpec] = {}
        self.protected_tests: set[str] = set()
        self._register_all()

    def snapshot_protected_tests(self) -> set[str]:
        """Record existing test files so autonomous repair cannot alter acceptance tests."""
        protected: set[str] = set()
        for p in self.workspace_root.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(self.workspace_root).as_posix()
            if any(part in rel.split("/") for part in (".git", "node_modules", ".venv", "venv", "data")):
                continue
            name = p.name.lower()
            if name.startswith("test_") or name.endswith(("_test.py", ".test.js", ".test.mjs", ".spec.ts", ".spec.js")):
                protected.add(rel)
        self.protected_tests = protected
        return protected

    def _safe_path(self, rel_or_abs: str, root: Path | None = None) -> Path:
        base = (root or self.workspace_root).resolve()
        candidate = (base / rel_or_abs).resolve() if not Path(rel_or_abs).is_absolute() else Path(rel_or_abs).resolve()
        if not str(candidate).startswith(str(base)):
            raise PermissionError(f"Path traversal blocked outside {base}: {rel_or_abs}")
        return candidate

    def _register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def list_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "permission": t.permission,
                "parameters": t.parameters,
            }
            for t in self._tools.values()
        ]

    def execute(self, name: str, args: dict[str, Any] | None = None, allow_write: bool = True, allow_git_write: bool = False) -> dict[str, Any]:
        if args is not None and (not isinstance(args, dict) or len(json.dumps(args)) > 200000):
            return {"ok": False, "error": "Invalid or oversized tool arguments."}
        spec = self._tools.get(name)
        if not spec:
            return {"ok": False, "error": f"Unknown tool: {name}"}
        if spec.permission in ("write", "exec") and not allow_write:
            self.db.log_audit("tool", f"blocked:{name}", "", "denied")
            return {"ok": False, "error": f"Permission denied for {name} (write/exec disabled)."}
        if spec.permission == "git_write" and not allow_git_write:
            self.db.log_audit("tool", f"blocked:{name}", "", "denied")
            return {"ok": False, "error": f"Permission denied for {name} (explicit authorization required)."}

        try:
            res = spec.handler(args or {})
            self.db.log_audit("tool", name, json.dumps(sorted((args or {}).keys()))[:300], "ok" if res.get("ok", True) else "error")
            return res
        except Exception as exc:
            self.db.log_audit("tool", name, json.dumps(sorted((args or {}).keys()))[:300], "exception", {"error": type(exc).__name__})
            return {"ok": False, "error": redact_secrets(str(exc))}

    def _register_all(self) -> None:
        self._register(ToolSpec(
            name="list_files",
            description="List indexed repository files.",
            parameters={"prefix": "string"},
            permission="read",
            handler=lambda a: {"ok": True, "files": self.code_index.list_files(a.get("prefix", ""), int(a.get("limit", 200)))},
        ))
        self._register(ToolSpec(
            name="read_file",
            description="Read a file inside the workspace.",
            parameters={"path": "string", "start_line": "int", "end_line": "int"},
            permission="read",
            handler=self._t_read_file,
        ))
        self._register(ToolSpec(
            name="search_code",
            description="Full-text search across indexed codebase.",
            parameters={"query": "string"},
            permission="read",
            handler=lambda a: {"ok": True, "matches": self.code_index.search_code(a.get("query", ""), int(a.get("limit", 12)))},
        ))
        self._register(ToolSpec(
            name="find_symbol",
            description="Find function or class symbols in the codebase.",
            parameters={"name": "string"},
            permission="read",
            handler=lambda a: {"ok": True, "symbols": self.code_index.find_symbol(a.get("name", ""), int(a.get("limit", 20)))},
        ))
        self._register(ToolSpec(
            name="inspect_dependencies",
            description="Read package.json and requirements manifests.",
            parameters={},
            permission="read",
            handler=self._t_inspect_deps,
        ))
        self._register(ToolSpec(
            name="inspect_git_status",
            description="Inspect git branch, status, and recent commits.",
            parameters={},
            permission="read",
            handler=lambda a: {"ok": True, **self.github.git_status(self.workspace_root)},
        ))
        self._register(ToolSpec(
            name="inspect_git_diff",
            description="Inspect unstaged git diff.",
            parameters={},
            permission="read",
            handler=lambda a: {"ok": True, "diff": self.github.git_diff(self.workspace_root)[:12000]},
        ))
        self._register(ToolSpec(
            name="create_file",
            description="Create or overwrite a file in the workspace.",
            parameters={"path": "string", "content": "string"},
            permission="write",
            handler=self._t_create_file,
        ))
        self._register(ToolSpec(
            name="apply_patch",
            description="Replace target text in a workspace file.",
            parameters={"path": "string", "target": "string", "replacement": "string"},
            permission="write",
            handler=self._t_apply_patch,
        ))
        self._register(ToolSpec(
            name="run_tests",
            description="Run pytest or npm test in the workspace.",
            parameters={"framework": "pytest|npm|unittest", "target": "string"},
            permission="exec",
            handler=self._t_run_tests,
        ))
        self._register(ToolSpec(
            name="run_build",
            description="Run frontend or project build.",
            parameters={"command": "string"},
            permission="exec",
            handler=self._t_run_build,
        ))
        self._register(ToolSpec(
            name="inspect_browser",
            description="Open a URL in headless Playwright, capture screenshot, console errors, and failed requests.",
            parameters={"url": "string"},
            permission="network",
            handler=lambda a: self.browser.inspect_url(a.get("url", "")),
        ))
        self._register(ToolSpec(
            name="capture_screenshot",
            description="Capture a screenshot of a URL.",
            parameters={"url": "string", "full_page": "bool"},
            permission="network",
            handler=lambda a: self.browser.inspect_url(a.get("url", ""), full_page=bool(a.get("full_page", False))),
        ))
        self._register(ToolSpec(
            name="inspect_pull_request",
            description="List pull requests for a GitHub repository.",
            parameters={"repo": "string"},
            permission="network",
            handler=lambda a: {"ok": True, "prs": self.github.list_pull_requests(a.get("repo", ""))},
        ))
        self._register(ToolSpec(
            name="inspect_github_actions",
            description="Inspect GitHub Actions workflow runs.",
            parameters={"repo": "string"},
            permission="network",
            handler=lambda a: {"ok": True, "runs": self.github.get_actions_runs(a.get("repo", ""))},
        ))
        self._register(ToolSpec(
            name="analyze_ci_failure",
            description="Extract structured CI diagnostics (failing test, exception, status, root cause) from CI logs.",
            parameters={"log_text": "string", "workflow_text": "string"},
            permission="read",
            handler=self._t_analyze_ci,
        ))
        self._register(ToolSpec(
            name="create_commit",
            description="Create a git commit (requires explicit authorization).",
            parameters={"message": "string", "files": "list[string]"},
            permission="git_write",
            handler=lambda a: self.github.git_commit(self.workspace_root, a.get("message", "Update"), a.get("files")),
        ))
        self._register(ToolSpec(
            name="push_branch",
            description="Push a git branch (requires explicit authorization).",
            parameters={"branch": "string"},
            permission="git_write",
            handler=lambda a: self.github.git_push(self.workspace_root, a.get("branch", "main")),
        ))
        self._register(ToolSpec(
            name="search_web",
            description="Search the internet for current information.",
            parameters={"query": "string"},
            permission="network",
            handler=lambda a: self.web.search_web(a.get("query", ""), int(a.get("max_results", 6))),
        ))
        self._register(ToolSpec(
            name="read_webpage",
            description="Fetch and extract clean text from a webpage URL.",
            parameters={"url": "string"},
            permission="network",
            handler=lambda a: self.web.read_webpage(a.get("url", "")),
        ))
        self._register(ToolSpec(
            name="search_documentation",
            description="Search official library documentation online.",
            parameters={"library": "string", "topic": "string"},
            permission="network",
            handler=lambda a: self.web.search_web(f"{a.get('library', '')} {a.get('topic', '')} official documentation"),
        ))
        self._register(ToolSpec(
            name="retrieve_memory",
            description="Search persistent local memories.",
            parameters={"query": "string"},
            permission="read",
            handler=lambda a: {"ok": True, "memories": self.knowledge.search_memories(a.get("query", ""))},
        ))
        self._register(ToolSpec(
            name="search_documents",
            description="Search uploaded documents via FTS5.",
            parameters={"query": "string"},
            permission="read",
            handler=lambda a: {"ok": True, "chunks": self.knowledge.search_documents(a.get("query", ""))},
        ))
        self._register(ToolSpec(
            name="analyze_image",
            description="Analyze an uploaded image or screenshot using Ministral vision.",
            parameters={"path": "string", "prompt": "string"},
            permission="read",
            handler=lambda a: analyze_image_with_engine(self.engine, Path(a.get("path", "")), a.get("prompt", "Analyze this image.")),
        ))
        self._register(ToolSpec(
            name="generate_image",
            description="Generate an image locally using stable-diffusion.cpp.",
            parameters={"prompt": "string", "negative_prompt": "string", "width": "int", "height": "int", "steps": "int"},
            permission="exec",
            handler=lambda a: self.image_gen.generate(
                a.get("prompt", ""),
                negative_prompt=a.get("negative_prompt", "blurry, distorted, low quality"),
                width=int(a.get("width", 512)),
                height=int(a.get("height", 512)),
                steps=int(a.get("steps", 20)),
            ),
        ))
        self._register(ToolSpec(
            name="calculate",
            description="Execute deterministic mathematical calculation via SymPy/NumPy.",
            parameters={"expression": "string"},
            permission="read",
            handler=lambda a: evaluate_math(a.get("expression", "")),
        ))
        self._register(ToolSpec(
            name="connector_execute",
            description="Execute an authorized action on a connected app (github, google_drive, figma, vercel, gitlab, notion).",
            parameters={"provider": "string", "action": "string", "args": "object", "authorized": "boolean"},
            permission="network",
            handler=lambda a: self.connectors.execute(
                str(a.get("provider", "")),
                str(a.get("action", "")),
                a.get("args") if isinstance(a.get("args"), dict) else {},
                authorized=bool(a.get("authorized", False)),
            ),
        ))
        self._register(ToolSpec(
            name="connector_workflow",
            description="Run a cross-application workflow (figma_to_github, github_to_vercel, notion_to_development, gdrive_to_application, complete_product_development).",
            parameters={"workflow": "string", "params": "object", "authorized": "boolean"},
            permission="network",
            handler=lambda a: self.workflow_engine.run_workflow(
                str(a.get("workflow", "")),
                a.get("params") if isinstance(a.get("params"), dict) else {},
                authorized=bool(a.get("authorized", False)),
            ),
        ))

    def _t_read_file(self, args: dict[str, Any]) -> dict[str, Any]:
        p = self._safe_path(args["path"])
        if not p.exists() or not p.is_file():
            return {"ok": False, "error": f"File not found: {args['path']}"}
        lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
        start = max(1, int(args.get("start_line", 1)))
        end = min(len(lines), int(args.get("end_line", start + 250)))
        snippet = "\n".join(f"{i}: {lines[i - 1]}" for i in range(start, end + 1))
        return {"ok": True, "path": args["path"], "total_lines": len(lines), "content": snippet}

    def _t_inspect_deps(self, _args: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {"ok": True}
        pkg = self.workspace_root / "package.json"
        if pkg.exists():
            out["package_json"] = json.loads(pkg.read_text(encoding="utf-8"))
        req = self.workspace_root / "requirements.txt"
        if req.exists():
            out["requirements_txt"] = req.read_text(encoding="utf-8").splitlines()
        return out

    def _t_create_file(self, args: dict[str, Any]) -> dict[str, Any]:
        p = self._safe_path(args["path"])
        rel = p.relative_to(self.workspace_root).as_posix()
        if rel in self.protected_tests:
            return {"ok": False, "error": f"Protected existing test file `{rel}` cannot be modified. Fix the implementation file instead."}
        if p.exists() and p.suffix == ".py":
            old_defs = set(re.findall(r"^(?:def|class)\s+([A-Za-z_]\w*)", p.read_text(encoding="utf-8", errors="ignore"), re.M))
            new_defs = set(re.findall(r"^(?:def|class)\s+([A-Za-z_]\w*)", args.get("content", ""), re.M))
            dropped = sorted(old_defs - new_defs)
            if dropped:
                return {
                    "ok": False,
                    "error": f"Refused overwrite of `{rel}`: existing symbols {dropped} would be removed. Read `{rel}` and its tests first, and preserve existing function/class names.",
                }
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(args.get("content", ""), encoding="utf-8")
        self.code_index.index_repository(incremental=True)
        return {"ok": True, "path": rel}

    def _t_apply_patch(self, args: dict[str, Any]) -> dict[str, Any]:
        p = self._safe_path(args["path"])
        rel = p.relative_to(self.workspace_root).as_posix()
        if rel in self.protected_tests:
            return {"ok": False, "error": f"Protected existing test file `{rel}` cannot be modified. Fix the implementation file instead."}
        if not p.exists():
            return {"ok": False, "error": f"File not found: {args['path']}"}
        text = p.read_text(encoding="utf-8")
        target = args.get("target", "")
        if not target or target not in text:
            return {"ok": False, "error": "Target text not found in file."}
        p.write_text(text.replace(target, args.get("replacement", ""), 1), encoding="utf-8")
        self.code_index.index_repository(incremental=True)
        return {"ok": True, "path": rel}

    def _t_run_tests(self, args: dict[str, Any]) -> dict[str, Any]:
        fw = args.get("framework", "pytest")
        target = args.get("target", "")
        if target:
            if not isinstance(target, str) or target.startswith("-"):
                return {"ok": False, "error": "Expected a workspace test path."}
            path = (self.workspace_root / target).resolve()
            if not path.is_relative_to(self.workspace_root.resolve()) or not path.exists():
                return {"ok": False, "error": "Test path is outside the workspace or missing."}
        if fw == "pytest":
            cmd = [sys.executable, "-m", "pytest", "-q"] + ([target] if target else [])
        elif fw == "unittest":
            cmd = [sys.executable, "-m", "unittest", "discover", "-s", target or "tests"]
        elif fw == "npm":
            cmd = ["npm", "test"]
        else:
            return {"ok": False, "error": f"Unsupported test framework: {fw}"}
        proc = subprocess.run(cmd, cwd=self.workspace_root, capture_output=True, text=True, timeout=120)
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": redact_secrets(proc.stdout[-4000:]),
            "stderr": redact_secrets(proc.stderr[-2000:]),
        }

    def _t_run_build(self, args: dict[str, Any]) -> dict[str, Any]:
        cmd_str = args.get("command", "npm run build")
        allowed = ("npm run build", "npx tsc --noEmit")
        if cmd_str not in allowed:
            return {"ok": False, "error": f"Build command not allowlisted: {cmd_str}"}
        proc = subprocess.run(cmd_str.split(), cwd=self.workspace_root, capture_output=True, text=True, timeout=120, shell=(os.name == "nt"))
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout[-3000:],
            "stderr": proc.stderr[-2000:],
        }

    @staticmethod
    def _t_analyze_ci(args: dict[str, Any]) -> dict[str, Any]:
        log_text = args.get("log_text", "")
        wf_text = args.get("workflow_text", "")
        test_m = re.search(r"FAILED\s+([^\s:]+::[^\s-]+)", log_text)
        exc_m = re.search(r"([A-Za-z_]\w*(?:Error|Exception)):\s*(.+)", log_text)
        status_m = re.search(r"(\d{3})\s*!=\s*(\d{3})", log_text)
        line_m = re.search(r"([A-Za-z0-9_./\\-]+\.py):(\d+)", log_text)
        failing_test = test_m.group(1) if test_m else ""
        failing_file = failing_test.split("::")[0] if "::" in failing_test else (line_m.group(1) if line_m else "")
        return {
            "ok": True,
            "failing_test": failing_test,
            "failing_file": failing_file,
            "failing_line": int(line_m.group(2)) if line_m else None,
            "exception_type": exc_m.group(1) if exc_m else "",
            "exception_detail": exc_m.group(2).strip() if exc_m else "",
            "actual_status": status_m.group(1) if status_m else "",
            "expected_status": status_m.group(2) if status_m else "",
            "workflow_mentions_pytest": "pytest" in wf_text.lower(),
            "root_cause": f"{exc_m.group(1)} in {failing_test or failing_file}: {exc_m.group(2).strip()}" if exc_m else "See CI log",
            "recommended_fix": f"Inspect {failing_file} and fix the handler/assertion causing {exc_m.group(1) if exc_m else 'failure'}.",
        }
