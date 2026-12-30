"""End-to-end verification of AutonomousDevAgent, ToolRegistry, CodebaseIndex, and Task Checkpoints on an isolated disposable repo."""
from __future__ import annotations

import subprocess
from pathlib import Path

from ai_app.browser_agent import BrowserAgent
from ai_app.config import CONFIG
from ai_app.database import DatabaseManager
from ai_app.dev_agent import AutonomousDevAgent
from ai_app.documents import KnowledgeManager
from ai_app.github_integration import GitHubClient
from ai_app.hf_manager import HuggingFaceManager
from ai_app.image_gen import ImageGenerator
from ai_app.inference import LlamaCppEngine
from ai_app.tools import ToolRegistry
from ai_app.web_research import WebResearchEngine


def _init_disposable_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "app.py").write_text(
        "def add(a: int, b: int) -> int:\n"
        "    return a - b  # controlled bug\n",
        encoding="utf-8",
    )
    (repo_dir / "index.html").write_text(
        "<script>fetch('/api/wrong_endpoint')</script>\n",
        encoding="utf-8",
    )
    (repo_dir / "test_app.py").write_text(
        "from app import add\n\n"
        "def test_add():\n"
        "    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@thinkframe.local"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "ThinkFrame Test"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "add", "-A"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial buggy repo"], cwd=repo_dir, check=True, capture_output=True)


def test_disposable_repo_debug_repair_and_checkpoints(tmp_path: Path):
    repo_dir = tmp_path / "disposable_repo"
    _init_disposable_repo(repo_dir)

    db = DatabaseManager(tmp_path / "test_v3.sqlite3")
    hf = HuggingFaceManager(CONFIG)
    eng = LlamaCppEngine(CONFIG)
    km = KnowledgeManager(db, CONFIG)
    web = WebResearchEngine(CONFIG)
    br = BrowserAgent(CONFIG)
    gh = GitHubClient(CONFIG)
    ig = ImageGenerator(db, hf, eng, CONFIG)
    tools = ToolRegistry(db, km, web, br, gh, ig, eng, workspace_root=repo_dir, config=CONFIG)
    agent = AutonomousDevAgent(db, eng, tools)

    # 1. Index & discover files/symbols
    idx_res = tools.code_index.index_repository(incremental=False)
    assert idx_res["indexed_files"] >= 3
    assert any(s["name"] == "add" for s in tools.code_index.find_symbol("add"))

    # 2. Reproduce controlled failure
    fail_res = tools.execute("run_tests", {"framework": "pytest", "target": "test_app.py"})
    assert fail_res["ok"] is False

    # 3. Repair backend bug + frontend/backend integration mismatch
    p1 = tools.execute("apply_patch", {
        "path": "app.py",
        "target": "return a - b  # controlled bug",
        "replacement": "return a + b",
    })
    assert p1["ok"] is True

    p2 = tools.execute("apply_patch", {
        "path": "index.html",
        "target": "/api/wrong_endpoint",
        "replacement": "/api/add",
    })
    assert p2["ok"] is True

    # 4. Verify tests now pass & git diff reflects changes
    pass_res = tools.execute("run_tests", {"framework": "pytest", "target": "test_app.py"})
    assert pass_res["ok"] is True

    diff_res = tools.execute("inspect_git_diff", {})
    assert "+    return a + b" in diff_res["diff"]
    assert "+<script>fetch('/api/add')</script>" in diff_res["diff"]

    # 5. Task lifecycle: create, checkpoint, pause, cancel
    task = agent.create_task("Repair disposable repo", "Fix add() and /api/add", project_id=None)
    tid = task["id"]
    agent._checkpoint(tid, "patched_files", "implement_changes", {"files": ["app.py", "index.html"]})
    agent.pause_task(tid)
    assert agent.get_task(tid)["status"] == "paused"
    agent.cancel_task(tid)
    assert agent.get_task(tid)["status"] == "cancelled"
    assert len(agent.get_task(tid)["checkpoints"]) >= 1
