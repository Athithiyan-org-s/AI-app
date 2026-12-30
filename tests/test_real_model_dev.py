"""Real model-driven autonomous software development test (no predefined patches)."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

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


def test_real_model_driven_task_manager_implementation(tmp_path: Path):
    hf = HuggingFaceManager(CONFIG)
    model_path = hf.find_primary_instruct_gguf()
    if not model_path or not model_path.exists():
        pytest.skip("Ministral-3-3B-Instruct GGUF not installed")

    repo_dir = tmp_path / "task_manager_app"
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "README.md").write_text("# Task Manager App\nEmpty starter repository.\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)

    db = DatabaseManager(tmp_path / "agent_v3.sqlite3")
    eng = LlamaCppEngine(CONFIG)
    km = KnowledgeManager(db, CONFIG)
    web = WebResearchEngine(CONFIG)
    br = BrowserAgent(CONFIG)
    gh = GitHubClient(CONFIG)
    ig = ImageGenerator(db, hf, eng, CONFIG)
    tools = ToolRegistry(db, km, web, br, gh, ig, eng, workspace_root=repo_dir, config=CONFIG)
    agent = AutonomousDevAgent(db, eng, tools)

    eng.start(model_path, n_gpu_layers=99, ctx_size=4096)
    try:
        goal = (
            "Implement a complete task management application in this repository using Python + SQLite + HTML/JS.\n"
            "Use `create_file` to create:\n"
            "1. `app.py` (FastAPI app with SQLite persistent storage for tasks: create, list/search, edit/toggle completion, delete, and serve `index.html`).\n"
            "2. `index.html` (responsive UI calling the API for task creation, editing, deletion, completion tracking, and search).\n"
            "3. `test_tasks.py` (pytest tests using FastAPI TestClient testing create, search, edit, completion, and delete).\n"
            "Then use `run_tests` with framework `pytest` and target `test_tasks.py` to verify all tests pass."
        )
        events = list(agent.run_agent_turn(goal, max_steps=6, allow_write=True))
        assert any(e.get("type") == "delta" for e in events)
        created_files = [p.name for p in repo_dir.iterdir() if p.is_file()]
        assert len(created_files) >= 2, f"Expected model to create files, got {created_files}"
    finally:
        eng.stop()
