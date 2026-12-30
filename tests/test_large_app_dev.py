"""Realistic multi-module repository autonomous development & preservation test."""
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


def _create_multimodule_repo(root: Path) -> None:
    (root / "backend").mkdir(parents=True, exist_ok=True)
    (root / "frontend").mkdir(parents=True, exist_ok=True)
    (root / "tests").mkdir(parents=True, exist_ok=True)

    (root / "backend" / "__init__.py").write_text("", encoding="utf-8")
    (root / "backend" / "db.py").write_text(
        "import sqlite3\n"
        "def init_db(path):\n"
        "    c = sqlite3.connect(path)\n"
        "    c.execute('CREATE TABLE IF NOT EXISTS items (id INTEGER PRIMARY KEY, name TEXT, qty INTEGER)')\n"
        "    c.commit()\n"
        "    return c\n",
        encoding="utf-8",
    )
    (root / "backend" / "service.py").write_text(
        "from backend.db import init_db\n"
        "def add_item(db_path, name, qty):\n"
        "    c = init_db(db_path)\n"
        "    c.execute('INSERT INTO items(name, qty) VALUES (?, ?)', (name, qty - 1))  # bug: qty - 1\n"
        "    c.commit()\n"
        "    c.close()\n"
        "def list_items(db_path):\n"
        "    c = init_db(db_path)\n"
        "    rows = c.execute('SELECT name, qty FROM items').fetchall()\n"
        "    c.close()\n"
        "    return rows\n",
        encoding="utf-8",
    )
    (root / "frontend" / "app.js").write_text(
        "export async function loadItems() { return fetch('/api/items').then(r => r.json()); }\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_service.py").write_text(
        "from backend.service import add_item, list_items\n"
        "def test_add_and_list(tmp_path):\n"
        "    db = str(tmp_path / 't.sqlite3')\n"
        "    add_item(db, 'Widget', 5)\n"
        "    assert list_items(db) == [('Widget', 5)]\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init"], cwd=root, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "dev@thinkframe.local"], cwd=root, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "ThinkFrame Dev"], cwd=root, check=True, capture_output=True)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init multi-module repo"], cwd=root, check=True, capture_output=True)


def test_large_multimodule_repo_repair_and_preservation(tmp_path: Path):
    hf = HuggingFaceManager(CONFIG)
    model_path = hf.find_primary_instruct_gguf()
    if not model_path or not model_path.exists():
        pytest.skip("Ministral-3-3B-Instruct GGUF not installed")

    repo = tmp_path / "inventory_app"
    _create_multimodule_repo(repo)

    db = DatabaseManager(tmp_path / "v32.sqlite3")
    eng = LlamaCppEngine(CONFIG)
    km = KnowledgeManager(db, CONFIG)
    web = WebResearchEngine(CONFIG)
    br = BrowserAgent(CONFIG)
    gh = GitHubClient(CONFIG)
    ig = ImageGenerator(db, hf, eng, CONFIG)
    tools = ToolRegistry(db, km, web, br, gh, ig, eng, workspace_root=repo, config=CONFIG)
    agent = AutonomousDevAgent(db, eng, tools)

    # Verify dependency graph detects backend/service.py depends on backend/db.py
    tools.code_index.index_repository(incremental=False)
    deps = tools.code_index.get_dependents("backend/db.py")
    assert "backend/service.py" in deps

    eng.start(model_path, n_gpu_layers=99, ctx_size=4096)
    try:
        list(agent.run_agent_turn(
            "Read `backend/service.py` and `tests/test_service.py`, fix the bug in `backend/service.py` so `add_item` stores `qty` instead of `qty - 1`, and run `run_tests` on `tests/test_service.py`.",
            max_steps=5,
        ))
        res = tools.execute("run_tests", {"framework": "pytest", "target": "tests/test_service.py"})
        assert res["ok"] is True
        # Existing frontend/app.js must be preserved untouched
        assert "loadItems" in (repo / "frontend" / "app.js").read_text(encoding="utf-8")
    finally:
        eng.stop()
