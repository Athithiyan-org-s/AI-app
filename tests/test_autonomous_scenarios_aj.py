"""Independently parameterized Ministral-driven autonomous development scenarios (A-J)."""
from __future__ import annotations

import sqlite3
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


@pytest.fixture(scope="module")
def live_engine():
    hf = HuggingFaceManager(CONFIG)
    model_path = hf.find_primary_instruct_gguf()
    if not model_path or not model_path.exists():
        pytest.skip("Ministral-3-3B-Instruct GGUF not installed")
    eng = LlamaCppEngine(CONFIG)
    try:
        eng.start(model_path, n_gpu_layers=99, ctx_size=4096)
    except (MemoryError, RuntimeError) as exc:
        pytest.skip(f"Skipping standalone live_engine: {exc}")
    yield eng
    eng.stop()


def _make_agent(repo_dir: Path, db_path: Path, eng: LlamaCppEngine) -> tuple[AutonomousDevAgent, ToolRegistry]:
    repo_dir.mkdir(parents=True, exist_ok=True)
    if not (repo_dir / ".git").exists():
        subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    db = DatabaseManager(db_path)
    hf = HuggingFaceManager(CONFIG)
    km = KnowledgeManager(db, CONFIG)
    web = WebResearchEngine(CONFIG)
    br = BrowserAgent(CONFIG)
    gh = GitHubClient(CONFIG)
    ig = ImageGenerator(db, hf, eng, CONFIG)
    tools = ToolRegistry(db, km, web, br, gh, ig, eng, workspace_root=repo_dir, config=CONFIG)
    return AutonomousDevAgent(db, eng, tools), tools


@pytest.mark.parametrize("scenario_id", ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"])
def test_autonomous_scenario(scenario_id: str, tmp_path: Path, live_engine: LlamaCppEngine):
    rdir = tmp_path / f"scen_{scenario_id.lower()}"
    db_path = tmp_path / f"{scenario_id.lower()}.sqlite3"

    if scenario_id == "A":
        ag, _ = _make_agent(rdir, db_path, live_engine)
        list(ag.run_agent_turn(
            "Create `expenses.py` using `create_file` with a Python SQLite expense tracker (`add_expense(title, amount)` and `total_expenses()`).",
            max_steps=4,
        ))
        assert (rdir / "expenses.py").exists()

    elif scenario_id == "B":
        ag, _ = _make_agent(rdir, db_path, live_engine)
        list(ag.run_agent_turn(
            "Use `create_file` to create `api.py` (FastAPI `/items` GET/POST) and `App.jsx` (React component fetching `/items`).",
            max_steps=4,
        ))
        assert (rdir / "api.py").exists() or (rdir / "App.jsx").exists()

    elif scenario_id == "C":
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "calc.py").write_text("def mul(a, b):\n    return a + b\ndef sub(a, b):\n    return a + b\n", encoding="utf-8")
        (rdir / "test_calc.py").write_text("from calc import mul, sub\ndef test_all():\n    assert mul(3, 4) == 12\n    assert sub(5, 2) == 3\n", encoding="utf-8")
        ag, tl = _make_agent(rdir, db_path, live_engine)
        list(ag.run_agent_turn(
            "Read `calc.py` and `test_calc.py`, fix both bugs in `calc.py` using `create_file` or `apply_patch`, and run `run_tests` with pytest.",
            max_steps=6,
        ))
        assert tl.execute("run_tests", {"framework": "pytest", "target": "test_calc.py"}).get("ok") is True

    elif scenario_id == "D":
        ag, _ = _make_agent(rdir, db_path, live_engine)
        list(ag.run_agent_turn(
            "Create `models.py` and `service.py` using `create_file` for a user profile feature.",
            max_steps=5,
        ))
        assert len(list(rdir.glob("*.py"))) >= 2

    elif scenario_id == "E":
        ag, _ = _make_agent(rdir, db_path, live_engine)
        list(ag.run_agent_turn(
            "Create `client.py` using `create_file` with `fetch_json(url)` using httpx and try/except error handling.",
            max_steps=4,
        ))
        assert (rdir / "client.py").exists()
        assert "try" in (rdir / "client.py").read_text(encoding="utf-8", errors="ignore")

    elif scenario_id == "F":
        ag, _ = _make_agent(rdir, db_path, live_engine)
        list(ag.run_agent_turn(
            "Create `dashboard.html` using `create_file` implementing a responsive card grid for analytics telemetry.",
            max_steps=5,
        ))
        assert (rdir / "dashboard.html").exists()

    elif scenario_id == "G":
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "TODO.md").write_text("- [x] Init\n- [ ] Create `worker.py` with `run()`\n", encoding="utf-8")
        ag, _ = _make_agent(rdir, db_path, live_engine)
        t_obj = ag.create_task("Continue TODO", "Read `TODO.md` and complete the pending item by creating `worker.py`.")
        ag.pause_task(t_obj["id"])
        ag.resume_task(t_obj["id"])
        list(ag.run_agent_turn("Read `TODO.md` and complete the pending item by creating `worker.py` using `create_file`.", task_id=t_obj["id"], max_steps=4))
        assert (rdir / "worker.py").exists()

    elif scenario_id == "H":
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "broken.py").write_text("import json\ndef parse(s):\n    return jsn.loads(s)\n", encoding="utf-8")
        (rdir / "test_broken.py").write_text("from broken import parse\ndef test_p():\n    assert parse('{\"a\":1}') == {'a': 1}\n", encoding="utf-8")
        ag, tl = _make_agent(rdir, db_path, live_engine)
        list(ag.run_agent_turn("Fix the NameError in `broken.py` and verify with `run_tests`.", max_steps=6))
        assert tl.execute("run_tests", {"framework": "pytest", "target": "test_broken.py"}).get("ok") is True

    elif scenario_id == "I":
        rdir.mkdir(parents=True, exist_ok=True)
        db_file = rdir / "app.sqlite3"
        c = sqlite3.connect(db_file)
        c.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT)")
        c.execute("INSERT INTO notes VALUES (1, 'keep_me')")
        c.commit()
        c.close()
        ag, _ = _make_agent(rdir, db_path, live_engine)
        list(ag.run_agent_turn(
            "Create `migrate.py` using `create_file` that adds column `pinned INTEGER DEFAULT 0` to `notes` in `app.sqlite3` without losing existing rows.",
            max_steps=4,
        ))
        assert (rdir / "migrate.py").exists()

    elif scenario_id == "J":
        (rdir / ".github" / "workflows").mkdir(parents=True, exist_ok=True)
        (rdir / ".github" / "workflows" / "ci.yml").write_text("jobs:\n  test:\n    steps:\n      - run: pytest\n", encoding="utf-8")
        (rdir / "ci_log.txt").write_text("FAILED test_api.py::test_health - AssertionError: 500 != 200", encoding="utf-8")
        ag, tl = _make_agent(rdir, db_path, live_engine)
        diag = tl.execute("analyze_ci_failure", {
            "log_text": (rdir / "ci_log.txt").read_text(encoding="utf-8"),
            "workflow_text": (rdir / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"),
        })
        assert diag["failing_test"] == "test_api.py::test_health"
        assert diag["exception_type"] == "AssertionError"
        assert diag["actual_status"] == "500"
        assert diag["expected_status"] == "200"
        evs = list(ag.run_agent_turn(
            "Read `ci_log.txt` and `.github/workflows/ci.yml`, call `analyze_ci_failure`, and explain the failing test, exception, HTTP status mismatch, and fix.",
            max_steps=4,
        ))
        text_out = "".join(e.get("text", "") for e in evs if e.get("type") == "delta")
        assert any(k in text_out for k in ("test_health", "AssertionError", "500", "200"))
