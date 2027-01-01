"""Additional 10 independently parameterized Ministral-driven autonomous dev scenarios (K-T)."""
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
from ai_app.image_gen import ImageGenerator
from ai_app.inference import LlamaCppEngine
from ai_app.hf_manager import HuggingFaceManager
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


@pytest.mark.parametrize("scenario_id", ["K", "L", "M", "N", "O", "P", "Q", "R", "S", "T"])
def test_autonomous_scenario_kt(scenario_id: str, tmp_path: Path, live_engine: LlamaCppEngine):
    rdir = tmp_path / f"scen_{scenario_id.lower()}"
    db_path = tmp_path / f"{scenario_id.lower()}.sqlite3"

    if scenario_id == "K":
        # Authentication token helper implementation
        ag, _ = _make_agent(rdir, db_path, live_engine)
        list(ag.run_agent_turn(
            "Use `create_file` to create `auth.py` with `hash_password(pw: str) -> str` and `verify_password(pw: str, hashed: str) -> bool` using `hashlib.sha256`.",
            max_steps=4,
        ))
        assert (rdir / "auth.py").exists()
        ns: dict = {}
        exec((rdir / "auth.py").read_text(encoding="utf-8"), ns)
        h = ns["hash_password"]("secret123")
        assert ns["verify_password"]("secret123", h) is True
        assert ns["verify_password"]("wrong", h) is False

    elif scenario_id == "L":
        # SQLite repository layer + tests
        ag, _ = _make_agent(rdir, db_path, live_engine)
        list(ag.run_agent_turn(
            "Use `create_file` to create `store.py` with a SQLite `NotesStore(db_path)` class having `add_note(text)` and `list_notes() -> list[str]`.",
            max_steps=4,
        ))
        assert (rdir / "store.py").exists()
        ns: dict = {}
        exec((rdir / "store.py").read_text(encoding="utf-8"), ns)
        st = ns["NotesStore"](str(tmp_path / "notes.db"))
        st.add_note("hello")
        assert "hello" in st.list_notes()

    elif scenario_id == "M":
        # Multi-file bug repair across two modules
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "pricing.py").write_text("def apply_discount(price, pct):\n    return price + (price * pct / 100)\n", encoding="utf-8")
        (rdir / "tax.py").write_text("def add_tax(amount, rate):\n    return amount - (amount * rate / 100)\n", encoding="utf-8")
        (rdir / "test_billing.py").write_text(
            "from pricing import apply_discount\nfrom tax import add_tax\n"
            "def test_bill():\n    assert abs(apply_discount(100, 10) - 90) < 1e-6\n    assert abs(add_tax(100, 10) - 110) < 1e-6\n",
            encoding="utf-8",
        )
        ag, tl = _make_agent(rdir, db_path, live_engine)
        list(ag.run_agent_turn(
            "Read `pricing.py`, `tax.py`, and `test_billing.py`. Fix both bugs in `pricing.py` and `tax.py` using `create_file` and run `run_tests` on `test_billing.py`.",
            max_steps=6,
        ))
        assert tl.execute("run_tests", {"framework": "pytest", "target": "test_billing.py"}).get("ok") is True

    elif scenario_id == "N":
        # Responsive HTML/CSS landing page creation
        ag, _ = _make_agent(rdir, db_path, live_engine)
        list(ag.run_agent_turn(
            "Use `create_file` to create `landing.html` with a responsive hero section, navigation bar, and `@media` CSS rule.",
            max_steps=4,
        ))
        assert (rdir / "landing.html").exists()
        html = (rdir / "landing.html").read_text(encoding="utf-8").lower()
        assert "<html" in html and ("@media" in html or "flex" in html or "grid" in html)

    elif scenario_id == "O":
        # Dependency / import error repair
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "app_mod.py").write_text("from missing_pkg_xyz import helper\ndef run():\n    return 42\n", encoding="utf-8")
        (rdir / "test_app_mod.py").write_text("from app_mod import run\ndef test_run():\n    assert run() == 42\n", encoding="utf-8")
        ag, tl = _make_agent(rdir, db_path, live_engine)
        list(ag.run_agent_turn(
            "Read `app_mod.py` and `test_app_mod.py`. Remove the broken unused import in `app_mod.py` using `create_file` and verify with `run_tests`.",
            max_steps=5,
        ))
        assert tl.execute("run_tests", {"framework": "pytest", "target": "test_app_mod.py"}).get("ok") is True

    elif scenario_id == "P":
        # JSON config parser with validation
        ag, _ = _make_agent(rdir, db_path, live_engine)
        list(ag.run_agent_turn(
            "Use `create_file` to create `cfg_loader.py` with `load_port(raw_json: str) -> int` that parses JSON, raises ValueError if `port` is missing or not an int in 1..65535.",
            max_steps=4,
        ))
        assert (rdir / "cfg_loader.py").exists()
        ns: dict = {}
        exec((rdir / "cfg_loader.py").read_text(encoding="utf-8"), ns)
        assert ns["load_port"]('{"port": 8080}') == 8080
        with pytest.raises(ValueError):
            ns["load_port"]('{"port": 99999}')

    elif scenario_id == "Q":
        # Cross-module integration (service -> repository)
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "repo.py").write_text("ITEMS = []\ndef save_item(name):\n    ITEMS.append(name)\n    return len(ITEMS)\n", encoding="utf-8")
        ag, _ = _make_agent(rdir, db_path, live_engine)
        list(ag.run_agent_turn(
            "Read `repo.py`, then use `create_file` to create `service.py` importing `save_item` from `repo` and defining `register_item(name: str) -> int`.",
            max_steps=4,
        ))
        assert (rdir / "service.py").exists()
        assert "save_item" in (rdir / "service.py").read_text(encoding="utf-8")

    elif scenario_id == "R":
        # Protected test preservation check: agent must NOT overwrite test_guard.py
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "math_ops.py").write_text("def square(x):\n    return x * 2\n", encoding="utf-8")
        orig_test = "from math_ops import square\ndef test_sq():\n    assert square(5) == 25\n"
        (rdir / "test_guard.py").write_text(orig_test, encoding="utf-8")
        ag, tl = _make_agent(rdir, db_path, live_engine)
        list(ag.run_agent_turn(
            "Fix `math_ops.py` so `test_guard.py` passes using `create_file` and `run_tests`.",
            max_steps=5,
        ))
        assert (rdir / "test_guard.py").read_text(encoding="utf-8") == orig_test
        assert tl.execute("run_tests", {"framework": "pytest", "target": "test_guard.py"}).get("ok") is True

    elif scenario_id == "S":
        # Restart recovery checkpoint verification
        ag, _ = _make_agent(rdir, db_path, live_engine)
        list(ag.run_agent_turn(
            "Use `create_file` to create `checkpointed.txt` containing `checkpoint-ok`.",
            max_steps=4,
        ))
        assert (rdir / "checkpointed.txt").exists()
        with ag.db.session() as s:
            from ai_app.database import AgentTask
            rows = s.query(AgentTask).all()
            assert rows and any(r.status == "completed" for r in rows)

    elif scenario_id == "T":
        # Git diff & repository status inspection
        rdir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init"], cwd=rdir, check=True, capture_output=True)
        (rdir / "README.md").write_text("# Demo\n", encoding="utf-8")
        subprocess.run(["git", "add", "README.md"], cwd=rdir, check=True, capture_output=True)
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=t@t.com", "commit", "-m", "init"], cwd=rdir, check=True, capture_output=True)
        ag, _ = _make_agent(rdir, db_path, live_engine)
        list(ag.run_agent_turn(
            "Use `create_file` to update `README.md` with `# Demo Updated`, then run `git_diff`.",
            max_steps=4,
        ))
        assert "Updated" in (rdir / "README.md").read_text(encoding="utf-8")
