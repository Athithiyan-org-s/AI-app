from types import SimpleNamespace

from ai_app.database import DatabaseManager
from ai_app.dev_agent import AutonomousDevAgent


def test_pause_and_retry_are_request_scoped(tmp_path, monkeypatch):
    monkeypatch.delenv("THINKFRAME_DATABASE_URL", raising=False)
    stopped = []
    engine = SimpleNamespace(cancel_active=stopped.append, cancelled=stopped.__contains__)
    agent = AutonomousDevAgent(DatabaseManager(tmp_path / "tasks.sqlite3"), engine, None)
    task = agent.create_task("Review", "Read changes")["id"]
    monkeypatch.setattr(agent, "_run_steps", lambda *args: iter([{"type": "status"}]))
    stream = agent.run_agent_turn("Read changes", task_id=task, request_id="first")
    next(stream)
    duplicate = agent.run_agent_turn("Read changes", task_id=task)
    assert next(duplicate)["type"] == "error"
    agent.pause_task(task)
    stream.close()
    assert stopped == ["first"]
    assert agent.get_task(task)["status"] == "paused"
    assert agent.resume_task(task)["status"] == "pending"
    monkeypatch.setattr(agent, "_run_steps", lambda *args: iter([{"type": "error", "message": "Offline"}]))
    list(agent.run_agent_turn("Read changes", task_id=task))
    assert agent.get_task(task)["status"] == "failed"
