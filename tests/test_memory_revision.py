import pytest

from ai_app.database import DatabaseManager, Project
from ai_app.documents import KnowledgeManager


def test_reviewed_instruction_revision_and_scope(monkeypatch, tmp_path):
    monkeypatch.delenv("THINKFRAME_DATABASE_URL", raising=False)
    db = DatabaseManager(tmp_path / "review.sqlite3")
    with db.session() as session:
        session.add(Project(id="alpha", name="Alpha"))
    memory = KnowledgeManager(db)
    old = memory.add_memory("Use metric units", "instruction", "alpha")
    assert memory.update_memory(old["id"], None, old["content"], "Use litres") is None
    memory.update_memory(old["id"], "alpha", old["content"], "Use litres")
    with pytest.raises(ValueError):
        memory.update_memory(old["id"], "alpha", old["content"], "Stale edit")
    assert memory.retrieve_relevant_memories("Plan a shopping list", "alpha")[0]["content"] == "Use litres"
    assert not memory.retrieve_relevant_memories("Use litres", None)
    assert memory.add_memory("use   LITRES", "instruction", "alpha")["id"] == old["id"]
    assert not memory.safe_memory("Authorization: Bearer example")
    assert not memory.safe_memory("hf_" + "x" * 30)
    assert memory.safe_memory("Secret project alpha uses Rust")
