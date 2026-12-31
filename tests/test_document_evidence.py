from types import SimpleNamespace

from ai_app.database import DatabaseManager
from ai_app.documents import KnowledgeManager, search_evidence
from ai_app.response_quality import postprocess_response


def test_distinct_evidence():
    urls = ["file:///local", "https://a:b@example.org", "https://example.org/a#x", "https://example.org/a"]
    evidence = search_evidence([{"url": u, "snippet": "Source"} for u in urls])
    assert evidence == "- example.org <https://example.org/a> Source"


def test_identical_upload_reuses_index(tmp_path, monkeypatch):
    monkeypatch.delenv("THINKFRAME_DATABASE_URL", raising=False)
    manager = KnowledgeManager(DatabaseManager(tmp_path / "docs.sqlite3"), SimpleNamespace(uploads_dir=tmp_path))
    first = manager.ingest_document("draft.md", b"One")
    assert manager.ingest_document("draft.md", b"One")["id"] == first["id"]
    assert manager.ingest_document("draft.md", b"Two")["id"] != first["id"]


def test_writing_question_vs_clarification():
    options = {"deliverable": True}
    draft = "Dear Lee,\n\nCould we meet tomorrow?"
    assert postprocess_response("Draft a letter", draft, constraints=options) == "```writing\n" + draft + "\n```"
    question = "Who should I address?"
    assert postprocess_response("Draft a letter", question, constraints=options) == question
