"""Startup recovery must claim only fresh, matching, resumable checkpoints."""
import json


def test_restart_claims_independent_text_answers_once(tmp_path, monkeypatch):
    from ai_app import api
    from ai_app.database import Chat, DatabaseManager, Message

    database = DatabaseManager(tmp_path / "restart.sqlite", database_url="sqlite://")
    monkeypatch.setattr(api, "db", database)
    with database.session() as session:
        for key in ("first", "second", "stopped", "mismatch", "old", "missing"):
            session.add(Chat(id=key))
            session.flush()
            parent = Message(chat_id=key, role="user", content="Design a SaaS deployment plan.")
            session.add(parent)
            session.flush()
            meta = {"request_id": "other" if key == "mismatch" else key}
            if key != "missing":
                meta["restart_text"] = {"effort": "high"}
            row = Message(chat_id=key, role="assistant", parent_id=parent.id,
                          content="Monitoring and log aggregation (ELK", generation_id=key,
                          generation_status="generating", metadata_json=json.dumps(meta))
            if key == "stopped":
                row.finish_reason = "cancel_requested"
            if key == "old":
                row.updated_at = "2020-01-01T00:00:00+00:00"
            session.add(row)

    claims = api._claim_restart()
    assert {req.chat_id for req in claims} == {"first", "second"}
    assert not api._claim_restart()
    with database.session() as session:
        for req in claims:
            row = session.get(Message, req.message_id)
            assert row.generation_id == req.source_generation_id == req.chat_id
            assert row.content.endswith("(ELK")
            assert req.thinking_effort == "high"
        assert session.query(Message).filter_by(generation_id="stopped").one().generation_status == "cancelled"

    seen = []

    def acquire(execution, preferred=None):
        execution.role = "ministral-instruct"
        return execution.role

    def stream(messages, **options):
        seen.append(messages)
        if len(seen) == 1:
            yield {"type": "delta", "text": " stack)."}
            yield {"type": "stats", "stats": {"finish_reason": "length"}}
        else:
            yield {"type": "delta", "text": " Section 6 covers testing. Section 7 covers deployment."}
            yield {"type": "stats", "stats": {"finish_reason": "stop"}}

    monkeypatch.setattr(api.policy.Execution, "acquire", acquire)
    monkeypatch.setattr(api.engine, "stream_chat", stream)
    monkeypatch.setattr(api.engine.telemetry, "context_length", 4096)
    monkeypatch.setattr(api.engine.telemetry, "active_model", "ministral-instruct")
    req = claims[0]
    api._resume_restart(req)
    assert len(seen) == 2
    assert [m["role"] for m in seen[0]] == ["system", "user", "assistant", "user"]
    assert "Design a SaaS deployment plan." in seen[0][1]["content"]
    with database.session() as session:
        row = session.get(Message, req.message_id)
        assert row.generation_status == "completed"
        assert row.generation_id == req.source_generation_id
        assert row.content.count("Monitoring") == 1
        assert "(ELK stack)." in row.content and "Section 7" in row.content

def test_numbered_resume_and_phase_identity():
    from ai_app.api import GenerationQueue, _remaining_sections

    prompt = "Write section 3 on monitoring, section 4 on testing and section 5 on deployment."
    answer = "3. Monitoring\n- Metrics.\n\n**4. Testing**\n- Unit tests."
    assert _remaining_sections(prompt, answer) == ["5"]
    assert not _remaining_sections(prompt, answer + "\n5. Deployment")
    assert not _remaining_sections(prompt, "Unnumbered overview.")

    queue = GenerationQueue()
    assert queue.begin("one", "a", 1)
    assert queue.begin("two", "b", 2)
    queue.publish("one", {"type": "status", "phase": "recovering"})
    assert queue.status("a")["lifecycle"] == "automatically_recovering"
    assert queue.status("b")["lifecycle"] == "queued"
    queue.publish("one", {"type": "delta", "text": "suffix"})
    assert queue.status("a")["lifecycle"] == "streaming"
    queue.request_cancel("one")
    assert queue.status("a")["lifecycle"] == "user_stopped"


def test_resume_inside_writing_card_preserves_headings():
    from ai_app.api import _resume_instruction
    from ai_app.response_quality import ContinuationPrefix, in_writing_card
    from ai_app.router import classify_request

    route = classify_request("Draft a 300 word internal memo describing a staged migration.")
    assert route.constraints["exact_words"] == 300
    prefix = "```writing\nInitial paragraph."
    assert in_writing_card(prefix)
    assert "close the writing fence" in _resume_instruction(
        prefix, open_block=True, answer=prefix, word_target=300)
    overlap = ContinuationPrefix(prefix)
    suffix = overlap.feed("## Rollback") + overlap.feed("\nRestore the snapshot.\n```", final=True)
    assert suffix.startswith("\n\n## Rollback")
    assert not in_writing_card(prefix + suffix)
    assert not in_writing_card(prefix + suffix + "\n```python\nprint(1)")
