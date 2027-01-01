"""Run in a dedicated test process with isolated data and llama port."""
import asyncio
import os
import pytest

MODES = ("auto", "instant", "low", "medium", "high", "extra_high")


@pytest.mark.parametrize("fault", ["restart", "stream_interrupted", "stalled", "length", "disconnect", "echo", "context", "cancel", "memory", "offline", "database"])
@pytest.mark.parametrize("effort", MODES)
def test_stream_resume(tmp_path, monkeypatch, effort, fault):
    if os.getenv("THINKFRAME_TEST_MODE") != "1" or os.getenv("THINKFRAME_LLAMA_PORT", "8081") == "8081":
        pytest.skip("Requires isolated test process")
    from ai_app import api, context_manager
    db = api.DatabaseManager(tmp_path / "recovery.sqlite")
    db.init_schema()
    monkeypatch.setattr(api, "db", db)
    monkeypatch.setattr(api.policy, "health", {})
    monkeypatch.setattr(api.policy, "failures", api.policy.deque())
    monkeypatch.setattr(api.policy, "diagnostics", lambda cfg: None)
    resident = [True]
    admissions = []
    stops = []
    def stop():
        stops.append(True)
        resident[0] = False

    monkeypatch.setattr(api.engine, "_proc", object())
    monkeypatch.setattr(api.engine, "stop", stop)
    monkeypatch.setattr(api.engine, "is_running", lambda: resident[0])
    if fault == "database":
        from sqlalchemy.exc import InterfaceError
        checkpoint = api._checkpoint_assistant_message
        writes = []
        def uncertain_commit(*args, **kwargs):
            result = checkpoint(*args, **kwargs)
            writes.append(args[0])
            if len(writes)==1:
                raise InterfaceError(None, None, Exception())
            return result
        monkeypatch.setattr(api, "_checkpoint_assistant_message", uncertain_commit)
    monkeypatch.setattr(api.engine.telemetry, "context_length", 4096)
    monkeypatch.setattr(api.engine.telemetry, "active_model", "test")
    monkeypatch.setattr(context_manager, "count_tokens", lambda text,*a,**kw: len(str(text))//3+1)
    monkeypatch.setattr(api, "count_tokens", context_manager.count_tokens)
    monkeypatch.setattr(api, "_approved_choices", lambda: dict.fromkeys(MODES, api.CONFIG.default_reasoning_file))

    def acquire(run, preferred=None):
        admissions.append(preferred or run.primary)
        resident[0] = True
        run.role = run.primary
        return run.role

    monkeypatch.setattr(api.policy.Execution, "acquire", acquire)
    calls = []
    prefix = "Water evaporates when molecules near the surface gain enough energy"
    suffix = " to escape into the air."

    def stream(messages, **opts):
        calls.append((messages, opts["request_id"], opts["max_tokens"]))
        if fault == "context" and len(calls)==1:
            yield {"type":"error", "code":"context_limit"}
            return
        yield {"type":"delta", "text":prefix if len(calls)==1 else prefix + ("" if fault=="echo" else suffix)}
        if len(calls)==1:
            if fault == "cancel":
                api.engine.cancel_active(opts["request_id"])
                yield {"type":"cancelled"}
                return
            if fault == "memory":
                raise MemoryError()
            if fault == "offline":
                resident[0] = False
                raise ConnectionResetError()
            if fault == "disconnect":
                raise ConnectionResetError("private fault")
            if fault == "length":
                yield {"type":"stats", "stats":{"finish_reason":"length"}}
            else:
                yield {"type":"error", "code":"stream_interrupted" if fault in ("echo", "database") else fault, "message":"private fault"}
        else:
            yield {"type":"stats", "stats":{"finish_reason":"stop"}}

    monkeypatch.setattr(api.engine, "stream_chat", stream)
    chat = api.create_chat(api.ChatCreateReq(title="Recovery"))
    prompt = "Explain how water evaporates."
    req = api.ChatMessageReq(chat_id=chat["id"], message=prompt, thinking_effort=effort,
                             use_memory=False, use_web_search=False)
    if fault == "restart":
        with db.session() as session:
            user = api.Message(chat_id=chat["id"], role="user", content=prompt)
            session.add(user)
            session.flush()
            parent = user.id
        message = api._persist_assistant(chat["id"], "", "", {"request_id": "restart-test"},
            parent_id=parent, generation_id="restart-test", generation_status="preparing")
        api._checkpoint_assistant_message(message["message_id"], chat["id"], prefix, "test",
            {"request_id":"restart-test", "restart_text":{"effort":effort}})
        db.close()
        db = api.DatabaseManager(tmp_path / "recovery.sqlite")
        monkeypatch.setattr(api, "db", db)
        restart = api._claim_restart()
        assert restart and restart.thinking_effort == effort
        assert api._claim_restart() is None
        calls.append(([], "restart-test", 0))
        api._resume_restart(restart)
        with db.session() as session:
            row = session.query(api.Message).filter_by(role="assistant").one()
            assert row.generation_status == "completed", (row.finish_reason, calls[-1][1])
            assert row.content == prefix + suffix
            assert row.generation_id == "restart-test"
        assert len(calls) == 2 and calls[-1][1] == "restart-test"
        return
    response = api.chat_stream(req)

    async def collect():
        return [str(item) async for item in response.body_iterator]

    events = "".join(asyncio.run(collect()))
    if fault == "cancel":
        assert len(calls)==1
        with db.session() as session:
            row = session.query(api.Message).filter_by(chat_id=chat["id"],role="assistant").one()
            assert row.generation_status=="cancelled", events
            identity = row.id, row.generation_id, row.content
        api._checkpoint_assistant_message(identity[0], chat["id"], "late stream", "test",
                                          {"request_id": identity[1]})
        with db.session() as session:
            row = session.get(api.Message, identity[0])
            assert (row.generation_status, row.content) == ("cancelled", identity[2])
        return
    if fault in ("memory", "offline"):
        assert len(admissions)==2 and admissions[0]==admissions[1]
        assert len(stops)==int(fault=="memory")
    if fault == "database":
        assert len(writes)>=2 and len(set(writes))==1
    assert len(calls)==2, events
    assert calls[0][1] == calls[1][1]
    if fault == "context":
        assert calls[0][0] == calls[1][0] and calls[1][2] < calls[0][2]
    else:
        assert calls[1][0][-2]["content"] == prefix
    assert "private fault" not in events and "recovering" not in events
    with db.session() as session:
        rows = session.query(api.Message).filter_by(chat_id=chat["id"]).order_by(api.Message.id).all()
        if fault == "echo":
            assert len(rows)==2 and rows[-1].generation_status == "interrupted" and rows[-1].content==prefix, events
            return
        assert [(m.role,m.content) for m in rows] == [("user",prompt),("assistant",prefix+suffix)], events
        assert rows[-1].generation_status == "completed"

def test_bounded_recovery(monkeypatch):
    from ai_app.recovery import Recovery, persist
    from sqlalchemy.exc import OperationalError
    from types import SimpleNamespace
    worker = SimpleNamespace(cancelled=lambda _: False)
    waits = []
    monkeypatch.setattr("ai_app.recovery.time.sleep", waits.append)
    budget = Recovery(worker, "request")
    assert not budget.wait(PermissionError())
    assert budget.wait(ConnectionError(), 10)
    assert not budget.wait(ConnectionError(), 10)
    assert budget.wait(MemoryError(), 15)
    assert not budget.wait(ConnectionError(), 20)
    assert len(waits) == 9
    worker.cancelled = lambda _: True
    with pytest.raises(InterruptedError):
        Recovery(worker, "request").wait(ConnectionError())

    attempts = []
    def operation():
        attempts.append(1)
        if len(attempts)<3:
            raise OperationalError(None, None, Exception())
        return 42

    assert persist(operation) == 42
    assert waits[-2:] == [.15, .30]


def test_buffered_artifact_retry():
    from ai_app.artifact_pipeline import _stream_llm_text
    from types import SimpleNamespace
    calls = []

    def stream(messages, **options):
        calls.append(options["request_id"])
        yield {"type":"delta","text":"incomplete" if len(calls)==1 else "valid"}
        yield {"type":"error","code":"stalled"} if len(calls)==1 else {"type":"stats"}

    worker = SimpleNamespace(cancelled=lambda _:False, stream_chat=stream)
    result = list(_stream_llm_text(worker, [], max_tokens=100, temperature=0,
                                   req_id="one", db=None, artifact_id="same"))
    assert result[-1] == ("text","valid")
    assert calls == ["one","one"]


def test_scalar_context_and_csv_boundaries():
    from ai_app.local_answers import scalar_followup
    from ai_app.artifact_pipeline import csv_export
    from ai_app.artifact_intent import ArtifactIntent
    prior = [{"role":"assistant","content":"625"}]
    assert scalar_followup("And 8% of that?",prior) == "50"
    assert scalar_followup("8% of it?",[]) is None
    assert scalar_followup("8% of it?",[{"role":"assistant","content":"625 or 75"}]) is None
    intent = ArtifactIntent("create","xlsx","data.xlsx","Data")
    request = "Create an Excel spreadsheet from this CSV.\n\nFile: stock.csv\n"
    assert csv_export(intent,request+'Item,Units\n"Pen, blue",3')["sections"][0]["table"]["rows"] == [["Pen, blue","3"]]
    assert csv_export(intent,request+"Item,Units\nPen,3,1") is None
    assert csv_export(intent,request+"Item,Units\nPen,3\n\nFile: b.csv\nName,Count") is None
    assert csv_export(intent,"Summarize this CSV:\na,b\n1,2") is None


def test_csv_export_literal_round_trip(tmp_path):
    from openpyxl import load_workbook
    from ai_app.artifact_engine import build_xlsx
    from ai_app.artifact_pipeline import csv_export
    from ai_app.artifact_intent import ArtifactIntent
    intent = ArtifactIntent("create", "xlsx", "data.xlsx", "Data")
    spec = csv_export(intent, "Create an Excel spreadsheet from this CSV.\n\nFile: stock.csv\n"
                      "**ID**,Units,Note\n0003,4,=2+3\n123456789012345678,2,**Pen**")
    path = tmp_path / "data.xlsx"
    build_xlsx(spec, path)
    sheet = load_workbook(path).active
    assert list(sheet.values) == [("**ID**", "Units", "Note"), ("0003", 4, "=2+3"),
                                  ("123456789012345678", 2, "**Pen**")]
    assert sheet["C2"].data_type == "s"


def test_unanswered_explanation_is_scoped_to_selected_failed_pair():
    from types import SimpleNamespace
    from ai_app.response_integrity import unanswered_topic
    question = SimpleNamespace(role="user", id=10, content="Why do bridges expand?")
    answer = SimpleNamespace(role="assistant", parent_id=10, generation_status="failed", content="")
    pair = [question, answer]
    followup = "Now explain that for a child."
    assert unanswered_topic(pair, followup) == question.content
    assert not unanswered_topic(pair, "Write a story")
    answer.parent_id = 11
    assert not unanswered_topic(pair, followup)
    answer.parent_id = 10
    answer.generation_status = "cancelled"
    assert not unanswered_topic(pair, followup)
    answer.generation_status = "failed"
    question.content = "Create a report"
    assert not unanswered_topic(pair, followup)


@pytest.mark.parametrize("reason", ["cancel_requested", "expired", "unmarked", "changed"])
def test_restart_skips_unsafe_checkpoints(tmp_path, monkeypatch, reason):
    if os.getenv("THINKFRAME_TEST_MODE") != "1":
        pytest.skip("Requires isolated test process")
    from ai_app import api
    db = api.DatabaseManager(tmp_path / "unsafe.sqlite")
    db.init_schema()
    monkeypatch.setattr(api, "db", db)
    chat_id = api.create_chat(api.ChatCreateReq(title="Checkpoint"))["id"]
    with db.session() as session:
        user = api.Message(chat_id=chat_id, role="user", content="What is evaporation?")
        session.add(user)
        session.flush()
        parent = user.id
    text = "Water molecules near the surface"
    meta = {"request_id": "test"}
    if reason != "unmarked":
        meta["restart_text"] = {"effort": "high"}
    identity = api._persist_assistant(chat_id, text, "test", meta, parent_id=parent,
        generation_id="test", generation_status="generating")
    with db.session() as session:
        row = session.get(api.Message, identity["message_id"])
        assert "restart_text" not in api._serialize_message(row)["metadata"]
        if reason == "expired":
            row.updated_at = "2000-01-01T00:00:00+00:00"
        if reason == "changed":
            session.add(api.Message(chat_id=chat_id, role="user", content="New task"))
        if reason == "cancel_requested":
            row.finish_reason = reason
    assert api._claim_restart() is None
    with db.session() as session:
        row = session.get(api.Message, identity["message_id"])
        assert row.content == text
        assert row.generation_status == ("cancelled" if reason == "cancel_requested" else "interrupted")
    db.close()
