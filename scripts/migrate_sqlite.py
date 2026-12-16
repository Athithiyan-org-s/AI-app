"""Make a consistent private backup and an owner-bound import; offline by default."""
import argparse
import base64
import json
import sqlite3
import uuid
from pathlib import Path


def sql_json(rows):
    encoded = base64.b64encode(json.dumps(rows, ensure_ascii=False).encode()).decode()
    return "convert_from(decode('" + encoded + "','base64'),'UTF8')::jsonb"


def export(source, folder, owner, pins=()):
    owner = uuid.UUID(str(owner))
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    backup = folder / "source.backup"
    con = sqlite3.connect(backup)
    try:
        src = sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            src.backup(con)
        finally:
            src.close()
        if con.execute("pragma integrity_check").fetchone()[0] != "ok" or con.execute("pragma foreign_key_check").fetchone():
            raise ValueError("SQLite integrity verification failed")
        con.row_factory = sqlite3.Row
        chats = [dict(r) for r in con.execute("select * from chats order by id")]
        msgs = [dict(r) for r in con.execute("select * from messages order by id")]
    finally:
        con.close()
    ids = {c["id"]:str(uuid.uuid5(owner,"chat/"+c["id"])) for c in chats}
    for c in chats:
        old = c["id"]
        c.update(id=ids[old], owner_id=str(owner), pinned=old in pins)
    for m in msgs:
        chat = m.pop("chat_id")
        # UUID ordering preserves SQLite row order even for equal timestamps.
        prefix = uuid.uuid5(owner,"turn/"+chat).hex[:16]
        m.update(id=str(uuid.UUID(prefix+format(m["id"],"016x"))),conversation_id=ids[chat],owner_id=str(owner))
    setup = ["begin;", "set local standard_conforming_strings=on;",
             f"do $$begin if not exists(select from auth.users where id='{owner}') then raise exception 'Unknown owner'; end if; end$$;"]
    columns = {"conversations":"id,owner_id,title,pinned,created_at,updated_at",
               "messages":"id,owner_id,conversation_id,role,content,created_at"}
    for table, rows in zip(columns,(chats,msgs)):
        cols = columns[table]
        setup.append(f"create temp table src_{table} on commit drop as select {cols} from jsonb_populate_recordset(null::public.{table},{sql_json(rows)});")
    verify = []
    insert = []
    for table, cols in columns.items():
        insert.append(f"insert into public.{table}({cols}) select {cols} from src_{table} on conflict(id) do nothing;")
        verify.append(f"do $$begin if exists(select * from src_{table} except select {cols} from public.{table}) then raise exception 'Import mismatch in {table}'; end if; end$$;")
    (folder/"import.sql").write_text("\n".join(setup+insert+verify+["commit;"]),encoding="utf8")
    # Refuse rollback after subsequent edits or related writes; no cascading new data.
    rollback = """do $$begin if exists(select from public.messages where conversation_id in (select id from src_conversations) and id not in (select id from src_messages))
      or exists(select from public.generation_jobs where conversation_id in (select id from src_conversations))
      or exists(select from public.message_revisions where message_id in (select id from src_messages))
      or exists(select from public.conversations where id in (select id from src_conversations) and (summary is not null or project_id is not null))
      then raise exception 'Imported conversations changed'; end if; end$$;
    delete from public.conversations where id in (select id from src_conversations); commit;"""
    (folder/"rollback.sql").write_text("\n".join(setup+verify+[rollback]),encoding="utf8")
    return len(chats),len(msgs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--owner",required=True,type=uuid.UUID)
    parser.add_argument("--pins",type=Path,help="JSON array exported from ai-app-pins in the original browser")
    args=parser.parse_args()
    counts=export(args.source,args.output,args.owner,json.loads(args.pins.read_text()) if args.pins else [])
    print(f"Prepared {counts[0]} conversations and {counts[1]} messages. Nothing uploaded.")
