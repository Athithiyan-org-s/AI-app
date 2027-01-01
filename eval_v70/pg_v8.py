"""PostgreSQL/pgvector integration checks. Always allocate a private loopback cluster."""
import os
from pathlib import Path
import secrets
import socket
import subprocess
import tempfile


def validate(url, root):
    from sqlalchemy import create_engine, text
    from alembic import command
    from alembic.config import Config
    config = Config("alembic.ini")
    engine = create_engine(url)
    with engine.begin() as c:
        assert Path(c.scalar(text("SHOW data_directory"))).resolve() == (root/"cluster").resolve()
        c.execute(text("""CREATE TABLE chats (
            id varchar(64) primary key, title varchar(255) not null, pinned boolean,
            archived boolean, project_id varchar(64), classification varchar(32) not null,
            created_at varchar(64), updated_at varchar(64))"""))
        c.execute(text("INSERT INTO chats(id,title,classification) VALUES ('original','Existing title','user')"))
    command.upgrade(config,"head")
    with engine.connect() as c:
        assert c.execute(text("select title,title_state from chats where id='original'")).one()==("Existing title",None)
        print("PostgreSQL",c.scalar(text("show server_version")),"pgvector",
              c.scalar(text("select extversion from pg_extension where extname='vector'")),flush=True)
        assert c.scalar(text("select '[1,0]'::vector <=> '[0,1]'::vector"))==1
    from ai_app.database import Chat, DatabaseManager, Message, Project
    from ai_app.title_gen import TitleGenerationQueue
    from ai_app.documents import KnowledgeManager
    from types import SimpleNamespace
    db = DatabaseManager(root/"unused.sqlite",database_url=url)
    with db.session() as session:
        session.add_all([Project(id="a",name="Rivers"),Project(id="b",name="Mountains")])
        session.flush()
        session.add(Chat(id="audit",title="New chat",title_state="open",project_id="a"))
        session.flush()
        session.add(Message(chat_id="audit",role="user",content="What is 178 + 13?"))
    TitleGenerationQueue(db,None)._restore_titles()
    with db.session() as session:
        assert session.get(Chat,"audit").title=="Simple Addition"
    vector = [1.]+[0.]*383
    knowledge = KnowledgeManager(db,embedder=SimpleNamespace(embed_one=lambda query:vector,trigger_backfill=lambda:None))
    item = knowledge.add_memory("River samples use metric units","preference","a")
    assert knowledge.add_memory("River samples use metric units","preference","a")["id"]==item["id"]
    with db.engine.begin() as c:
        c.execute(text("update memories set embedding=cast(:v as vector) where id=:mid"),
                  {"v":str(vector),"mid":item["id"]})
        pid = c.scalar(text("select pg_backend_pid()"))
    with engine.begin() as c:
        assert c.scalar(text("SELECT pg_terminate_backend(:pid)"),{"pid":pid})
    with db.engine.connect() as c:
        assert c.scalar(text("select pg_backend_pid()")) != pid
        assert c.scalar(text("select count(*) from messages"))==1
    assert knowledge.retrieve_relevant_memories("waterway measurements","a")[0]["id"]==item["id"]
    assert not knowledge.retrieve_relevant_memories("river samples","b")
    assert not knowledge.retrieve_relevant_memories("river samples",None)
    assert db.search_fts_messages("178")
    # Race two fresh processes over one synthetic checkpoint on this cluster.
    import sys
    import json
    with db.session() as session:
        session.add(Chat(id="restart",title="Test restart",title_state="manual"))
        session.flush()
        parent = Message(chat_id="restart", role="user", content="Explain a rain shadow.")
        session.add(parent)
        session.flush()
        session.add(Message(chat_id="restart", role="assistant", parent_id=parent.id,
            content="Air rises over the mountain and cools", generation_status="generating",
            generation_id="pg-test", metadata_json=json.dumps({
                "request_id":"pg-test", "restart_text":{"effort":"medium"}})))
    probe = """
from ai_app import api
assert api.db.engine.url.get_backend_name() == "postgresql"
claim = api._claim_restart()
if claim:
    assert claim.chat_id == "restart" and claim.source_generation_id == "pg-test"
    print("claimed")
"""
    workers = [subprocess.Popen([sys.executable, "-c", probe], stdout=subprocess.PIPE, text=True)
               for _ in range(2)]
    results = [child.communicate(timeout=90)[0] for child in workers]
    assert all(child.returncode == 0 for child in workers)
    assert sum("claimed" in result.splitlines() for result in results) == 1
    with db.session() as session:
        saved = session.query(Message).filter_by(generation_id="pg-test").one()
        assert saved.content == "Air rises over the mountain and cools"
        assert saved.generation_status == "interrupted"
    print("PASS one restart claim across two PostgreSQL clients")
    db.close()
    engine.dispose()
    print("PASS legacy migration, title, fresh connection, vector retrieval, memory deduplication and project isolation")


def main():
    bin_dir = Path(os.getenv("ProgramFiles","C:/Program Files"))/"PostgreSQL/17/bin"
    base = Path(".v65-data").resolve()
    base.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        root = Path(tmp)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1",0))
            port=probe.getsockname()[1]
        password=secrets.token_hex(24)
        url=f"postgresql+psycopg://audit:{password}@127.0.0.1:{port}/postgres"
        os.environ.update(THINKFRAME_TEST_MODE="1",THINKFRAME_DATA_DIR=str(root/"app"),
            THINKFRAME_DB=str(root/"unused.sqlite"),THINKFRAME_DATABASE_URL=url,
            THINKFRAME_LLAMA_PORT="19847",THINKFRAME_BIN_DIR=str(base/"empty"),THINKFRAME_PORT="18048",THINKFRAME_OFFLINE="1")
        data = root/"cluster"
        pwfile = root/"bootstrap"
        pwfile.write_text(password,encoding="ascii")
        subprocess.run([bin_dir/"initdb.exe","-D",data,"-U","audit","-A","scram-sha-256",
                        "--pwfile",pwfile,"-E","UTF8","--locale=C"],check=True,
                        stdout=subprocess.DEVNULL)
        pwfile.unlink()
        control=[bin_dir/"pg_ctl.exe","-D",data,"-w"]
        subprocess.run([*control,"-l",root/"database.log","-o",
                        f"-p {port} -h 127.0.0.1 -c shared_buffers=16MB -c max_connections=18","start"],check=True)
        try:
            validate(url,root)
            if os.getenv("V8_MEMORY"):
                from eval_v70 import audit_v8
                os.environ["THINKFRAME_BIN_DIR"]=str(base/"empty")
                os.environ["THINKFRAME_DB"]=str(base/"audit"/"audit.sqlite")
                audit_v8.main(private_pg=url)
        finally:
            subprocess.run([*control,"-m","fast","stop"],check=True)


if __name__=="__main__":
    main()
