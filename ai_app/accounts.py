"""Opt-in, loopback-only PostgreSQL accounts. Owner tables are never in a tenant search path."""
import argparse
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
import hashlib
import re
import secrets
import threading
import time

from sqlalchemy import (Boolean, Column, DateTime, ForeignKey, MetaData, String, Table,
                        create_engine, event, func, select)
from sqlalchemy.schema import CreateSchema

from .database import Base

principal = ContextVar("thinkframe_principal", default=None)
metadata = MetaData(schema="public")
accounts = Table("tf_accounts", metadata,
    Column("id", String(32), primary_key=True),
    Column("name", String(64), unique=True, nullable=False),
    Column("key_digest", String(64), unique=True, nullable=False),
    Column("admin", Boolean, nullable=False),
    Column("enabled", Boolean, nullable=False))
sessions = Table("tf_sessions", metadata,
    Column("digest", String(64), primary_key=True),
    Column("account_id", String(32), ForeignKey(accounts.c.id), index=True, nullable=False),
    Column("expires", DateTime(timezone=True), index=True, nullable=False))


def digest(secret):
    return hashlib.sha256(secret.encode()).hexdigest()


def schema_name(account_id):
    if not re.fullmatch("[0-9a-f]{32}", account_id):
        raise ValueError("Invalid account identifier")
    return "tf_" + account_id


def provision(engine, name, *, admin=False):
    """Generate a high entropy access key. Never store its plaintext."""
    if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,64}", name):
        raise ValueError("Choose a short alphanumeric account name.")
    key = secrets.token_urlsafe(32)
    uid = secrets.token_hex(16)
    schema = schema_name(uid)
    with engine.begin() as conn:
        metadata.create_all(conn)
        conn.execute(accounts.insert().values(id=uid, name=name, key_digest=digest(key),
                                              admin=admin, enabled=True))
        conn.execute(CreateSchema(schema))
        Base.metadata.create_all(conn.execution_options(schema_translate_map={None: schema}), checkfirst=False)
    return key


def scope_database(db):
    if not db.is_postgres:
        raise RuntimeError("Account mode requires PostgreSQL.")

    @event.listens_for(db.engine, "begin")
    def select_account(conn):
        account = principal.get()
        if account is not None:
            schema = schema_name(account["id"])
            conn.exec_driver_sql('SET LOCAL search_path TO "' + schema + '", pg_catalog')

    @event.listens_for(db.SessionLocal, "after_begin")
    def require_account(session, transaction, conn):
        if principal.get() is None:
            raise RuntimeError("Authenticated database scope is missing.")


class Sessions:
    def __init__(self, engine):
        self.engine = engine
        self.lock = threading.Lock()
        self.failed = {}

    def login(self, name, key):
        now = time.monotonic()
        with self.lock:
            self.failed = {n: t for n, t in self.failed.items() if t[1] > now}
            count, deadline = self.failed.get(name, (0, now + 60))
            if count >= 10 or len(self.failed) >= 1024:
                return None
            self.failed[name] = count + 1, deadline
        with self.engine.begin() as conn:
            uid = conn.scalar(select(accounts.c.id).where(
                accounts.c.name == name, accounts.c.enabled.is_(True), accounts.c.key_digest == digest(key)))
            if not uid:
                return None
            token = secrets.token_urlsafe(32)
            conn.execute(sessions.delete().where(sessions.c.expires <= func.now()))
            conn.execute(sessions.insert().values(digest=digest(token), account_id=uid,
                expires=datetime.now(timezone.utc) + timedelta(hours=8)))
        with self.lock:
            self.failed.pop(name, None)
        return token

    def resolve(self, token):
        if not re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
            return None
        with self.engine.connect() as conn:
            return conn.execute(select(accounts.c.id, accounts.c.name, accounts.c.admin)
                .select_from(accounts.join(sessions)).where(accounts.c.enabled.is_(True),
                    sessions.c.digest == digest(token), sessions.c.expires > func.now())).mappings().first()

    def revoke(self, token):
        with self.engine.begin() as conn:
            conn.execute(sessions.delete().where(sessions.c.digest == digest(token)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Provision an isolated local ThinkFrame account")
    parser.add_argument("name")
    parser.add_argument("--admin", action="store_true")
    args = parser.parse_args()
    from .config import CONFIG
    engine = create_engine(CONFIG.database_url, hide_parameters=True)
    if engine.dialect.name != "postgresql" or engine.url.host not in ("127.0.0.1", "localhost"):
        raise SystemExit("Local PostgreSQL required.")
    import sys
    if not sys.stdout.isatty():
        raise SystemExit("Run interactively so the one-time key does not enter a log.")
    print("Save this private access key now.", provision(engine, args.name, admin=args.admin))
