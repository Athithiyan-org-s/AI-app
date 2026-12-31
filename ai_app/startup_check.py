"""Local launcher checks. Only Setup-Local requests schema initialization."""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys


def connection_error(exc):
    """Classify libpq errors without echoing DSNs, credentials or server details."""
    cause = getattr(exc, "orig", exc)
    code = getattr(cause, "sqlstate", None) or getattr(cause, "pgcode", None) or ""
    message = str(cause).casefold()
    # libpq may omit SQLSTATE on failures during the initial handshake.
    if code.startswith("28") or ("role " in message and "does not exist" in message) or any(s in message for s in (
        "authentication failed", "no password supplied", "no pg_hba.conf entry",
        "password is required", "invalid password",
    )):
        return 4, "PostgreSQL authentication denied. Check credentials and server access rules."
    if code == "3D000" or ("database " in message and "does not exist" in message):
        return 3, "Configured PostgreSQL database does not exist."
    if code == "42501" or "permission denied" in message:
        return 7, "Database permission denied. Check CONNECT and catalog access."
    if code in {"57P03", "53300"} or any(s in message for s in (
        "connection refused", "actively refused", "timed out", "timeout expired",
        "connection timeout", "could not translate host", "getaddrinfo failed",
        "network is unreachable", "no route to host", "server closed the connection",
    )):
        return 5, "PostgreSQL server unavailable. Check service, host, port and network."
    if "invalid connection option" in message or "invalid sslmode" in message:
        return 3, "Invalid PostgreSQL connection options."
    return 6, "Database connection failed. Check database access, path or TLS configuration."


def check_database(config):
    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import URL, make_url
    from sqlalchemy.exc import ArgumentError, DBAPIError, NoSuchModuleError

    backend = os.getenv("THINKFRAME_DB_BACKEND", "").strip().lower()
    raw = config.database_url.strip()
    if backend not in {"", "postgres", "postgresql", "sqlite"}:
        return 3, "Invalid THINKFRAME_DB_BACKEND. Choose postgresql or sqlite."
    if not raw and backend in {"postgres", "postgresql"}:
        return 3, "PostgreSQL requires THINKFRAME_DATABASE_URL."
    if raw and backend == "sqlite":
        return 3, "SQLite configuration conflicts with THINKFRAME_DATABASE_URL. Check .env.local."

    try:
        if raw:
            url = make_url(raw)
            if url.drivername in {"postgres", "postgresql"}:
                url = url.set(drivername="postgresql+psycopg")
            if url.get_backend_name() != "postgresql" or (url.port is not None and not 1 <= url.port <= 65535):
                return 3, "Invalid PostgreSQL URL in THINKFRAME_DATABASE_URL."
            if config.test_mode and "thinkframe_production" in raw:
                return 3, "Test mode cannot access the production database."
            args = {"connect_timeout": 10, "application_name": "thinkframe-startup"}
        else:
            path = config.db_path
            if path.is_dir():
                return 3, "THINKFRAME_DB must point to a SQLite file."
            path.parent.mkdir(parents=True, exist_ok=True)
            url = URL.create("sqlite", database=str(path))
            args = {"timeout": 15}
        engine = create_engine(url, connect_args=args, hide_parameters=True)
    except NoSuchModuleError:
        return 2, "Database driver unavailable. Check the URL driver and installed packages."
    except (ArgumentError, TypeError, ValueError, OSError):
        return 3, "Invalid database URL, port or SQLite path. Check .env.local."

    connected = False
    try:
        with engine.connect() as conn:
            if conn.scalar(text("SELECT 1")) != 1:
                return 6, "Database connectivity probe returned an unexpected result."
            connected = True
            if raw:
                extensions = set(conn.scalars(text(
                    "SELECT extname FROM pg_catalog.pg_extension WHERE extname IN (:vector, :trigram)"
                ), {"vector": "vector", "trigram": "pg_trgm"}))
                print("PostgreSQL connected.")
                for name, feature in (("vector", "semantic search"), ("pg_trgm", "trigram search")):
                    if name in extensions:
                        print(f"  {name}: installed")
                    else:
                        print(f"  Warning: {name} missing; {feature} unavailable.")
            else:
                # Read the schema as well as SELECT 1 so an invalid file fails here.
                conn.scalar(text("SELECT count(*) FROM sqlite_master"))
                if not conn.scalar(text("SELECT 1 FROM pragma_module_list WHERE name = :name"), {"name": "fts5"}):
                    return 7, "SQLite connected but required FTS5 support is missing."
                print("SQLite connected. FTS5 available.")
    except DBAPIError as exc:
        if connected and not exc.connection_invalidated:
            return 7, "Database connected but capability inspection failed. Check catalog access or SQLite file format."
        return connection_error(exc)
    finally:
        engine.dispose()
    return 0, ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--setup", action="store_true")
    parser.add_argument("--skip-models", action="store_true")
    options = parser.parse_args()
    if sys.version_info < (3, 10):
        print("Python 3.10+ is required.")
        return 2
    required = ("fastapi", "uvicorn", "sqlalchemy", "pydantic", "multipart", "PIL", "httpx")
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        print("Missing dependencies: " + ", ".join(missing) + ". Run Setup-Local.ps1.")
        return 2
    stage = "configuration"
    try:
        from .config import CONFIG
        stage = "database preflight"
        code, reason = check_database(CONFIG)
        if code:
            print(reason)
            return code
        if options.setup:
            stage = "database initialization"
            from .database import DatabaseManager
            db = DatabaseManager(CONFIG.db_path, CONFIG.database_url)
            try:
                print(db.migrate_legacy_sqlite(CONFIG.legacy_db_path))
            finally:
                db.close()
            if not options.skip_models:
                stage = "model discovery"
                from .hf_manager import HuggingFaceManager
                print("Primary GGUF:", HuggingFaceManager(CONFIG).find_primary_instruct_gguf() or "Not yet downloaded")
    except ImportError as exc:
        print(f"Missing or incompatible dependency: {exc.name or 'Python driver'}. Run Setup-Local.ps1.")
        return 2
    except SyntaxError as exc:
        print(f"Python syntax error in {exc.filename} at line {exc.lineno}.")
        return 8
    except Exception as exc:
        print(f"Startup {stage} failed ({type(exc).__name__}).")
        return 3 if stage == "configuration" else 9
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
