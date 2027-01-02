"""Local, rollback-only PostgreSQL/pgvector workload. Run as scripts.benchmark_history."""
from concurrent.futures import ThreadPoolExecutor
import math
import os
import threading
import time

import psutil
from sqlalchemy import text
from sqlalchemy.engine import make_url
from pathlib import Path

from ai_app.database import DatabaseManager


def main():
    url = make_url(os.environ["THINKFRAME_BENCHMARK_DATABASE_URL"])
    if url.host != "127.0.0.1" or url.database != "thinkframe_benchmark":
        raise SystemExit("Only the local benchmark database is supported.")
    class BenchmarkDatabase(DatabaseManager):
        def init_schema(self):
            pass  # Never create persistent tables for this probe.

    db = BenchmarkDatabase(Path("."), url.set(drivername="postgresql+psycopg").render_as_string(hide_password=False))
    engine = db.engine
    try:
        with engine.connect() as conn:
            assert conn.scalar(text("SELECT current_database()")) == "thinkframe_benchmark"
            print("pgvector", conn.scalar(text("SELECT extversion FROM pg_extension WHERE extname='vector'")))
        for n in (1, 2, 3, 5, 10, 15, 20, 30, 50, 100):
            if psutil.virtual_memory().available < 1024**3:
                print("Memory floor reached")
                break
            gate = threading.Barrier(n, timeout=10)

            def workload(i):
                gate.wait()
                start = time.perf_counter()
                with engine.connect() as conn:
                    acquired = time.perf_counter()
                    conn.execute(text("SET LOCAL statement_timeout = '3s'"))
                    conn.execute(text("CREATE TEMP TABLE messages (id int PRIMARY KEY, chat_id text, "
                                      "content text, embedding vector(3)) ON COMMIT DROP"))
                    conn.execute(text("INSERT INTO pg_temp.messages SELECT j, :chat, "
                                      "'inventory item ' || j, ARRAY[j::real,1,2]::vector "
                                      "FROM generate_series(1,100) j"), {"chat": str(i)})
                    rows = DatabaseManager.search_fts_messages(
                        db, "inventory", 10, connection=conn)
                    assert len(rows) == 10 and all(r["chat_id"] == str(i) for r in rows)
                    nearest = conn.scalar(text("SELECT id FROM pg_temp.messages ORDER BY "
                                               "embedding <-> '[42,1,2]'::vector LIMIT 1"))
                    assert nearest == 42
                    peak = engine.pool.checkedout()
                    conn.rollback()
                return (time.perf_counter()-start)*1000, (acquired-start)*1000, peak

            with ThreadPoolExecutor(n) as pool:
                results = list(pool.map(workload, range(n)))
            times = sorted(t[0] for t in results)
            p50, p95, p99 = [times[math.ceil(n*p)-1] for p in (.5, .95, .99)]
            print(n, "p50/p95/p99 ms", round(p50), round(p95), round(p99),
                  "max checkout ms", round(max(t[1] for t in results)),
                  "peak connections", max(t[2] for t in results), flush=True)
            if p95 > 500:
                break
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
