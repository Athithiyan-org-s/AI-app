"""Isolated account API integration probe. Requires dedicated local benchmark PostgreSQL."""
import asyncio
import os
import secrets
import time
import json

import httpx
from sqlalchemy import update
from sqlalchemy.engine import make_url


async def main():
    url = make_url(os.environ["THINKFRAME_DATABASE_URL"])
    if not (os.environ.get("THINKFRAME_TEST_MODE") == "1" and url.database == "thinkframe_benchmark"
            and url.host == "127.0.0.1"):
        raise SystemExit("Refusing non-benchmark database")
    from ai_app.config import CONFIG
    if CONFIG.legacy_db_path.exists() or not CONFIG.test_mode:
        raise SystemExit("An empty test data directory is required.")
    from ai_app.account_api import create_app
    from ai_app import api
    from ai_app.accounts import accounts, principal, provision, Sessions


    app = create_app()
    store = Sessions(api.db.engine)
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 1))
    names = ["probe_" + secrets.token_hex(10) for _ in range(2)]
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
        async def login(name, key):
            response = await client.post("/api/session/login", json={"name": name, "key": key})
            assert response.status_code == 200
            return {"Authorization": "Bearer " + response.json()["token"]}

        try:
            keys = [provision(api.db.engine, n, admin=i == 0) for i, n in enumerate(names)]
            a, b = await asyncio.gather(*(login(*pair) for pair in zip(names, keys)))
            again = await login(names[0], keys[0])
            assert (await client.get("/api/chats")).status_code == 401
            assert (await client.post("/api/session/login", json={"name":names[0],"key":keys[1]})).status_code == 401
            assert (await client.get("/api/admin/metrics", headers=b)).status_code == 403
            assert (await client.get("/api/admin/metrics", headers=a)).status_code == 200
            assert (await client.get("/api/diagnostics", headers=b)).status_code == 404
            project = (await client.post("/api/projects", headers=a, json={"name":"Private"})).json()["id"]
            chat = (await client.post("/api/chats", headers=a, json={"title":"Inventory", "project_id":project})).json()["id"]
            assert (await client.get("/api/projects", headers=b)).json() == []
            assert (await client.get("/api/chats/" + chat, headers=b)).status_code == 404
            assert (await client.patch("/api/chats/" + chat, headers=b, json={"title":"Changed"})).status_code == 404
            assert (await client.post("/api/chat", headers=b, json={"chat_id":chat, "message":"hi"})).status_code == 404
            assert (await client.get("/api/chats/" + chat, headers=again)).json()["title"] == "Inventory"
            assert (await client.get("/api/chats/" + chat + "/artifacts", headers=b)).status_code == 404
            assert (await client.post("/api/memories", headers=a, json={"content":"Prefer concise notes."})).is_success
            assert (await client.get("/api/memories", headers=b)).json() == []
            assert len((await client.get("/api/memories", headers=again)).json()) == 1
            assert (await client.put("/api/preferences", headers=a, json={"effort":"high"})).is_success
            assert (await client.get("/api/preferences", headers=b)).json()["effort"] == "auto"
            assert (await client.get("/api/preferences", headers=again)).json()["effort"] == "high"
            plugin_secret = secrets.token_urlsafe(24)
            created = await client.post("/api/plugins", headers=a, json={
                "name":"PrivatePlugin", "auth_type":"bearer", "auth_secret":plugin_secret})
            assert created.is_success and plugin_secret not in created.text
            plugin_id = created.json()["plugin"]["id"]
            assert (await client.post("/api/skills", headers=a, json={
                "name":"PrivateSkill", "content_md":"Use short lines."})).is_success
            art_id = secrets.token_hex(16)
            marker = principal.set(store.resolve(a["Authorization"][7:]))
            try:
                assert api.plugins_mgr.creds.load("plugin:" + plugin_id)["secret"] == plugin_secret
                relative = "artifacts/" + chat + "/sample.txt"
                sample = api.db.db_path.parent / relative
                sample.parent.mkdir(parents=True, exist_ok=True)
                sample.write_bytes(b"Inventory sample")
                api.db.create_artifact(artifact_id=art_id, chat_id=chat, filename="sample.txt",
                                       fmt="txt", mime_type="text/plain", storage_ref=relative)
                api.db.update_artifact(art_id, status="ready", file_size=sample.stat().st_size)
                assert api.generation_state.begin("probe", chat)
            finally:
                principal.reset(marker)
            marker = principal.set(store.resolve(b["Authorization"][7:]))
            try:
                assert api.plugins_mgr.creds.load("plugin:" + plugin_id) is None
            finally:
                principal.reset(marker)
            for action in ("download", "preview"):
                endpoint = "/api/artifacts/" + art_id + "/" + action
                assert (await client.get(endpoint, headers=b)).status_code == 404
                result = await client.get(endpoint, headers=again)
                assert result.is_success and b"Inventory sample" in result.content
            assert (await client.get("/api/generation-state", headers=b)).json()["request_id"] is None
            assert (await client.get("/api/generation-state", headers=a)).json()["request_id"] == "probe"
            assert not (await client.post("/api/cancel", headers=b, json={
                "conversation_id":chat, "request_id":"probe"})).json()["cancelled"]
            api.generation_state.complete("probe")
            for path, title in [("plugins", "PrivatePlugin"), ("skills", "PrivateSkill")]:
                assert title in (await client.get("/api/" + path, headers=a)).text
                assert title not in (await client.get("/api/" + path, headers=b)).text
            print("Account boundaries passed", flush=True)
            chat_b = (await client.post("/api/chats", headers=b, json={"title":"Ledger"})).json()["id"]
            async def calculate(auth, cid, base):
                response = await client.post("/api/chat", headers=auth, json=dict(
                    chat_id=cid, message=f"Calculate ({base} * 23) - 89. Return only the number.",
                    thinking_effort="instant", use_memory=False))
                assert response.is_success, response.status_code
                events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
                assert events[-1]["type"] == "done", events[-1].get("code")
                assert len({e["request_id"] for e in events}) == 1
                assert all(e["chat_id"] == cid for e in events)
                saved = (await client.get("/api/chats/" + cid, headers=auth)).json()["messages"]
                assert len(saved) == 2 and saved[-1]["content"] == str(base * 23 - 89)
                return events[-1]["request_id"]
            if os.environ.get("TF_PROBE_CALCULATIONS") == "1":
                ids = await asyncio.gather(calculate(a, chat, 147), calculate(b, chat_b, 215))
                assert ids[0] != ids[1]
                print("Concurrent calculations persisted separately", flush=True)
            if os.environ.get("TF_PROBE_DISTINCT") == "1":
                identities = [(a, chat), (b, chat_b)]
            else:
                identities = []

            import math
            import psutil
            for n in (1, 2, 3, 5, 10, 15, 20, 30, 50, 100):
                if n > int(os.environ.get("TF_PROBE_LIMIT", "100")):
                    break
                if psutil.virtual_memory().available < 1024**3:
                    print("Stopped at RAM floor")
                    break
                if identities:
                    while len(identities) < n:
                        name = "probe_" + secrets.token_hex(10)
                        names.append(name)
                        auth = await login(name, provision(api.db.engine, name))
                        cid = (await client.post("/api/chats", headers=auth, json={"title":name})).json()["id"]
                        identities.append((auth, cid))
                    headers = [item[0] for item in identities[:n]]
                else:
                    headers = [await login(names[i % 2], keys[i % 2]) for i in range(n)]
                async def browse(i):
                    started = time.perf_counter()
                    response = await client.get("/api/chats?limit=30", headers=headers[i])
                    expected = identities[i][1] if identities else (chat_b if i % 2 else chat)
                    assert response.is_success and [c["id"] for c in response.json()["chats"]] == [expected]
                    return (time.perf_counter() - started)*1000
                durations = sorted(await asyncio.gather(*(browse(i) for i in range(n))))
                values = [round(durations[math.ceil(n*p)-1], 1) for p in (.50,.95,.99)]
                print(n, "history p50/95/99 ms", values, flush=True)
                if not identities:
                    for h in headers:
                        store.revoke(h["Authorization"][7:])
                if values[1] > 500:
                    break
            assert (await client.post("/api/session/logout", headers=a)).is_success
            assert (await client.get("/api/chats", headers=a)).status_code == 401
            assert (await client.get("/api/chats", headers=again)).is_success
            print("Revocation passed")
        finally:
            with api.db.engine.begin() as conn:
                conn.execute(update(accounts).where(accounts.c.name.in_(names)).values(enabled=False))
            api.db.close()


if __name__ == "__main__":
    asyncio.run(main())
