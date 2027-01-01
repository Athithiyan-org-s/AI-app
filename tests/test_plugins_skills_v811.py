from __future__ import annotations

import uuid

from fastapi.testclient import TestClient

from ai_app.api import app, plugins_mgr


def test_select_skills_for_prompt_explicit_and_auto() -> None:
    uid = uuid.uuid4().hex[:6]
    sk = plugins_mgr.create_or_update_skill(
        {
            "name": f"SQL Reviewer {uid}",
            "description": "Review SQL queries",
            "triggers": ["postgres", "explain"],
            "content_md": f"---\nname: SQL Reviewer {uid}\ndescription: Review SQL\ntriggers: [postgres, explain]\n---\nCheck indexes.",
            "enabled": True,
        }
    )
    try:
        # Explicit @mention match
        res_mention = plugins_mgr.select_skills_for_prompt(f'Please use @"SQL Reviewer {uid}" on this.')
        assert any(item["id"] == sk["id"] for item in res_mention)

        # Explicit selected_skills ID match
        res_id = plugins_mgr.select_skills_for_prompt("Check this query", explicit_skills=[sk["id"]])
        assert any(item["id"] == sk["id"] for item in res_id)

        # Automatic trigger match
        res_auto = plugins_mgr.select_skills_for_prompt("Can you optimize this postgres query?")
        assert any(item["id"] == sk["id"] for item in res_auto)
    finally:
        plugins_mgr.delete_skill(sk["id"])


def test_generate_skill_draft_and_api_crud() -> None:
    client = TestClient(app)
    resp = client.post(
        "/api/skills/generate",
        json={"description": "Review Python FastAPI endpoints for input validation and error handling", "name": "FastAPI Auditor"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    draft = body["draft"]
    assert draft["name"] == "FastAPI Auditor"
    assert "## Instructions" in draft["content_md"]

    create_resp = client.post("/api/skills", json=draft)
    assert create_resp.status_code == 200
    skill_id = create_resp.json()["skill"]["id"]
    try:
        list_resp = client.get("/api/skills")
        assert list_resp.status_code == 200
        assert any(s["id"] == skill_id for s in list_resp.json()["skills"])

        tog_resp = client.patch(f"/api/skills/{skill_id}/toggle", json={"enabled": False})
        assert tog_resp.status_code == 200
        assert tog_resp.json()["skill"]["enabled"] is False
    finally:
        del_resp = client.delete(f"/api/skills/{skill_id}")
        assert del_resp.status_code == 200
        assert del_resp.json()["ok"] is True


def test_plugins_and_connectors_endpoints_non_empty() -> None:
    client = TestClient(app)
    c_resp = client.get("/api/connectors")
    assert c_resp.status_code == 200
    connectors = c_resp.json()["connectors"]
    assert len(connectors) >= 4

    p_resp = client.get("/api/plugins")
    assert p_resp.status_code == 200
    p_data = p_resp.json()
    assert isinstance(p_data["plugins"], list)
    assert isinstance(p_data["mcp_servers"], list)
