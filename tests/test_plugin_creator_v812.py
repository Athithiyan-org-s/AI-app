from __future__ import annotations

from fastapi.testclient import TestClient

from ai_app.api import app, plugins_mgr


def test_plugin_creator_lifecycle_and_archive_roundtrip() -> None:
    pkg = plugins_mgr.generate_plugin_package(
        "Create a plugin that analyzes my Excel files and generates professional sales reports."
    )
    assert pkg["validation"]["valid"] is True
    assert pkg["name"] == "Sales Report Analyzer"
    tool_names = {t["name"] for t in pkg["tools"]}
    assert "analyze_spreadsheet" in tool_names
    assert "generate_report_artifact" in tool_names
    assert "files:read" in pkg["permissions"]
    assert "artifacts:write" in pkg["permissions"]

    # Revision
    revised = plugins_mgr.generate_plugin_package(
        "Change the plugin name to Sales Insights Pro and add PDF generation support.",
        existing_package=pkg,
    )
    assert revised["name"] == "Sales Insights Pro"
    assert revised["version"] == "1.0.1"
    assert any(t["name"] == "generate_pdf_report" for t in revised["tools"])

    # Archive round-trip
    raw_zip = plugins_mgr.build_plugin_archive_bytes(revised)
    inspected = plugins_mgr.inspect_archive(raw_zip)
    assert inspected["valid"] is True
    assert inspected["manifest"]["name"] == "Sales Insights Pro"

    # Install + Execute + Cleanup
    inst = plugins_mgr.install_plugin_package(revised)
    assert inst["ok"] is True
    pid = inst["plugin"]["id"]
    try:
        exec_res = plugins_mgr.execute_user_plugin_tool(pid, "analyze_spreadsheet", {"focus": "Q4"})
        assert exec_res["ok"] is True
        assert exec_res["result"]["status"] == "executed"
    finally:
        plugins_mgr.delete_plugin(pid)
        for sk in inst.get("installed_skills", []):
            plugins_mgr.delete_skill(sk["id"])


def test_plugin_creator_api_endpoints() -> None:
    client = TestClient(app)
    pkg = plugins_mgr.generate_plugin_package("Build a web research briefing plugin")

    val_resp = client.post("/api/plugins/creator/validate", json={"package": pkg})
    assert val_resp.status_code == 200
    assert val_resp.json()["valid"] is True

    zip_resp = client.post("/api/plugins/creator/archive", json={"package": pkg})
    assert zip_resp.status_code == 200
    assert zip_resp.headers["content-type"].startswith("application/zip")
    assert len(zip_resp.content) > 100

    inst_resp = client.post("/api/plugins/creator/install", json={"package": pkg})
    assert inst_resp.status_code == 200
    data = inst_resp.json()
    assert data["ok"] is True
    pid = data["plugin"]["id"]
    try:
        list_resp = client.get("/api/plugins")
        assert list_resp.status_code == 200
        assert any(p["id"] == pid for p in list_resp.json()["plugins"])
    finally:
        client.delete(f"/api/plugins/{pid}")
        for sk in data.get("installed_skills", []):
            client.delete(f"/api/skills/{sk['id']}")
