from __future__ import annotations

from ai_app.api import connector_registry, plugins_mgr, web_engine


def test_requirement_discovery_for_multiple_services() -> None:
    gh = plugins_mgr.analyze_plugin_requirements("github", connector_registry=connector_registry)
    assert gh["needs_discovery"] is True
    assert gh["service"] == "github"
    assert len(gh["options"]) >= 5

    gd = plugins_mgr.analyze_plugin_requirements("google drive", connector_registry=connector_registry)
    assert gd["needs_discovery"] is True
    assert gd["service"] == "google_drive"
    assert len(gd["options"]) >= 1


def test_github_plugin_generation_permissions_and_real_execution() -> None:
    pkg = plugins_mgr.generate_plugin_package(
        "Create a GitHub plugin to view issues, pull requests, and create issues",
        service_id="github",
        selected_capabilities=["repos", "issues_read", "issues_write", "prs"],
        connector_registry=connector_registry,
    )
    assert pkg["service"] == "github"
    assert pkg["validation"]["valid"] is True
    assert pkg["validation"]["lifecycle_state"] in ("ready_to_install", "requires_authentication")
    tool_names = {t["name"] for t in pkg["tools"]}
    assert {"get_repository", "list_issues", "create_issue", "list_pull_requests"}.issubset(tool_names)

    inst = plugins_mgr.install_plugin_package(pkg)
    pid = inst["plugin"]["id"]
    try:
        # Write action must require explicit authorization
        blocked = plugins_mgr.execute_user_plugin_tool(
            pid,
            "create_issue",
            {"repo": "octocat/Hello-World", "title": "Test"},
            connector_registry=connector_registry,
            authorized=False,
        )
        assert blocked["ok"] is False
        assert blocked["requires_authorization"] is True

        # Read-only public GitHub execution
        res = plugins_mgr.execute_user_plugin_tool(
            pid,
            "get_repository",
            {"repo": "octocat/Hello-World"},
            connector_registry=connector_registry,
            web_engine=web_engine,
            authorized=False,
        )
        assert res["ok"] is True
        assert res["result"]["repository"]["full_name"].lower() == "octocat/hello-world"
    finally:
        plugins_mgr.delete_plugin(pid)
        for sk in inst.get("installed_skills", []):
            plugins_mgr.delete_skill(sk["id"])
