"""Comprehensive unit & integration tests for ThinkFrame AI V3.3 Unified API Connector System."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ai_app.connectors.authentication import OAuthSessionManager
from ai_app.connectors.credentials import CredentialStore
from ai_app.connectors.figma import extract_design_tokens, parse_figma_file_key
from ai_app.connectors.permissions import AuditLogger, Permission, redact_secrets
from ai_app.connectors.registry import ConnectorRegistry
from ai_app.connectors.workflows import CrossAppWorkflowEngine


def _make_registry(tmp_path: Path) -> ConnectorRegistry:
    cfg = SimpleNamespace(
        db_path=tmp_path / "thinkframe.sqlite3",
        workspace_repos_dir=tmp_path / "repos",
        host="127.0.0.1",
        port=8000,
    )
    return ConnectorRegistry(cfg)  # type: ignore[arg-type]


def test_all_six_connectors_registered(tmp_path: Path):
    reg = _make_registry(tmp_path)
    ids = {p.provider_id for p in reg.all_plugins()}
    assert ids == {"github", "google_drive", "figma", "vercel", "gitlab", "notion"}


def test_dpapi_credential_save_load_delete(tmp_path: Path):
    store = CredentialStore(tmp_path / "creds")
    store.save("github", {"access_token": "gho_super_secret_12345", "account": {"login": "tester"}})
    raw_file = (tmp_path / "creds" / "github.dpapi").read_bytes()
    assert b"gho_super_secret_12345" not in raw_file
    loaded = store.load("github")
    assert loaded is not None and loaded["access_token"] == "gho_super_secret_12345"
    assert store.delete("github") is True
    assert store.load("github") is None


def test_oauth_start_reports_missing_developer_registration(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("THINKFRAME_FIGMA_CLIENT_ID", raising=False)
    reg = _make_registry(tmp_path)
    res = reg.oauth.start_authorization("figma")
    assert res["ok"] is False
    assert res["status"] == "developer_registration_required"


def test_oauth_pkce_url_generation_and_callback(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("THINKFRAME_GOOGLE_CLIENT_ID", "test_google_client_id")
    reg = _make_registry(tmp_path)
    start = reg.oauth.start_authorization("google_drive")
    assert start["ok"] is True
    assert "code_challenge=" in start["authorize_url"]
    assert "code_challenge_method=S256" in start["authorize_url"]

    class FakeResp:
        def json(self):
            return {"access_token": "ya29.test_access", "refresh_token": "1//test_refresh", "expires_in": 3600}

    monkeypatch.setattr("ai_app.connectors.authentication.httpx.post", lambda *a, **kw: FakeResp())
    cb = reg.oauth.complete_pkce_callback("google_drive", "auth_code_123", start["state"])
    assert cb["ok"] is True
    assert reg.get("google_drive").is_connected()


def test_permission_and_explicit_authorization_gates(tmp_path: Path):
    reg = _make_registry(tmp_path)
    vc = reg.get("vercel")
    reg.creds.save("vercel", {"access_token": "vc_tok_123", "permissions": ["read", "publish"]})

    # Consequential action without explicit authorization must be blocked
    blocked = reg.executor.execute(vc, "deploy_production", {"deployment_id": "d1", "name": "site", "target": "production"}, authorized=False)
    assert blocked["ok"] is False
    assert blocked["status"] == "authorization_required"

    # Missing permission must be denied
    vc.set_granted_permissions(["read"])
    denied = reg.executor.execute(vc, "redeploy_preview", {"deployment_id": "d1", "name": "site"}, authorized=True)
    assert denied["ok"] is False
    assert "not granted" in denied["error"]


def test_secret_redaction_and_audit(tmp_path: Path):
    redacted = redact_secrets({"token": "ghp_1234567890abcdef", "msg": "Bearer ya29.secret_token_value"})
    assert redacted["token"] == "[REDACTED]"
    assert "[REDACTED]" in redacted["msg"]

    audit = AuditLogger(tmp_path / "audit.jsonl")
    audit.record(provider="github", action="read_file", permission="read", ok=True, detail="Bearer ghp_1234567890abcdef")
    recent = audit.recent(limit=5)
    assert len(recent) == 1
    assert "ghp_1234567890abcdef" not in recent[0]["detail"]


def test_figma_url_parser_and_design_token_extraction():
    assert parse_figma_file_key("https://www.figma.com/design/AbCdEf12345/My-App?node-id=0-1") == "AbCdEf12345"
    tokens = extract_design_tokens({
        "name": "Dashboard",
        "components": {"c1": {}},
        "document": {
            "type": "DOCUMENT",
            "children": [{
                "type": "FRAME",
                "id": "1:2",
                "name": "Hero",
                "absoluteBoundingBox": {"width": 1200, "height": 640},
                "fills": [{"type": "SOLID", "color": {"r": 0.0, "g": 0.5, "b": 1.0}}],
                "style": {"fontFamily": "Inter", "fontSize": 16},
            }],
        },
    })
    assert tokens["name"] == "Dashboard"
    assert "#007FFF" in tokens["colors"]
    assert "Inter 16px" in tokens["typography"]
    assert len(tokens["frames"]) == 1


def test_auto_connector_selection_and_workflows(tmp_path: Path, monkeypatch):
    reg = _make_registry(tmp_path)
    assert set(reg.select_connectors_for_prompt("Fix my portfolio website deployment on Vercel from GitHub")) == {"github", "vercel"}
    assert set(reg.select_connectors_for_prompt("Implement this Figma design in GitHub")) == {"figma", "github"}

    # Mock connected plugins for cross-app workflow execution
    reg.creds.save("figma", {"access_token": "fig_tok"})
    reg.creds.save("github", {"access_token": "gh_tok"})
    monkeypatch.setattr(reg.get("figma"), "execute_tool", lambda a, args: {"ok": True, "design": {"name": "UI"}})
    monkeypatch.setattr(reg.get("github"), "execute_tool", lambda a, args: {"ok": True, "branches": ["main"]})
    wf = CrossAppWorkflowEngine(reg)
    res = wf.run_workflow("figma_to_github", {"figma_key": "AbCd", "repo": "user/app"})
    assert res["ok"] is True
    assert len(res["steps"]) == 2
