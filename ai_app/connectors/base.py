"""Abstract base plugin interface for ThinkFrame AI API connectors."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from .capabilities import Capability, ConnectorResource
from .credentials import CredentialStore
from .permissions import Permission


class ConnectorPlugin(ABC):
    provider_id: str = ""
    display_name: str = ""
    description: str = ""
    auth_type: str = "oauth_pkce"  # oauth_pkce | device_flow
    default_scopes: tuple[str, ...] = ()

    def __init__(self, creds: CredentialStore):
        self.creds = creds

    def is_connected(self) -> bool:
        tok = self.get_access_token()
        return bool(tok)

    def get_session(self) -> dict[str, Any] | None:
        return self.creds.load(self.provider_id)

    def get_access_token(self) -> str:
        sess = self.get_session()
        return str((sess or {}).get("access_token") or "")

    def get_granted_permissions(self) -> list[str]:
        sess = self.get_session() or {}
        perms = sess.get("permissions")
        if isinstance(perms, list) and perms:
            return [str(p) for p in perms]
        return sorted({cap.permission.value for cap in self.discover_capabilities()})

    def set_granted_permissions(self, permissions: list[str]) -> list[str]:
        sess = self.get_session()
        if not sess:
            raise RuntimeError(f"{self.display_name} is not connected.")
        valid = {p.value for p in Permission}
        cleaned = sorted({p for p in permissions if p in valid})
        sess["permissions"] = cleaned
        self.creds.save(self.provider_id, sess)
        return cleaned

    def disconnect(self) -> dict[str, Any]:
        removed = self.creds.delete(self.provider_id)
        return {"disconnected": True, "provider": self.provider_id, "credentials_removed": removed}

    def refresh_token_if_needed(self) -> bool:
        return False

    @abstractmethod
    def discover_account(self) -> dict[str, Any]:
        """Return connected account identity (username/email/workspace) without secrets."""

    @abstractmethod
    def discover_resources(self, query: str = "", limit: int = 25) -> list[ConnectorResource]:
        """List accessible resources (repos, files, Figma files, Vercel projects, Notion pages)."""

    @abstractmethod
    def discover_capabilities(self) -> list[Capability]:
        """Return supported tools and their required permission levels."""

    @abstractmethod
    def execute_tool(self, action: str, args: dict[str, Any]) -> dict[str, Any]:
        """Execute an authorized provider action."""

    def health_check(self) -> dict[str, Any]:
        if not self.is_connected():
            return {"ok": False, "status": "disconnected"}
        try:
            acct = self.discover_account()
            return {"ok": bool(acct.get("authenticated")), "status": "connected" if acct.get("authenticated") else "error", "account": acct}
        except Exception as exc:
            return {"ok": False, "status": "error", "error": str(exc)}

    def to_status_dict(self) -> dict[str, Any]:
        sess = self.get_session() or {}
        connected = bool(sess.get("access_token"))
        return {
            "provider": self.provider_id,
            "name": self.display_name,
            "description": self.description,
            "auth_type": self.auth_type,
            "connected": connected,
            "account": sess.get("account") if connected else None,
            "scopes": sess.get("scopes", list(self.default_scopes)),
            "permissions": self.get_granted_permissions() if connected else [],
            "capabilities": [c.to_dict() for c in self.discover_capabilities()],
            "connected_at": sess.get("updated_at") if connected else None,
        }
