"""Permission-enforced, audited execution layer for connector actions."""
from __future__ import annotations

from typing import Any

from .base import ConnectorPlugin
from .permissions import AuditLogger, Permission, redact_secrets, requires_explicit_authorization


class ConnectorExecutor:
    def __init__(self, audit: AuditLogger):
        self.audit = audit

    def execute(
        self,
        plugin: ConnectorPlugin,
        action: str,
        args: dict[str, Any] | None = None,
        *,
        authorized: bool = False,
    ) -> dict[str, Any]:
        clean_args = dict(args or {})
        caps = {c.name: c for c in plugin.discover_capabilities()}
        cap = caps.get(action)
        if not cap:
            return {"ok": False, "error": f"Unknown capability '{action}' for {plugin.display_name}."}

        if cap.requires_auth and not plugin.is_connected():
            return {
                "ok": False,
                "status": "user_authorization_required",
                "error": f"{plugin.display_name} is not connected. Connect it in Settings > Apps & Integrations.",
            }

        granted = set(plugin.get_granted_permissions())
        if cap.permission.value not in granted:
            self.audit.record(
                provider=plugin.provider_id,
                action=action,
                permission=cap.permission.value,
                ok=False,
                detail="Permission denied by policy",
            )
            return {"ok": False, "error": f"Permission '{cap.permission.value}' is not granted for {plugin.display_name}."}

        if requires_explicit_authorization(cap.permission, action, clean_args) and not authorized:
            return {
                "ok": False,
                "status": "authorization_required",
                "permission": cap.permission.value,
                "action": action,
                "message": f"Explicit authorization is required before executing '{action}' on {plugin.display_name}.",
            }

        plugin.refresh_token_if_needed()
        try:
            res = plugin.execute_tool(action, clean_args)
            safe_res = redact_secrets(res)
            self.audit.record(
                provider=plugin.provider_id,
                action=action,
                permission=cap.permission.value,
                ok=bool(safe_res.get("ok", True)),
                account=str((plugin.get_session() or {}).get("account", {}).get("login", "")),
                detail=f"Completed {action}",
            )
            return safe_res
        except Exception as exc:
            msg = str(redact_secrets(str(exc)))
            self.audit.record(
                provider=plugin.provider_id,
                action=action,
                permission=cap.permission.value,
                ok=False,
                detail=msg,
            )
            return {"ok": False, "error": msg}
