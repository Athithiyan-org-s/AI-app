"""Connector permissions, consequential-action gates, and secret-safe audit logging."""
from __future__ import annotations

import json
import re
from enum import Enum
from pathlib import Path
from typing import Any

from . import __name__ as _pkg  # noqa: F401


class Permission(str, Enum):
    READ = "read"
    SEARCH = "search"
    CREATE = "create"
    EDIT = "edit"
    EXECUTE = "execute"
    PUBLISH = "publish"
    DELETE = "delete"


CONSEQUENTIAL_PERMISSIONS = {Permission.PUBLISH, Permission.DELETE}
_SECRET_REDACT_RE = re.compile(
    r"(?:ghp_|gho_|github_pat_|figd_|secret_|ntn_|glpat-|ya29\.|Bearer\s+)[A-Za-z0-9._\-]{8,}",
    re.IGNORECASE,
)


def redact_secrets(value: Any) -> Any:
    """Recursively redact credential-like strings before logging or returning to LLM."""
    if isinstance(value, str):
        return _SECRET_REDACT_RE.sub("[REDACTED]", value)
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            kl = str(k).lower()
            if any(s in kl for s in ("token", "secret", "password", "authorization", "api_key")):
                out[k] = "[REDACTED]"
            else:
                out[k] = redact_secrets(v)
        return out
    if isinstance(value, list):
        return [redact_secrets(x) for x in value]
    return value


def requires_explicit_authorization(permission: Permission, action_name: str, args: dict[str, Any]) -> bool:
    """Return True for production deployments, public sharing, destructive ops, or repo writes."""
    if permission in CONSEQUENTIAL_PERMISSIONS:
        return True
    low = action_name.lower()
    if any(k in low for k in ("push", "commit", "merge", "deploy_prod", "production", "public_share", "delete")):
        return True
    if str(args.get("target", "")).lower() == "production":
        return True
    return False


class AuditLogger:
    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        *,
        provider: str,
        action: str,
        permission: str,
        ok: bool,
        account: str = "",
        detail: str = "",
    ) -> None:
        entry = {
            "provider": provider,
            "action": action,
            "permission": permission,
            "ok": ok,
            "account": account,
            "detail": redact_secrets(detail[:300]),
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def recent(self, limit: int = 50, provider: str | None = None) -> list[dict[str, Any]]:
        if not self.log_path.exists():
            return []
        lines = self.log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        items: list[dict[str, Any]] = []
        for ln in reversed(lines):
            if not ln.strip():
                continue
            try:
                row = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if provider and row.get("provider") != provider:
                continue
            items.append(row)
            if len(items) >= limit:
                break
        return items
