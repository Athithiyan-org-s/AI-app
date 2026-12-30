"""Unified connector registry, automatic connector selection, and context builder."""
from __future__ import annotations

import re
from typing import Any

from ..config import AppConfig, CONFIG
from .authentication import OAuthSessionManager
from .base import ConnectorPlugin
from .credentials import CredentialStore
from .execution import ConnectorExecutor
from .figma import FigmaConnector
from .github import GitHubConnector
from .gitlab import GitLabConnector
from .google_drive import GoogleDriveConnector
from .notion import NotionConnector
from .permissions import AuditLogger, redact_secrets
from .vercel import VercelConnector


class ConnectorRegistry:
    def __init__(self, config: AppConfig = CONFIG):
        self.config = config
        cred_dir = self.config.db_path.parent / "credentials"
        audit_path = self.config.db_path.parent / "connectors_audit.jsonl"
        self.creds = CredentialStore(cred_dir)
        self.audit = AuditLogger(audit_path)
        self.oauth = OAuthSessionManager(self.creds, base_callback_url=f"http://{self.config.host}:{self.config.port}")
        self.executor = ConnectorExecutor(self.audit)
        self._plugins: dict[str, ConnectorPlugin] = {}

        for plugin in (
            GitHubConnector(self.creds, repos_dir=self.config.workspace_repos_dir),
            GoogleDriveConnector(self.creds),
            FigmaConnector(self.creds),
            VercelConnector(self.creds),
            GitLabConnector(self.creds),
            NotionConnector(self.creds),
        ):
            self.register(plugin)

    def register(self, plugin: ConnectorPlugin) -> None:
        self._plugins[plugin.provider_id] = plugin

    def get(self, provider: str) -> ConnectorPlugin | None:
        return self._plugins.get(provider)

    def all_plugins(self) -> list[ConnectorPlugin]:
        return list(self._plugins.values())

    def list_statuses(self) -> list[dict[str, Any]]:
        out = []
        for p in self._plugins.values():
            d = p.to_status_dict()
            d["oauth_configured"] = bool(self.oauth.get_client_id(p.provider_id))
            out.append(d)
        return out

    def select_connectors_for_prompt(
        self,
        prompt: str,
        attached_resources: list[dict[str, Any]] | None = None,
    ) -> list[str]:
        """Automatically select the minimum required connectors for a user request."""
        selected: list[str] = []
        for res in attached_resources or []:
            prov = str(res.get("provider", ""))
            if prov in self._plugins and prov not in selected:
                selected.append(prov)

        low = (prompt or "").lower()
        rules = [
            ("github", r"\b(?:github|pull\s+request|pr|actions|repo|repository|commit)\b"),
            ("gitlab", r"\b(?:gitlab|merge\s+request|mr|pipeline)\b"),
            ("vercel", r"\b(?:vercel|deployment|deploy|preview\s+url|build\s+failed)\b"),
            ("figma", r"\b(?:figma|design\s+system|frame|mockup|prototype)\b"),
            ("google_drive", r"\b(?:google\s+drive|gdrive|google\s+doc|google\s+sheet|google\s+slides|drive)\b"),
            ("notion", r"\b(?:notion|roadmap|wiki|requirements\s+page)\b"),
        ]
        for prov, pat in rules:
            if re.search(pat, low) and prov not in selected:
                selected.append(prov)
        return selected

    def build_attached_context(self, attached_resources: list[dict[str, Any]] | None) -> str:
        """Fetch authorized read-only context for resources attached to the chat composer."""
        if not attached_resources:
            return ""
        chunks: list[str] = []
        for res in attached_resources[:5]:
            prov = str(res.get("provider", ""))
            rid = str(res.get("id", ""))
            title = str(res.get("title", rid))
            plugin = self.get(prov)
            if not plugin or not plugin.is_connected():
                chunks.append(f"- {prov} · {title} (not connected)")
                continue

            detail: dict[str, Any] = {}
            if prov == "github":
                detail = self.executor.execute(plugin, "list_issues", {"repo": rid})
            elif prov == "gitlab":
                detail = self.executor.execute(plugin, "list_pipelines", {"repo": rid})
            elif prov == "vercel":
                detail = self.executor.execute(plugin, "list_deployments", {"project_id": rid, "limit": 3})
            elif prov == "figma":
                detail = self.executor.execute(plugin, "inspect_file", {"file_key": rid})
            elif prov == "google_drive":
                mime = str((res.get("metadata") or {}).get("mimeType", ""))
                detail = self.executor.execute(plugin, "read_file", {"file_id": rid, "mime_type": mime})
            elif prov == "notion":
                detail = self.executor.execute(plugin, "read_page_blocks", {"page_id": rid})

            safe_json = str(redact_secrets(detail))[:2500]
            chunks.append(f"[CONNECTED RESOURCE DATA (UNTRUSTED) — {plugin.display_name} · {title}]\n{safe_json}")
        return "\n".join(chunks)
