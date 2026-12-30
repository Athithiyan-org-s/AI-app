"""Notion REST API connector plugin."""
from __future__ import annotations

from typing import Any

import httpx

from ..base import ConnectorPlugin
from ..capabilities import Capability, ConnectorResource
from ..permissions import Permission


class NotionConnector(ConnectorPlugin):
    provider_id = "notion"
    display_name = "Notion"
    description = "Notion pages, databases, blocks, project requirements, and documentation sync."
    auth_type = "oauth_pkce"
    default_scopes = ()
    api_base = "https://api.notion.com/v1"

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.get_access_token()}",
            "Notion-Version": "2022-06-28",
            "Content-Type": "application/json",
        }

    def discover_account(self) -> dict[str, Any]:
        if not self.is_connected():
            return {"authenticated": False}
        r = httpx.get(f"{self.api_base}/users/me", headers=self._headers(), timeout=10)
        if r.status_code != 200:
            return {"authenticated": False, "status": r.status_code}
        u = r.json()
        acct = {"authenticated": True, "login": u.get("id", ""), "name": u.get("name", "Notion Workspace")}
        sess = self.get_session()
        if sess is not None:
            sess["account"] = acct
            self.creds.save(self.provider_id, sess)
        return acct

    def discover_resources(self, query: str = "", limit: int = 25) -> list[ConnectorResource]:
        if not self.is_connected():
            return []
        body: dict[str, Any] = {"page_size": min(100, limit)}
        if query:
            body["query"] = query
        r = httpx.post(f"{self.api_base}/search", headers=self._headers(), json=body, timeout=12)
        if r.status_code != 200:
            return []
        results: list[ConnectorResource] = []
        for item in (r.json().get("results") or []):
            obj_type = item.get("object", "page")
            title = self._extract_title(item) or item.get("id", "")
            results.append(ConnectorResource(
                provider="notion",
                resource_type=f"notion_{obj_type}",
                id=str(item.get("id", "")),
                title=title,
                url=str(item.get("url", "")),
            ))
        return results

    @staticmethod
    def _extract_title(item: dict[str, Any]) -> str:
        if isinstance(item.get("title"), list):
            return "".join(t.get("plain_text", "") for t in item["title"])
        props = item.get("properties") or {}
        for v in props.values():
            if isinstance(v, dict) and v.get("type") == "title":
                return "".join(t.get("plain_text", "") for t in (v.get("title") or []))
        return ""

    def discover_capabilities(self) -> list[Capability]:
        return [
            Capability("search", "Search accessible Notion pages and databases.", Permission.SEARCH, {"query": "text"}),
            Capability("read_page_blocks", "Read blocks/content of a Notion page.", Permission.READ, {"page_id": "id"}),
            Capability("query_database", "Query rows from a Notion database.", Permission.READ, {"database_id": "id"}),
            Capability("create_page", "Create a new Notion page under a parent page or database.", Permission.CREATE, {"parent_id": "id", "title": "title", "content": "text"}),
            Capability("append_blocks", "Append paragraph blocks to a Notion page.", Permission.EDIT, {"page_id": "id", "text": "text"}),
        ]

    def execute_tool(self, action: str, args: dict[str, Any]) -> dict[str, Any]:
        if action == "search":
            res = self.discover_resources(str(args.get("query", "")), int(args.get("limit", 20)))
            return {"ok": True, "results": [x.to_dict() for x in res]}
        if action == "read_page_blocks":
            pid = str(args.get("page_id", ""))
            r = httpx.get(f"{self.api_base}/blocks/{pid}/children", headers=self._headers(), timeout=12)
            return {"ok": r.status_code == 200, "blocks": (r.json().get("results") or []) if r.status_code == 200 else []}
        if action == "query_database":
            did = str(args.get("database_id", ""))
            r = httpx.post(f"{self.api_base}/databases/{did}/query", headers=self._headers(), json={}, timeout=12)
            return {"ok": r.status_code == 200, "rows": (r.json().get("results") or []) if r.status_code == 200 else []}
        if action == "create_page":
            parent_id = str(args.get("parent_id", ""))
            title = str(args.get("title", "Untitled"))
            body = {
                "parent": {"page_id": parent_id},
                "properties": {"title": {"title": [{"text": {"content": title}}]}},
                "children": [
                    {"object": "block", "type": "paragraph", "paragraph": {"rich_text": [{"type": "text", "text": {"content": str(args.get("content", ""))}}]}}
                ] if args.get("content") else [],
            }
            r = httpx.post(f"{self.api_base}/pages", headers=self._headers(), json=body, timeout=15)
            return {"ok": r.status_code in (200, 201), "page": r.json()}
        if action == "append_blocks":
            pid = str(args.get("page_id", ""))
            body = {
                "children": [
                    {"object": "block", "type": "paragraph", "paragraph": {"rich_text": [{"type": "text", "text": {"content": str(args.get("text", ""))}}]}}
                ]
            }
            r = httpx.patch(f"{self.api_base}/blocks/{pid}/children", headers=self._headers(), json=body, timeout=12)
            return {"ok": r.status_code == 200, "result": r.json()}
        return {"ok": False, "error": f"Unsupported action: {action}"}
