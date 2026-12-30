"""Vercel REST API connector plugin."""
from __future__ import annotations

from typing import Any

import httpx

from ..base import ConnectorPlugin
from ..capabilities import Capability, ConnectorResource
from ..permissions import Permission


class VercelConnector(ConnectorPlugin):
    provider_id = "vercel"
    display_name = "Vercel"
    description = "Teams, projects, preview/production deployments, build logs, and domain inspection."
    auth_type = "oauth_pkce"
    default_scopes = ("user", "projects", "deployments")
    api_base = "https://api.vercel.com"

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.get_access_token()}"}

    def discover_account(self) -> dict[str, Any]:
        if not self.is_connected():
            return {"authenticated": False}
        r = httpx.get(f"{self.api_base}/v2/user", headers=self._headers(), timeout=10)
        if r.status_code != 200:
            return {"authenticated": False, "status": r.status_code}
        u = r.json().get("user") or {}
        acct = {"authenticated": True, "login": u.get("username") or u.get("email", ""), "name": u.get("name", "")}
        sess = self.get_session()
        if sess is not None:
            sess["account"] = acct
            self.creds.save(self.provider_id, sess)
        return acct

    def discover_resources(self, query: str = "", limit: int = 25) -> list[ConnectorResource]:
        if not self.is_connected():
            return []
        r = httpx.get(f"{self.api_base}/v9/projects", headers=self._headers(), params={"limit": limit}, timeout=12)
        if r.status_code != 200:
            return []
        projects = r.json().get("projects") or []
        if query:
            ql = query.lower()
            projects = [p for p in projects if ql in str(p.get("name", "")).lower()]
        return [
            ConnectorResource(
                provider="vercel",
                resource_type="vercel_project",
                id=str(p.get("id", "")),
                title=str(p.get("name", "")),
                url=f"https://vercel.com/{p.get('name', '')}",
                metadata={"framework": p.get("framework", ""), "link": p.get("link")},
            )
            for p in projects[:limit]
        ]

    def discover_capabilities(self) -> list[Capability]:
        return [
            Capability("list_teams", "List Vercel teams.", Permission.READ),
            Capability("list_projects", "List Vercel projects.", Permission.SEARCH, {"query": "optional"}),
            Capability("list_deployments", "List recent deployments for a project.", Permission.READ, {"project_id": "id"}),
            Capability("get_build_logs", "Fetch build events/logs for a deployment.", Permission.READ, {"deployment_id": "id"}),
            Capability("list_domains", "Inspect domains attached to a project.", Permission.READ, {"project_id": "id"}),
            Capability("redeploy_preview", "Trigger a preview redeployment.", Permission.EXECUTE, {"deployment_id": "id", "name": "project name"}),
            Capability("deploy_production", "Trigger a production deployment (requires explicit authorization).", Permission.PUBLISH, {"deployment_id": "id", "name": "project name", "target": "production"}),
        ]

    def execute_tool(self, action: str, args: dict[str, Any]) -> dict[str, Any]:
        if action == "list_teams":
            r = httpx.get(f"{self.api_base}/v2/teams", headers=self._headers(), timeout=10)
            return {"ok": r.status_code == 200, "teams": (r.json().get("teams") or []) if r.status_code == 200 else []}
        if action == "list_projects":
            res = self.discover_resources(str(args.get("query", "")), int(args.get("limit", 25)))
            return {"ok": True, "projects": [x.to_dict() for x in res]}
        if action == "list_deployments":
            params: dict[str, Any] = {"limit": int(args.get("limit", 10))}
            if args.get("project_id"):
                params["projectId"] = str(args["project_id"])
            r = httpx.get(f"{self.api_base}/v6/deployments", headers=self._headers(), params=params, timeout=12)
            return {"ok": r.status_code == 200, "deployments": (r.json().get("deployments") or []) if r.status_code == 200 else []}
        if action == "get_build_logs":
            did = str(args.get("deployment_id", ""))
            r = httpx.get(f"{self.api_base}/v2/deployments/{did}/events", headers=self._headers(), timeout=15)
            return {"ok": r.status_code == 200, "events": r.json() if r.status_code == 200 else []}
        if action == "list_domains":
            pid = str(args.get("project_id", ""))
            r = httpx.get(f"{self.api_base}/v9/projects/{pid}/domains", headers=self._headers(), timeout=10)
            return {"ok": r.status_code == 200, "domains": (r.json().get("domains") or []) if r.status_code == 200 else []}
        if action in ("redeploy_preview", "deploy_production"):
            body: dict[str, Any] = {
                "name": str(args.get("name", "")),
                "deploymentId": str(args.get("deployment_id", "")),
                "target": "production" if action == "deploy_production" else "preview",
            }
            r = httpx.post(f"{self.api_base}/v13/deployments", headers=self._headers(), json=body, timeout=20)
            return {"ok": r.status_code in (200, 201), "deployment": r.json()}
        return {"ok": False, "error": f"Unsupported action: {action}"}
