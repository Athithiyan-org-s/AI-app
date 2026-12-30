"""GitLab REST API v4 connector plugin sharing RepositoryProvider."""
from __future__ import annotations

import base64
from typing import Any
from urllib.parse import quote

import httpx

from ..capabilities import Capability, ConnectorResource
from ..credentials import CredentialStore
from ..permissions import Permission
from ..repo_provider import RepositoryProvider


class GitLabConnector(RepositoryProvider):
    provider_id = "gitlab"
    display_name = "GitLab"
    description = "Groups, projects, branches, merge requests, issues, and CI/CD pipeline logs."
    auth_type = "oauth_pkce"
    default_scopes = ("api", "read_user", "read_repository", "write_repository")
    api_base = "https://gitlab.com/api/v4"

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.get_access_token()}"}

    def discover_account(self) -> dict[str, Any]:
        if not self.is_connected():
            return {"authenticated": False}
        r = httpx.get(f"{self.api_base}/user", headers=self._headers(), timeout=10)
        if r.status_code != 200:
            return {"authenticated": False, "status": r.status_code}
        u = r.json()
        acct = {"authenticated": True, "login": u.get("username", ""), "name": u.get("name", ""), "avatar_url": u.get("avatar_url", "")}
        sess = self.get_session()
        if sess is not None:
            sess["account"] = acct
            self.creds.save(self.provider_id, sess)
        return acct

    def list_repositories(self, query: str = "", limit: int = 25) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"membership": "true", "per_page": limit, "order_by": "updated_at"}
        if query:
            params["search"] = query
        r = httpx.get(f"{self.api_base}/projects", headers=self._headers(), params=params, timeout=12)
        return r.json() if r.status_code == 200 else []

    def discover_resources(self, query: str = "", limit: int = 25) -> list[ConnectorResource]:
        if not self.is_connected():
            return []
        return [
            ConnectorResource(
                provider="gitlab",
                resource_type="project",
                id=str(p.get("id", "")),
                title=str(p.get("path_with_namespace") or p.get("name", "")),
                url=str(p.get("web_url", "")),
                metadata={"default_branch": p.get("default_branch", "main"), "visibility": p.get("visibility", "private")},
            )
            for p in self.list_repositories(query=query, limit=limit)
        ]

    def list_branches(self, repo: str) -> list[str]:
        enc = quote(repo, safe="")
        r = httpx.get(f"{self.api_base}/projects/{enc}/repository/branches", headers=self._headers(), timeout=10)
        return [b["name"] for b in r.json()] if r.status_code == 200 else []

    def get_file_content(self, repo: str, path: str, ref: str = "main") -> dict[str, Any]:
        enc_proj = quote(repo, safe="")
        enc_file = quote(path.lstrip("/"), safe="")
        r = httpx.get(f"{self.api_base}/projects/{enc_proj}/repository/files/{enc_file}", headers=self._headers(), params={"ref": ref}, timeout=12)
        if r.status_code != 200:
            return {"ok": False, "error": f"HTTP {r.status_code}"}
        data = r.json()
        content = base64.b64decode(data.get("content", "")).decode("utf-8", errors="replace") if data.get("content") else ""
        return {"ok": True, "path": path, "content": content}

    def list_issues(self, repo: str, state: str = "opened") -> list[dict[str, Any]]:
        enc = quote(repo, safe="")
        r = httpx.get(f"{self.api_base}/projects/{enc}/issues", headers=self._headers(), params={"state": state}, timeout=10)
        return r.json() if r.status_code == 200 else []

    def list_change_requests(self, repo: str, state: str = "opened") -> list[dict[str, Any]]:
        enc = quote(repo, safe="")
        r = httpx.get(f"{self.api_base}/projects/{enc}/merge_requests", headers=self._headers(), params={"state": state}, timeout=10)
        return r.json() if r.status_code == 200 else []

    def list_ci_runs(self, repo: str, limit: int = 10) -> list[dict[str, Any]]:
        enc = quote(repo, safe="")
        r = httpx.get(f"{self.api_base}/projects/{enc}/pipelines", headers=self._headers(), params={"per_page": limit}, timeout=10)
        return r.json() if r.status_code == 200 else []

    def discover_capabilities(self) -> list[Capability]:
        return [
            Capability("list_groups", "List GitLab groups.", Permission.READ),
            Capability("list_projects", "List accessible GitLab projects.", Permission.SEARCH, {"query": "optional"}),
            Capability("list_branches", "List branches.", Permission.READ, {"repo": "project_id_or_path"}),
            Capability("read_file", "Read a file from GitLab.", Permission.READ, {"repo": "project", "path": "path", "ref": "branch"}),
            Capability("list_commits", "List project commits.", Permission.READ, {"repo": "project"}),
            Capability("list_issues", "List project issues.", Permission.READ, {"repo": "project"}),
            Capability("list_merge_requests", "List merge requests.", Permission.READ, {"repo": "project"}),
            Capability("list_pipelines", "List CI/CD pipelines.", Permission.READ, {"repo": "project"}),
            Capability("get_pipeline_jobs", "Inspect jobs and failure status in a pipeline.", Permission.READ, {"repo": "project", "pipeline_id": "id"}),
            Capability("commit_file", "Commit a file update to GitLab.", Permission.EDIT, {"repo": "project", "path": "path", "content": "text", "message": "msg", "branch": "branch"}),
            Capability("create_merge_request", "Create a GitLab merge request.", Permission.PUBLISH, {"repo": "project", "source_branch": "src", "target_branch": "main", "title": "title"}),
        ]

    def execute_tool(self, action: str, args: dict[str, Any]) -> dict[str, Any]:
        repo = str(args.get("repo", "")).strip()
        enc = quote(repo, safe="")
        if action == "list_groups":
            r = httpx.get(f"{self.api_base}/groups", headers=self._headers(), timeout=10)
            return {"ok": r.status_code == 200, "groups": r.json() if r.status_code == 200 else []}
        if action == "list_projects":
            return {"ok": True, "projects": self.list_repositories(str(args.get("query", "")), int(args.get("limit", 25)))}
        if action == "list_branches":
            return {"ok": True, "branches": self.list_branches(repo)}
        if action == "read_file":
            return self.get_file_content(repo, str(args.get("path", "")), str(args.get("ref", "main")))
        if action == "list_commits":
            r = httpx.get(f"{self.api_base}/projects/{enc}/repository/commits", headers=self._headers(), timeout=10)
            return {"ok": r.status_code == 200, "commits": r.json() if r.status_code == 200 else []}
        if action == "list_issues":
            return {"ok": True, "issues": self.list_issues(repo)}
        if action == "list_merge_requests":
            return {"ok": True, "merge_requests": self.list_change_requests(repo)}
        if action == "list_pipelines":
            return {"ok": True, "pipelines": self.list_ci_runs(repo)}
        if action == "get_pipeline_jobs":
            pid = str(args.get("pipeline_id", ""))
            r = httpx.get(f"{self.api_base}/projects/{enc}/pipelines/{pid}/jobs", headers=self._headers(), timeout=10)
            return {"ok": r.status_code == 200, "jobs": r.json() if r.status_code == 200 else []}
        if action == "commit_file":
            enc_file = quote(str(args.get("path", "")).lstrip("/"), safe="")
            r = httpx.post(
                f"{self.api_base}/projects/{enc}/repository/files/{enc_file}",
                headers=self._headers(),
                json={
                    "branch": str(args.get("branch", "main")),
                    "content": str(args.get("content", "")),
                    "commit_message": str(args.get("message", "Update via ThinkFrame AI")),
                },
                timeout=15,
            )
            return {"ok": r.status_code in (200, 201), "status": r.status_code, "data": r.json()}
        if action == "create_merge_request":
            r = httpx.post(
                f"{self.api_base}/projects/{enc}/merge_requests",
                headers=self._headers(),
                json={
                    "source_branch": str(args.get("source_branch", "")),
                    "target_branch": str(args.get("target_branch", "main")),
                    "title": str(args.get("title", "")),
                },
                timeout=15,
            )
            return {"ok": r.status_code in (200, 201), "status": r.status_code, "mr": r.json()}
        return {"ok": False, "error": f"Unsupported action: {action}"}
