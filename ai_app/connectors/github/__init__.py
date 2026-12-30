"""GitHub API connector plugin."""
from __future__ import annotations

import base64
import subprocess
from pathlib import Path
from typing import Any

import httpx

from ..capabilities import Capability, ConnectorResource
from ..credentials import CredentialStore
from ..permissions import Permission
from ..repo_provider import RepositoryProvider


class GitHubConnector(RepositoryProvider):
    provider_id = "github"
    display_name = "GitHub"
    description = "Repositories, pull requests, issues, Actions CI logs, and automated code workflows."
    auth_type = "device_flow"
    default_scopes = ("repo", "read:org", "workflow", "read:user")
    api_base = "https://api.github.com"

    def __init__(self, creds: CredentialStore, repos_dir: Path | None = None):
        super().__init__(creds)
        self.repos_dir = repos_dir

    def _headers(self) -> dict[str, str]:
        tok = self.get_access_token()
        return {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {tok}",
            "User-Agent": "ThinkFrame-AI-V3.3",
        }

    def discover_account(self) -> dict[str, Any]:
        if not self.is_connected():
            return {"authenticated": False}
        r = httpx.get(f"{self.api_base}/user", headers=self._headers(), timeout=10)
        if r.status_code != 200:
            return {"authenticated": False, "status": r.status_code}
        u = r.json()
        acct = {"authenticated": True, "login": u.get("login", ""), "name": u.get("name") or u.get("login", ""), "avatar_url": u.get("avatar_url", "")}
        sess = self.get_session()
        if sess is not None:
            sess["account"] = acct
            self.creds.save(self.provider_id, sess)
        return acct

    def list_organizations(self) -> list[dict[str, Any]]:
        r = httpx.get(f"{self.api_base}/user/orgs", headers=self._headers(), timeout=10)
        return r.json() if r.status_code == 200 else []

    def list_repositories(self, query: str = "", limit: int = 25) -> list[dict[str, Any]]:
        params = {"per_page": min(100, max(1, limit)), "sort": "updated", "affiliation": "owner,collaborator,organization_member"}
        r = httpx.get(f"{self.api_base}/user/repos", headers=self._headers(), params=params, timeout=12)
        if r.status_code != 200:
            return []
        repos = r.json()
        if query:
            ql = query.lower()
            repos = [x for x in repos if ql in str(x.get("full_name", "")).lower() or ql in str(x.get("description", "")).lower()]
        return repos[:limit]

    def discover_resources(self, query: str = "", limit: int = 25) -> list[ConnectorResource]:
        if not self.is_connected():
            return []
        return [
            ConnectorResource(
                provider="github",
                resource_type="repository",
                id=str(r.get("full_name", "")),
                title=str(r.get("full_name", "")),
                url=str(r.get("html_url", "")),
                metadata={"private": bool(r.get("private")), "default_branch": r.get("default_branch", "main")},
            )
            for r in self.list_repositories(query=query, limit=limit)
        ]

    def list_branches(self, repo: str) -> list[str]:
        r = httpx.get(f"{self.api_base}/repos/{repo}/branches", headers=self._headers(), timeout=10)
        return [b["name"] for b in r.json()] if r.status_code == 200 else []

    def get_file_content(self, repo: str, path: str, ref: str = "main") -> dict[str, Any]:
        r = httpx.get(f"{self.api_base}/repos/{repo}/contents/{path.lstrip('/')}", headers=self._headers(), params={"ref": ref}, timeout=12)
        if r.status_code != 200:
            return {"ok": False, "error": f"HTTP {r.status_code}"}
        data = r.json()
        content = base64.b64decode(data.get("content", "")).decode("utf-8", errors="replace") if data.get("content") else ""
        return {"ok": True, "path": path, "sha": data.get("sha", ""), "content": content}

    def list_issues(self, repo: str, state: str = "open") -> list[dict[str, Any]]:
        r = httpx.get(f"{self.api_base}/repos/{repo}/issues", headers=self._headers(), params={"state": state, "per_page": 20}, timeout=10)
        return r.json() if r.status_code == 200 else []

    def list_change_requests(self, repo: str, state: str = "open") -> list[dict[str, Any]]:
        r = httpx.get(f"{self.api_base}/repos/{repo}/pulls", headers=self._headers(), params={"state": state, "per_page": 20}, timeout=10)
        return r.json() if r.status_code == 200 else []

    def list_ci_runs(self, repo: str, limit: int = 10) -> list[dict[str, Any]]:
        r = httpx.get(f"{self.api_base}/repos/{repo}/actions/runs", headers=self._headers(), params={"per_page": limit}, timeout=10)
        return (r.json().get("workflow_runs") or []) if r.status_code == 200 else []

    def discover_capabilities(self) -> list[Capability]:
        return [
            Capability("list_orgs", "List GitHub organizations.", Permission.READ),
            Capability("list_repos", "List accessible GitHub repositories.", Permission.SEARCH, {"query": "optional"}),
            Capability("list_branches", "List branches in a repository.", Permission.READ, {"repo": "owner/name"}),
            Capability("read_file", "Read a file from a GitHub repository.", Permission.READ, {"repo": "owner/name", "path": "file path", "ref": "branch"}),
            Capability("list_commits", "List recent commits.", Permission.READ, {"repo": "owner/name"}),
            Capability("list_issues", "List repository issues.", Permission.READ, {"repo": "owner/name"}),
            Capability("list_prs", "List pull requests.", Permission.READ, {"repo": "owner/name"}),
            Capability("list_actions", "List GitHub Actions workflow runs.", Permission.READ, {"repo": "owner/name"}),
            Capability("get_workflow_logs", "Fetch failed job logs for a workflow run.", Permission.READ, {"repo": "owner/name", "run_id": "run id"}),
            Capability("clone_repo", "Clone repository into local workspace.", Permission.CREATE, {"repo": "owner/name"}),
            Capability("commit_file", "Create or update a file on a branch.", Permission.EDIT, {"repo": "owner/name", "path": "path", "content": "text", "message": "commit msg", "branch": "branch"}),
            Capability("create_pr", "Open a pull request.", Permission.PUBLISH, {"repo": "owner/name", "title": "title", "head": "head", "base": "main", "body": "desc"}),
        ]

    def execute_tool(self, action: str, args: dict[str, Any]) -> dict[str, Any]:
        repo = str(args.get("repo", "")).strip()
        if action == "list_orgs":
            return {"ok": True, "orgs": self.list_organizations()}
        if action == "list_repos":
            return {"ok": True, "repos": self.list_repositories(str(args.get("query", "")), int(args.get("limit", 25)))}
        if action == "list_branches":
            return {"ok": True, "branches": self.list_branches(repo)}
        if action == "read_file":
            return self.get_file_content(repo, str(args.get("path", "")), str(args.get("ref", "main")))
        if action == "list_commits":
            r = httpx.get(f"{self.api_base}/repos/{repo}/commits", headers=self._headers(), params={"per_page": 15}, timeout=10)
            return {"ok": r.status_code == 200, "commits": r.json() if r.status_code == 200 else []}
        if action == "list_issues":
            return {"ok": True, "issues": self.list_issues(repo, str(args.get("state", "open")))}
        if action == "list_prs":
            return {"ok": True, "pulls": self.list_change_requests(repo, str(args.get("state", "open")))}
        if action == "list_actions":
            return {"ok": True, "runs": self.list_ci_runs(repo)}
        if action == "get_workflow_logs":
            run_id = str(args.get("run_id", ""))
            r = httpx.get(f"{self.api_base}/repos/{repo}/actions/runs/{run_id}/jobs", headers=self._headers(), timeout=10)
            return {"ok": r.status_code == 200, "jobs": (r.json().get("jobs") or []) if r.status_code == 200 else []}
        if action == "clone_repo":
            if not self.repos_dir:
                return {"ok": False, "error": "Local repos directory not configured."}
            target = self.repos_dir / repo.replace("/", "__")
            if target.exists():
                return {"ok": True, "path": str(target), "reused": True}
            url = f"https://x-access-token:{self.get_access_token()}@github.com/{repo}.git"
            proc = subprocess.run(["git", "clone", "--depth", "1", url, str(target)], capture_output=True, text=True, timeout=60)
            return {"ok": proc.returncode == 0, "path": str(target), "stderr": proc.stderr[:300]}
        if action == "commit_file":
            path = str(args.get("path", "")).lstrip("/")
            branch = str(args.get("branch", "main"))
            existing = self.get_file_content(repo, path, ref=branch)
            body: dict[str, Any] = {
                "message": str(args.get("message", f"Update {path} via ThinkFrame AI")),
                "content": base64.b64encode(str(args.get("content", "")).encode("utf-8")).decode("ascii"),
                "branch": branch,
            }
            if existing.get("sha"):
                body["sha"] = existing["sha"]
            r = httpx.put(f"{self.api_base}/repos/{repo}/contents/{path}", headers=self._headers(), json=body, timeout=15)
            return {"ok": r.status_code in (200, 201), "status": r.status_code, "data": r.json()}
        if action == "create_pr":
            r = httpx.post(
                f"{self.api_base}/repos/{repo}/pulls",
                headers=self._headers(),
                json={
                    "title": str(args.get("title", "")),
                    "head": str(args.get("head", "")),
                    "base": str(args.get("base", "main")),
                    "body": str(args.get("body", "")),
                },
                timeout=15,
            )
            return {"ok": r.status_code in (200, 201), "status": r.status_code, "pr": r.json()}
        return {"ok": False, "error": f"Unsupported action: {action}"}
