"""GitHub REST API, Git CLI, and Windows Credential Manager integration."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import httpx

from .config import AppConfig, CONFIG

_CRED_TARGET = "ThinkFrameAI_GitHub_Token"


def _win_cred_save(token: str) -> bool:
    if os.name != "nt":
        return False
    res = subprocess.run(
        ["cmdkey", f"/generic:{_CRED_TARGET}", "/user:thinkframe", f"/pass:{token}"],
        capture_output=True, text=True, timeout=5,
    )
    return res.returncode == 0


def _win_cred_load() -> str:
    env_tok = os.getenv("GITHUB_TOKEN", "")
    if env_tok:
        return env_tok
    if os.name != "nt":
        return ""
    ps = (
        f"Add-Type -AssemblyName System.Security; "
        f"$c = cmdkey /list:{_CRED_TARGET} 2>$null; "
        f"if ($LASTEXITCODE -eq 0) {{ 'PRESENT' }}"
    )
    # Fallback: read from DPAPI-protected local file in data/
    dpapi_file = CONFIG.db_path.parent / ".gh_token.dpapi"
    if dpapi_file.exists():
        try:
            script = (
                f"$enc = Get-Content -LiteralPath '{dpapi_file}' -Raw; "
                f"$sec = ConvertTo-SecureString $enc; "
                f"$bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec); "
                f"[Runtime.InteropServices.Marshal]::PtrToStringAuto($bstr)"
            )
            out = subprocess.check_output(["powershell", "-NoProfile", "-Command", script], text=True, timeout=5)
            if out.strip():
                return out.strip()
        except Exception:
            pass
    # Fallback: read from Git Credential Manager non-interactively
    try:
        env = {**os.environ, "GCM_INTERACTIVE": "never", "GIT_TERMINAL_PROMPT": "0"}
        proc = subprocess.run(
            ["git", "credential", "fill"],
            input="protocol=https\nhost=github.com\n\n",
            capture_output=True, text=True, timeout=3, env=env,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                if line.startswith("password="):
                    return line.split("=", 1)[1].strip()
    except Exception:
        pass
    return ""


def disconnect_github() -> bool:
    dpapi_file = CONFIG.db_path.parent / ".gh_token.dpapi"
    if dpapi_file.exists():
        dpapi_file.unlink(missing_ok=True)
    if os.name == "nt":
        subprocess.run(["cmdkey", f"/delete:{_CRED_TARGET}"], capture_output=True, timeout=5)
    return True


def save_github_token_secure(token: str) -> bool:
    token = token.strip()
    if not token:
        return False
    _win_cred_save(token)
    if os.name == "nt":
        dpapi_file = CONFIG.db_path.parent / ".gh_token.dpapi"
        dpapi_file.parent.mkdir(parents=True, exist_ok=True)
        script = (
            f"$sec = ConvertTo-SecureString '{token.replace(chr(39), chr(39)*2)}' -AsPlainText -Force; "
            f"$enc = ConvertFrom-SecureString $sec; "
            f"Set-Content -LiteralPath '{dpapi_file}' -Value $enc -NoNewline"
        )
        subprocess.run(["powershell", "-NoProfile", "-Command", script], check=True, timeout=5)
        return True
    return False


class GitHubClient:
    def __init__(self, config: AppConfig = CONFIG):
        self.config = config
        self.api_base = "https://api.github.com"

    def _headers(self) -> dict[str, str]:
        tok = _win_cred_load()
        h = {"Accept": "application/vnd.github+json", "User-Agent": "ThinkFrame-AI/3.0"}
        if tok:
            h["Authorization"] = f"Bearer {tok}"
        return h

    def is_authenticated(self) -> dict[str, Any]:
        tok = _win_cred_load()
        if not tok:
            return {"authenticated": False, "user": None}
        try:
            r = httpx.get(f"{self.api_base}/user", headers=self._headers(), timeout=8.0)
            if r.status_code == 200:
                u = r.json()
                scopes = r.headers.get("x-oauth-scopes", "")
                return {
                    "authenticated": True,
                    "login": u.get("login"),
                    "name": u.get("name"),
                    "avatar_url": u.get("avatar_url"),
                    "scopes": [s.strip() for s in scopes.split(",") if s.strip()],
                }
            return {"authenticated": False, "status": r.status_code}
        except Exception as exc:
            return {"authenticated": False, "error": str(exc)}

    @staticmethod
    def start_device_flow(client_id: str, scope: str = "repo read:org read:user workflow") -> dict[str, Any]:
        r = httpx.post(
            "https://github.com/login/device/code",
            headers={"Accept": "application/json"},
            data={"client_id": client_id, "scope": scope},
            timeout=10.0,
        )
        return r.json()

    @staticmethod
    def poll_device_flow(client_id: str, device_code: str) -> dict[str, Any]:
        r = httpx.post(
            "https://github.com/login/oauth/access_token",
            headers={"Accept": "application/json"},
            data={
                "client_id": client_id,
                "device_code": device_code,
                "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
            },
            timeout=10.0,
        )
        data = r.json()
        tok = data.get("access_token")
        if tok:
            save_github_token_secure(tok)
            return {"ok": True, "authenticated": True}
        return {"ok": False, "error": data.get("error", "authorization_pending"), "description": data.get("error_description", "")}

    def list_orgs(self) -> list[dict[str, Any]]:
        r = httpx.get(f"{self.api_base}/user/orgs", headers=self._headers(), timeout=8.0)
        if r.status_code != 200:
            return []
        return [{"login": o.get("login"), "description": o.get("description", "")} for o in r.json()]

    def list_issues(self, full_name: str, state: str = "open") -> list[dict[str, Any]]:
        r = httpx.get(f"{self.api_base}/repos/{full_name}/issues", params={"state": state, "per_page": 20}, headers=self._headers(), timeout=8.0)
        if r.status_code != 200:
            return []
        return [{"number": i["number"], "title": i["title"], "state": i["state"], "is_pr": "pull_request" in i} for i in r.json()]

    def list_commits(self, full_name: str, branch: str = "main", limit: int = 10) -> list[dict[str, Any]]:
        r = httpx.get(f"{self.api_base}/repos/{full_name}/commits", params={"sha": branch, "per_page": limit}, headers=self._headers(), timeout=8.0)
        if r.status_code != 200:
            return []
        return [{"sha": c["sha"][:7], "message": (c.get("commit", {}).get("message") or "").splitlines()[0], "author": (c.get("commit", {}).get("author") or {}).get("name", "")} for c in r.json()]

    def get_failed_run_jobs(self, full_name: str, run_id: int) -> list[dict[str, Any]]:
        r = httpx.get(f"{self.api_base}/repos/{full_name}/actions/runs/{run_id}/jobs", headers=self._headers(), timeout=10.0)
        if r.status_code != 200:
            return []
        jobs = r.json().get("jobs") or []
        return [
            {
                "name": j.get("name"),
                "conclusion": j.get("conclusion"),
                "failed_steps": [s.get("name") for s in (j.get("steps") or []) if s.get("conclusion") == "failure"],
            }
            for j in jobs
        ]

    def list_repos(self, per_page: int = 30) -> list[dict[str, Any]]:
        r = httpx.get(
            f"{self.api_base}/user/repos",
            params={"sort": "updated", "per_page": per_page},
            headers=self._headers(),
            timeout=10.0,
        )
        if r.status_code != 200:
            return []
        return [
            {
                "full_name": item.get("full_name"),
                "default_branch": item.get("default_branch"),
                "private": item.get("private"),
                "permissions": item.get("permissions", {}),
                "clone_url": item.get("clone_url"),
                "html_url": item.get("html_url"),
            }
            for item in r.json()
        ]

    def list_branches(self, full_name: str) -> list[str]:
        r = httpx.get(f"{self.api_base}/repos/{full_name}/branches", headers=self._headers(), timeout=8.0)
        if r.status_code != 200:
            return []
        return [b["name"] for b in r.json() if "name" in b]

    def list_pull_requests(self, full_name: str, state: str = "open") -> list[dict[str, Any]]:
        r = httpx.get(
            f"{self.api_base}/repos/{full_name}/pulls",
            params={"state": state, "per_page": 20},
            headers=self._headers(),
            timeout=8.0,
        )
        if r.status_code != 200:
            return []
        return [
            {"number": p["number"], "title": p["title"], "state": p["state"], "head": p["head"]["ref"], "base": p["base"]["ref"]}
            for p in r.json()
        ]

    def get_actions_runs(self, full_name: str, limit: int = 10) -> list[dict[str, Any]]:
        r = httpx.get(
            f"{self.api_base}/repos/{full_name}/actions/runs",
            params={"per_page": limit},
            headers=self._headers(),
            timeout=10.0,
        )
        if r.status_code != 200:
            return []
        runs = r.json().get("workflow_runs") or []
        return [
            {
                "id": run["id"],
                "name": run["name"],
                "status": run["status"],
                "conclusion": run["conclusion"],
                "head_branch": run["head_branch"],
                "html_url": run["html_url"],
            }
            for run in runs
        ]

    def clone_repo(self, clone_url: str, target_name: str, branch: str | None = None) -> Path:
        dest = self.config.workspace_repos_dir / target_name
        if dest.exists():
            subprocess.run(["git", "-C", str(dest), "fetch", "--all"], check=True, timeout=60)
            return dest
        cmd = ["git", "clone"]
        if branch:
            cmd.extend(["-b", branch])
        cmd.extend([clone_url, str(dest)])
        subprocess.run(cmd, check=True, timeout=120)
        return dest

    @staticmethod
    def git_status(repo_path: Path) -> dict[str, Any]:
        branch = subprocess.check_output(["git", "-C", str(repo_path), "rev-parse", "--abbrev-ref", "HEAD"], text=True, timeout=5).strip()
        status = subprocess.check_output(["git", "-C", str(repo_path), "status", "--short"], text=True, timeout=5)
        log = subprocess.check_output(["git", "-C", str(repo_path), "log", "-n", "5", "--oneline"], text=True, timeout=5)
        return {"branch": branch, "status": status, "recent_commits": log.splitlines()}

    @staticmethod
    def git_diff(repo_path: Path) -> str:
        return subprocess.check_output(["git", "-C", str(repo_path), "diff"], text=True, timeout=10)

    @staticmethod
    def git_commit(repo_path: Path, message: str, files: list[str] | None = None) -> dict[str, Any]:
        if files:
            subprocess.run(["git", "-C", str(repo_path), "add", "--", *files], check=True, timeout=10)
        else:
            subprocess.run(["git", "-C", str(repo_path), "add", "-A"], check=True, timeout=10)
        res = subprocess.run(["git", "-C", str(repo_path), "commit", "-m", message], capture_output=True, text=True, timeout=15)
        return {"ok": res.returncode == 0, "stdout": res.stdout, "stderr": res.stderr}

    @staticmethod
    def git_push(repo_path: Path, branch: str) -> dict[str, Any]:
        res = subprocess.run(["git", "-C", str(repo_path), "push", "origin", branch], capture_output=True, text=True, timeout=30)
        return {"ok": res.returncode == 0, "stdout": res.stdout, "stderr": res.stderr}
