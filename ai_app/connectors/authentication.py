"""Unified OAuth 2.0 + PKCE and Device Flow authentication manager."""
from __future__ import annotations

import base64
import hashlib
import os
import secrets
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode

import httpx

from .credentials import CredentialStore


@dataclass
class OAuthProviderConfig:
    provider_id: str
    auth_url: str
    token_url: str
    client_id_env: str
    client_secret_env: str
    scopes: tuple[str, ...]
    auth_type: str = "oauth_pkce"  # oauth_pkce | device_flow
    registration_url: str = ""


PROVIDER_OAUTH_CONFIGS: dict[str, OAuthProviderConfig] = {
    "github": OAuthProviderConfig(
        provider_id="github",
        auth_url="https://github.com/login/device/code",
        token_url="https://github.com/login/oauth/access_token",
        client_id_env="THINKFRAME_GITHUB_CLIENT_ID",
        client_secret_env="THINKFRAME_GITHUB_CLIENT_SECRET",
        scopes=("repo", "read:org", "workflow", "read:user"),
        auth_type="device_flow",
        registration_url="https://github.com/settings/applications/new",
    ),
    "google_drive": OAuthProviderConfig(
        provider_id="google_drive",
        auth_url="https://accounts.google.com/o/oauth2/v2/auth",
        token_url="https://oauth2.googleapis.com/token",
        client_id_env="THINKFRAME_GOOGLE_CLIENT_ID",
        client_secret_env="THINKFRAME_GOOGLE_CLIENT_SECRET",
        scopes=(
            "https://www.googleapis.com/auth/drive.file",
            "https://www.googleapis.com/auth/drive.readonly",
            "https://www.googleapis.com/auth/documents",
            "https://www.googleapis.com/auth/spreadsheets",
            "https://www.googleapis.com/auth/presentations",
        ),
        registration_url="https://console.cloud.google.com/apis/credentials",
    ),
    "figma": OAuthProviderConfig(
        provider_id="figma",
        auth_url="https://www.figma.com/oauth",
        token_url="https://api.figma.com/v1/oauth/token",
        client_id_env="THINKFRAME_FIGMA_CLIENT_ID",
        client_secret_env="THINKFRAME_FIGMA_CLIENT_SECRET",
        scopes=("files:read", "file_comments:write"),
        registration_url="https://www.figma.com/developers/apps",
    ),
    "vercel": OAuthProviderConfig(
        provider_id="vercel",
        auth_url="https://vercel.com/oauth/authorize",
        token_url="https://api.vercel.com/v2/oauth/access_token",
        client_id_env="THINKFRAME_VERCEL_CLIENT_ID",
        client_secret_env="THINKFRAME_VERCEL_CLIENT_SECRET",
        scopes=("user", "projects", "deployments"),
        registration_url="https://vercel.com/account/integrations",
    ),
    "gitlab": OAuthProviderConfig(
        provider_id="gitlab",
        auth_url="https://gitlab.com/oauth/authorize",
        token_url="https://gitlab.com/oauth/token",
        client_id_env="THINKFRAME_GITLAB_CLIENT_ID",
        client_secret_env="THINKFRAME_GITLAB_CLIENT_SECRET",
        scopes=("api", "read_user", "read_repository", "write_repository"),
        registration_url="https://gitlab.com/-/user_settings/applications",
    ),
    "notion": OAuthProviderConfig(
        provider_id="notion",
        auth_url="https://api.notion.com/v1/oauth/authorize",
        token_url="https://api.notion.com/v1/oauth/token",
        client_id_env="THINKFRAME_NOTION_CLIENT_ID",
        client_secret_env="THINKFRAME_NOTION_CLIENT_SECRET",
        scopes=(),
        registration_url="https://www.notion.so/profile/integrations",
    ),
}


def _pkce_pair() -> tuple[str, str]:
    verifier = base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode("ascii")
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


class OAuthSessionManager:
    def __init__(self, creds: CredentialStore, base_callback_url: str = "http://127.0.0.1:8000"):
        self.creds = creds
        self.base_callback_url = base_callback_url.rstrip("/")
        self._pending_states: dict[str, dict[str, Any]] = {}

    def get_client_id(self, provider: str) -> str:
        cfg = PROVIDER_OAUTH_CONFIGS.get(provider)
        if not cfg:
            return ""
        env_val = os.getenv(cfg.client_id_env, "").strip()
        if env_val:
            return env_val
        stored = self.creds.load(f"dev_cfg_{provider}")
        if stored and isinstance(stored, dict):
            return str(stored.get("client_id", "")).strip()
        return ""

    def get_developer_config(self, provider: str) -> dict[str, Any]:
        cfg = PROVIDER_OAUTH_CONFIGS.get(provider)
        if not cfg:
            return {"ok": False, "error": f"Unknown provider: {provider}"}
        stored = self.creds.load(f"dev_cfg_{provider}") or {}
        client_id = self.get_client_id(provider)
        callback_url = str(stored.get("callback_url") or f"{self.base_callback_url}/api/connectors/{provider}/oauth/callback")
        return {
            "ok": True,
            "provider": provider,
            "configured": bool(client_id),
            "client_id_preview": (client_id[:4] + "..." + client_id[-4:]) if len(client_id) > 8 else ("set" if client_id else ""),
            "auth_type": cfg.auth_type,
            "callback_url": callback_url,
            "scopes": list(cfg.scopes),
            "client_id_env": cfg.client_id_env,
            "registration_url": cfg.registration_url,
        }

    def set_developer_config(self, provider: str, client_id: str, callback_url: str = "") -> dict[str, Any]:
        cfg = PROVIDER_OAUTH_CONFIGS.get(provider)
        if not cfg:
            return {"ok": False, "error": f"Unknown provider: {provider}"}
        clean_id = (client_id or "").strip()
        clean_cb = (callback_url or f"{self.base_callback_url}/api/connectors/{provider}/oauth/callback").strip()
        if not clean_id:
            self.creds.delete(f"dev_cfg_{provider}")
        else:
            self.creds.save(f"dev_cfg_{provider}", {"client_id": clean_id, "callback_url": clean_cb})
        return self.get_developer_config(provider)

    def start_authorization(self, provider: str) -> dict[str, Any]:
        cfg = PROVIDER_OAUTH_CONFIGS.get(provider)
        if not cfg:
            return {"ok": False, "error": f"Unknown provider: {provider}"}

        client_id = self.get_client_id(provider)
        if not client_id:
            return {
                "ok": False,
                "status": "developer_registration_required",
                "provider": provider,
                "auth_type": cfg.auth_type,
                "client_id_env": cfg.client_id_env,
                "message": (
                    f"{provider} OAuth app registration is not configured on this host "
                    f"(set {cfg.client_id_env} for one-click browser OAuth)."
                ),
            }

        if cfg.auth_type == "device_flow":
            r = httpx.post(
                cfg.auth_url,
                headers={"Accept": "application/json"},
                data={"client_id": client_id, "scope": " ".join(cfg.scopes)},
                timeout=10,
            )
            data = r.json()
            if "device_code" not in data:
                return {"ok": False, "error": data.get("error_description") or "Device flow start failed."}
            return {
                "ok": True,
                "status": "awaiting_user_authorization",
                "auth_type": "device_flow",
                "provider": provider,
                "device_code": data["device_code"],
                "user_code": data["user_code"],
                "verification_uri": data["verification_uri"],
                "interval": int(data.get("interval", 5)),
            }

        verifier, challenge = _pkce_pair()
        state = secrets.token_urlsafe(24)
        redirect_uri = f"{self.base_callback_url}/api/connectors/{provider}/oauth/callback"
        self._pending_states[state] = {
            "provider": provider,
            "verifier": verifier,
            "redirect_uri": redirect_uri,
            "created_at": time.time(),
        }
        params: dict[str, str] = {
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "state": state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        if cfg.scopes:
            params["scope"] = " ".join(cfg.scopes)
        if provider == "google_drive":
            params["access_type"] = "offline"
            params["prompt"] = "consent"
        if provider == "notion":
            params["owner"] = "user"
            params.pop("code_challenge", None)
            params.pop("code_challenge_method", None)

        return {
            "ok": True,
            "status": "awaiting_user_authorization",
            "auth_type": "oauth_pkce",
            "provider": provider,
            "authorize_url": f"{cfg.auth_url}?{urlencode(params)}",
            "state": state,
            "redirect_uri": redirect_uri,
        }

    def poll_device_flow(self, provider: str, device_code: str) -> dict[str, Any]:
        cfg = PROVIDER_OAUTH_CONFIGS.get(provider)
        client_id = self.get_client_id(provider)
        if not cfg or not client_id:
            return {"ok": False, "error": "Provider OAuth not configured."}
        r = httpx.post(
            cfg.token_url,
            headers={"Accept": "application/json"},
            data={
                "client_id": client_id,
                "device_code": device_code,
                "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
            },
            timeout=10,
        )
        data = r.json()
        if "access_token" in data:
            self.creds.save(provider, {
                "access_token": data["access_token"],
                "refresh_token": data.get("refresh_token", ""),
                "token_type": data.get("token_type", "bearer"),
                "scopes": list(cfg.scopes),
            })
            return {"ok": True, "status": "connected"}
        return {"ok": False, "status": data.get("error", "authorization_pending")}

    def complete_pkce_callback(self, provider: str, code: str, state: str) -> dict[str, Any]:
        pending = self._pending_states.pop(state, None)
        if not pending or pending.get("provider") != provider:
            return {"ok": False, "error": "Invalid or expired OAuth state."}
        cfg = PROVIDER_OAUTH_CONFIGS.get(provider)
        client_id = self.get_client_id(provider)
        client_secret = os.getenv(cfg.client_secret_env, "").strip() if cfg else ""
        if not cfg or not client_id:
            return {"ok": False, "error": "Provider OAuth not configured."}

        form: dict[str, str] = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": pending["redirect_uri"],
            "client_id": client_id,
            "code_verifier": pending["verifier"],
        }
        headers = {"Accept": "application/json"}
        auth = None
        if provider == "notion" and client_secret:
            auth = (client_id, client_secret)
            form.pop("code_verifier", None)
        elif client_secret:
            form["client_secret"] = client_secret

        r = httpx.post(cfg.token_url, data=form, headers=headers, auth=auth, timeout=15)
        data = r.json()
        if "access_token" not in data:
            return {"ok": False, "error": data.get("error_description") or data.get("error") or "Token exchange failed."}

        expires_in = int(data.get("expires_in", 0) or 0)
        self.creds.save(provider, {
            "access_token": data["access_token"],
            "refresh_token": data.get("refresh_token", ""),
            "expires_at": (time.time() + expires_in) if expires_in else 0,
            "scopes": list(cfg.scopes),
        })
        return {"ok": True, "status": "connected", "provider": provider}

    def refresh_access_token(self, provider: str) -> bool:
        cfg = PROVIDER_OAUTH_CONFIGS.get(provider)
        sess = self.creds.load(provider)
        if not cfg or not sess or not sess.get("refresh_token"):
            return False
        client_id = self.get_client_id(provider)
        if not client_id:
            return False
        form: dict[str, str] = {
            "grant_type": "refresh_token",
            "refresh_token": sess["refresh_token"],
            "client_id": client_id,
        }
        secret = os.getenv(cfg.client_secret_env, "").strip()
        if secret:
            form["client_secret"] = secret
        r = httpx.post(cfg.token_url, data=form, headers={"Accept": "application/json"}, timeout=15)
        if r.status_code != 200:
            return False
        data = r.json()
        if "access_token" not in data:
            return False
        expires_in = int(data.get("expires_in", 0) or 0)
        sess["access_token"] = data["access_token"]
        if data.get("refresh_token"):
            sess["refresh_token"] = data["refresh_token"]
        if expires_in:
            sess["expires_at"] = time.time() + expires_in
        self.creds.save(provider, sess)
        return True
