"""Backend manager for custom plugins, ZIP archive validation, MCP servers, and SKILL.md skills."""
from __future__ import annotations

import io
import json
import os
import re
import subprocess
import uuid
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from .connectors.credentials import CredentialStore
from .database import DatabaseManager, McpServer, UserPlugin, UserSkill, utc_now

_UNSAFE_EXTS = {
    ".exe", ".dll", ".bat", ".cmd", ".ps1", ".sh", ".vbs", ".js", ".msi", ".so", ".dylib", ".com", ".scr"
}
_SAFE_STDIO_BINS = {"npx", "node", "python", "python3", "uvx", "uv", "deno", "bun"}
_MAX_ZIP_BYTES = 5 * 1024 * 1024
_MAX_UNCOMPRESSED_BYTES = 20 * 1024 * 1024
_MAX_ZIP_ENTRIES = 100


def _validate_http_url(url: str) -> str:
    u = (url or "").strip()
    if not u:
        return ""
    parsed = urlparse(u)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Endpoint URL must be a valid http:// or https:// URL.")
    host = (parsed.hostname or "").lower()
    if host in ("169.254.169.254", "metadata.google.internal"):
        raise ValueError("Blocked metadata endpoint URL.")
    return u


def _parse_skill_frontmatter(md_text: str) -> tuple[dict[str, Any], str]:
    text = (md_text or "").strip()
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            fm_raw, body = parts[1], parts[2].strip()
            meta: dict[str, Any] = {}
            for line in fm_raw.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    k = k.strip().lower()
                    v = v.strip().strip("\"'")
                    if k == "triggers":
                        meta[k] = [x.strip() for x in v.strip("[]").split(",") if x.strip()]
                    else:
                        meta[k] = v
            return meta, body
    # Fallback: extract first H1 as name
    name = ""
    for line in text.splitlines():
        if line.startswith("# "):
            name = line[2:].strip()
            break
    return ({"name": name} if name else {}), text


class PluginsManager:
    def __init__(self, db: DatabaseManager, creds: CredentialStore):
        self.db = db
        self.creds = creds

    # --- Custom Plugins ---
    def list_plugins(self) -> list[dict[str, Any]]:
        with self.db.session() as s:
            rows = s.query(UserPlugin).order_by(UserPlugin.created_at.desc()).all()
            return [self._plugin_dict(r) for r in rows]

    def _plugin_dict(self, r: UserPlugin) -> dict[str, Any]:
        try:
            perms = json.loads(r.permissions_json or '["read"]')
        except Exception:
            perms = ["read"]
        try:
            manifest = json.loads(r.manifest_json or "{}")
        except Exception:
            manifest = {}
        return {
            "id": r.id,
            "name": r.name,
            "description": r.description or "",
            "icon": r.icon or "plug",
            "version": r.version or "1.0.0",
            "author": r.author or "User",
            "source_type": r.source_type or "custom",
            "endpoint_url": r.endpoint_url or "",
            "auth_type": r.auth_type or "none",
            "auth_header": r.auth_header or "Authorization",
            "permissions": perms,
            "manifest": manifest,
            "tools": manifest.get("tools", []),
            "skills": manifest.get("skills", []),
            "enabled": bool(r.enabled),
            "created_at": r.created_at,
            "updated_at": r.updated_at,
        }

    def create_or_update_plugin(self, payload: dict[str, Any], plugin_id: str | None = None) -> dict[str, Any]:
        name = str(payload.get("name") or "").strip()
        if not name:
            raise ValueError("Plugin name is required.")
        endpoint_url = _validate_http_url(str(payload.get("endpoint_url") or ""))
        tools = payload.get("tools") or []
        if not isinstance(tools, list):
            raise ValueError("tools must be a list.")
        perms = payload.get("permissions") or ["read"]
        if not isinstance(perms, list):
            perms = ["read"]
        pid = plugin_id or f"plugin_{uuid.uuid4().hex[:10]}"
        manifest = {
            "schema_version": "thinkframe-plugin-v1",
            "id": pid,
            "name": name,
            "description": str(payload.get("description") or "").strip(),
            "version": str(payload.get("version") or "1.0.0").strip(),
            "author": str(payload.get("author") or "User").strip(),
            "endpoint_url": endpoint_url,
            "auth_type": str(payload.get("auth_type") or "none").strip(),
            "permissions": perms,
            "tools": tools,
            "skills": payload.get("skills") or [],
        }
        now = utc_now()
        with self.db.session() as s:
            row = s.get(UserPlugin, pid)
            if row is None:
                row = UserPlugin(
                    id=pid,
                    name=name,
                    description=manifest["description"],
                    icon=str(payload.get("icon") or "plug")[:64],
                    version=manifest["version"],
                    author=manifest["author"],
                    source_type=str(payload.get("source_type") or "custom"),
                    endpoint_url=endpoint_url,
                    auth_type=manifest["auth_type"],
                    auth_header=str(payload.get("auth_header") or "Authorization")[:64],
                    permissions_json=json.dumps(perms),
                    manifest_json=json.dumps(manifest),
                    enabled=bool(payload.get("enabled", True)),
                    created_at=now,
                    updated_at=now,
                )
                s.add(row)
            else:
                row.name = name
                row.description = manifest["description"]
                row.icon = str(payload.get("icon") or row.icon or "plug")[:64]
                row.version = manifest["version"]
                row.author = manifest["author"]
                row.endpoint_url = endpoint_url
                row.auth_type = manifest["auth_type"]
                row.auth_header = str(payload.get("auth_header") or row.auth_header or "Authorization")[:64]
                row.permissions_json = json.dumps(perms)
                row.manifest_json = json.dumps(manifest)
                if "enabled" in payload:
                    row.enabled = bool(payload["enabled"])
                row.updated_at = now
            s.commit()
            s.refresh(row)
            if payload.get("auth_secret"):
                self.creds.save(f"plugin:{pid}", {"secret": str(payload["auth_secret"])})
            return self._plugin_dict(row)

    def toggle_plugin(self, plugin_id: str, enabled: bool) -> dict[str, Any]:
        with self.db.session() as s:
            row = s.get(UserPlugin, plugin_id)
            if not row:
                raise KeyError("Plugin not found")
            row.enabled = bool(enabled)
            row.updated_at = utc_now()
            s.commit()
            s.refresh(row)
            return self._plugin_dict(row)

    def delete_plugin(self, plugin_id: str) -> bool:
        with self.db.session() as s:
            row = s.get(UserPlugin, plugin_id)
            if not row:
                return False
            s.delete(row)
            s.commit()
        self.creds.delete(f"plugin:{plugin_id}")
        return True

    # --- Plugin Archive Upload (.zip) ---
    def inspect_archive(self, raw_bytes: bytes) -> dict[str, Any]:
        if len(raw_bytes) > _MAX_ZIP_BYTES:
            raise ValueError("Archive exceeds maximum size (5 MB).")
        try:
            zf = zipfile.ZipFile(io.BytesIO(raw_bytes))
        except zipfile.BadZipFile as exc:
            raise ValueError("Invalid ZIP archive.") from exc

        infos = zf.infolist()
        if len(infos) > _MAX_ZIP_ENTRIES:
            raise ValueError("Archive contains too many entries.")
        total_uncompressed = 0
        manifest_data: dict[str, Any] | None = None
        unsafe_files: list[str] = []

        for info in infos:
            fname = info.filename.replace("\\", "/")
            if fname.startswith("/") or ".." in Path(fname).parts:
                raise ValueError(f"Unsafe path detected in archive: {info.filename}")
            total_uncompressed += info.file_size
            if total_uncompressed > _MAX_UNCOMPRESSED_BYTES:
                raise ValueError("Archive uncompressed size exceeds safety limit (20 MB).")
            if info.is_dir():
                continue
            ext = Path(fname).suffix.lower()
            if ext in _UNSAFE_EXTS:
                unsafe_files.append(fname)
            base = Path(fname).name.lower()
            if base in ("manifest.json", "thinkframe-plugin.json", "plugin.json") and len(Path(fname).parts) <= 2:
                try:
                    manifest_data = json.loads(zf.read(info).decode("utf-8"))
                except Exception as exc:
                    raise ValueError(f"Invalid manifest JSON in {fname}: {exc}") from exc

        if unsafe_files:
            raise ValueError(f"Archive contains disallowed executable/script files: {', '.join(unsafe_files[:5])}")
        if not manifest_data or not isinstance(manifest_data, dict):
            raise ValueError("Archive must contain a valid manifest.json or thinkframe-plugin.json.")
        if not str(manifest_data.get("name") or "").strip():
            raise ValueError("Plugin manifest is missing 'name'.")
        return {
            "valid": True,
            "manifest": manifest_data,
            "entry_count": len(infos),
            "uncompressed_bytes": total_uncompressed,
        }

    def install_archive(self, raw_bytes: bytes) -> dict[str, Any]:
        inspected = self.inspect_archive(raw_bytes)
        manifest = dict(inspected["manifest"])
        manifest["source_type"] = "archive"
        # Check duplicate by name+version
        with self.db.session() as s:
            existing = s.query(UserPlugin).filter(UserPlugin.name == str(manifest["name"]).strip()).first()
            pid = existing.id if existing else None
        return self.create_or_update_plugin(manifest, plugin_id=pid)

    # --- MCP Servers ---
    def list_mcp_servers(self) -> list[dict[str, Any]]:
        with self.db.session() as s:
            rows = s.query(McpServer).order_by(McpServer.created_at.desc()).all()
            return [self._mcp_dict(r) for r in rows]

    def _mcp_dict(self, r: McpServer) -> dict[str, Any]:
        def _j(raw: str, default: Any) -> Any:
            try:
                return json.loads(raw or "")
            except Exception:
                return default
        return {
            "id": r.id,
            "name": r.name,
            "transport": r.transport or "http",
            "url": r.url or "",
            "command": r.command or "",
            "args": _j(r.args_json, []),
            "auth_type": r.auth_type or "none",
            "status": r.status or "disconnected",
            "tools": _j(r.tools_json, []),
            "resources": _j(r.resources_json, []),
            "prompts": _j(r.prompts_json, []),
            "permissions": _j(r.permissions_json, ["read"]),
            "enabled": bool(r.enabled),
            "last_error": r.last_error or "",
            "created_at": r.created_at,
            "updated_at": r.updated_at,
        }

    def add_mcp_server(self, payload: dict[str, Any]) -> dict[str, Any]:
        name = str(payload.get("name") or "").strip()
        if not name:
            raise ValueError("MCP server name is required.")
        transport = str(payload.get("transport") or "http").strip().lower()
        if transport not in ("http", "sse", "stdio"):
            raise ValueError("Transport must be http, sse, or stdio.")
        url = ""
        command = ""
        args: list[str] = []
        if transport in ("http", "sse"):
            url = _validate_http_url(str(payload.get("url") or ""))
            if not url:
                raise ValueError("Server URL is required for HTTP/SSE transport.")
        else:
            if not payload.get("authorized"):
                raise ValueError("Explicit authorization is required for local stdio MCP servers.")
            command = str(payload.get("command") or "").strip()
            if not command:
                raise ValueError("Command is required for stdio transport.")
            bin_name = Path(command).name.lower().removesuffix(".exe").removesuffix(".cmd")
            if bin_name not in _SAFE_STDIO_BINS:
                raise ValueError(f"Stdio command '{bin_name}' is not in the authorized runtime allowlist.")
            raw_args = payload.get("args") or []
            if isinstance(raw_args, str):
                args = [a for a in raw_args.split() if a]
            elif isinstance(raw_args, list):
                args = [str(a) for a in raw_args]

        sid = f"mcp_{uuid.uuid4().hex[:10]}"
        auth_type = str(payload.get("auth_type") or "none").strip()
        auth_ref = f"mcp:{sid}"
        if payload.get("auth_token"):
            self.creds.save(auth_ref, {"token": str(payload["auth_token"])})

        perms = payload.get("permissions") or ["read"]
        now = utc_now()
        with self.db.session() as s:
            row = McpServer(
                id=sid,
                name=name,
                transport=transport,
                url=url,
                command=command,
                args_json=json.dumps(args),
                auth_type=auth_type,
                auth_ref=auth_ref,
                status="disconnected",
                permissions_json=json.dumps(perms),
                enabled=True,
                created_at=now,
                updated_at=now,
            )
            s.add(row)
            s.commit()
            s.refresh(row)
            return self._mcp_dict(row)

    def _mcp_headers(self, r: McpServer) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if r.auth_type != "none" and r.auth_ref:
            sec = self.creds.load(r.auth_ref) or {}
            tok = sec.get("token", "")
            if tok:
                headers["Authorization"] = f"Bearer {tok}" if r.auth_type == "bearer" else tok
        return headers

    def connect_mcp_server(self, server_id: str) -> dict[str, Any]:
        with self.db.session() as s:
            row = s.get(McpServer, server_id)
            if not row:
                raise KeyError("MCP server not found")
            transport = row.transport or "http"
            url = row.url or ""
            command = row.command or ""
            args = json.loads(row.args_json or "[]")
            headers = self._mcp_headers(row)

        tools: list[Any] = []
        resources: list[Any] = []
        prompts: list[Any] = []
        err_msg = ""
        status_val = "connected"

        try:
            if transport in ("http", "sse"):
                with httpx.Client(timeout=8.0) as client:
                    init_req = {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2024-11-05",
                            "capabilities": {},
                            "clientInfo": {"name": "ThinkFrame-AI", "version": "3.0.0"},
                        },
                    }
                    r1 = client.post(url, json=init_req, headers=headers)
                    r1.raise_for_status()
                    for idx, (method, key) in enumerate(
                        [("tools/list", "tools"), ("resources/list", "resources"), ("prompts/list", "prompts")], start=2
                    ):
                        try:
                            resp = client.post(url, json={"jsonrpc": "2.0", "id": idx, "method": method, "params": {}}, headers=headers)
                            if resp.status_code == 200:
                                body = resp.json()
                                res_items = (body.get("result") or {}).get(key) or []
                                if key == "tools":
                                    tools = res_items
                                elif key == "resources":
                                    resources = res_items
                                else:
                                    prompts = res_items
                        except Exception:
                            pass
            else:
                # Stdio JSON-RPC discovery
                proc = subprocess.Popen(
                    [command, *args],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    shell=False,
                )
                try:
                    msgs = [
                        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "ThinkFrame-AI", "version": "3.0.0"}}}),
                        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
                    ]
                    out, err = proc.communicate("\n".join(msgs) + "\n", timeout=8)
                    for line in out.splitlines():
                        line = line.strip()
                        if not line.startswith("{"):
                            continue
                        obj = json.loads(line)
                        if obj.get("id") == 2:
                            tools = (obj.get("result") or {}).get("tools") or []
                finally:
                    if proc.poll() is None:
                        proc.kill()
        except Exception as exc:
            status_val = "error"
            err_msg = str(exc)

        with self.db.session() as s:
            row = s.get(McpServer, server_id)
            row.status = status_val
            row.last_error = err_msg
            row.tools_json = json.dumps(tools)
            row.resources_json = json.dumps(resources)
            row.prompts_json = json.dumps(prompts)
            row.updated_at = utc_now()
            s.commit()
            s.refresh(row)
            return self._mcp_dict(row)

    def toggle_mcp_server(self, server_id: str, enabled: bool) -> dict[str, Any]:
        with self.db.session() as s:
            row = s.get(McpServer, server_id)
            if not row:
                raise KeyError("MCP server not found")
            row.enabled = bool(enabled)
            row.updated_at = utc_now()
            s.commit()
            s.refresh(row)
            return self._mcp_dict(row)

    def delete_mcp_server(self, server_id: str) -> bool:
        with self.db.session() as s:
            row = s.get(McpServer, server_id)
            if not row:
                return False
            s.delete(row)
            s.commit()
        self.creds.delete(f"mcp:{server_id}")
        return True

    def call_mcp_tool(self, server_id: str, tool_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        with self.db.session() as s:
            row = s.get(McpServer, server_id)
            if not row:
                raise KeyError("MCP server not found")
            if not row.enabled:
                raise ValueError("MCP server is disabled.")
            transport = row.transport or "http"
            url = row.url or ""
            command = row.command or ""
            args = json.loads(row.args_json or "[]")
            headers = self._mcp_headers(row)

        req = {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": tool_name, "arguments": arguments or {}}}
        if transport in ("http", "sse"):
            with httpx.Client(timeout=15.0) as client:
                resp = client.post(url, json=req, headers=headers)
                resp.raise_for_status()
                body = resp.json()
                if "error" in body:
                    return {"ok": False, "error": body["error"]}
                return {"ok": True, "result": body.get("result")}
        proc = subprocess.Popen(
            [command, *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            shell=False,
        )
        try:
            init_msg = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "ThinkFrame-AI", "version": "3.0.0"}}})
            out, _ = proc.communicate(init_msg + "\n" + json.dumps(req) + "\n", timeout=15)
            for line in out.splitlines():
                line = line.strip()
                if not line.startswith("{"):
                    continue
                obj = json.loads(line)
                if obj.get("id") == 10:
                    if "error" in obj:
                        return {"ok": False, "error": obj["error"]}
                    return {"ok": True, "result": obj.get("result")}
            return {"ok": False, "error": "No tool response received from stdio MCP server."}
        finally:
            if proc.poll() is None:
                proc.kill()

    def execute_user_plugin_tool(self, plugin_id: str, tool_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        with self.db.session() as s:
            row = s.get(UserPlugin, plugin_id)
            if not row:
                raise KeyError("Plugin not found")
            if not row.enabled:
                raise ValueError("Plugin is disabled.")
            endpoint_url = _validate_http_url(row.endpoint_url or "")
            if not endpoint_url:
                raise ValueError("Plugin has no API endpoint URL configured.")
            auth_type = row.auth_type or "none"
            auth_header = row.auth_header or "Authorization"

        headers = {"Content-Type": "application/json"}
        if auth_type != "none":
            sec = self.creds.load(f"plugin:{plugin_id}") or {}
            secret = sec.get("secret", "")
            if secret:
                headers[auth_header] = f"Bearer {secret}" if auth_type == "bearer" else secret

        with httpx.Client(timeout=15.0) as client:
            resp = client.post(endpoint_url, json={"tool": tool_name, "arguments": arguments or {}}, headers=headers)
            resp.raise_for_status()
            try:
                return {"ok": True, "result": resp.json()}
            except Exception:
                return {"ok": True, "result": resp.text}

    # --- Skills (SKILL.md) ---
    def list_skills(self) -> list[dict[str, Any]]:
        with self.db.session() as s:
            rows = s.query(UserSkill).order_by(UserSkill.created_at.desc()).all()
            return [self._skill_dict(r) for r in rows]

    def _skill_dict(self, r: UserSkill) -> dict[str, Any]:
        try:
            triggers = json.loads(r.triggers_json or "[]")
        except Exception:
            triggers = []
        return {
            "id": r.id,
            "name": r.name,
            "description": r.description or "",
            "icon": r.icon or "sparkles",
            "content_md": r.content_md or "",
            "triggers": triggers,
            "source_type": r.source_type or "custom",
            "enabled": bool(r.enabled),
            "created_at": r.created_at,
            "updated_at": r.updated_at,
        }

    def create_or_update_skill(self, payload: dict[str, Any], skill_id: str | None = None) -> dict[str, Any]:
        content_md = str(payload.get("content_md") or "").strip()
        meta, body = _parse_skill_frontmatter(content_md) if content_md else ({}, "")
        name = str(payload.get("name") or meta.get("name") or "").strip()
        if not name:
            raise ValueError("Skill name is required.")
        description = str(payload.get("description") or meta.get("description") or "").strip()
        triggers = payload.get("triggers")
        if triggers is None:
            triggers = meta.get("triggers") or []
        if isinstance(triggers, str):
            triggers = [t.strip() for t in triggers.split(",") if t.strip()]
        sid = skill_id or f"skill_{uuid.uuid4().hex[:10]}"
        now = utc_now()
        with self.db.session() as s:
            row = s.get(UserSkill, sid)
            if row is None:
                row = UserSkill(
                    id=sid,
                    name=name,
                    description=description,
                    icon=str(payload.get("icon") or "sparkles")[:64],
                    content_md=content_md or f"# {name}\n\n{description}",
                    triggers_json=json.dumps(triggers),
                    source_type=str(payload.get("source_type") or "custom"),
                    enabled=bool(payload.get("enabled", True)),
                    created_at=now,
                    updated_at=now,
                )
                s.add(row)
            else:
                row.name = name
                row.description = description
                if content_md:
                    row.content_md = content_md
                row.triggers_json = json.dumps(triggers)
                if "enabled" in payload:
                    row.enabled = bool(payload["enabled"])
                row.updated_at = now
            s.commit()
            s.refresh(row)
            return self._skill_dict(row)

    def toggle_skill(self, skill_id: str, enabled: bool) -> dict[str, Any]:
        with self.db.session() as s:
            row = s.get(UserSkill, skill_id)
            if not row:
                raise KeyError("Skill not found")
            row.enabled = bool(enabled)
            row.updated_at = utc_now()
            s.commit()
            s.refresh(row)
            return self._skill_dict(row)

    def delete_skill(self, skill_id: str) -> bool:
        with self.db.session() as s:
            row = s.get(UserSkill, skill_id)
            if not row:
                return False
            s.delete(row)
            s.commit()
        return True

    def select_skills_for_prompt(
        self,
        prompt: str,
        limit: int = 2,
        explicit_skills: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        low = (prompt or "").lower()
        all_skills = [sk for sk in self.list_skills() if sk.get("enabled")]
        if not all_skills:
            return []

        explicit_tokens: list[str] = [str(x).strip().lower() for x in (explicit_skills or []) if str(x).strip()]
        for m in re.finditer(r'@"([^"]+)"|@([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})', prompt or ""):
            tok = (m.group(1) or m.group(2) or "").strip().lower()
            if tok and tok not in explicit_tokens:
                explicit_tokens.append(tok)

        matched: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        if explicit_tokens:
            for sk in all_skills:
                sid = str(sk.get("id") or "").lower()
                sname = str(sk.get("name") or "").lower()
                slug = re.sub(r"[^a-z0-9]+", "-", sname).strip("-")
                if any(tok in (sid, sname, slug) for tok in explicit_tokens):
                    matched.append(sk)
                    seen_ids.add(sk["id"])
                    if len(matched) >= max(limit, 3):
                        return matched

        if low:
            for sk in all_skills:
                if sk["id"] in seen_ids:
                    continue
                terms = [sk["name"].lower(), *[str(t).lower() for t in sk.get("triggers", [])]]
                if any(t and t in low for t in terms):
                    matched.append(sk)
                    seen_ids.add(sk["id"])
                    if len(matched) >= limit:
                        break
        return matched

    def generate_skill_draft(
        self,
        description: str,
        name_hint: str = "",
        engine: Any = None,
    ) -> dict[str, Any]:
        desc = (description or "").strip()
        if not desc:
            raise ValueError("Skill description is required.")

        raw_name = (name_hint or "").strip()
        if not raw_name:
            words = re.findall(r"[A-Za-z0-9]+", desc)[:4]
            raw_name = " ".join(w.capitalize() for w in words) if words else "Custom Skill"

        stop = {"this", "that", "with", "from", "into", "when", "user", "asks", "about", "create", "skill", "should", "always", "make", "help", "using", "format"}
        kw = [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", desc) if w.lower() not in stop]
        triggers = list(dict.fromkeys(kw[:6]))

        content_md = ""
        if engine is not None and getattr(engine, "is_running", lambda: False)():
            acquired = engine.workload.acquire(blocking=False)
            if acquired:
                try:
                    sys_msg = (
                        "Write a concise, practical SKILL.md file with YAML frontmatter (name, description, triggers) "
                        "followed by ## Purpose, ## Instructions, ## Output Format, and ## Guardrails. "
                        "Output only the SKILL.md markdown without outer code fences."
                    )
                    user_msg = f"Skill name: {raw_name}\nUser goal: {desc}"
                    res = engine.complete_sync(
                        [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                        max_tokens=550,
                        temperature=0.2,
                    )
                    txt = (res.get("text") or "").strip()
                    if txt.startswith("```"):
                        txt = re.sub(r"^```(?:markdown|md)?\s*|\s*```$", "", txt, flags=re.I | re.S).strip()
                    if txt and ("##" in txt or txt.startswith("---")):
                        content_md = txt
                except Exception:
                    content_md = ""
                finally:
                    engine.workload.release()

        if not content_md:
            trig_yaml = ", ".join(triggers) if triggers else raw_name.lower()
            content_md = (
                f"---\n"
                f"name: {raw_name}\n"
                f"description: {desc[:180]}\n"
                f"triggers: [{trig_yaml}]\n"
                f"---\n\n"
                f"# {raw_name}\n\n"
                f"## Purpose\n{desc}\n\n"
                f"## Instructions\n"
                f"- Follow the user's goal directly and thoroughly.\n"
                f"- Ask clarifying questions only when critical details are missing.\n"
                f"- Keep output structured, accurate, and ready to use.\n\n"
                f"## Output Format\n"
                f"- Use clear headings, bullet points, or tables where helpful.\n"
                f"- Avoid filler, disclaimers, or internal reasoning traces.\n"
            )

        meta, _ = _parse_skill_frontmatter(content_md)
        return {
            "name": str(meta.get("name") or raw_name).strip(),
            "description": str(meta.get("description") or desc[:180]).strip(),
            "triggers": meta.get("triggers") or triggers,
            "content_md": content_md,
        }
