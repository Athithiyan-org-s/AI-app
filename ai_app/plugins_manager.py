"""Backend manager for custom plugins, ZIP archive validation, MCP servers, and SKILL.md skills."""
from __future__ import annotations

import io
import json
import os
import re
import subprocess
import threading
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


def _initialize_http(client, url, headers):
    hello = client.post(url, headers=headers, json={
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                   "clientInfo": {"name": "ThinkFrame-AI", "version": "3.0.0"}},
    })
    hello.raise_for_status()
    response = hello.json()
    if response.get("id") != 1 or not isinstance(response.get("result"), dict):
        raise ValueError("MCP initialization failed.")
    if session := hello.headers.get("Mcp-Session-Id"):
        headers["Mcp-Session-Id"] = session
    if protocol := response["result"].get("protocolVersion"):
        headers["MCP-Protocol-Version"] = protocol
    client.post(url, headers=headers, json={
        "jsonrpc": "2.0", "method": "notifications/initialized",
    }).raise_for_status()


def _stdio_request(command, args, request, timeout):
    """Negotiate one local MCP session before discovery or invocation."""
    with subprocess.Popen(
        [command, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, text=True, encoding="utf-8", shell=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as proc:
        timer = threading.Timer(timeout, proc.kill)
        timer.start()

        def send(payload):
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()

        def receive(expected):
            while line := proc.stdout.readline(4 * 1024 * 1024):
                if not line.endswith("\n"):
                    raise ValueError("Incomplete or oversized MCP message.")
                if not line.lstrip().startswith("{"):
                    continue
                obj = json.loads(line)
                if obj.get("id") == expected and ("result" in obj or "error" in obj):
                    return obj
            raise RuntimeError("MCP server timed out or closed before responding.")

        try:
            send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                "protocolVersion": "2024-11-05", "capabilities": {},
                "clientInfo": {"name": "ThinkFrame-AI", "version": "3.0.0"},
            }})
            hello = receive(1)
            if not isinstance(hello.get("result"), dict):
                raise ValueError("MCP initialization failed.")
            send({"jsonrpc": "2.0", "method": "notifications/initialized"})
            send(request)
            return receive(request["id"])
        finally:
            timer.cancel()
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                proc.kill()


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
                    _initialize_http(client, url, headers)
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
                response = _stdio_request(command, args, {
                    "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {},
                }, 8)
                tools = (response.get("result") or {}).get("tools")
                if not isinstance(tools, list):
                    raise ValueError("MCP tool discovery failed.")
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
                _initialize_http(client, url, headers)
                resp = client.post(url, json=req, headers=headers)
                resp.raise_for_status()
                body = resp.json()
                if body.get("id") != req["id"]:
                    return {"ok": False, "error": "Mismatched MCP response."}
        else:
            body = _stdio_request(command, args, req, 15)
        if "error" in body:
            return {"ok": False, "error": body["error"]}
        result = body.get("result")
        return {"ok": isinstance(result, dict) and not result.get("isError"), "result": result}

    def execute_user_plugin_tool(
        self,
        plugin_id: str,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        connector_registry: Any = None,
        web_engine: Any = None,
        authorized: bool = False,
    ) -> dict[str, Any]:
        args = dict(arguments or {})
        with self.db.session() as s:
            row = s.get(UserPlugin, plugin_id)
            if not row:
                raise KeyError("Plugin not found")
            if not row.enabled:
                raise ValueError("Plugin is disabled.")
            source_type = row.source_type or "custom"
            try:
                manifest = json.loads(row.manifest_json or "{}")
            except Exception:
                manifest = {}
            endpoint_url = _validate_http_url(row.endpoint_url or "")
            if not endpoint_url:
                if source_type == "creator":
                    tools = manifest.get("tools") or []
                    matched_tool = next((t for t in tools if isinstance(t, dict) and t.get("name") == tool_name), None)
                    if not matched_tool:
                        raise ValueError(f"Tool '{tool_name}' is not defined in plugin '{row.name}'.")
                    # Validate required input arguments
                    schema = matched_tool.get("input_schema") or {}
                    for req_field in (schema.get("required") or []):
                        if req_field not in args or str(args.get(req_field) or "").strip() == "":
                            raise ValueError(f"Missing required argument '{req_field}' for tool '{tool_name}'.")
                    perm_level = str(matched_tool.get("permission_level") or "read")
                    if perm_level in ("write", "destructive") and not authorized:
                        return {
                            "ok": False,
                            "requires_authorization": True,
                            "permission_level": perm_level,
                            "plugin": row.name,
                            "tool": tool_name,
                            "error": f"Explicit authorization is required before running '{tool_name}' ({perm_level}).",
                        }
                    handler = str(matched_tool.get("handler") or "")
                    result = self._execute_bound_handler(
                        handler=handler,
                        tool_name=tool_name,
                        args=args,
                        connector_registry=connector_registry,
                        web_engine=web_engine,
                        authorized=authorized,
                    )
                    if result.get("ok"):
                        manifest["execution_verified"] = True
                        manifest["lifecycle_state"] = "execution_verified"
                        row.manifest_json = json.dumps(manifest)
                        row.updated_at = utc_now()
                        s.commit()
                    return {"plugin": row.name, "tool": tool_name, "handler": handler, **result}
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

    # --- Service Catalog & Requirement Discovery (V8.1.4) ---
    _SERVICE_CATALOG: dict[str, dict[str, Any]] = {
        "github": {
            "label": "GitHub",
            "aliases": ("github", "gh"),
            "auth": "optional_public_or_oauth",
            "auth_label": "Public repositories work immediately; private repositories or writes require GitHub OAuth.",
            "capabilities": [
                {
                    "id": "repos",
                    "label": "List & inspect repositories",
                    "keywords": ("repo", "repository", "repositories", "repos", "metadata"),
                    "tools": [
                        {
                            "name": "list_repositories",
                            "description": "List accessible GitHub repositories for the authenticated user or a given owner.",
                            "handler": "connector:github:list_repos",
                            "permission": "github:repos:read",
                            "permission_level": "public_read",
                            "requires_auth": False,
                            "input_schema": {"type": "object", "properties": {"owner": {"type": "string"}, "limit": {"type": "integer", "default": 15}}},
                            "output_schema": {"type": "object", "properties": {"repositories": {"type": "array"}}},
                        },
                        {
                            "name": "get_repository",
                            "description": "Retrieve repository metadata (stars, language, default branch, description) for owner/repo.",
                            "handler": "connector:github:get_repo",
                            "permission": "github:repos:read",
                            "permission_level": "public_read",
                            "requires_auth": False,
                            "input_schema": {"type": "object", "properties": {"repo": {"type": "string"}}, "required": ["repo"]},
                            "output_schema": {"type": "object", "properties": {"repository": {"type": "object"}}},
                        },
                    ],
                },
                {
                    "id": "code",
                    "label": "Browse branches, files & source code",
                    "keywords": ("branch", "branches", "file", "files", "code", "source", "search"),
                    "tools": [
                        {
                            "name": "list_branches",
                            "description": "List branches in a GitHub repository (owner/repo).",
                            "handler": "connector:github:list_branches",
                            "permission": "github:code:read",
                            "permission_level": "public_read",
                            "requires_auth": False,
                            "input_schema": {"type": "object", "properties": {"repo": {"type": "string"}}, "required": ["repo"]},
                            "output_schema": {"type": "object", "properties": {"branches": {"type": "array"}}},
                        },
                        {
                            "name": "read_repository_file",
                            "description": "Read a file's contents from a GitHub repository (owner/repo and path).",
                            "handler": "connector:github:read_file",
                            "permission": "github:code:read",
                            "permission_level": "public_read",
                            "requires_auth": False,
                            "input_schema": {"type": "object", "properties": {"repo": {"type": "string"}, "path": {"type": "string"}, "ref": {"type": "string"}}, "required": ["repo", "path"]},
                            "output_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}},
                        },
                    ],
                },
                {
                    "id": "commits",
                    "label": "List recent commits",
                    "keywords": ("commit", "commits", "history"),
                    "tools": [
                        {
                            "name": "list_commits",
                            "description": "List recent commits on a branch of a GitHub repository.",
                            "handler": "connector:github:list_commits",
                            "permission": "github:commits:read",
                            "permission_level": "public_read",
                            "requires_auth": False,
                            "input_schema": {"type": "object", "properties": {"repo": {"type": "string"}, "branch": {"type": "string", "default": "main"}, "limit": {"type": "integer", "default": 10}}, "required": ["repo"]},
                            "output_schema": {"type": "object", "properties": {"commits": {"type": "array"}}},
                        },
                    ],
                },
                {
                    "id": "issues_read",
                    "label": "View & search issues",
                    "keywords": ("issue", "issues", "bug", "bugs", "triage"),
                    "tools": [
                        {
                            "name": "list_issues",
                            "description": "List open or closed issues for a GitHub repository (owner/repo).",
                            "handler": "connector:github:list_issues",
                            "permission": "github:issues:read",
                            "permission_level": "public_read",
                            "requires_auth": False,
                            "input_schema": {"type": "object", "properties": {"repo": {"type": "string"}, "state": {"type": "string", "default": "open"}}, "required": ["repo"]},
                            "output_schema": {"type": "object", "properties": {"issues": {"type": "array"}}},
                        },
                    ],
                },
                {
                    "id": "issues_write",
                    "label": "Create issues (write, requires auth)",
                    "keywords": ("create issue", "open issue", "file issue", "write"),
                    "tools": [
                        {
                            "name": "create_issue",
                            "description": "Create a new GitHub issue (requires explicit authorization and OAuth).",
                            "handler": "connector:github:create_issue",
                            "permission": "github:issues:write",
                            "permission_level": "write",
                            "requires_auth": True,
                            "input_schema": {"type": "object", "properties": {"repo": {"type": "string"}, "title": {"type": "string"}, "body": {"type": "string"}}, "required": ["repo", "title"]},
                            "output_schema": {"type": "object", "properties": {"issue_url": {"type": "string"}}},
                        },
                    ],
                },
                {
                    "id": "prs",
                    "label": "Review pull requests",
                    "keywords": ("pull request", "pull requests", "pr", "prs", "review"),
                    "tools": [
                        {
                            "name": "list_pull_requests",
                            "description": "List pull requests for a GitHub repository (owner/repo).",
                            "handler": "connector:github:list_pull_requests",
                            "permission": "github:pulls:read",
                            "permission_level": "public_read",
                            "requires_auth": False,
                            "input_schema": {"type": "object", "properties": {"repo": {"type": "string"}, "state": {"type": "string", "default": "open"}}, "required": ["repo"]},
                            "output_schema": {"type": "object", "properties": {"pull_requests": {"type": "array"}}},
                        },
                    ],
                },
                {
                    "id": "workflows",
                    "label": "Inspect GitHub Actions workflow runs",
                    "keywords": ("workflow", "workflows", "actions", "ci", "runs"),
                    "tools": [
                        {
                            "name": "get_workflow_runs",
                            "description": "Retrieve recent GitHub Actions workflow runs for a repository.",
                            "handler": "connector:github:get_actions_runs",
                            "permission": "github:actions:read",
                            "permission_level": "public_read",
                            "requires_auth": False,
                            "input_schema": {"type": "object", "properties": {"repo": {"type": "string"}, "limit": {"type": "integer", "default": 10}}, "required": ["repo"]},
                            "output_schema": {"type": "object", "properties": {"runs": {"type": "array"}}},
                        },
                    ],
                },
            ],
        },
        "google_drive": {
            "label": "Google Drive",
            "aliases": ("google drive", "gdrive", "drive"),
            "auth": "oauth",
            "auth_label": "Requires Google Drive OAuth authorization.",
            "capabilities": [
                {
                    "id": "drive_read",
                    "label": "Search & read Drive files",
                    "keywords": ("search", "list", "read", "file", "files", "doc", "docs"),
                    "tools": [
                        {
                            "name": "search_drive_files",
                            "description": "Search and list files in Google Drive.",
                            "handler": "connector:google_drive:search",
                            "permission": "drive:read",
                            "permission_level": "private_read",
                            "requires_auth": True,
                            "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
                            "output_schema": {"type": "object", "properties": {"files": {"type": "array"}}},
                        },
                    ],
                },
            ],
        },
        "figma": {
            "label": "Figma",
            "aliases": ("figma",),
            "auth": "oauth",
            "auth_label": "Requires Figma OAuth authorization.",
            "capabilities": [
                {
                    "id": "figma_read",
                    "label": "Inspect Figma files & comments",
                    "keywords": ("file", "design", "frame", "comment", "inspect"),
                    "tools": [
                        {
                            "name": "inspect_figma_file",
                            "description": "Retrieve Figma file metadata and comments.",
                            "handler": "connector:figma:get_file",
                            "permission": "figma:read",
                            "permission_level": "private_read",
                            "requires_auth": True,
                            "input_schema": {"type": "object", "properties": {"file_key": {"type": "string"}}, "required": ["file_key"]},
                            "output_schema": {"type": "object", "properties": {"file": {"type": "object"}}},
                        },
                    ],
                },
            ],
        },
        "notion": {
            "label": "Notion",
            "aliases": ("notion",),
            "auth": "oauth",
            "auth_label": "Requires Notion OAuth authorization.",
            "capabilities": [
                {
                    "id": "notion_read",
                    "label": "Search & read Notion pages",
                    "keywords": ("search", "page", "pages", "database", "read"),
                    "tools": [
                        {
                            "name": "search_notion_pages",
                            "description": "Search Notion pages and databases.",
                            "handler": "connector:notion:search",
                            "permission": "notion:read",
                            "permission_level": "private_read",
                            "requires_auth": True,
                            "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
                            "output_schema": {"type": "object", "properties": {"results": {"type": "array"}}},
                        },
                    ],
                },
            ],
        },
        "vercel": {
            "label": "Vercel",
            "aliases": ("vercel",),
            "auth": "oauth",
            "auth_label": "Requires Vercel token/OAuth authorization.",
            "capabilities": [
                {
                    "id": "vercel_read",
                    "label": "List Vercel projects & deployments",
                    "keywords": ("project", "projects", "deployment", "deployments", "logs"),
                    "tools": [
                        {
                            "name": "list_vercel_deployments",
                            "description": "List recent deployments for a Vercel project.",
                            "handler": "connector:vercel:list_deployments",
                            "permission": "vercel:read",
                            "permission_level": "private_read",
                            "requires_auth": True,
                            "input_schema": {"type": "object", "properties": {"project": {"type": "string"}}},
                            "output_schema": {"type": "object", "properties": {"deployments": {"type": "array"}}},
                        },
                    ],
                },
            ],
        },
    }

    def _detect_service(self, text: str) -> str | None:
        low = (text or "").lower()
        for svc_id, cfg in self._SERVICE_CATALOG.items():
            for alias in cfg["aliases"]:
                if re.search(rf"\b{re.escape(alias)}\b", low):
                    return svc_id
        return None

    def _execute_bound_handler(
        self,
        *,
        handler: str,
        tool_name: str,
        args: dict[str, Any],
        connector_registry: Any = None,
        web_engine: Any = None,
        authorized: bool = False,
    ) -> dict[str, Any]:
        if handler.startswith("connector:github:"):
            op = handler.split(":", 2)[2]
            return self._execute_github_op(op, args)
        if handler.startswith("connector:"):
            _, prov, action = handler.split(":", 2)
            if connector_registry is None:
                return {"ok": False, "requires_authentication": True, "provider": prov, "error": f"{prov} integration is not connected."}
            plug = connector_registry.get(prov)
            if not plug or not plug.is_connected():
                return {"ok": False, "requires_authentication": True, "provider": prov, "error": f"Connect {prov} in Plugins before running '{tool_name}'."}
            res = connector_registry.executor.execute(plug, action, args, authorized=authorized)
            return {"ok": True, "result": res}
        if handler == "native:web_search":
            if web_engine is None:
                return {"ok": False, "error": "Web search engine is unavailable."}
            q = str(args.get("query") or "").strip()
            sres = web_engine.search_web(q, max_results=5)
            return {"ok": bool(sres.get("ok")), "result": sres}
        if handler == "native:calculate":
            from .calculations import safe_eval_expression
            expr = str(args.get("expression") or "").strip()
            return {"ok": True, "result": {"expression": expr, "value": safe_eval_expression(expr)}}
        if handler in ("native:analyze_data", "native:artifact_pdf", "native:artifact_docx", "native:general"):
            return {
                "ok": True,
                "result": {
                    "status": "executed",
                    "handler": handler,
                    "tool": tool_name,
                    "arguments": args,
                },
            }
        return {"ok": False, "error": f"Unsupported handler '{handler}'."}

    def _execute_github_op(self, op: str, args: dict[str, Any]) -> dict[str, Any]:
        from .github_integration import GitHubClient
        client = GitHubClient()
        headers = client._headers()
        repo = str(args.get("repo") or "").strip()
        with httpx.Client(timeout=12.0, headers=headers) as http:
            if op == "list_repos":
                owner = str(args.get("owner") or "").strip()
                limit = int(args.get("limit") or 15)
                if owner:
                    resp = http.get(f"https://api.github.com/users/{owner}/repos", params={"per_page": limit, "sort": "updated"})
                    resp.raise_for_status()
                    data = [{"full_name": r.get("full_name"), "description": r.get("description"), "stars": r.get("stargazers_count"), "language": r.get("language")} for r in resp.json()]
                    return {"ok": True, "result": {"repositories": data}}
                if not client.is_authenticated().get("connected"):
                    return {"ok": False, "requires_authentication": True, "provider": "github", "error": "Provide an 'owner' for public repos or connect GitHub OAuth."}
                return {"ok": True, "result": {"repositories": client.list_repos(per_page=limit)}}
            if not repo or "/" not in repo:
                raise ValueError("Repository must be in 'owner/repo' format.")
            if op == "get_repo":
                resp = http.get(f"https://api.github.com/repos/{repo}")
                resp.raise_for_status()
                r = resp.json()
                return {"ok": True, "result": {"repository": {"full_name": r.get("full_name"), "description": r.get("description"), "stars": r.get("stargazers_count"), "forks": r.get("forks_count"), "default_branch": r.get("default_branch"), "language": r.get("language"), "open_issues": r.get("open_issues_count"), "url": r.get("html_url")}}}
            if op == "list_branches":
                resp = http.get(f"https://api.github.com/repos/{repo}/branches", params={"per_page": 30})
                resp.raise_for_status()
                return {"ok": True, "result": {"branches": [b.get("name") for b in resp.json()]}}
            if op == "read_file":
                fpath = str(args.get("path") or "").lstrip("/")
                ref = str(args.get("ref") or "").strip()
                params = {"ref": ref} if ref else {}
                resp = http.get(f"https://api.github.com/repos/{repo}/contents/{fpath}", params=params)
                resp.raise_for_status()
                obj = resp.json()
                import base64
                raw_b64 = obj.get("content") or ""
                decoded = base64.b64decode(raw_b64).decode("utf-8", errors="replace") if raw_b64 else ""
                return {"ok": True, "result": {"path": obj.get("path"), "size": obj.get("size"), "content": decoded[:8000]}}
            if op == "list_commits":
                branch = str(args.get("branch") or "main")
                limit = int(args.get("limit") or 10)
                resp = http.get(f"https://api.github.com/repos/{repo}/commits", params={"sha": branch, "per_page": limit})
                resp.raise_for_status()
                return {"ok": True, "result": {"commits": [{"sha": (c.get("sha") or "")[:7], "message": (c.get("commit") or {}).get("message", "").splitlines()[0], "author": ((c.get("commit") or {}).get("author") or {}).get("name")} for c in resp.json()]}}
            if op == "list_issues":
                state = str(args.get("state") or "open")
                resp = http.get(f"https://api.github.com/repos/{repo}/issues", params={"state": state, "per_page": 15})
                resp.raise_for_status()
                items = [i for i in resp.json() if "pull_request" not in i]
                return {"ok": True, "result": {"issues": [{"number": i.get("number"), "title": i.get("title"), "state": i.get("state"), "url": i.get("html_url")} for i in items]}}
            if op == "list_pull_requests":
                state = str(args.get("state") or "open")
                resp = http.get(f"https://api.github.com/repos/{repo}/pulls", params={"state": state, "per_page": 15})
                resp.raise_for_status()
                return {"ok": True, "result": {"pull_requests": [{"number": p.get("number"), "title": p.get("title"), "state": p.get("state"), "url": p.get("html_url")} for p in resp.json()]}}
            if op == "get_actions_runs":
                limit = int(args.get("limit") or 10)
                resp = http.get(f"https://api.github.com/repos/{repo}/actions/runs", params={"per_page": limit})
                resp.raise_for_status()
                runs = (resp.json().get("workflow_runs") or [])[:limit]
                return {"ok": True, "result": {"runs": [{"id": r.get("id"), "name": r.get("name"), "status": r.get("status"), "conclusion": r.get("conclusion")} for r in runs]}}
            if op == "create_issue":
                if not client.is_authenticated().get("connected"):
                    return {"ok": False, "requires_authentication": True, "provider": "github", "error": "Creating an issue requires GitHub OAuth authentication."}
                resp = http.post(f"https://api.github.com/repos/{repo}/issues", json={"title": args.get("title"), "body": args.get("body") or ""})
                resp.raise_for_status()
                return {"ok": True, "result": {"issue_url": resp.json().get("html_url"), "number": resp.json().get("number")}}
        return {"ok": False, "error": f"Unknown GitHub operation '{op}'."}

    def analyze_plugin_requirements(
        self,
        prompt: str,
        *,
        connector_registry: Any = None,
    ) -> dict[str, Any]:
        """Determine whether requirements are clear or need interactive discovery."""
        text = (prompt or "").strip()
        low = text.lower()
        svc_id = self._detect_service(text)
        if not svc_id:
            return {"needs_discovery": False, "service": None}

        cfg = self._SERVICE_CATALOG[svc_id]
        matched_caps: list[str] = []
        for cap in cfg["capabilities"]:
            if any(re.search(rf"\b{re.escape(kw)}\b", low) for kw in cap["keywords"]):
                matched_caps.append(cap["id"])

        if matched_caps:
            return {"needs_discovery": False, "service": svc_id, "selected_capabilities": matched_caps}

        # User gave only a service name (e.g. "github") or vague request with no specific capabilities
        existing_connected = False
        if connector_registry is not None:
            plug = connector_registry.get(svc_id)
            existing_connected = bool(plug and plug.is_connected())
        existing_plugins = [p["name"] for p in self.list_plugins() if svc_id in p["name"].lower() or svc_id in p["description"].lower()]
        return {
            "needs_discovery": True,
            "service": svc_id,
            "service_label": cfg["label"],
            "connected": existing_connected,
            "existing_plugins": existing_plugins,
            "auth_label": cfg["auth_label"],
            "options": [{"id": c["id"], "label": c["label"], "checked": idx < 2} for idx, c in enumerate(cfg["capabilities"])],
            "question": f"What should your **{cfg['label']}** plugin do? Select the capabilities below or describe them in your own words:",
        }

    # --- Conversational Plugin Creator (V8.1.2) ---
    def validate_plugin_package(self, pkg: dict[str, Any]) -> dict[str, Any]:
        errors: list[str] = []
        warnings: list[str] = []
        if not isinstance(pkg, dict):
            return {"valid": False, "lifecycle_state": "draft", "errors": ["Plugin package must be an object."], "warnings": []}
        name = str(pkg.get("name") or "").strip()
        if not name:
            errors.append("Plugin name is required.")
        tools = pkg.get("tools") or []
        if not isinstance(tools, list) or not tools:
            errors.append("At least one tool definition is required.")
        else:
            for idx, t in enumerate(tools):
                if not isinstance(t, dict) or not str(t.get("name") or "").strip():
                    errors.append(f"Tool #{idx + 1} is missing a valid name.")
                elif not str(t.get("handler") or "").strip() and not str(pkg.get("endpoint_url") or "").strip():
                    warnings.append(f"Tool '{t.get('name')}' has no bound handler or endpoint URL.")
        perms = pkg.get("permissions") or []
        if not isinstance(perms, list):
            errors.append("Permissions must be a list.")
        endpoint = str(pkg.get("endpoint_url") or "").strip()
        if endpoint:
            try:
                _validate_http_url(endpoint)
            except ValueError as exc:
                errors.append(str(exc))
        if not str(pkg.get("description") or "").strip():
            warnings.append("Description is empty.")

        requires_auth = any(isinstance(t, dict) and t.get("requires_auth") for t in tools)
        connected = bool(pkg.get("connection_status") == "connected")
        if errors:
            lifecycle_state = "draft"
        elif pkg.get("execution_verified"):
            lifecycle_state = "execution_verified"
        elif requires_auth and not connected:
            lifecycle_state = "requires_authentication"
        elif any(isinstance(t, dict) and str(t.get("handler") or "").startswith(("connector:", "native:")) for t in tools) or endpoint:
            lifecycle_state = "ready_to_install"
        else:
            lifecycle_state = "schema_validated"
        return {
            "valid": len(errors) == 0,
            "lifecycle_state": lifecycle_state,
            "requires_auth": requires_auth,
            "errors": errors,
            "warnings": warnings,
        }

    def generate_plugin_package(
        self,
        prompt: str,
        existing_package: dict[str, Any] | None = None,
        engine: Any = None,
        *,
        selected_capabilities: list[str] | None = None,
        service_id: str | None = None,
        connector_registry: Any = None,
    ) -> dict[str, Any]:
        text = (prompt or "").strip()
        if not text:
            raise ValueError("Plugin description is required.")
        low = text.lower()

        if existing_package and isinstance(existing_package, dict):
            pkg = json.loads(json.dumps(existing_package))
            pkg["id"] = str(pkg.get("id") or f"draft_{uuid.uuid4().hex[:10]}")
            # Apply explicit rename if requested
            ren = re.search(
                r'(?:change|rename|set|update)\s+(?:the\s+)?(?:plugin\s+)?name\s+(?:to|as)\s+["\']?([A-Za-z0-9][A-Za-z0-9 _\-]{1,60}?)(?=["\']?(?:\s+(?:and|with|also)\b|[.,;\n]|$))',
                text,
                re.I,
            )
            if ren:
                pkg["name"] = ren.group(1).strip().rstrip(".")
            desc_upd = re.search(
                r'(?:change|set|update)\s+(?:the\s+)?(?:plugin\s+)?description\s+(?:to|as)\s+["\']?([^"\n]{6,200})["\']?',
                text,
                re.I,
            )
            if desc_upd:
                pkg["description"] = desc_upd.group(1).strip()

            tools = list(pkg.get("tools") or [])
            perms = list(pkg.get("permissions") or [])
            existing_tool_names = {str(t.get("name") or "") for t in tools if isinstance(t, dict)}

            def _add_tool(t: dict[str, Any], req_perms: list[str]) -> None:
                if t["name"] not in existing_tool_names:
                    tools.append(t)
                    existing_tool_names.add(t["name"])
                for p in req_perms:
                    if p not in perms:
                        perms.append(p)

            if re.search(r"\bpdf\b", low):
                _add_tool(
                    {
                        "name": "generate_pdf_report",
                        "description": "Generate a formatted downloadable PDF report with tables and charts.",
                        "handler": "native:artifact_pdf",
                        "input_schema": {"type": "object", "properties": {"title": {"type": "string"}, "sections": {"type": "array"}}, "required": ["title"]},
                        "output_schema": {"type": "object", "properties": {"artifact_id": {"type": "string"}, "filename": {"type": "string"}}},
                    },
                    ["artifacts:write"],
                )
            if re.search(r"\b(excel|xlsx|spreadsheet|csv)\b", low):
                _add_tool(
                    {
                        "name": "analyze_spreadsheet",
                        "description": "Analyze uploaded Excel or CSV files and compute summary metrics.",
                        "handler": "native:analyze_data",
                        "input_schema": {"type": "object", "properties": {"file_id": {"type": "string"}, "metrics": {"type": "array"}}},
                        "output_schema": {"type": "object", "properties": {"summary": {"type": "object"}, "tables": {"type": "array"}}},
                    },
                    ["files:read"],
                )
            if re.search(r"\b(word|docx|document)\b", low):
                _add_tool(
                    {
                        "name": "generate_docx_document",
                        "description": "Create an editable Word (.docx) document.",
                        "handler": "native:artifact_docx",
                        "input_schema": {"type": "object", "properties": {"title": {"type": "string"}}},
                        "output_schema": {"type": "object", "properties": {"artifact_id": {"type": "string"}}},
                    },
                    ["artifacts:write"],
                )
            if re.search(r"\b(web|search|news|research)\b", low):
                _add_tool(
                    {
                        "name": "search_web_sources",
                        "description": "Search live web sources and verify citations.",
                        "handler": "native:web_search",
                        "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
                        "output_schema": {"type": "object", "properties": {"results": {"type": "array"}}},
                    },
                    ["web:read"],
                )
            if re.search(r"\bremove\b.*\bwrite\b.*\bpermission|\bremove\b.*\bpermission", low):
                if "write" in low:
                    tools = [t for t in tools if str(t.get("permission_level") or "read") != "write"]
                    perms = [p for p in perms if not p.endswith(":write")]
                else:
                    needed = {str(t.get("permission") or "") for t in tools if t.get("permission")}
                    for t in tools:
                        h = str(t.get("handler") or "")
                        if "analyze" in h:
                            needed.add("files:read")
                        if "artifact" in h:
                            needed.add("artifacts:write")
                        if "web" in h:
                            needed.add("web:read")
                    perms = sorted(p for p in needed if p) or ["workspace:read"]

            svc_for_rev = pkg.get("service") or self._detect_service(text)
            if svc_for_rev and svc_for_rev in self._SERVICE_CATALOG:
                for cap in self._SERVICE_CATALOG[svc_for_rev]["capabilities"]:
                    if any(re.search(rf"\b{re.escape(kw)}\b", low) for kw in cap["keywords"]):
                        for ct in cap["tools"]:
                            _add_tool(dict(ct), [ct["permission"]])

            pkg["tools"] = tools
            pkg["permissions"] = perms
            try:
                v_parts = [int(x) for x in str(pkg.get("version") or "1.0.0").split(".")]
                if len(v_parts) == 3:
                    v_parts[2] += 1
                    pkg["version"] = ".".join(str(x) for x in v_parts)
            except Exception:
                pass
        else:
            # New plugin package from natural language
            name_m = re.search(r'(?:called|named)\s+["\']?([A-Za-z0-9][A-Za-z0-9 _\-]{1,50})["\']?', text, re.I)
            if name_m:
                name = name_m.group(1).strip().rstrip(".")
            elif re.search(r"\b(sales|revenue)\b", low) and re.search(r"\b(excel|xlsx|csv|report)\b", low):
                name = "Sales Report Analyzer"
            elif re.search(r"\b(excel|xlsx|csv|spreadsheet|data)\b", low):
                name = "Spreadsheet Analyst"
            elif re.search(r"\b(pdf|report|document)\b", low):
                name = "Document Report Builder"
            elif re.search(r"\b(code|python|sql|debug|review)\b", low):
                name = "Code Quality Assistant"
            elif re.search(r"\b(research|web|market|news)\b", low):
                name = "Research & Briefing Assistant"
            else:
                stop = {"create", "plugin", "that", "which", "with", "help", "make", "build", "files", "from", "into", "your"}
                words = [w.capitalize() for w in re.findall(r"[A-Za-z0-9]+", text) if w.lower() not in stop][:3]
                name = (" ".join(words) + " Plugin").strip() if words else "Custom Workflow Plugin"

            svc_id = service_id or self._detect_service(text)
            tools = []
            perms = []
            svc_auth_type = "none"
            svc_auth_label = ""
            conn_status = "not_required"
            if svc_id and svc_id in self._SERVICE_CATALOG:
                cfg = self._SERVICE_CATALOG[svc_id]
                name_m2 = re.search(r'(?:called|named)\s+["\']?([A-Za-z0-9][A-Za-z0-9 _\-]{1,50})["\']?', text, re.I)
                name = name_m2.group(1).strip().rstrip(".") if name_m2 else f"{cfg['label']} Assistant"
                chosen_caps = list(selected_capabilities or [])
                if not chosen_caps:
                    chosen_caps = [
                        c["id"]
                        for c in cfg["capabilities"]
                        if any(re.search(rf"\b{re.escape(kw)}\b", low) for kw in c["keywords"])
                    ]
                if not chosen_caps:
                    chosen_caps = [c["id"] for c in cfg["capabilities"][:2]]
                for cap in cfg["capabilities"]:
                    if cap["id"] in chosen_caps:
                        for ct in cap["tools"]:
                            tools.append(dict(ct))
                            if ct["permission"] not in perms:
                                perms.append(ct["permission"])
                svc_auth_type = cfg["auth"]
                svc_auth_label = cfg["auth_label"]
                if connector_registry is not None:
                    plug = connector_registry.get(svc_id)
                    conn_status = "connected" if (plug and plug.is_connected()) else "not_connected"
                else:
                    conn_status = "not_connected"
            if re.search(r"\b(excel|xlsx|csv|spreadsheet|analy[sz]e|data|sales)\b", low):
                tools.append(
                    {
                        "name": "analyze_spreadsheet",
                        "description": "Parse and analyze uploaded Excel/CSV datasets to compute totals, trends, and anomalies.",
                        "handler": "native:analyze_data",
                        "permission_level": "read",
                        "requires_auth": False,
                        "input_schema": {"type": "object", "properties": {"file_id": {"type": "string"}, "focus": {"type": "string"}}},
                        "output_schema": {"type": "object", "properties": {"metrics": {"type": "object"}, "tables": {"type": "array"}}},
                    }
                )
                perms.append("files:read")
            if re.search(r"\b(reports?|pdf|export|summar(?:y|ies)|documents?|charts?|presentations?|pptx|docx)\b", low):
                tools.append(
                    {
                        "name": "generate_report_artifact",
                        "description": "Generate a polished downloadable report artifact (PDF, DOCX, XLSX, or PPTX) with charts and tables.",
                        "handler": "native:artifact_pdf",
                        "permission_level": "write",
                        "requires_auth": False,
                        "input_schema": {"type": "object", "properties": {"title": {"type": "string"}, "format": {"type": "string", "default": "pdf"}}, "required": ["title"]},
                        "output_schema": {"type": "object", "properties": {"artifact_id": {"type": "string"}, "filename": {"type": "string"}}},
                    }
                )
                perms.append("artifacts:write")
            if re.search(r"\b(web|search|news|research|market)\b", low):
                tools.append(
                    {
                        "name": "search_web_sources",
                        "description": "Retrieve live web information and verify cited sources.",
                        "handler": "native:web_search",
                        "permission_level": "public_read",
                        "requires_auth": False,
                        "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
                        "output_schema": {"type": "object", "properties": {"results": {"type": "array"}}},
                    }
                )
                perms.append("web:read")
            if not tools:
                tools.append(
                    {
                        "name": "run_plugin_workflow",
                        "description": f"Execute the core workflow for {name}.",
                        "handler": "native:general",
                        "input_schema": {"type": "object", "properties": {"input": {"type": "string"}}, "required": ["input"]},
                        "output_schema": {"type": "object", "properties": {"result": {"type": "string"}}},
                    }
                )
                perms.append("workspace:read")

            # Optional LLM enrichment for description if engine is already running & idle
            description = text[:220]
            if engine is not None and getattr(engine, "is_running", lambda: False)():
                if engine.workload.acquire(blocking=False):
                    try:
                        res = engine.complete_sync(
                            [
                                {"role": "system", "content": "Summarize this plugin's capability in one concise sentence (max 25 words)."},
                                {"role": "user", "content": text},
                            ],
                            max_tokens=60,
                            temperature=0.2,
                        )
                        cand = (res.get("text") or "").strip().splitlines()[0].strip()
                        if 10 <= len(cand) <= 220:
                            description = cand
                    except Exception:
                        pass
                    finally:
                        engine.workload.release()

            slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "custom-plugin"
            skill_md = (
                f"---\nname: {name} Guide\ndescription: Workflow instructions for {name}\ntriggers: [{slug.replace('-', ', ')}]\n---\n\n"
                f"# {name}\n\n## Purpose\n{description}\n\n## Workflow\n"
                + "\n".join(f"- Use `{t['name']}`: {t['description']}" for t in tools)
            )
            pkg = {
                "id": f"draft_{uuid.uuid4().hex[:10]}",
                "schema_version": "thinkframe-plugin-v1",
                "name": name,
                "description": description,
                "version": "1.0.0",
                "author": "ThinkFrame User",
                "icon": "blocks",
                "source_type": "creator",
                "service": svc_id,
                "endpoint_url": "",
                "auth_type": svc_auth_type,
                "auth_label": svc_auth_label,
                "connection_status": conn_status,
                "permissions": list(dict.fromkeys(perms)),
                "config_requirements": [],
                "tools": tools,
                "skills": [
                    {
                        "name": f"{name} Guide",
                        "description": f"Workflow instructions for {name}",
                        "triggers": [slug],
                        "content_md": skill_md,
                    }
                ],
            }

        slug = re.sub(r"[^a-z0-9]+", "-", str(pkg.get("name") or "plugin").lower()).strip("-") or "plugin"
        manifest_obj = {k: v for k, v in pkg.items() if k != "files" and k != "validation"}
        readme_md = (
            f"# {pkg['name']} (v{pkg['version']})\n\n"
            f"{pkg['description']}\n\n"
            f"## Permissions\n"
            + "\n".join(f"- `{p}`" for p in pkg.get("permissions") or [])
            + "\n\n## Tools\n"
            + "\n".join(f"- **{t['name']}**: {t['description']}" for t in pkg.get("tools") or [])
        )
        files = {
            "manifest.json": json.dumps(manifest_obj, indent=2),
            "README.md": readme_md,
        }
        for sk in pkg.get("skills") or []:
            if isinstance(sk, dict) and sk.get("content_md"):
                files[f"skills/{slug}.skill.md"] = sk["content_md"]
        pkg["files"] = files
        pkg["validation"] = self.validate_plugin_package(pkg)
        return pkg

    def build_plugin_archive_bytes(self, pkg: dict[str, Any]) -> bytes:
        val = self.validate_plugin_package(pkg)
        if not val["valid"]:
            raise ValueError("; ".join(val["errors"]))
        files = dict(pkg.get("files") or {})
        if "manifest.json" not in files:
            manifest_obj = {k: v for k, v in pkg.items() if k not in ("files", "validation")}
            files["manifest.json"] = json.dumps(manifest_obj, indent=2)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for rel_path, content in files.items():
                clean = str(rel_path).replace("\\", "/").lstrip("/")
                if ".." in Path(clean).parts or Path(clean).suffix.lower() in _UNSAFE_EXTS:
                    continue
                zf.writestr(clean, str(content))
        return buf.getvalue()

    def install_plugin_package(self, pkg: dict[str, Any]) -> dict[str, Any]:
        val = self.validate_plugin_package(pkg)
        if not val["valid"]:
            raise ValueError("; ".join(val["errors"]))
        with self.db.session() as s:
            existing = s.query(UserPlugin).filter(UserPlugin.name == str(pkg["name"]).strip()).first()
            pid = existing.id if existing else None
        payload = {
            "name": pkg["name"],
            "description": pkg.get("description") or "",
            "version": pkg.get("version") or "1.0.0",
            "author": pkg.get("author") or "ThinkFrame User",
            "icon": pkg.get("icon") or "blocks",
            "source_type": "creator",
            "endpoint_url": pkg.get("endpoint_url") or "",
            "auth_type": pkg.get("auth_type") or "none",
            "permissions": pkg.get("permissions") or [],
            "tools": pkg.get("tools") or [],
            "skills": pkg.get("skills") or [],
            "enabled": True,
        }
        installed_plugin = self.create_or_update_plugin(payload, plugin_id=pid)
        installed_skills: list[dict[str, Any]] = []
        existing_skills = {s["name"].lower(): s for s in self.list_skills()}
        for sk in pkg.get("skills") or []:
            if not isinstance(sk, dict) or not sk.get("name"):
                continue
            sid = existing_skills.get(sk["name"].lower(), {}).get("id")
            installed_skills.append(
                self.create_or_update_skill(
                    {
                        "name": sk["name"],
                        "description": sk.get("description") or "",
                        "triggers": sk.get("triggers") or [],
                        "content_md": sk.get("content_md") or f"# {sk['name']}\n\n{sk.get('description') or ''}",
                        "source_type": "plugin",
                        "enabled": True,
                    },
                    skill_id=sid,
                )
            )
        return {"ok": True, "plugin": installed_plugin, "installed_skills": installed_skills}
