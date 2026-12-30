"""Figma REST API connector plugin + design-token extractor."""
from __future__ import annotations

import re
from typing import Any

import httpx

from ..base import ConnectorPlugin
from ..capabilities import Capability, ConnectorResource
from ..permissions import Permission

_FIGMA_URL_RE = re.compile(r"figma\.com/(?:file|design)/([A-Za-z0-9]+)", re.IGNORECASE)


def parse_figma_file_key(file_key_or_url: str) -> str:
    m = _FIGMA_URL_RE.search(file_key_or_url or "")
    return m.group(1) if m else (file_key_or_url or "").strip()


def extract_design_tokens(doc_json: dict[str, Any]) -> dict[str, Any]:
    """Extract frames, typography, colors, and spacing from a Figma file JSON tree."""
    colors: set[str] = set()
    fonts: set[str] = set()
    frames: list[dict[str, Any]] = []

    def _walk(node: dict[str, Any], depth: int = 0) -> None:
        if len(frames) < 40 and node.get("type") in ("FRAME", "COMPONENT", "COMPONENT_SET"):
            bbox = node.get("absoluteBoundingBox") or {}
            frames.append({
                "id": node.get("id"),
                "name": node.get("name"),
                "type": node.get("type"),
                "width": bbox.get("width"),
                "height": bbox.get("height"),
            })
        for fill in node.get("fills") or []:
            if fill.get("type") == "SOLID" and isinstance(fill.get("color"), dict):
                c = fill["color"]
                r, g, b = int(c.get("r", 0) * 255), int(c.get("g", 0) * 255), int(c.get("b", 0) * 255)
                colors.add(f"#{r:02X}{g:02X}{b:02X}")
        style = node.get("style") or {}
        if style.get("fontFamily"):
            fonts.add(f"{style['fontFamily']} {style.get('fontSize', '')}px".strip())
        if depth < 8:
            for ch in node.get("children") or []:
                _walk(ch, depth + 1)

    if isinstance(doc_json.get("document"), dict):
        _walk(doc_json["document"])
    return {
        "name": doc_json.get("name", ""),
        "lastModified": doc_json.get("lastModified", ""),
        "frames": frames,
        "colors": sorted(colors)[:32],
        "typography": sorted(fonts)[:24],
        "components_count": len(doc_json.get("components") or {}),
    }


class FigmaConnector(ConnectorPlugin):
    provider_id = "figma"
    display_name = "Figma"
    description = "Figma files, frames, components, design tokens, image export, and companion canvas plugin."
    auth_type = "oauth_pkce"
    default_scopes = ("files:read", "file_comments:write")
    api_base = "https://api.figma.com/v1"

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.get_access_token()}"}

    def discover_account(self) -> dict[str, Any]:
        if not self.is_connected():
            return {"authenticated": False}
        r = httpx.get(f"{self.api_base}/me", headers=self._headers(), timeout=10)
        if r.status_code != 200:
            return {"authenticated": False, "status": r.status_code}
        u = r.json()
        acct = {
            "authenticated": True,
            "login": u.get("email") or u.get("handle", ""),
            "name": u.get("handle", ""),
            "avatar_url": u.get("img_url", ""),
        }
        sess = self.get_session()
        if sess is not None:
            sess["account"] = acct
            self.creds.save(self.provider_id, sess)
        return acct

    def discover_resources(self, query: str = "", limit: int = 25) -> list[ConnectorResource]:
        if not self.is_connected():
            return []
        sess = self.get_session() or {}
        imported = sess.get("imported_files") or []
        out: list[ConnectorResource] = []
        for item in imported:
            if query and query.lower() not in str(item.get("title", "")).lower():
                continue
            out.append(ConnectorResource(
                provider="figma",
                resource_type="figma_file",
                id=str(item.get("key", "")),
                title=str(item.get("title", item.get("key", ""))),
                url=f"https://www.figma.com/design/{item.get('key', '')}",
            ))
        return out[:limit]

    def discover_capabilities(self) -> list[Capability]:
        return [
            Capability("import_file", "Import a Figma file by URL or file key.", Permission.READ, {"file_url": "url or key"}),
            Capability("inspect_file", "Inspect pages, frames, components, colors, and typography.", Permission.READ, {"file_key": "key"}),
            Capability("export_images", "Export PNG/SVG image URLs for Figma node IDs.", Permission.READ, {"file_key": "key", "ids": "comma-separated node ids", "format": "png|svg"}),
            Capability("post_comment", "Post a review comment on a Figma file.", Permission.CREATE, {"file_key": "key", "message": "comment"}),
        ]

    def execute_tool(self, action: str, args: dict[str, Any]) -> dict[str, Any]:
        key = parse_figma_file_key(str(args.get("file_key") or args.get("file_url") or ""))
        if not key:
            return {"ok": False, "error": "Provide a valid Figma file URL or file key."}
        if action in ("import_file", "inspect_file"):
            r = httpx.get(f"{self.api_base}/files/{key}", headers=self._headers(), params={"depth": 3}, timeout=20)
            if r.status_code != 200:
                return {"ok": False, "status": r.status_code, "error": r.text[:300]}
            doc = r.json()
            tokens = extract_design_tokens(doc)
            sess = self.get_session() or {}
            imported = [x for x in (sess.get("imported_files") or []) if x.get("key") != key]
            imported.insert(0, {"key": key, "title": tokens["name"] or key})
            sess["imported_files"] = imported[:30]
            self.creds.save(self.provider_id, sess)
            return {"ok": True, "file_key": key, "design": tokens}
        if action == "export_images":
            ids = str(args.get("ids", ""))
            fmt = str(args.get("format", "png"))
            r = httpx.get(f"{self.api_base}/images/{key}", headers=self._headers(), params={"ids": ids, "format": fmt}, timeout=15)
            return {"ok": r.status_code == 200, "images": r.json() if r.status_code == 200 else {}}
        if action == "post_comment":
            r = httpx.post(
                f"{self.api_base}/files/{key}/comments",
                headers=self._headers(),
                json={"message": str(args.get("message", ""))},
                timeout=12,
            )
            return {"ok": r.status_code in (200, 201), "comment": r.json()}
        return {"ok": False, "error": f"Unsupported action: {action}"}
