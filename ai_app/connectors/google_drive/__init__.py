"""Google Drive, Docs, Sheets, and Slides REST API connector plugin."""
from __future__ import annotations

import json
from typing import Any

import httpx

from ..base import ConnectorPlugin
from ..capabilities import Capability, ConnectorResource
from ..permissions import Permission


class GoogleDriveConnector(ConnectorPlugin):
    provider_id = "google_drive"
    display_name = "Google Drive"
    description = "Google Drive files, Docs, Sheets, and Slides within granted permissions."
    auth_type = "oauth_pkce"
    default_scopes = (
        "https://www.googleapis.com/auth/drive.file",
        "https://www.googleapis.com/auth/drive.readonly",
        "https://www.googleapis.com/auth/documents",
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/presentations",
    )

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.get_access_token()}"}

    def discover_account(self) -> dict[str, Any]:
        if not self.is_connected():
            return {"authenticated": False}
        r = httpx.get(
            "https://www.googleapis.com/drive/v3/about",
            headers=self._headers(),
            params={"fields": "user(displayName,emailAddress,photoLink)"},
            timeout=10,
        )
        if r.status_code != 200:
            return {"authenticated": False, "status": r.status_code}
        u = r.json().get("user") or {}
        acct = {
            "authenticated": True,
            "login": u.get("emailAddress", ""),
            "name": u.get("displayName", ""),
            "avatar_url": u.get("photoLink", ""),
        }
        sess = self.get_session()
        if sess is not None:
            sess["account"] = acct
            self.creds.save(self.provider_id, sess)
        return acct

    def discover_resources(self, query: str = "", limit: int = 25) -> list[ConnectorResource]:
        if not self.is_connected():
            return []
        q_parts = ["trashed = false"]
        if query:
            safe_q = query.replace("'", "\\'")
            q_parts.append(f"name contains '{safe_q}'")
        r = httpx.get(
            "https://www.googleapis.com/drive/v3/files",
            headers=self._headers(),
            params={
                "q": " and ".join(q_parts),
                "pageSize": min(100, limit),
                "fields": "files(id,name,mimeType,webViewLink,modifiedTime)",
                "orderBy": "modifiedTime desc",
            },
            timeout=12,
        )
        if r.status_code != 200:
            return []
        return [
            ConnectorResource(
                provider="google_drive",
                resource_type="file",
                id=str(f.get("id", "")),
                title=str(f.get("name", "")),
                url=str(f.get("webViewLink", "")),
                metadata={"mimeType": f.get("mimeType", ""), "modifiedTime": f.get("modifiedTime", "")},
            )
            for f in (r.json().get("files") or [])
        ]

    def discover_capabilities(self) -> list[Capability]:
        return [
            Capability("search_files", "Search files and folders in Google Drive.", Permission.SEARCH, {"query": "search text"}),
            Capability("read_file", "Download or export text/Doc content from Drive.", Permission.READ, {"file_id": "id", "mime_type": "optional"}),
            Capability("create_folder", "Create a folder in Google Drive.", Permission.CREATE, {"name": "folder name"}),
            Capability("create_doc", "Create a Google Doc.", Permission.CREATE, {"title": "title", "content": "text"}),
            Capability("create_sheet", "Create a Google Sheet.", Permission.CREATE, {"title": "title"}),
            Capability("create_slides", "Create a Google Slides presentation.", Permission.CREATE, {"title": "title"}),
            Capability("append_doc_text", "Append text to an existing Google Doc.", Permission.EDIT, {"document_id": "id", "text": "text"}),
            Capability("upload_text_file", "Upload a text/markdown file to Google Drive.", Permission.CREATE, {"name": "filename", "content": "text"}),
        ]

    def execute_tool(self, action: str, args: dict[str, Any]) -> dict[str, Any]:
        if action == "search_files":
            res = self.discover_resources(str(args.get("query", "")), int(args.get("limit", 20)))
            return {"ok": True, "files": [x.to_dict() for x in res]}
        if action == "read_file":
            fid = str(args.get("file_id", ""))
            mime = str(args.get("mime_type", ""))
            if "google-apps.document" in mime or "google-apps" in mime:
                r = httpx.get(
                    f"https://www.googleapis.com/drive/v3/files/{fid}/export",
                    headers=self._headers(),
                    params={"mimeType": "text/plain"},
                    timeout=15,
                )
            else:
                r = httpx.get(
                    f"https://www.googleapis.com/drive/v3/files/{fid}",
                    headers=self._headers(),
                    params={"alt": "media"},
                    timeout=15,
                )
            return {"ok": r.status_code == 200, "content": r.text[:16000] if r.status_code == 200 else "", "status": r.status_code}
        if action == "create_folder":
            r = httpx.post(
                "https://www.googleapis.com/drive/v3/files",
                headers=self._headers(),
                json={"name": str(args.get("name", "New Folder")), "mimeType": "application/vnd.google-apps.folder"},
                timeout=12,
            )
            return {"ok": r.status_code in (200, 201), "folder": r.json()}
        if action == "create_doc":
            r = httpx.post(
                "https://docs.googleapis.com/v1/documents",
                headers=self._headers(),
                json={"title": str(args.get("title", "Untitled Document"))},
                timeout=12,
            )
            data = r.json()
            if r.status_code in (200, 201) and args.get("content") and data.get("documentId"):
                httpx.post(
                    f"https://docs.googleapis.com/v1/documents/{data['documentId']}:batchUpdate",
                    headers=self._headers(),
                    json={"requests": [{"insertText": {"location": {"index": 1}, "text": str(args["content"])}}]},
                    timeout=12,
                )
            return {"ok": r.status_code in (200, 201), "document": data}
        if action == "append_doc_text":
            doc_id = str(args.get("document_id", ""))
            r = httpx.post(
                f"https://docs.googleapis.com/v1/documents/{doc_id}:batchUpdate",
                headers=self._headers(),
                json={"requests": [{"insertText": {"endOfSegmentLocation": {}, "text": "\n" + str(args.get("text", ""))}}]},
                timeout=12,
            )
            return {"ok": r.status_code == 200, "result": r.json()}
        if action == "create_sheet":
            r = httpx.post(
                "https://sheets.googleapis.com/v4/spreadsheets",
                headers=self._headers(),
                json={"properties": {"title": str(args.get("title", "Untitled Sheet"))}},
                timeout=12,
            )
            return {"ok": r.status_code in (200, 201), "spreadsheet": r.json()}
        if action == "create_slides":
            r = httpx.post(
                "https://slides.googleapis.com/v1/presentations",
                headers=self._headers(),
                json={"title": str(args.get("title", "Untitled Presentation"))},
                timeout=12,
            )
            return {"ok": r.status_code in (200, 201), "presentation": r.json()}
        if action == "upload_text_file":
            meta = json.dumps({"name": str(args.get("name", "note.txt"))})
            files = {
                "metadata": ("metadata", meta, "application/json; charset=UTF-8"),
                "file": ("file", str(args.get("content", "")), "text/plain"),
            }
            r = httpx.post(
                "https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart",
                headers=self._headers(),
                files=files,
                timeout=15,
            )
            return {"ok": r.status_code in (200, 201), "file": r.json()}
        return {"ok": False, "error": f"Unsupported action: {action}"}
