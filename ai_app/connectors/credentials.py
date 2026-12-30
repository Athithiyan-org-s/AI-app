"""DPAPI-protected local credential storage for connector OAuth tokens and sessions."""
from __future__ import annotations

import base64
import ctypes
import ctypes.wintypes
import json
import os
import time
from pathlib import Path
from typing import Any


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", ctypes.wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def _dpapi_protect(raw: bytes) -> bytes:
    if os.name != "nt":
        return base64.b64encode(raw)
    blob_in = _DATA_BLOB(len(raw), ctypes.cast(ctypes.create_string_buffer(raw), ctypes.POINTER(ctypes.c_char)))
    blob_out = _DATA_BLOB()
    if not ctypes.windll.crypt32.CryptProtectData(
        ctypes.byref(blob_in), "ThinkFrameAI_Connector", None, None, None, 0, ctypes.byref(blob_out)
    ):
        raise RuntimeError("Windows DPAPI CryptProtectData failed.")
    try:
        return ctypes.string_at(blob_out.pbData, blob_out.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(blob_out.pbData)


def _dpapi_unprotect(enc: bytes) -> bytes:
    if os.name != "nt":
        return base64.b64decode(enc)
    blob_in = _DATA_BLOB(len(enc), ctypes.cast(ctypes.create_string_buffer(enc), ctypes.POINTER(ctypes.c_char)))
    blob_out = _DATA_BLOB()
    if not ctypes.windll.crypt32.CryptUnprotectData(
        ctypes.byref(blob_in), None, None, None, None, 0, ctypes.byref(blob_out)
    ):
        raise RuntimeError("Windows DPAPI CryptUnprotectData failed.")
    try:
        return ctypes.string_at(blob_out.pbData, blob_out.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(blob_out.pbData)


class CredentialStore:
    """Stores per-provider OAuth tokens encrypted with Windows DPAPI (never exposed to LLM/UI)."""

    def __init__(self, root_dir: Path):
        self.root_dir = root_dir
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, provider: str) -> Path:
        safe = "".join(ch for ch in provider if ch.isalnum() or ch in ("_", "-"))
        return self.root_dir / f"{safe}.dpapi"

    def save(self, provider: str, data: dict[str, Any]) -> None:
        payload = {
            **data,
            "updated_at": time.time(),
        }
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        enc = _dpapi_protect(raw)
        p = self._path(provider)
        p.write_bytes(enc)

    def load(self, provider: str) -> dict[str, Any] | None:
        p = self._path(provider)
        if not p.exists():
            return None
        try:
            raw = _dpapi_unprotect(p.read_bytes())
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def delete(self, provider: str) -> bool:
        p = self._path(provider)
        if p.exists():
            p.unlink(missing_ok=True)
            return True
        return False

    def list_connected_providers(self) -> list[str]:
        return sorted(p.stem for p in self.root_dir.glob("*.dpapi"))
