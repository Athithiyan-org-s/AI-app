"""Tests for Local Voice Intelligence (Whisper STT + SAPI TTS), Developer Connector Config, and Apps & Connections Nav."""
from __future__ import annotations

import httpx
import pytest
from playwright.sync_api import sync_playwright

from ai_app.voice import LocalVoiceEngine

BASE = "http://127.0.0.1:8000"


def _up() -> bool:
    try:
        r = httpx.get(f"{BASE}/api/health", timeout=2.0)
        return r.status_code == 200
    except Exception:
        return False


def test_local_voice_tts_and_stt_roundtrip():
    ve = LocalVoiceEngine(model_size="tiny")
    st = ve.status()
    assert st["stt_available"] is True
    assert st["stt_engine"] == "faster-whisper"

    # Empty audio is rejected cleanly
    bad = ve.transcribe_bytes(b"123", "empty.wav")
    assert bad["ok"] is False

    # Synthesize real speech via Windows SAPI and transcribe locally via faster-whisper CPU int8
    wav = ve.synthesize_wav("Hello ThinkFrame artificial intelligence.")
    assert wav[:4] == b"RIFF" and len(wav) > 1000

    res = ve.transcribe_bytes(wav, "hello.wav", language="en")
    assert res["ok"] is True
    assert "hello" in res["text"].lower() or "thinkframe" in res["text"].lower()


@pytest.mark.skipif(not _up(), reason="ThinkFrame server not running on :8000")
def test_developer_connector_config_and_apps_navigation():
    with httpx.Client(timeout=15.0) as client:
        cfgs = client.get(f"{BASE}/api/connectors/configs").json()["configs"]
        assert len(cfgs) == 6
        assert all("registration_url" in c and "callback_url" in c for c in cfgs)

        saved = client.post(f"{BASE}/api/connectors/github/config", json={"client_id": "Iv1.testclient1234"}).json()
        assert saved["configured"] is True
        tested = client.post(f"{BASE}/api/connectors/github/test", json={}).json()
        assert tested["ok"] is True
        # Clean up test client_id
        cleared = client.post(f"{BASE}/api/connectors/github/config", json={"client_id": ""}).json()
        assert cleared["configured"] is False

        # Voice HTTP endpoints
        vst = client.get(f"{BASE}/api/voice/status").json()
        assert vst["stt_available"] is True
        tts = client.post(f"{BASE}/api/voice/tts", json={"text": "ThinkFrame voice ready."})
        assert tts.status_code == 200 and tts.content[:4] == b"RIFF"

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        page.goto(BASE, wait_until="networkidle", timeout=20000)

        # Verify microphone button is present in composer
        assert page.locator("#mic-btn").is_visible()

        # Entry point 1: Sidebar Apps button
        page.locator("#side-apps-btn").click()
        assert page.locator("#preferences").is_visible()
        assert page.locator('.stab[data-stab="integrations"]').evaluate("el => el.classList.contains('active')")
        assert page.locator("#integrations-list").is_visible()
        page.keyboard.press("Escape")

        # Entry point 2: Account menu -> Apps & connections
        page.locator("#account-menu-btn").click()
        page.locator("#acct-apps").click()
        assert page.locator('.stab[data-stab="integrations"]').evaluate("el => el.classList.contains('active')")
        assert page.locator("#integrations-list").is_visible()
        page.keyboard.press("Escape")

        # Entry point 3: Composer + menu -> Manage Apps & Integrations
        page.locator("#attach").click()
        page.locator("#plus-open-integrations").click()
        assert page.locator('.stab[data-stab="integrations"]').evaluate("el => el.classList.contains('active')")
        assert page.locator("#integrations-list").is_visible()
        page.keyboard.press("Escape")

        browser.close()
