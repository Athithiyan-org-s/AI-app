"""Playwright-based autonomous browser agent with isolated profiles and diagnostics."""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from .config import AppConfig, CONFIG


class BrowserAgent:
    def __init__(self, config: AppConfig = CONFIG):
        self.config = config
        self.config.screenshots_dir.mkdir(parents=True, exist_ok=True)

    def inspect_url(
        self,
        url: str,
        *,
        wait_ms: int = 1500,
        viewport_width: int = 1280,
        viewport_height: int = 800,
        full_page: bool = False,
    ) -> dict[str, Any]:
        if not url.startswith(("http://", "https://")):
            return {"ok": False, "error": "Only HTTP/HTTPS URLs are allowed."}
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            return {"ok": False, "error": "Playwright is not installed in the Python environment."}

        console_errors: list[str] = []
        failed_requests: list[dict[str, Any]] = []
        shot_name = f"shot_{uuid.uuid4().hex[:12]}.png"
        shot_path = self.config.screenshots_dir / shot_name

        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(headless=True)
                context = browser.new_context(viewport={"width": viewport_width, "height": viewport_height})
                page = context.new_page()
                page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
                page.on("requestfailed", lambda req: failed_requests.append({"url": req.url, "failure": req.failure}))

                resp = page.goto(url, wait_until="domcontentloaded", timeout=20000)
                page.wait_for_timeout(wait_ms)
                title = page.title()
                text_preview = page.inner_text("body")[:2500]
                page.screenshot(path=str(shot_path), full_page=full_page)
                context.close()
                browser.close()

            return {
                "ok": True,
                "url": url,
                "status": resp.status if resp else 0,
                "title": title,
                "screenshot_path": str(shot_path),
                "screenshot_url": f"/api/screenshots/{shot_name}",
                "console_errors": console_errors,
                "failed_requests": failed_requests,
                "text_preview": text_preview,
            }
        except Exception as exc:
            return {
                "ok": False,
                "url": url,
                "error": str(exc),
                "console_errors": console_errors,
                "failed_requests": failed_requests,
            }
