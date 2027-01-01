"""Persistent V7.0 Playwright browser evaluation runner with SQLite ledger, checkpoint recovery, and chat isolation."""
from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from playwright.sync_api import sync_playwright

ROOT = Path(r"D:\project\New folder")
sys.path.insert(0, str(ROOT))

from eval_v49.controller import set_effort, submit_and_wait
from eval_v70.case_generator import generate_case
from eval_v70.evaluators import evaluate_turn

LEDGER_PATH = ROOT / "eval_v70" / "ledger.sqlite3"
SUMMARY_PATH = ROOT / "eval_v70" / "summary.json"
APP_URL = "http://127.0.0.1:8000"

STAGE_LIMITS = {1: 100, 2: 500, 3: 1000, 4: 2500, 5: 5000, 6: 10000}


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True).strip()
    except Exception:
        return "unknown"


def _init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS ledger (
            test_id TEXT PRIMARY KEY,
            idx INTEGER NOT NULL,
            stage INTEGER NOT NULL,
            category TEXT NOT NULL,
            persona TEXT NOT NULL,
            thinking_mode TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            score INTEGER DEFAULT 0,
            attempts INTEGER DEFAULT 0,
            latency_ms INTEGER DEFAULT 0,
            reasons_json TEXT DEFAULT '[]',
            actual_excerpt TEXT DEFAULT '',
            commit_sha TEXT DEFAULT '',
            updated_at REAL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS meta (
            k TEXT PRIMARY KEY,
            v TEXT NOT NULL
        );
        """
    )
    conn.commit()


def ensure_cases_seeded(conn: sqlite3.Connection, max_idx: int) -> None:
    existing = conn.execute("SELECT COUNT(*) FROM ledger").fetchone()[0]
    if existing >= max_idx:
        return
    rows = []
    for i in range(existing + 1, max_idx + 1):
        c = generate_case(i)
        rows.append((c["test_id"], i, c["stage"], c["category"], c["persona"], c["thinking_mode"], "pending"))
    conn.executemany(
        "INSERT OR IGNORE INTO ledger (test_id, idx, stage, category, persona, thinking_mode, status) VALUES (?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()


def _cleanup_chat(page) -> None:
    """Cancel any active test generation and delete the temporary test chat so user history stays clean."""
    try:
        try:
            st = json.loads(urllib.request.urlopen(f"{APP_URL}/api/generation-state", timeout=3).read().decode())
            if st.get("request_id") and st.get("chat_id"):
                c_req = urllib.request.Request(
                    f"{APP_URL}/api/chat/cancel",
                    data=json.dumps({"request_id": st["request_id"], "conversation_id": st["chat_id"]}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                urllib.request.urlopen(c_req, timeout=3).read()
                time.sleep(0.5)
        except Exception:
            pass
        url = page.url
        if "chat=" in url:
            cid = url.split("chat=", 1)[1].split("&", 1)[0]
            if cid:
                req = urllib.request.Request(f"{APP_URL}/api/chats/{cid}", method="DELETE")
                urllib.request.urlopen(req, timeout=5).read()
    except Exception:
        pass


def export_summary(conn: sqlite3.Connection) -> dict[str, Any]:
    total = conn.execute("SELECT COUNT(*) FROM ledger").fetchone()[0]
    counts = dict(conn.execute("SELECT status, COUNT(*) FROM ledger GROUP BY status").fetchall())
    by_mode = {
        r[0]: {"total": r[1], "passed": r[2], "failed": r[3]}
        for r in conn.execute(
            "SELECT thinking_mode, COUNT(*), SUM(status='passed'), SUM(status='failed') FROM ledger WHERE status != 'pending' GROUP BY thinking_mode"
        ).fetchall()
    }
    by_cat = {
        r[0]: {"total": r[1], "passed": r[2], "failed": r[3], "avg_score": round(r[4] or 0, 1)}
        for r in conn.execute(
            "SELECT category, COUNT(*), SUM(status='passed'), SUM(status='failed'), AVG(score) FROM ledger WHERE status != 'pending' GROUP BY category"
        ).fetchall()
    }
    summary = {
        "total_planned": total,
        "executed": counts.get("passed", 0) + counts.get("failed", 0) + counts.get("blocked", 0),
        "passed": counts.get("passed", 0),
        "failed": counts.get("failed", 0),
        "blocked": counts.get("blocked", 0),
        "pending": counts.get("pending", 0),
        "pass_rate_pct": round(100.0 * counts.get("passed", 0) / max(1, counts.get("passed", 0) + counts.get("failed", 0)), 2),
        "by_thinking_mode": by_mode,
        "by_category": by_cat,
        "commit": _git_head(),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_batch(stage: int = 1, batch_size: int = 25, headless: bool = False, retry_failed: bool = False) -> dict[str, Any]:
    conn = sqlite3.connect(str(LEDGER_PATH))
    _init_db(conn)
    ensure_cases_seeded(conn, STAGE_LIMITS[stage])

    target_status = "failed" if retry_failed else "pending"
    rows = conn.execute(
        "SELECT idx, test_id FROM ledger WHERE stage <= ? AND status = ? ORDER BY thinking_mode ASC, idx ASC LIMIT ?",
        (stage, target_status, batch_size),
    ).fetchall()
    if not rows:
        summary = export_summary(conn)
        conn.close()
        return summary

    commit_sha = _git_head()
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless, args=["--start-maximized"] if not headless else [])
        context = browser.new_context(no_viewport=True if not headless else False, accept_downloads=True)
        page = context.new_page()

        for idx, test_id in rows:
            case = generate_case(idx)
            t_start = time.perf_counter()
            all_passed = True
            min_score = 100
            all_reasons: list[str] = []
            last_excerpt = ""

            try:
                page.goto(APP_URL, wait_until="networkidle", timeout=30000)
                page.locator("#message:not([disabled])").wait_for(state="visible", timeout=15000)
                page.wait_for_timeout(200)
                new_btn = page.locator("#new-chat, button:has-text('New chat'), [aria-label='New chat']").first
                if new_btn.is_visible():
                    new_btn.click()
                    page.wait_for_function("() => document.querySelectorAll('.message.assistant').length === 0", timeout=5000)

                try:
                    set_effort(page, case["thinking_mode"])
                except Exception:
                    page.keyboard.press("Escape")
                    page.wait_for_timeout(200)
                    set_effort(page, case["thinking_mode"])

                for t_i, turn in enumerate(case["turns"]):
                    timeout_s = 240 if (turn.get("required_artifact") in ("pdf", "docx", "pptx") or case["category"] == "prompt_generation") else (180 if case["thinking_mode"] in ("Medium", "High", "Extra High") else 120)
                    obs = submit_and_wait(page, turn["prompt"], timeout_s=timeout_s)
                    obs["artifact_cards"] = page.locator(".message.assistant .artifact-card").count()
                    last_msg = page.locator(".message.assistant").last
                    obs["rendered_code_blocks"] = [
                        last_msg.locator(".code-card pre code, .message-text pre code").nth(ci).inner_text()
                        for ci in range(last_msg.locator(".code-card pre code, .message-text pre code").count())
                    ]
                    dl_path: Path | None = None
                    if turn.get("required_artifact") and obs["artifact_cards"] > 0:
                        card = page.locator(".message.assistant .artifact-card").last
                        with page.expect_download(timeout=15000) as dl_info:
                            card.locator("button:has-text('Download')").click()
                        dl_path = Path(dl_info.value.path())

                    ev = evaluate_turn(turn, obs, downloaded_path=dl_path)
                    min_score = min(min_score, ev["score"])
                    if not ev["passed"]:
                        all_passed = False
                        all_reasons.extend([f"T{t_i+1}:{r}" for r in ev["reasons"]])
                    last_excerpt = (obs.get("text") or "")[:240]

                set_effort(page, "Auto")
                status = "passed" if all_passed else "failed"
            except Exception as exc:
                status = "failed"
                min_score = 0
                all_reasons.append(f"runner_exception:{type(exc).__name__}:{str(exc)[:140]}")
                try:
                    req = urllib.request.Request(f"{APP_URL}/api/chat/cancel", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
                    urllib.request.urlopen(req, timeout=3).read()
                except Exception:
                    pass
            finally:
                _cleanup_chat(page)

            lat_ms = int((time.perf_counter() - t_start) * 1000)
            conn.execute(
                """
                UPDATE ledger
                SET status = ?, score = ?, attempts = attempts + 1, latency_ms = ?, reasons_json = ?, actual_excerpt = ?, commit_sha = ?, updated_at = ?
                WHERE test_id = ?
                """,
                (status, min_score, lat_ms, json.dumps(all_reasons), last_excerpt, commit_sha, time.time(), test_id),
            )
            conn.commit()
            print(f"[{test_id}] ({case['category']} | {case['thinking_mode']} | {case['persona']}) -> {status.upper()} score={min_score} ({lat_ms}ms) {all_reasons}", flush=True)

        browser.close()

    summary = export_summary(conn)
    conn.close()
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()

    if args.status:
        conn = sqlite3.connect(str(LEDGER_PATH))
        _init_db(conn)
        print(json.dumps(export_summary(conn), indent=2))
        conn.close()
    else:
        res = run_batch(stage=args.stage, batch_size=args.batch, headless=args.headless, retry_failed=args.retry_failed)
        print("SUMMARY:", json.dumps(res, indent=2), flush=True)
