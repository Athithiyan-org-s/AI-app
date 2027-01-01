"""Regression tests for V4.6 follow-up context resolution, constraint inheritance, and real-time retrieval."""
from __future__ import annotations

from types import SimpleNamespace

from ai_app.context_manager import inherit_active_constraints, resolve_followup_context
from ai_app.response_quality import validate_response_quality
from ai_app.router import classify_request
from ai_app.web_research import WebResearchEngine, clean_search_query


def test_clean_search_query_strips_constraints():
    q = clean_search_query("Search the web for the latest news about NVIDIA. No code examples.")
    assert q == "the latest news about NVIDIA" or "NVIDIA" in q and "code" not in q.casefold()


def test_followup_subject_resolution_ignores_assistant_sites():
    history = [
        {"role": "user", "content": "Search the web for the latest news about Apple. Keep it brief and do not include any code examples."},
        {"role": "assistant", "content": "Apple's latest news includes iPhone updates. Check MacRumors."},
        {"role": "user", "content": "What is its stock price right now?"},
        {"role": "assistant", "content": "Check Yahoo Finance or Google Finance for AAPL."},
        {"role": "user", "content": "Compare it with Microsoft in a short table."},
    ]
    res1 = resolve_followup_context("What is its stock price right now?", history[:3])
    assert res1["subject"] == "Apple"
    assert "Apple" in res1["rewritten_query"]

    res2 = resolve_followup_context("Compare it with Microsoft in a short table.", history)
    assert res2["subject"] == "Apple"
    assert "Apple" in res2["rewritten_query"]
    assert "Google" not in res2["rewritten_query"]


def test_inherit_no_code_constraint_across_turns():
    history = [
        {"role": "user", "content": "Tell me about NVIDIA. Do not include any code examples."},
        {"role": "assistant", "content": "NVIDIA is a GPU and AI computing company."},
        {"role": "user", "content": "What is its stock price?"},
    ]
    c = inherit_active_constraints("What is its stock price?", history, {})
    assert c.get("no_code") is True

    c_override = inherit_active_constraints("Write me a python script to fetch it.", history, {})
    assert c_override.get("no_code") is False


def test_router_detects_stock_and_time_internet_needs():
    r1 = classify_request("What is its stock price right now?", has_history=True)
    assert r1.needs_internet is True

    r2 = classify_request("What's the current weather in Tokyo and what time is it there right now?")
    assert r2.needs_internet is True

    from ai_app.math_engine import evaluate_math
    p_disc = "After a 20% discount, a monitor costs $320. What was its original price before the discount?"
    r3 = classify_request(p_disc)
    assert r3.needs_math is True and r3.needs_internet is False
    m3 = evaluate_math(p_disc)
    assert m3["ok"] is True and m3["result"] == "400"

    p_inc = "A jacket's price increased by 25% to $150. What was the price before the increase?"
    r4 = classify_request(p_inc)
    assert r4.needs_math is True
    m4 = evaluate_math(p_inc)
    assert m4["ok"] is True and m4["result"] == "120"

    r5 = classify_request("JWT token na enna nu Tanglish la simple ah 3 lines la sollunga.")
    assert r5.constraints.get("target_language") == "Tanglish"
    assert r5.constraints.get("line_limit") == 3
    assert r5.max_tokens <= 320

    r6 = classify_request("Write a complete, consolidated, directly usable implementation prompt for an AI coding agent to build an offline FastAPI app.")
    assert r6.primary_intent == "prompt_generation"
    assert r6.constraints.get("deliverable") == "prompt"
    assert not r6.constraints.get("only_code")


def test_citation_trailing_slash_normalized():
    res = validate_response_quality(
        "Search the web for Apple news.",
        "See [Apple Newsroom](https://www.apple.com/newsroom) for details.",
        constraints={"ground_sources": True},
        allowed_context_text="- Newsroom - Apple <https://www.apple.com/newsroom/> Official source",
    )
    assert "unsupported_citation" not in res["issues"]


def test_fetch_market_quote_and_weather_mocked(monkeypatch, tmp_path):
    cfg = SimpleNamespace(hf_root=tmp_path, offline_mode=False, searxng_url="")
    eng = WebResearchEngine(cfg)
    monkeypatch.setattr(eng, "is_online", lambda force=False: True)

    class FakeResp:
        def __init__(self, status_code, data):
            self.status_code = status_code
            self._data = data

        def json(self):
            return self._data

    def fake_get(url, **kwargs):
        if "finance.yahoo.com/v1/finance/search" in url:
            return FakeResp(200, {"quotes": [{"symbol": "NVDA", "quoteType": "EQUITY", "shortname": "NVIDIA Corporation"}]})
        if "finance.yahoo.com/v8/finance/chart/NVDA" in url:
            return FakeResp(200, {
                "chart": {
                    "result": [{
                        "meta": {
                            "regularMarketPrice": 142.5,
                            "chartPreviousClose": 140.0,
                            "currency": "USD",
                            "fullExchangeName": "NasdaqGS",
                            "marketState": "REGULAR",
                            "regularMarketTime": 1798770000,
                        }
                    }]
                }
            })
        if "geocoding-api.open-meteo.com" in url:
            return FakeResp(200, {"results": [{"name": "Tokyo", "country": "Japan", "latitude": 35.6895, "longitude": 139.6917, "timezone": "Asia/Tokyo"}]})
        if "api.open-meteo.com/v1/forecast" in url:
            return FakeResp(200, {"current": {"temperature_2m": 7.5, "apparent_temperature": 5.2, "relative_humidity_2m": 45, "weather_code": 1, "wind_speed_10m": 12.0, "time": "2027-01-01T11:45"}})
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr("ai_app.web_research.httpx.get", fake_get)

    qt = eng.fetch_market_quote("NVIDIA")
    assert qt["ok"] is True
    assert qt["symbol"] == "NVDA"
    assert qt["price"] == 142.5
    assert qt["currency"] == "USD"
    assert "Current/Latest Price: 142.5 USD" in qt["summary"]
    assert "Previous Close: 140.0 USD" in qt["summary"]
    assert "finance.yahoo.com/quote/NVDA" in qt["url"]

    wt = eng.fetch_weather_and_time("Tokyo", include_weather=True, include_time=True)
    assert wt["ok"] is True
    assert wt["timezone"] == "Asia/Tokyo"
    assert "7.5°C" in wt["summary"]
    assert "Asia/Tokyo" in wt["summary"]

    # Mixed-case <=5-letter company names like "Apple" must resolve via search, not "APPLE"
    def fake_get_apple(url, **kwargs):
        if "finance.yahoo.com/v1/finance/search" in url:
            return FakeResp(200, {"quotes": [{"symbol": "AAPL", "quoteType": "EQUITY", "shortname": "Apple Inc."}]})
        if "finance.yahoo.com/v8/finance/chart/AAPL" in url:
            return FakeResp(200, {"chart": {"result": [{"meta": {"regularMarketPrice": 250.0, "currency": "USD", "fullExchangeName": "NasdaqGS", "marketState": "CLOSED", "regularMarketTime": 1798770000}}]}})
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr("ai_app.web_research.httpx.get", fake_get_apple)
    qt_apple = eng.fetch_market_quote("Apple")
    assert qt_apple["ok"] is True and qt_apple["symbol"] == "AAPL" and qt_apple["price"] == 250.0

    # All-caps company names that aren't tickers (e.g. "TSMC") must fall back to search on 404
    def fake_get_tsmc(url, **kwargs):
        if "finance.yahoo.com/v8/finance/chart/TSMC" in url:
            return FakeResp(404, {})
        if "finance.yahoo.com/v1/finance/search" in url:
            return FakeResp(200, {"quotes": [{"symbol": "TSM", "quoteType": "EQUITY", "shortname": "Taiwan Semiconductor"}]})
        if "finance.yahoo.com/v8/finance/chart/TSM" in url:
            return FakeResp(200, {"chart": {"result": [{"meta": {"regularMarketPrice": 210.5, "currency": "USD", "fullExchangeName": "NYSE", "marketState": "CLOSED", "regularMarketTime": 1798770000}}]}})
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr("ai_app.web_research.httpx.get", fake_get_tsmc)
    qt_tsmc = eng.fetch_market_quote("TSMC")
    assert qt_tsmc["ok"] is True and qt_tsmc["symbol"] == "TSM" and qt_tsmc["price"] == 210.5

    # FX pairs like EUR/USD convert to EURUSD=X
    def fake_get_fx(url, **kwargs):
        if "finance.yahoo.com/v8/finance/chart/EURUSD=X" in url:
            return FakeResp(200, {"chart": {"result": [{"meta": {"regularMarketPrice": 1.0552, "currency": "USD", "fullExchangeName": "CCY", "regularMarketTime": 1798770000}}]}})
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr("ai_app.web_research.httpx.get", fake_get_fx)
    qt_fx = eng.fetch_market_quote("EUR/USD")
    assert qt_fx["ok"] is True and qt_fx["symbol"] == "EURUSD=X" and qt_fx["price"] == 1.0552
