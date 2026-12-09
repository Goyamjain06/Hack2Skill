"""NSE official MCP client: protocol handling and parsing (no network)."""

import json

import pytest

from research_desk.agents.guard import ManipulationGuard
from research_desk.data import nse_mcp
from research_desk.models import Status


class FakeResponse:
    def __init__(self, payload, sse=False, session_id="abc"):
        self.status_code = 200
        body = json.dumps(payload)
        self.text = f"event: message\ndata: {body}\n\n" if sse else body
        self.headers = {"content-type": "text/event-stream" if sse else "application/json", "mcp-session-id": session_id}
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class FakeServer:
    """Answers initialize, tools/list and tools/call like the NSE live server."""

    def __init__(self):
        self.calls = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append((json, headers))
        method, rid = json.get("method"), json.get("id")
        if rid is None:
            return FakeResponse({})
        if method == "initialize":
            return FakeResponse({"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": nse_mcp.PROTOCOL}}, sse=True)
        if method == "tools/list":
            tools = [{"name": "cm_get_stock_quote", "inputSchema": {"properties": {"tradingSymbol": {"type": "string"}}}}]
            return FakeResponse({"jsonrpc": "2.0", "id": rid, "result": {"tools": tools}})
        args = json["params"]["arguments"]
        quote = {"data": [{"symbol": args["tradingSymbol"], "lastPrice": "1,652.40", "change": -3.1}]}
        content = [{"type": "text", "text": __import__("json").dumps(quote)}]
        return FakeResponse({"jsonrpc": "2.0", "id": rid, "result": {"content": content}}, sse=True)


def test_client_handshake_schema_mapping_and_sse(monkeypatch):
    server = FakeServer()
    client = nse_mcp.MCPHttpClient("https://example.test/mcp")
    monkeypatch.setattr(client, "http", server)
    client.connect()
    text = client.call("cm_get_stock_quote", "INFY")
    assert nse_mcp.extract_price(text) == pytest.approx(1652.40)
    sent_args = server.calls[-1][0]["params"]["arguments"]
    assert sent_args == {"tradingSymbol": "INFY"}  # symbol mapped onto the tool's own parameter name
    assert server.calls[-1][1]["Mcp-Session-Id"] == "abc"


@pytest.mark.parametrize(
    "text, price",
    [
        ('{"lastPrice": 101.5}', 101.5),
        ('{"priceInfo": {"lastPrice": "2,500.00", "open": 2400}}', 2500.0),
        ('[{"ltp": 99.9}]', 99.9),
        ("Last traded price: 1,234.50 INR", 1234.5),
        ('{"message": "no data"}', None),
    ],
)
def test_extract_price_variants(text, price):
    assert nse_mcp.extract_price(text) == (pytest.approx(price) if price else None)


def test_price_check_document_is_official_and_accepted():
    doc = nse_mcp.price_check_document("INFY.NS", 1652.4, 1650.0)
    assert "consistent" in doc.text
    verdict = ManipulationGuard().review([doc])[doc.doc_id]
    assert verdict.status is Status.ACCEPTED and verdict.credibility >= 0.9


def test_corporate_actions_parsing():
    text = json.dumps({"data": [{"purpose": "Interim Dividend - Rs 21 Per Share", "exDate": "2026-10-17"}]})
    doc = nse_mcp.corporate_actions_document("INFY.NS", text)
    assert doc is not None and "Interim Dividend" in doc.text
    assert nse_mcp.corporate_actions_document("INFY.NS", "{}") is None


def test_per_ticker_calls_stop_after_repeated_failures_and_respect_budget():
    import time

    class Flaky:
        def __init__(self):
            self.n = 0

        def call(self, tool, symbol):
            self.n += 1
            if symbol in ("BAD1", "BAD2", "BAD3"):
                raise RuntimeError("boom")
            if symbol == "SLOW":
                time.sleep(2)
            return f"{symbol} ok"

    start = time.monotonic()
    out = nse_mcp._run_per_ticker(Flaky(), "t", ["INFY.NS", "SLOW.NS"], deadline=time.monotonic() + 0.5)
    assert out == {"INFY.NS": "INFY ok"} and time.monotonic() - start < 1.5
    out = nse_mcp._run_per_ticker(Flaky(), "t", ["BAD1.NS", "BAD2.NS", "BAD3.NS"], deadline=time.monotonic() + 5)
    assert out == {}
