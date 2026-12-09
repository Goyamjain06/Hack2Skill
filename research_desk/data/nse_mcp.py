"""NSE's official MCP servers (Model Context Protocol), used as a second,
*official* source next to Yahoo Finance.

* ``cm-market``  — live snapshot (1-3 min delayed): official last price
* ``nse-bhavcopy`` — end-of-day archive: corporate actions (dividends, splits, bonus)

The desk uses them to (1) cross-check the Yahoo price against the exchange's
own number, and (2) add official corporate-action records as citable filings.

A tiny dependency-free MCP client (JSON-RPC over Streamable HTTP) is used so
the app does not depend on a particular MCP SDK version. Everything fails
soft: if NSE is unreachable the desk simply runs without these documents.

Self-test from a terminal:  python -m research_desk.data.nse_mcp INFY
"""

from __future__ import annotations

import json
import logging
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, date, datetime
from typing import Any

from research_desk.config import company_name
from research_desk.data.store import make_doc_id
from research_desk.models import DocKind, Document

log = logging.getLogger(__name__)

LIVE_URL = "https://mcp.nseindia.in/cmmkt/mcp"
BHAVCOPY_URL = "https://mcp.nseindia.in/bhavcopy/cm/mcp"
SOURCE = "NSE official MCP (National Stock Exchange of India)"
PROTOCOL = "2025-06-18"
_STATE = {"blocked": False}
_PRICE_KEYS = re.compile(r"^(last_?price|ltp|last_?traded_?price|lastprice|close_?price|close|price)$", re.I)


class MCPError(RuntimeError):
    pass


class MCPHttpClient:
    """Minimal MCP client: initialize, tools/list, tools/call over Streamable HTTP."""

    def __init__(self, url: str, timeout: float = 8.0) -> None:
        import requests

        self.url = url
        self.timeout = timeout
        self.http = requests.Session()
        self.session_id: str | None = None
        self._next_id = 0
        self._lock = threading.Lock()
        self.tools: dict[str, dict[str, Any]] = {}

    def _post(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": PROTOCOL,
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        r = self.http.post(self.url, json=payload, headers=headers, timeout=self.timeout)
        r.raise_for_status()
        self.session_id = r.headers.get("mcp-session-id", self.session_id)
        if "id" not in payload:  # notification
            return None
        if "text/event-stream" in r.headers.get("content-type", ""):
            for line in r.text.splitlines():
                if line.startswith("data:"):
                    msg = json.loads(line[5:].strip() or "{}")
                    if msg.get("id") == payload["id"]:
                        return msg
            raise MCPError("no matching response in event stream")
        return r.json()

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            self._next_id += 1
            rid = self._next_id
        msg = self._post({"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}})
        if not msg or "error" in msg:
            raise MCPError(str((msg or {}).get("error", "empty response")))
        return msg.get("result", {})

    def connect(self) -> MCPHttpClient:
        self.request(
            "initialize", {"protocolVersion": PROTOCOL, "capabilities": {}, "clientInfo": {"name": "signal-desk", "version": "0.1"}}
        )
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.tools = {t["name"]: t for t in self.request("tools/list").get("tools", [])}
        return self

    def call(self, name: str, symbol: str, **extra: Any) -> str:
        """Call a tool, mapping ``symbol`` onto whatever the tool's schema calls it."""
        schema = (self.tools.get(name) or {}).get("inputSchema") or {}
        props = schema.get("properties") or {}
        key = next((k for k in props if "symbol" in k.lower()), None) or next(iter(schema.get("required") or []), "symbol")
        args = {key: symbol, **{k: v for k, v in extra.items() if k in props}}
        result = self.request("tools/call", {"name": name, "arguments": args})
        if result.get("isError"):
            raise MCPError(f"{name} returned an error")
        return "\n".join(c.get("text", "") for c in result.get("content", []) if c.get("type") == "text").strip()


def _flatten(obj: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(_flatten(v, f"{prefix}{k}." if isinstance(v, (dict, list)) else f"{prefix}{k}"))
    elif isinstance(obj, list) and obj:
        out.update(_flatten(obj[0], prefix))
    else:
        out[prefix.rstrip(".")] = obj
    return out


def extract_price(text: str) -> float | None:
    """Find the last-traded price in a tool's (usually JSON) answer."""
    try:
        flat = _flatten(json.loads(text))
    except (json.JSONDecodeError, TypeError):
        m = re.search(r"(?:last\s*price|ltp|last\s*traded\s*price)\D{0,12}([\d,]+\.?\d*)", text, re.I)
        return float(m.group(1).replace(",", "")) if m else None
    for key in sorted(flat, key=lambda k: (k.count("."), len(k))):
        if _PRICE_KEYS.match(key.split(".")[-1]):
            try:
                value = float(str(flat[key]).replace(",", ""))
            except ValueError:
                continue
            if value > 0:
                return value
    return None


def price_check_document(ticker: str, nse_price: float, yahoo_price: float) -> Document:
    sym = ticker.replace(".NS", "")
    diff = nse_price / yahoo_price - 1 if yahoo_price else 0.0
    verdict = "consistent" if abs(diff) <= 0.03 else "NOT consistent (prices may have moved since the last close)"
    text = (
        f"{sym} official NSE price is INR {nse_price:,.2f}.\n"
        f"{sym} price cross-check: NSE official INR {nse_price:,.2f} versus Yahoo Finance last close INR {yahoo_price:,.2f} "
        f"({diff * 100:+.2f}%), {verdict}."
    )
    return Document(
        doc_id=make_doc_id(DocKind.OFFICIAL, ticker, f"nse-mcp-quote:{sym}:{nse_price}"),
        kind=DocKind.OFFICIAL,
        source_name=SOURCE,
        title=f"{company_name(ticker)}: official NSE price cross-check",
        text=text,
        ticker=ticker,
        url="https://www.nseindia.com/nse-mcp",
    )


def corporate_actions_document(ticker: str, text: str, window_days: int = 45, today: date | None = None) -> Document | None:
    """Recent or upcoming corporate actions (ex-date within ``window_days``) as a citable filing.

    NSE returns the full multi-year history (under ``actions``); only actions
    close to today matter for a 4-week forecast, so older ones are dropped.
    """
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict):
        rows = next((data[k] for k in ("actions", "data", "corporateActions", "results") if isinstance(data.get(k), list)), [])
    else:
        rows = []
    today = today or date.today()
    recent: list[tuple[date, str]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        purpose = row.get("purpose") or row.get("subject") or row.get("action") or row.get("PURPOSE")
        raw_date = str(row.get("exDate") or row.get("ex_date") or row.get("EX_DATE") or row.get("date") or "")[:10]
        try:
            ex = date.fromisoformat(raw_date)
        except ValueError:
            continue
        if purpose and abs((ex - today).days) <= window_days:
            recent.append((ex, str(purpose).strip()))
    if not recent:
        return None
    sym = ticker.replace(".NS", "")
    recent.sort(reverse=True)
    lines = [
        f"{sym} corporate action: {purpose} (ex-date {ex.isoformat()}{', upcoming' if ex >= today else ''})." for ex, purpose in recent[:3]
    ]
    return Document(
        doc_id=make_doc_id(DocKind.FILING, ticker, f"nse-mcp-ca:{sym}:{lines[0]}"),
        kind=DocKind.FILING,
        source_name=SOURCE,
        title=f"{company_name(ticker)}: recent corporate actions (NSE)",
        text="\n".join(lines),
        ticker=ticker,
        url="https://www.nseindia.com/nse-mcp",
        published=datetime.combine(recent[0][0], datetime.min.time(), tzinfo=UTC),
    )


def _run_per_ticker(client: MCPHttpClient, tool: str, tickers: list[str], deadline: float) -> dict[str, str]:
    """Call ``tool`` for each ticker in parallel, within a time budget; give up after 2 failures."""
    results: dict[str, str] = {}
    failures = 0
    pool = ThreadPoolExecutor(max_workers=4)
    try:
        futures = {pool.submit(client.call, tool, t.replace(".NS", "")): t for t in tickers}
        for fut in as_completed(futures, timeout=max(deadline - time.monotonic(), 0.1)):
            try:
                results[futures[fut]] = fut.result()
            except Exception as exc:
                failures += 1
                log.info("NSE MCP %s failed for %s: %s", tool, futures[fut], exc)
                if failures >= 2:
                    break
    except TimeoutError:
        log.info("NSE MCP %s: time budget reached with %d/%d answers", tool, len(results), len(tickers))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return results


def fetch_official_documents(features: dict[str, dict], timeout: float = 6.0, budget_s: float = 20.0) -> tuple[list[Document], list[str]]:
    """Official price cross-checks and corporate actions for every ticker; fails soft and fast."""
    if _STATE["blocked"]:
        return [], ["NSE MCP skipped (unreachable earlier in this session)"]
    deadline = time.monotonic() + budget_s
    docs: list[Document] = []
    errors: list[str] = []
    tickers = list(features)
    try:
        live = MCPHttpClient(LIVE_URL, timeout).connect()
        quote_tool = next((n for n in ("cm_get_stock_quote", "get_stock_quote") if n in live.tools), None)
        if quote_tool:
            for ticker, text in _run_per_ticker(live, quote_tool, tickers, deadline).items():
                price = extract_price(text)
                if price and features[ticker].get("last_price"):
                    docs.append(price_check_document(ticker, price, float(features[ticker]["last_price"])))
    except Exception as exc:
        _STATE["blocked"] = True
        log.info("NSE MCP live server unavailable: %s", exc)
        return docs, [f"NSE MCP unavailable: {exc}"]
    if time.monotonic() >= deadline:
        return docs, errors + ["NSE MCP time budget used up before corporate actions"]
    try:
        eod = MCPHttpClient(BHAVCOPY_URL, timeout).connect()
        if "get_corporate_actions" in eod.tools:
            for ticker, text in _run_per_ticker(eod, "get_corporate_actions", tickers, deadline).items():
                doc = corporate_actions_document(ticker, text)
                if doc:
                    docs.append(doc)
    except Exception as exc:
        errors.append(f"NSE MCP bhavcopy server unavailable: {exc}")
    return docs, errors


if __name__ == "__main__":  # manual connectivity check
    symbol = (sys.argv[1] if len(sys.argv) > 1 else "INFY").upper()
    client = MCPHttpClient(LIVE_URL).connect()
    print("live tools:", sorted(client.tools))
    answer = client.call("cm_get_stock_quote", symbol)
    print(answer[:800])
    print("parsed price:", extract_price(answer))
    eod_client = MCPHttpClient(BHAVCOPY_URL).connect()
    print("bhavcopy tools:", sorted(eod_client.tools))
    print(eod_client.call("get_corporate_actions", symbol)[:800])
