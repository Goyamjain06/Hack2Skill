"""News, filings and official releases from free public sources.

* Google News RSS (India edition) for company headlines
* yfinance ticker news
* NSE corporate announcements (best effort; NSE often blocks cloud IPs)
* RBI press-release RSS for macro/policy events

Every fetcher fails soft: on any error it logs and returns ``[]`` so the desk
keeps running on whatever evidence it has.
"""

from __future__ import annotations

import html
import logging
import re
from datetime import UTC, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import quote_plus, urlparse

from research_desk.data.store import make_doc_id
from research_desk.models import DocKind, Document

log = logging.getLogger(__name__)

IST = timezone(timedelta(hours=5, minutes=30))
_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")
USER_AGENT = "Mozilla/5.0 (research-desk hackathon project; educational use)"


def clean_html(text: str) -> str:
    """Strip tags and entities from an RSS summary."""
    return _WS.sub(" ", html.unescape(_TAG.sub(" ", text or ""))).strip()


def _norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", title.lower())[:90]


def dedupe(docs: list[Document]) -> list[Document]:
    """Drop repeated headlines (same normalised title), keeping the first."""
    seen: set[str] = set()
    out: list[Document] = []
    for d in docs:
        key = _norm_title(d.title)
        if key and key not in seen:
            seen.add(key)
            out.append(d)
    return out


def _parse_date(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(value, tz=UTC)
        if isinstance(value, str) and value[:4].isdigit():
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        for fmt in ("%d-%b-%Y %H:%M:%S", "%d-%b-%Y"):  # NSE announcement dates
            try:
                return datetime.strptime(str(value), fmt).replace(tzinfo=IST)
            except ValueError:
                continue
        return parsedate_to_datetime(str(value))
    except (ValueError, TypeError, OverflowError):
        return None


def fetch_google_news(query: str, ticker: str | None, max_items: int = 8) -> list[Document]:
    """Recent Google News RSS headlines for a query, as documents."""
    import feedparser

    url = f"https://news.google.com/rss/search?q={quote_plus(query + ' when:30d')}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        feed = feedparser.parse(url, agent=USER_AGENT)
    except Exception as exc:
        log.warning("Google News failed for %s: %s", query, exc)
        return []
    docs: list[Document] = []
    for entry in feed.get("entries", [])[:max_items]:
        raw_title = clean_html(entry.get("title", ""))
        source = (entry.get("source") or {}).get("title") or ""
        title = raw_title
        if source and raw_title.endswith(f" - {source}"):
            title = raw_title[: -len(source) - 3]
        link = entry.get("link", "")
        source_url = (entry.get("source") or {}).get("href", "")
        docs.append(
            Document(
                doc_id=make_doc_id(DocKind.NEWS, ticker, link or title),
                kind=DocKind.NEWS,
                source_name=source or urlparse(source_url).netloc or "Google News",
                title=title,
                text=title,
                ticker=ticker,
                url=source_url if source_url and not link else link,
                published=_parse_date(entry.get("published")),
            )
        )
    return docs


def fetch_yfinance_news(ticker: str, max_items: int = 6) -> list[Document]:
    """Recent Yahoo Finance headlines for a stock, as documents."""
    try:
        import yfinance as yf

        items = yf.Ticker(ticker).news or []
    except Exception as exc:
        log.warning("yfinance news failed for %s: %s", ticker, exc)
        return []
    docs: list[Document] = []
    for item in items[:max_items]:
        content = item.get("content", item)  # newer yfinance nests under "content"
        title = clean_html(content.get("title", ""))
        if not title:
            continue
        summary = clean_html(content.get("summary", "") or content.get("description", ""))
        provider = content.get("provider") or {}
        publisher = provider.get("displayName") if isinstance(provider, dict) else None
        url = (content.get("canonicalUrl") or {}).get("url") if isinstance(content.get("canonicalUrl"), dict) else None
        docs.append(
            Document(
                doc_id=make_doc_id(DocKind.NEWS, ticker, url or content.get("link", "") or title),
                kind=DocKind.NEWS,
                source_name=publisher or item.get("publisher") or "Yahoo Finance",
                title=title,
                text=summary or title,
                ticker=ticker,
                url=url or item.get("link", ""),
                published=_parse_date(content.get("pubDate") or item.get("providerPublishTime")),
            )
        )
    return docs


_NSE_STATE = {"blocked": False}


def fetch_nse_announcements(ticker: str, max_items: int = 5) -> list[Document]:
    """Corporate announcements from NSE. Frequently blocked outside India; fails soft.

    A simple circuit breaker stops retrying once NSE has refused a request, so a
    blocked host costs one short timeout instead of one per stock.
    """
    import requests

    if _NSE_STATE["blocked"]:
        return []
    symbol = ticker.replace(".NS", "")
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json", "Referer": "https://www.nseindia.com/"}
    try:
        with requests.Session() as s:
            s.get("https://www.nseindia.com", headers=headers, timeout=4)
            r = s.get(
                "https://www.nseindia.com/api/corporate-announcements",
                params={"index": "equities", "symbol": symbol},
                headers=headers,
                timeout=5,
            )
            r.raise_for_status()
            rows = r.json()
    except Exception as exc:
        _NSE_STATE["blocked"] = True
        log.info("NSE announcements unavailable (circuit open): %s", exc)
        return []
    docs: list[Document] = []
    for row in (rows if isinstance(rows, list) else [])[:max_items]:
        subject = clean_html(row.get("desc", ""))
        body = clean_html(row.get("attchmntText", ""))
        if not subject and not body:
            continue
        docs.append(
            Document(
                doc_id=make_doc_id(DocKind.FILING, ticker, f"{symbol}:{row.get('an_dt')}:{subject}"),
                kind=DocKind.FILING,
                source_name="NSE corporate announcements",
                title=f"{symbol} filing: {subject}",
                text=body or subject,
                ticker=ticker,
                url=row.get("attchmntFile", "") or "https://www.nseindia.com/companies-listing/corporate-filings-announcements",
                published=_parse_date(row.get("an_dt")),
            )
        )
    return docs


def fetch_rbi_press_releases(max_items: int = 10) -> list[Document]:
    """Latest RBI press releases from the official RSS feed, as documents."""
    import feedparser

    try:
        feed = feedparser.parse("https://www.rbi.org.in/pressreleases_rss.xml", agent=USER_AGENT)
    except Exception as exc:
        log.warning("RBI RSS failed: %s", exc)
        return []
    docs: list[Document] = []
    for entry in feed.get("entries", [])[:max_items]:
        title = clean_html(entry.get("title", ""))
        summary = clean_html(entry.get("summary", ""))[:600]
        link = entry.get("link", "")
        docs.append(
            Document(
                doc_id=make_doc_id(DocKind.OFFICIAL, None, link or title),
                kind=DocKind.OFFICIAL,
                source_name="Reserve Bank of India",
                title=title,
                text=summary or title,
                ticker=None,
                url=link or "https://www.rbi.org.in",
                published=_parse_date(entry.get("published")),
            )
        )
    return docs
