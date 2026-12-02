"""News collection for the macro agent: Fed press releases/RSS and FRED.

Items are written to the Parquet store (macro/news/store.py). Two modes:

* ``collect_history(start, end)`` - long history for backtesting (Fed press-release archive
  and FRED, see ``macro/config.py``).
* ``collect_live(lookback_days)`` - short, cheap refresh for production (Fed RSS + latest FRED).

Point-in-time rule: ``published_at`` is when the information became public. Items without a
reliable publication date are dropped rather than stamped with "now", so backtests never see
information early and item ids stay stable across runs.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import logging
import os
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import requests
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from macro.config import NEWS_CONFIG, FredSeries
from macro.news.store import NewsStore
from macro.schemas import NewsItem
from paths import NEWS_STORE

load_dotenv()
log = logging.getLogger(__name__)

# User agent and timezone
USER_AGENT = "CapstoneETFBot/1.0"
ET_ZONE = ZoneInfo("America/New_York")

# Keywords, RSS sources and FRED series come from macro/config.py
_CONFIG = NEWS_CONFIG
ETF_KEYWORDS: dict[str, list[str]] = _CONFIG.etf_keywords
THEME_KEYWORDS: dict[str, list[str]] = _CONFIG.theme_keywords
RSS_SOURCES: list[tuple[str, str]] = [(s.url, s.name) for s in _CONFIG.rss_sources]
FRED_SERIES: list[FredSeries] = _CONFIG.fred_series
FRED_OBS_URL = "https://api.stlouisfed.org/fred/series/observations"
FED_PRESS_JSON = "https://www.federalreserve.gov/json/ne-press.json"
FED_BASE_URL = "https://www.federalreserve.gov"


# ----------------------------------------------------------------------------- helpers

def _utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=3, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504), allowed_methods=("GET",))
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.headers["User-Agent"] = USER_AGENT
    return s


def _clean_text(raw: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", raw or ""))).strip()


def _canonical_url(url: str | None) -> str | None:
    """Normalise a URL so the same article from different feeds yields the same id."""
    if not url:
        return None
    parts = urlsplit(url.strip())
    if not parts.netloc:
        return None
    return f"https://{parts.netloc.lower()}{parts.path.rstrip('/')}"


def make_item_id(source: str, published_at: datetime, title: str, url: str | None = None) -> str:
    """Stable item id: based on the canonical URL when available, else source + date + title."""
    canon = _canonical_url(url)
    if canon:
        raw = f"url|{canon}"
    else:
        raw = f"{source}|{_utc(published_at).isoformat()}|{title.strip().lower()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def tag_text(title: str, summary: str) -> tuple[list[str], list[str]]:
    """Tag the text with relevant ETFs and themes based on keywords."""
    blob = f"{title} {summary}".lower()
    etfs = [t for t, kws in ETF_KEYWORDS.items() if any(k in blob for k in kws)]
    themes = [th for th, kws in THEME_KEYWORDS.items() if any(k in blob for k in kws)]
    return etfs, themes


def _parse_rss_date(raw_date: str | None) -> datetime | None:
    """Parse an RSS date into UTC; returns None if missing/unparseable (never 'now')."""
    if not raw_date:
        return None
    try:
        return _utc(parsedate_to_datetime(raw_date))
    except (TypeError, ValueError):
        return None


def _in_range(dt: datetime, start: datetime | None, end: datetime | None) -> bool:
    return (start is None or dt >= start) and (end is None or dt <= end)


# ----------------------------------------------------------------------------- fetchers

def fetch_rss_items(
    url: str,
    source_name: str,
    timeout: float = 10.0,
    session: requests.Session | None = None,
) -> list[NewsItem]:
    """Fetch RSS feed items (only the feed's recent window; RSS has no history)."""
    resp = (session or _session()).get(url, timeout=timeout)
    resp.raise_for_status()
    root = ET.fromstring(resp.content)

    items: list[NewsItem] = []
    for elem in root.findall(".//item"):
        title = _clean_text(elem.findtext("title") or "")
        pub_dt = _parse_rss_date(elem.findtext("pubDate") or elem.findtext("date"))
        if not title or pub_dt is None:
            continue
        summary = _clean_text(elem.findtext("description") or "")
        link = (elem.findtext("link") or "").strip() or None
        etfs, themes = tag_text(title, summary)
        items.append(
            NewsItem(
                item_id=make_item_id(source_name, pub_dt, title, link),
                source=source_name,
                published_at=pub_dt,
                title=title,
                summary=summary,
                url=link,
                matched_etfs=etfs,
                themes=themes,
            )
        )
    return items


def fetch_fed_press_history(
    start: datetime | None = None,
    end: datetime | None = None,
    categories: tuple[str, ...] = ("Monetary Policy",),
    timeout: float = 60.0,
    session: requests.Session | None = None,
) -> list[NewsItem]:
    """Fed press-release archive (back to 2016) from the Board's own JSON index."""
    start = _utc(start) if start else None
    end = _utc(end) if end else None
    resp = (session or _session()).get(FED_PRESS_JSON, timeout=timeout)
    resp.raise_for_status()
    # The file starts with a UTF-8 BOM
    records = json.loads(resp.content.decode("utf-8-sig"))

    items: list[NewsItem] = []
    for rec in records:
        if rec.get("pt") not in categories or not rec.get("d") or not rec.get("t"):
            continue
        try:
            local = datetime.strptime(rec["d"], "%m/%d/%Y %I:%M:%S %p").replace(tzinfo=ET_ZONE)
        except ValueError:
            continue
        pub_dt = local.astimezone(timezone.utc)
        if not _in_range(pub_dt, start, end):
            continue
        title = _clean_text(rec["t"])
        link = f"{FED_BASE_URL}{rec['l']}" if rec.get("l") else None
        etfs, themes = tag_text(title, "")
        items.append(
            NewsItem(
                item_id=make_item_id("Fed_Monetary", pub_dt, title, link),
                source="Fed_Monetary",
                published_at=pub_dt,
                title=title,
                summary=rec.get("pt", ""),
                url=link,
                matched_etfs=etfs,
                themes=themes or ["monetary_policy"],
            )
        )
    return items


def _fred_observations(series_id: str, params: dict, session: requests.Session | None) -> list[dict] | None:
    key = os.getenv("FRED_API_KEY")
    if not key:
        log.warning("FRED_API_KEY not set; skipping FRED %s", series_id)
        return None
    resp = (session or _session()).get(
        FRED_OBS_URL,
        params={"series_id": series_id, "api_key": key, "file_type": "json", **params},
        timeout=30.0,
    )
    resp.raise_for_status()
    return resp.json().get("observations", [])


def _to_float(val: str | None) -> float | None:
    try:
        return float(val) if val not in (None, "", ".") else None
    except ValueError:
        return None


def _fred_item(series: FredSeries, pub_dt: datetime, obs_date: str, title: str, summary: str) -> NewsItem:
    # Explicit config mapping (not keyword matching) decides which ETFs a series is relevant to
    etfs = [e for e in series.etfs if e in ETF_KEYWORDS]
    return NewsItem(
        # Same value can recur across periods, so the id keys on the observation date
        item_id=make_item_id(f"FRED:{series.series_id}", pub_dt, f"{title}|{obs_date}"),
        source=f"FRED:{series.series_id}",
        published_at=pub_dt,
        title=title,
        summary=summary,
        url=f"https://fred.stlouisfed.org/series/{series.series_id}",
        matched_etfs=etfs,
        themes=list(series.themes),
    )


def _fred_release_items(
    series: FredSeries, start: datetime | None, end: datetime | None, session: requests.Session | None
) -> list[NewsItem]:
    """One item per release, stamped with the *initial release* date (ALFRED vintages).

    The observation date would leak: Q3 GDP is observed on 09-30 but first published weeks
    later. ``output_type=4`` returns the first-release value and the date it first became
    public (``realtime_start``), which is what a backtest may legitimately use.
    """
    params: dict[str, str | int] = {
        "output_type": 4,
        "realtime_start": "1776-07-04",
        "realtime_end": "9999-12-31",
    }
    if start:
        # Initial releases lag their observation date by at most a few months; the extra
        # history provides the "prior value" for the first releases in range
        params["observation_start"] = (start - timedelta(days=200)).date().isoformat()
    rows = _fred_observations(series.series_id, params, session)

    parsed = sorted(
        (r["date"], r["value"], r["realtime_start"])
        for r in rows or []
        if _to_float(r.get("value")) is not None and r.get("date") and r.get("realtime_start")
    )

    items: list[NewsItem] = []
    prev_val: float | None = None
    for obs_date, val, released in parsed:
        cur = float(val)
        # End of release day: conservative, as the intraday release time is unknown
        pub_dt = datetime.fromisoformat(f"{released}T23:59:59+00:00")
        summary = f"{series.label} for {obs_date}: {val}"
        if prev_val is not None:
            summary += f" (prior {prev_val:g}, change {cur - prev_val:+.4g})"
        prev_val = cur
        if _in_range(pub_dt, start, end):
            title = f"FRED {series.label} ({series.series_id}): {val}"
            items.append(_fred_item(series, pub_dt, obs_date, title, summary))
    return items


def _fred_daily_digest_items(
    series: FredSeries, start: datetime | None, end: datetime | None, session: requests.Session | None
) -> list[NewsItem]:
    """One item per *completed* week for daily series (yields, prices, spreads).

    These series have no vintage history, and one item per day would flood the prompt. FRED
    posts a day's value by the next day, so a week is stamped at the end of the day after its
    last observation (conservative).
    """
    first = (start or datetime.now(timezone.utc) - timedelta(days=60)) - timedelta(days=14)
    params: dict[str, str] = {"observation_start": first.date().isoformat()}
    if end:
        params["observation_end"] = end.date().isoformat()
    rows = _fred_observations(series.series_id, params, session)

    weekly_close: dict[tuple[int, int], tuple[datetime, float]] = {}
    for r in sorted(rows or [], key=lambda r: r["date"]):
        val = _to_float(r.get("value"))
        if val is None:
            continue
        d = datetime.fromisoformat(r["date"]).replace(tzinfo=timezone.utc)
        iso = d.isocalendar()
        weekly_close[(iso.year, iso.week)] = (d, val)  # later days overwrite earlier ones

    today = datetime.now(timezone.utc).date()
    items: list[NewsItem] = []
    prev: float | None = None
    for _, (d, val) in sorted(weekly_close.items()):
        week_end = d.date() + timedelta(days=6 - d.weekday())
        change = None if prev is None else val - prev
        pct = None if not prev else (val / prev - 1) * 100
        prev = val
        if week_end >= today:
            continue  # partial week
        pub_dt = datetime.combine(d.date() + timedelta(days=1), datetime.max.time(), tzinfo=timezone.utc)
        pub_dt = pub_dt.replace(microsecond=0)
        if not _in_range(pub_dt, start, end):
            continue
        day = d.date().isoformat()
        title = f"FRED {series.label} ({series.series_id}) week ending {day}: {val:g}"
        summary = f"{series.label} last value of the week ({day}): {val:g}"
        if change is not None:
            summary += f", {change:+.4g}"
            if pct is not None:
                summary += f" ({pct:+.2f}%)"
            summary += " vs prior week"
        items.append(_fred_item(series, pub_dt, day, title, summary))
    return items


def fetch_fred_series_items(
    series: FredSeries,
    start: datetime | None = None,
    end: datetime | None = None,
    session: requests.Session | None = None,
) -> list[NewsItem]:
    """Fetch one configured FRED series as point-in-time news items (see the two helpers)."""
    start = _utc(start) if start else None
    end = _utc(end) if end else None
    fetch = _fred_release_items if series.mode == "release" else _fred_daily_digest_items
    return fetch(series, start, end, session)


# ----------------------------------------------------------------------------- collectors

def _safe(name: str, fn, *args, **kwargs) -> list[NewsItem]:
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        # Log only the type/status: request errors embed the URL (and FRED api_key)
        status = getattr(getattr(exc, "response", None), "status_code", "")
        log.warning("Could not fetch %s: %s %s", name, type(exc).__name__, status)
        return []


def _collect_rss(session: requests.Session) -> list[NewsItem]:
    out: list[NewsItem] = []
    for url, name in RSS_SOURCES:
        out.extend(_safe(name, fetch_rss_items, url, name, session=session))
    return out


def _collect_fred(start: datetime | None, end: datetime | None, session: requests.Session) -> list[NewsItem]:
    out: list[NewsItem] = []
    for series in FRED_SERIES:
        out.extend(_safe(f"FRED {series.series_id}", fetch_fred_series_items, series, start, end, session))
    return out


def collect_live(lookback_days: int = 7, now: datetime | None = None) -> list[NewsItem]:
    """Short history for production: recent Fed RSS items and the latest FRED releases/digests."""
    now = _utc(now) if now else datetime.now(timezone.utc)
    start = now - timedelta(days=lookback_days)
    session = _session()

    items = _collect_rss(session) + _collect_fred(start, now, session)
    return [i for i in items if _in_range(i.published_at, start, now)]


def collect_history(start: datetime, end: datetime | None = None) -> list[NewsItem]:
    """Long history for backtesting over [start, end] (end defaults to now).

    Fed archive and FRED cover the full range (FRED credit-spread series only go back to
    late 2023 because of ICE licensing).
    """
    start = _utc(start)
    end = _utc(end) if end else datetime.now(timezone.utc)
    session = _session()

    items = _safe("Fed archive", fetch_fed_press_history, start, end, session=session)
    items.extend(_collect_fred(start, end, session))
    items.extend(i for i in _collect_rss(session) if _in_range(i.published_at, start, end))
    return items


def filter_point_in_time(
    items: list[NewsItem],
    cutoff_utc: datetime,
    lookback_days: int = 14,
    max_items: int = 25,
) -> list[NewsItem]:
    """Items published within [cutoff - lookback_days, cutoff], newest first, at most max_items."""
    cutoff = _utc(cutoff_utc)
    earliest = cutoff - timedelta(days=lookback_days)
    unique_by_id = {i.item_id: i for i in items if earliest <= i.published_at <= cutoff}
    ordered = sorted(unique_by_id.values(), key=lambda x: x.published_at, reverse=True)
    return ordered[:max_items]


# ----------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Collect macro news into the Parquet store.")
    p.add_argument("--store", default=str(NEWS_STORE))
    sub = p.add_subparsers(dest="mode", required=True)
    live = sub.add_parser("live", help="short refresh for production")
    live.add_argument("--lookback-days", type=int, default=7)
    hist = sub.add_parser("history", help="long backfill for backtesting")
    hist.add_argument("--start", required=True, help="YYYY-MM-DD (UTC)")
    hist.add_argument("--end", help="YYYY-MM-DD (UTC), default now")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.mode == "live":
        items = collect_live(args.lookback_days)
    else:
        parse = lambda s: datetime.fromisoformat(s).replace(tzinfo=timezone.utc)
        items = collect_history(parse(args.start), parse(args.end) if args.end else None)
    added = NewsStore(args.store).upsert(items)
    print(f"Fetched {len(items)} items, {added} new -> {args.store}")


if __name__ == "__main__":
    main()

