"""Parquet-backed news store, partitioned by month of ``published_at``.

Layout: ``<root>/YYYY-MM.parquet``. Upserts are idempotent (dedup on ``item_id``), so the
same store serves long backtest backfills and short live refreshes. Reads only open the
monthly files overlapping the requested window.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from macro.schemas import NewsItem
from paths import NEWS_STORE

DEFAULT_ROOT = NEWS_STORE
_LIST_COLS = ("matched_etfs", "themes")


def _utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _month_keys(start: datetime, end: datetime) -> list[str]:
    keys, y, m = [], start.year, start.month
    while (y, m) <= (end.year, end.month):
        keys.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return keys


def _to_frame(items: list[NewsItem]) -> pd.DataFrame:
    df = pd.DataFrame([i.model_dump() for i in items])
    for col in ("published_at", "ingested_at"):
        df[col] = pd.to_datetime(df[col], utc=True)
    return df


class NewsStore:
    def __init__(self, root: str | os.PathLike = DEFAULT_ROOT):
        self.root = Path(root)

    def _path(self, month_key: str) -> Path:
        return self.root / f"{month_key}.parquet"

    def upsert(self, items: list[NewsItem]) -> int:
        """Insert new items; existing item_ids are kept as-is. Returns the number of new rows."""
        if not items:
            return 0
        self.root.mkdir(parents=True, exist_ok=True)
        df = _to_frame(items)
        df["_month"] = df["published_at"].dt.strftime("%Y-%m")

        added = 0
        for month_key, part in df.groupby("_month"):
            part = part.drop(columns="_month").drop_duplicates("item_id")
            path = self._path(month_key)
            if path.exists():
                existing = pd.read_parquet(path)
                part = part[~part["item_id"].isin(existing["item_id"])]
                if part.empty:
                    continue
                merged = pd.concat([existing, part], ignore_index=True)
            else:
                merged = part
            added += len(part)
            merged = merged.sort_values("published_at", ascending=False, kind="stable")
            tmp = path.with_suffix(".parquet.tmp")
            merged.to_parquet(tmp, index=False)
            tmp.replace(path)  # atomic: readers never see a half-written file
        return added

    def load(
        self,
        start: datetime | None = None,
        end: datetime | None = None,
        sources: list[str] | None = None,
    ) -> pd.DataFrame:
        """Load rows with ``start <= published_at <= end`` (both inclusive, UTC)."""
        files = sorted(self.root.glob("????-??.parquet")) if self.root.exists() else []
        if start is not None or end is not None:
            lo = _utc(start) if start else datetime(1970, 1, 1, tzinfo=timezone.utc)
            hi = _utc(end) if end else datetime.now(timezone.utc)
            wanted = set(_month_keys(lo, hi))
            files = [f for f in files if f.stem in wanted]

        frames = [pd.read_parquet(f) for f in files]
        if not frames:
            return pd.DataFrame(columns=list(NewsItem.model_fields))
        df = pd.concat(frames, ignore_index=True)
        if start is not None:
            df = df[df["published_at"] >= _utc(start)]
        if end is not None:
            df = df[df["published_at"] <= _utc(end)]
        if sources:
            df = df[df["source"].isin(sources)]
        return df.sort_values("published_at", ascending=False).reset_index(drop=True)

    def load_recent(self, days: int = 14, now: datetime | None = None, **kwargs) -> pd.DataFrame:
        """Short-history view for live use."""
        now = _utc(now) if now else datetime.now(timezone.utc)
        return self.load(start=now - timedelta(days=days), end=now, **kwargs)

    def load_items(self, *args, **kwargs) -> list[NewsItem]:
        return frame_to_items(self.load(*args, **kwargs))

    def prune(self, before: datetime) -> int:
        """Delete monthly files entirely older than ``before``. Returns files removed."""
        cutoff_key = _utc(before).strftime("%Y-%m")
        removed = 0
        for f in self.root.glob("????-??.parquet"):
            if f.stem < cutoff_key:
                f.unlink()
                removed += 1
        return removed


def frame_to_items(df: pd.DataFrame) -> list[NewsItem]:
    items = []
    for rec in df.to_dict(orient="records"):
        for col in _LIST_COLS:
            rec[col] = list(rec[col]) if rec.get(col) is not None else []
        if pd.isna(rec.get("url")):
            rec["url"] = None
        items.append(NewsItem.model_validate(rec))
    return items
