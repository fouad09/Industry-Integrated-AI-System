from pydantic import BaseModel, Field, field_validator
from datetime import datetime, timezone


class NewsItem(BaseModel):
    item_id: str
    source: str
    published_at: datetime
    title: str
    summary: str = ""
    url: str | None = None
    matched_etfs: list[str] = Field(default_factory=list)
    themes: list[str] = Field(default_factory=list)
    # When we collected the item; published_at is the point-in-time field for backtests.
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("published_at", "ingested_at")
    @classmethod
    def ensure_utc(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            return v.replace(tzinfo=timezone.utc)
        return v.astimezone(timezone.utc)