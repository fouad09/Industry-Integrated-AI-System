"""Data models shared by the macro workflow: news items and the macro agent's output."""

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, field_validator

# --- News --------------------------------------------------------------------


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


# --- Macro agent output ------------------------------------------------------

# 1 = sell, 2 = hold / neutral, 3 = buy
Score = Field(ge=1, le=3, description="1 sell, 2 hold, 3 buy")

MacroRegime = Literal[
    "growth_disinflation",  # Period of economic growth with disinflationary pressures
    "stagflation_risk",  # Period of stagnant growth with rising inflation
    "rate_hike_pressure",  # Period with pressure for central banks to raise interest rates
    "rate_cut_easing",  # Period with easing pressure and potential rate cuts
    "neutral_mixed",  # Period with neutral or mixed macroeconomic signals
]


class ETFRating(BaseModel):
    ticker: str = Field(description="Ticker symbol of the ETF")
    score: int = Score
    confidence: int = Field(
        ge=0, le=100, description="How strongly the cited news supports the score: 0 = no evidence, 100 = overwhelming evidence"
    )
    reasoning: str = Field(description="Reasoning behind the rating: at most 25 words, no item ids", max_length=300)


class MacroDraft(BaseModel):
    """What the macro agent returns."""

    macro_regime: MacroRegime = Field(description="Current macroeconomic regime")
    regime_reasoning: str = Field(
        description="Reasoning behind the macro regime: at most 50 words, no item ids (put them in cited_item_ids)",
        max_length=600,
    )
    etf_ratings: list[ETFRating] = Field(description="Exactly one rating per allowed ETF.")
    cited_item_ids: list[str] = Field(default_factory=list, description="List of cited news item IDs")


class MacroSignal(MacroDraft):
    as_of_cutoff: datetime = Field(description="The cutoff datetime for the signal")
