from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

# 1 = strong sell, 2 = sell, 3 = hold / neutral, 4 = buy, 5 = strong buy
Score = Field(ge=1, le=5, description="1 strong sell, 2 sell, 3 hold, 4 buy, 5 strong buy")

MacroRegime = Literal[
    "growth_disinflation",
    "stagflation_risk",
    "rate_hike_pressure",
    "rate_cut_easing",
    "neutral_mixed",
]


class ETFRating(BaseModel):
    ticker: str = Field(description="Ticker symbol of the ETF")
    score: int = Score
    reasoning: str = Field(description="Reasoning behind the rating: at most 25 words, no item ids", max_length=300)


# --- Macro agent -------------------------------------------------------------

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
