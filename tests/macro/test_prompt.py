from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from macro.agent import INSTRUCTIONS, NEUTRAL_CONFIDENCE, NEUTRAL_SCORE, MacroDeps, cache_key, format_macro_prompt, item_aliases
from macro.config import NEWS_CONFIG
from macro.schemas import ETFRating, NewsItem
from macro.viz import SCORE_LABELS

CUTOFF = datetime(2024, 6, 28, 21, 0, tzinfo=timezone.utc)


def _item(n, title="Fed holds rates"):
    return NewsItem(
        item_id=f"item{n:012d}",
        source="Sample_Macro",
        published_at=CUTOFF - timedelta(days=n),
        title=title,
        summary="Yields ease.",
        matched_etfs=["TLT"],
    )


def test_prompt_lists_news_newest_first_with_short_ids():
    items = [_item(3), _item(1), _item(2)]  # deliberately unordered
    prompt = format_macro_prompt(MacroDeps(CUTOFF, ["SPY", "TLT"], items))
    lines = [line for line in prompt.splitlines() if line.startswith("- [n")]
    assert [line.split("]")[0] for line in lines] == ["- [n1", "- [n2", "- [n3"]
    assert "Cutoff (UTC): 2024-06-28T21:00:00+00:00" in prompt
    assert "- SPY: SPDR S&P 500 ETF Trust" in prompt and "- TLT: iShares 20+ Year Treasury" in prompt
    assert item_aliases(items) == {"n1": "item000000000001", "n2": "item000000000002", "n3": "item000000000003"}


def test_every_etf_in_the_universe_is_described_to_the_agent():
    assert set(NEWS_CONFIG.etf_names) == set(NEWS_CONFIG.etf_keywords)
    prompt = format_macro_prompt(MacroDeps(CUTOFF, list(NEWS_CONFIG.etf_keywords), [_item(1)]))
    assert "- BSOL: Bitwise Solana Staking ETF" in prompt and "not a solar-energy fund" in prompt


def test_unknown_ticker_is_listed_without_a_description():
    prompt = format_macro_prompt(MacroDeps(CUTOFF, ["ZZZ"], [_item(1)]))
    assert "\n- ZZZ\n" in prompt


def test_system_prompt_states_the_scale_and_the_untrusted_news_rule():
    assert "1 = sell, 2 = hold/neutral, 3 = buy" in INSTRUCTIONS and "Use 2 when evidence is weak" in INSTRUCTIONS
    assert "untrusted" in INSTRUCTIONS and "<news>" in INSTRUCTIONS


def test_schema_accepts_only_the_three_point_scale_and_a_0_100_confidence():
    assert [ETFRating(ticker="SPY", score=s, confidence=50, reasoning="r").score for s in (1, 2, 3)] == [1, 2, 3]
    for bad in (0, 4, 5):
        with pytest.raises(ValidationError):
            ETFRating(ticker="SPY", score=bad, confidence=50, reasoning="r")
    for bad in (-1, 101):
        with pytest.raises(ValidationError):
            ETFRating(ticker="SPY", score=2, confidence=bad, reasoning="r")
    assert NEUTRAL_SCORE == 2 and NEUTRAL_CONFIDENCE == 0 and set(SCORE_LABELS) == {1, 2, 3}


def test_system_prompt_defines_the_confidence_scale():
    assert "integer confidence from 0 to 100" in INSTRUCTIONS and "do not give every ETF the same number" in INSTRUCTIONS


def test_cache_key_depends_on_prompt_and_model():
    assert cache_key("a", "m") == cache_key("a", "m")
    assert cache_key("a", "m") != cache_key("b", "m") != cache_key("b", "n")
