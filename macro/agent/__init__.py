"""The macro agent: prompt (prompt.py), agent + runners (agent.py), result cache (cache.py)."""

from macro.agent.agent import (
    NEUTRAL_CONFIDENCE,
    NEUTRAL_SCORE,
    MacroRun,
    agenerate_macro_signal,
    agenerate_signal_from_store,
    agenerate_signals_for_cutoffs,
    default_allowed_etfs,
    generate_macro_signal,
    get_macro_agent,
    load_window_items,
    macro_fallback,
    offline_macro_model,
    resolve_model,
)
from macro.agent.cache import cache_key
from macro.agent.prompt import INSTRUCTIONS, SCORE_SCALE, WINDOW, MacroDeps, format_macro_prompt, item_aliases, ordered

__all__ = [
    "INSTRUCTIONS", "NEUTRAL_CONFIDENCE", "NEUTRAL_SCORE", "SCORE_SCALE", "WINDOW", "MacroDeps", "MacroRun", "agenerate_macro_signal",
    "agenerate_signal_from_store", "agenerate_signals_for_cutoffs", "cache_key", "default_allowed_etfs",
    "format_macro_prompt", "generate_macro_signal", "get_macro_agent", "item_aliases", "load_window_items",
    "macro_fallback", "offline_macro_model", "ordered", "resolve_model",
]
