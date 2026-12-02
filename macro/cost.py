"""Token counting, pricing and cost estimates for the macro agent.

Prices come from the ``genai_prices`` snapshot installed with pydantic-ai (USD per 1M tokens), so
they follow whatever model is configured. Input tokens are counted exactly with tiktoken on the
real prompt; output tokens are modelled from the output schema, because the model's reasoning
length is not known in advance.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime

import pandas as pd
import tiktoken
from genai_prices import Usage, calc_price

log = logging.getLogger(__name__)


def split_model(model: str) -> tuple[str | None, str]:
    """'openai:gpt-4o' -> ('openai', 'gpt-4o')."""
    provider, _, name = model.rpartition(":")
    return (provider or None), name


def count_tokens(text: str, model: str = "openai:gpt-4o") -> int:
    _, name = split_model(model)
    try:
        enc = tiktoken.encoding_for_model(name)
    except KeyError:
        enc = tiktoken.get_encoding("o200k_base")
    return len(enc.encode(text))


def price_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Cost in USD, or None if the model is unknown to the price table."""
    provider, name = split_model(model)
    try:
        price = calc_price(Usage(input_tokens=input_tokens, output_tokens=output_tokens), model_ref=name, provider_id=provider)
    except Exception:
        log.warning("No price data for model %s", model)
        return None
    return float(price.total_price)


def model_prices_per_million(model: str) -> tuple[float, float] | None:
    """(input, output) USD per 1M tokens."""
    provider, name = split_model(model)
    try:
        p = calc_price(Usage(input_tokens=1_000_000, output_tokens=1_000_000), model_ref=name, provider_id=provider)
        return float(p.input_price), float(p.output_price)
    except Exception:
        return None


def _synthetic_output(allowed_etfs: list[str], reasoning_chars: int, cited_ids: int = 8) -> str:
    """A realistic structured output of the macro agent, to count output tokens."""
    sentence = "Higher real yields and a firm dollar weigh on duration and commodity exposure here. "
    reasoning = (sentence * 10)[:reasoning_chars]
    payload = {
        "macro_regime": "rate_hike_pressure",
        "regime_reasoning": (sentence * 10)[: min(600, reasoning_chars * 3)],
        "etf_ratings": [{"ticker": t, "score": 3, "confidence": 70, "reasoning": reasoning} for t in allowed_etfs],
        "cited_item_ids": ["0123456789abcdef"] * cited_ids,
    }
    return json.dumps(payload)


@dataclass
class CostEstimate:
    model: str
    n_runs: int
    avg_input_tokens: float
    scenarios: pd.DataFrame  # index: low/typical/high; per-run and total cost
    per_cutoff: pd.DataFrame  # sampled cutoffs with their input tokens

    def __str__(self) -> str:
        return (
            f"{self.model}: {self.n_runs} runs, avg input {self.avg_input_tokens:,.0f} tokens\n"
            + self.scenarios.round(4).to_string()
        )


def estimate_macro_cost(
    store,
    cutoffs: list[datetime],
    allowed_etfs: list[str] | None = None,
    model: str | None = None,
    reasoning_chars: dict[str, int] | None = None,
    retry_factor: float = 1.2,
    sample: int = 40,
) -> CostEstimate:
    """Estimate the cost of running the macro agent once per cutoff.

    Input tokens are measured on up to ``sample`` evenly spaced cutoffs (the real prompt built
    from the store, plus instructions and the output tool schema) and scaled to all cutoffs.
    ``retry_factor`` inflates cost for output-validation retries (a retry resends the prompt and
    the rejected answer). Measured with gpt-4o: 2 of 12 runs retried (about 1.2x) when the model
    cited mis-copied 16-hex ids; the prompt now uses short ids, which should lower that. Check
    ``run.requests`` / ``run.retry_reasons`` and adjust.
    """
    # Imported here: macro.agent depends on this module for pricing
    from macro.agent import (
        INSTRUCTIONS, WINDOW, MacroDeps, default_allowed_etfs, format_macro_prompt, load_window_items, resolve_model,
    )
    from macro.schemas import MacroDraft

    etfs = allowed_etfs or default_allowed_etfs()
    model = model or resolve_model()
    reasoning_chars = reasoning_chars or {"low": 40, "typical": 60, "high": 150}  # measured avg: ~45 chars per ETF
    if not cutoffs:
        raise ValueError("cutoffs is empty")

    step = max(1, len(cutoffs) // sample)
    rows = []
    # Fixed per-request overhead: instructions + tool schema the model must fill in
    overhead = count_tokens(INSTRUCTIONS, model) + count_tokens(json.dumps(MacroDraft.model_json_schema()), model) + 60
    for cutoff in cutoffs[::step]:
        items = load_window_items(store, cutoff)
        items = sorted(items, key=lambda i: i.published_at, reverse=True)[: WINDOW.max_items]
        prompt_tokens = count_tokens(format_macro_prompt(MacroDeps(cutoff, etfs, items)), model)
        rows.append({"cutoff": cutoff, "items": len(items), "input_tokens": prompt_tokens + overhead})
    per_cutoff = pd.DataFrame(rows)
    avg_in = float(per_cutoff["input_tokens"].mean())

    out = {}
    for name, chars in reasoning_chars.items():
        out_tok = count_tokens(_synthetic_output(etfs, chars), model)
        per_run = price_usd(model, int(avg_in * retry_factor), int(out_tok * retry_factor))
        out[name] = {
            "reasoning_chars": chars,
            "output_tokens": out_tok,
            "cost_per_run_usd": per_run,
            "total_usd": None if per_run is None else per_run * len(cutoffs),
        }
    return CostEstimate(model, len(cutoffs), avg_in, pd.DataFrame(out).T, per_cutoff)
