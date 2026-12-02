"""Result cache for the macro agent: an LLM call is never paid for twice for the same inputs.

The key hashes everything that determines the model's output: the exact user prompt (cutoff, ETF
list and every news item shown), the model name, the system instructions and the output schema.
Change any of them and the key changes, so the agent runs fresh.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from macro.agent.prompt import INSTRUCTIONS
from macro.schemas import MacroDraft, MacroSignal
from paths import AGENT_CACHE

log = logging.getLogger(__name__)


def cache_key(prompt: str, model: str) -> str:
    payload = json.dumps(
        {"model": model, "instructions": INSTRUCTIONS, "schema": MacroDraft.model_json_schema(), "prompt": prompt},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:32]


def cache_path(key: str, cache_dir: Path | str | None = None) -> Path:
    return Path(cache_dir or AGENT_CACHE) / f"{key}.json"


def read_cached(path: Path) -> tuple[MacroSignal, dict] | None:
    """The cached signal and the usage of the call that produced it, or None if absent or unreadable."""
    if not path.exists():
        return None
    try:
        rec = json.loads(path.read_text())
        usage = {k: rec.get(k) for k in ("input_tokens", "output_tokens", "requests", "cost_usd")}
        return MacroSignal.model_validate(rec["signal"]), usage
    except Exception:
        log.warning("Ignoring unreadable macro cache file %s", path.name)
        return None


def write_cached(path: Path, signal: MacroSignal, model: str, usage: dict) -> None:
    """``usage`` (tokens, requests, cost of the original call) is stored for reference only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "cutoff": signal.as_of_cutoff.isoformat(),
        "model": model,
        "created_at": datetime.now(timezone.utc).isoformat(),
        **usage,
        "signal": signal.model_dump(mode="json"),
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    tmp.replace(path)  # atomic, so a crash never leaves a half-written cache entry
