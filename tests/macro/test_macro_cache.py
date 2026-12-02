import asyncio
from datetime import datetime, timedelta, timezone

import pytest
from pydantic_ai import Agent

import macro.agent.agent as ms
from macro.schemas import MacroDraft, NewsItem

CUTOFF = datetime(2024, 6, 28, 21, 0, tzinfo=timezone.utc)
ETFS = ["SPY", "TLT", "GLD"]


def _item(title="Fed holds rates", n=1):
    return NewsItem(
        item_id=f"item{n:012d}",
        source="Sample_Macro",
        published_at=CUTOFF - timedelta(days=n),
        title=title,
        summary="Yields ease.",
        matched_etfs=["TLT"],
    )


class CountingAgent:
    """Real agent on a deterministic stub model that counts how often the LLM is called."""

    def __init__(self, etfs):
        self.inner = Agent(ms.offline_macro_model(etfs), deps_type=ms.MacroDeps, output_type=MacroDraft)
        self.calls = 0

    async def run(self, *args, **kwargs):
        self.calls += 1
        return await self.inner.run(*args, **kwargs)


@pytest.fixture
def agent(monkeypatch):
    a = CountingAgent(ETFS)
    monkeypatch.setattr(ms, "get_macro_agent", lambda: a)
    return a


def _run(cache_dir, items=None, etfs=ETFS, **kw):
    return asyncio.run(
        ms.agenerate_macro_signal(CUTOFF, etfs, items if items is not None else [_item()], cache_dir=cache_dir, **kw)
    )


def test_identical_inputs_are_served_from_the_cache(agent, tmp_path):
    first = _run(tmp_path)
    second = _run(tmp_path)
    assert agent.calls == 1
    assert not first.cached and second.cached
    assert second.status == "ok_llm_signal"
    assert second.signal == first.signal
    assert second.requests == 0 and not second.cost_usd  # a cache hit costs nothing now...
    assert second.original_usage["requests"] == first.requests  # ...but remembers what the original call used
    assert second.original_usage["input_tokens"] == first.input_tokens


def test_changed_news_or_etfs_trigger_a_new_call(agent, tmp_path):
    _run(tmp_path)
    _run(tmp_path, items=[_item("Fed cuts rates")])
    assert agent.calls == 2
    agent.inner = Agent(ms.offline_macro_model(["SPY", "TLT"]), deps_type=ms.MacroDeps, output_type=MacroDraft)
    _run(tmp_path, etfs=["SPY", "TLT"])
    assert agent.calls == 3


def test_use_cache_false_forces_a_fresh_call(agent, tmp_path):
    _run(tmp_path)
    assert not _run(tmp_path, use_cache=False).cached
    assert agent.calls == 2


def test_model_override_and_fallbacks_are_never_cached(agent, tmp_path):
    _run(tmp_path, model_override=ms.offline_macro_model(ETFS))
    empty = _run(tmp_path, items=[])
    assert empty.status == "fallback_empty_window"
    assert not list(tmp_path.glob("*.json"))


def test_corrupt_cache_file_is_ignored_and_rewritten(agent, tmp_path):
    _run(tmp_path)
    (path,) = tmp_path.glob("*.json")
    path.write_text("{not json")
    assert not _run(tmp_path).cached
    assert agent.calls == 2 and _run(tmp_path).cached
