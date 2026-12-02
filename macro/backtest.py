"""Run the macro agent over many cutoffs and store everything it produces.

    python -m macro.backtest --freq monthly --start 2016-06-30   # writes to results/macro/monthly_backtest

Layout of the output directory:
    runs.jsonl        one record per cutoff (written as each run finishes; makes reruns resumable)
    prompts/          the exact prompt sent at each cutoff
    ratings.csv       long table: cutoff, ticker, score, label, reasoning
    scores.csv        cutoff x ticker score matrix
    regimes.csv       cutoff, regime, regime reasoning, cited item ids
    runs_summary.csv  status, requests, tokens, cost and retry reasons per cutoff
    summary.json      totals (cost, tokens, status counts, model)
    images/           heatmap, regime timeline and one score chart per cutoff
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from macro import agent as ms
from macro.news.store import NewsStore
from macro.schemas import MacroSignal
from paths import BACKTEST_DIR, NEWS_STORE

log = logging.getLogger(__name__)


def make_cutoffs(start: str, end: str | None, freq: str, hour_utc: int = 21) -> list[datetime]:
    """Cutoffs at ``hour_utc`` on each period end: 'monthly' (month end) or 'weekly' (Friday)."""
    rule = {"monthly": "ME", "weekly": "W-FRI"}[freq]
    end_ts = pd.Timestamp(end, tz="UTC") if end else pd.Timestamp.now(tz="UTC")
    dates = pd.date_range(pd.Timestamp(start, tz="UTC").normalize(), end_ts.normalize(), freq=rule)
    return [d.to_pydatetime() + pd.Timedelta(hours=hour_utc) for d in dates if d + pd.Timedelta(hours=hour_utc) <= end_ts]


def _read_records(path: Path) -> dict[str, dict]:
    """Latest record per cutoff."""
    records: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                records[rec["cutoff"]] = rec
    return records


async def run_backtest(
    store: NewsStore,
    cutoffs: list[datetime],
    out_dir: str | Path,
    allowed_etfs: list[str] | None = None,
    model_override: object | None = None,
    concurrency: int = 4,
) -> dict[str, dict]:
    """Run one agent call per cutoff, appending each result to ``runs.jsonl`` as it completes.

    Cutoffs already stored with status ``ok_llm_signal`` are skipped, so an interrupted run can be
    restarted without paying twice. Returns the records for all cutoffs.
    """
    out = Path(out_dir)
    (out / "prompts").mkdir(parents=True, exist_ok=True)
    runs_path = out / "runs.jsonl"
    etfs = allowed_etfs or ms.default_allowed_etfs()
    done = {k for k, r in _read_records(runs_path).items() if r["status"] == "ok_llm_signal"}
    todo = [c for c in cutoffs if c.isoformat() not in done]
    log.info("%d cutoffs, %d already done, %d to run", len(cutoffs), len(done), len(todo))

    sem, lock, finished = asyncio.Semaphore(concurrency), asyncio.Lock(), 0

    async def one(cutoff: datetime) -> None:
        nonlocal finished
        async with sem:
            items = ms.load_window_items(store, cutoff)
            shown = ms.ordered([i for i in items if i.published_at <= cutoff])[: ms.WINDOW.max_items]
            prompt = ms.format_macro_prompt(ms.MacroDeps(cutoff, etfs, shown))
            run = await ms.agenerate_macro_signal(cutoff, etfs, items, model_override)
        # Usage is what producing this result cost, even when this run read it from the cache
        spent = run.original_usage if run.cached else {}
        record = {
            "cutoff": cutoff.isoformat(),
            "status": run.status,
            "input_tokens": spent.get("input_tokens", run.input_tokens),
            "output_tokens": spent.get("output_tokens", run.output_tokens),
            "requests": spent.get("requests", run.requests),
            "cost_usd": spent.get("cost_usd", run.cost_usd),
            "cached": run.cached,
            "retry_reasons": run.retry_reasons,
            "n_items": len(shown),
            "signal": run.signal.model_dump(mode="json"),
        }
        async with lock:
            (out / "prompts" / f"{cutoff:%Y-%m-%d}.txt").write_text(prompt)
            with runs_path.open("a") as f:
                f.write(json.dumps(record) + "\n")
            finished += 1
            if finished % 10 == 0 or finished == len(todo):
                log.info("%d/%d done", finished, len(todo))

    await asyncio.gather(*(one(c) for c in todo))
    return _read_records(runs_path)


def save_artifacts(out_dir: str | Path, model: str | None = None) -> dict:
    """Write the CSVs, summary and all images from ``runs.jsonl``. Returns the summary dict."""
    import matplotlib.pyplot as plt

    from macro import viz

    out = Path(out_dir)
    records = sorted(_read_records(out / "runs.jsonl").values(), key=lambda r: r["cutoff"])
    signals = [MacroSignal.model_validate(r["signal"]) for r in records]
    (out / "images" / "signals").mkdir(parents=True, exist_ok=True)

    ratings = pd.DataFrame(
        [
            {"cutoff": s.as_of_cutoff, "ticker": r.ticker, "score": r.score, "label": viz.SCORE_LABELS[r.score],
             "confidence": r.confidence, "reasoning": r.reasoning}
            for s in signals for r in s.etf_ratings
        ]
    )
    ratings.to_csv(out / "ratings.csv", index=False)
    viz.scores_matrix(signals).to_csv(out / "scores.csv")
    pd.DataFrame(
        [
            {"cutoff": s.as_of_cutoff, "regime": s.macro_regime, "regime_reasoning": s.regime_reasoning, "cited_item_ids": ",".join(s.cited_item_ids)}
            for s in signals
        ]
    ).to_csv(out / "regimes.csv", index=False)
    summary_df = pd.DataFrame(
        [{k: r[k] for k in ("cutoff", "status", "requests", "input_tokens", "output_tokens", "cost_usd", "n_items")}
         | {"retry_reasons": " | ".join(r["retry_reasons"])} for r in records]
    )
    summary_df.to_csv(out / "runs_summary.csv", index=False)

    viz.plot_score_heatmap(signals)
    plt.savefig(out / "images" / "heatmap.png", dpi=120, bbox_inches="tight")
    plt.close("all")
    viz.plot_regime_timeline(signals)
    plt.savefig(out / "images" / "regime_timeline.png", dpi=120, bbox_inches="tight")
    plt.close("all")
    for s in signals:
        viz.plot_signal(s)
        plt.savefig(out / "images" / "signals" / f"signal_{s.as_of_cutoff:%Y-%m-%d}.png", dpi=80, bbox_inches="tight")
        plt.close("all")

    summary = {
        "model": model or ms.resolve_model(),
        "n_cutoffs": len(records),
        "first_cutoff": records[0]["cutoff"] if records else None,
        "last_cutoff": records[-1]["cutoff"] if records else None,
        "status_counts": summary_df["status"].value_counts().to_dict(),
        "requests_total": int(summary_df["requests"].sum()),
        "runs_with_retries": int((summary_df["requests"] > 1).sum()),
        "input_tokens": int(summary_df["input_tokens"].sum()),
        "output_tokens": int(summary_df["output_tokens"].sum()),
        "cost_usd": round(float(summary_df["cost_usd"].fillna(0).sum()), 4),
        "score_counts": {int(k): int(v) for k, v in ratings["score"].value_counts().sort_index().items()},
        "regime_counts": pd.Series([s.macro_regime for s in signals]).value_counts().to_dict(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description="Run the macro agent over many cutoffs and store the results.")
    p.add_argument("--store", default=str(NEWS_STORE))
    p.add_argument("--out", default=str(BACKTEST_DIR))
    p.add_argument("--freq", choices=["monthly", "weekly"], default="monthly")
    p.add_argument("--start", required=True, help="YYYY-MM-DD (UTC)")
    p.add_argument("--end", help="YYYY-MM-DD (UTC), default now")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--offline", action="store_true", help="use the stub model (no OpenAI calls)")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    etfs = ms.default_allowed_etfs()
    cutoffs = make_cutoffs(args.start, args.end, args.freq)
    override = ms.offline_macro_model(etfs, []) if args.offline else None
    asyncio.run(run_backtest(NewsStore(args.store), cutoffs, args.out, etfs, override, args.concurrency))
    summary = save_artifacts(args.out, "offline-stub" if args.offline else None)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
