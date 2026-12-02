"""Plot helpers for the macro agent output (scores: 1 sell, 2 hold, 3 buy)."""

from __future__ import annotations

from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.colors import Normalize

from macro.schemas import MacroSignal, NewsItem

SCORE_LABELS = {1: "sell", 2: "hold", 3: "buy"}
LOW, HIGH = min(SCORE_LABELS), max(SCORE_LABELS)
_CMAP = plt.get_cmap("RdYlGn")
_NORM = Normalize(vmin=LOW, vmax=HIGH)


def signal_frame(signal: MacroSignal) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"ticker": r.ticker, "score": r.score, "label": SCORE_LABELS[r.score], "confidence": r.confidence,
             "reasoning": r.reasoning}
            for r in signal.etf_ratings
        ]
    )


def plot_signal(signal: MacroSignal, ax=None):
    """Horizontal bars of ETF scores, coloured red (sell) to green (buy)."""
    df = signal_frame(signal).sort_values(["score", "ticker"], ascending=[True, False])
    if ax is None:
        _, ax = plt.subplots(figsize=(8, max(3, 0.28 * len(df) + 1.2)))
    ax.barh(df["ticker"], df["score"], color=[_CMAP(_NORM(s)) for s in df["score"]], edgecolor="black", linewidth=0.3)
    ax.axvline((LOW + HIGH) / 2, color="grey", linestyle="--", linewidth=0.8)
    ax.set_xlim(0, HIGH + 0.4)
    ax.set_xticks(range(LOW, HIGH + 1), [f"{k}\n{v}" for k, v in SCORE_LABELS.items()])
    ax.set_title(f"Macro regime: {signal.macro_regime}  |  as of {signal.as_of_cutoff:%Y-%m-%d %H:%M} UTC")
    ax.set_xlabel("score (confidence 0-100)")
    for y, (s, c) in enumerate(zip(df["score"], df["confidence"])):
        ax.text(s + 0.05, y, f"{s} ({c})", va="center", fontsize=8)
    return ax


def scores_matrix(signals: list[MacroSignal]) -> pd.DataFrame:
    """Rows = cutoff date, columns = ETF, values = score."""
    rows = {s.as_of_cutoff: {r.ticker: r.score for r in s.etf_ratings} for s in signals}
    df = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    df.index = df.index.strftime("%Y-%m-%d")
    return df


def plot_score_heatmap(signals: list[MacroSignal]):
    """ETF scores over time (columns = cutoffs)."""
    matrix = scores_matrix(signals)
    n = len(matrix)
    _, ax = plt.subplots(figsize=(min(24, max(6, 0.45 * n + 3)), max(4, 0.3 * matrix.shape[1] + 1.5)))
    sns.heatmap(
        matrix.T, ax=ax, cmap="RdYlGn", vmin=LOW, vmax=HIGH, annot=n <= 16, fmt="d",
        cbar_kws={"label": "1 sell, 2 hold, 3 buy", "ticks": list(SCORE_LABELS)}, linewidths=0.3 if n <= 40 else 0,
        xticklabels=max(1, n // 24),  # thin out date labels on long histories
    )
    ax.set_title("ETF macro scores over time")
    return ax


def plot_regime_timeline(signals: list[MacroSignal]):
    ordered = sorted(signals, key=lambda s: s.as_of_cutoff)
    regimes = sorted({s.macro_regime for s in ordered})
    fig, ax = plt.subplots(figsize=(min(24, max(6, 0.45 * len(ordered) + 2)), 2.6))
    ax.step([s.as_of_cutoff for s in ordered], [regimes.index(s.macro_regime) for s in ordered], where="post")
    ax.set_yticks(range(len(regimes)), regimes)
    ax.set_title("Macro regime over time")
    fig.autofmt_xdate()
    return ax


def plot_input_overview(items: list[NewsItem], top: int = 20):
    """What the agent will read: item count per source, and per day."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    by_source = Counter(i.source for i in items).most_common(top)
    a1.barh([s for s, _ in by_source][::-1], [n for _, n in by_source][::-1])
    a1.set_title(f"Items by source ({len(items)} total)")
    by_day = pd.Series(1, index=pd.to_datetime([i.published_at for i in items])).resample("D").sum()
    a2.bar([d.strftime("%m-%d") for d in by_day.index], by_day.values)
    a2.tick_params(axis="x", rotation=90)
    a2.set_title("Items per day")
    fig.tight_layout()
    return fig
