"""Draws docs/architecture.png: the system's components and data flow.

    python docs/make_architecture_diagram.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parent / "architecture.png"

KINDS = {  # fill, edge
    "data": ("#ececec", "#7f7f7f"),
    "code": ("#cfe2f3", "#3d85c6"),
    "llm": ("#fce5cd", "#e69138"),
    "artifact": ("#d9ead3", "#6aa84f"),
}

fig, ax = plt.subplots(figsize=(18, 10.4))
ax.set_xlim(0, 180)
ax.set_ylim(0, 104)
ax.axis("off")


def lane(y0, y1, label, color):
    ax.add_patch(Rectangle((1, y0), 178, y1 - y0, facecolor=color, edgecolor="#b7b7b7", linewidth=1, zorder=0))
    ax.text(3, y1 - 2.2, label, fontsize=12, fontweight="bold", color="#434343", va="top", zorder=1)


def box(x, y, w, h, text, kind):
    fill, edge = KINDS[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5", facecolor=fill,
                                edgecolor=edge, linewidth=1.8, zorder=3))
    title, *rest = text.split("\n")
    ax.text(x + w / 2, y + h - 2.4, title, ha="center", va="top", fontsize=10.5, fontweight="bold", zorder=4)
    ax.text(x + w / 2, y + h - 5.8, "\n".join(rest), ha="center", va="top", fontsize=8.6, color="#333333",
            linespacing=1.35, zorder=4)


def arrow(p, q, style="-|>", color="#444444", rad=0.0):
    ax.annotate("", xy=q, xytext=p, zorder=2,
                arrowprops={"arrowstyle": style, "color": color, "lw": 1.9, "shrinkA": 0, "shrinkB": 0,
                            "connectionstyle": f"arc3,rad={rad}"})


def path(points, color="#444444", dashed=False):
    xs, ys = zip(*points)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=color, lw=1.9, linestyle="--" if dashed else "-", zorder=2,
            solid_capstyle="butt")
    ax.annotate("", xy=points[-1], xytext=points[-2], zorder=2,
                arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.9, "shrinkA": 0, "shrinkB": 0})


ax.text(90, 102.6, "Macro-News ETF Signal System: architecture and data flow", ha="center", fontsize=16, fontweight="bold")
ax.text(90, 99.4, "Code, not the model, sets the time cutoff, retrieves the news and validates the output. "
        "The LLM is the only non-deterministic step.", ha="center", fontsize=10.5, color="#555555")

lane(46, 97, "MACRO WORKFLOW   (macro/)", "#f3f8fd")
lane(1, 43, "QUANT WORKFLOW   (quant/)", "#f6fbf4")

# Macro row 1, left to right
W, H = 26, 14
row1, row2 = 74, 54
box(4, row1, W, H, "Fed releases + FRED\nFed RSS, press-release archive\nand FRED economic series", "data")
box(38, row1, W, H, "News collection\nmacro/news/collect.py\nitems stamped with the date\nthey became public", "code")
box(72, row1, W, H, "Parquet news store\ndata/macro/news\nmonthly files, de-duplicated", "data")
box(106, row1, W, H, "Window loader\nnews published before the\ncutoff only (14-day window)", "code")
box(140, row1, 36, H, "Prompt builder\nmacro/agent/prompt.py\ninstructions + ETF descriptions\n+ news items (short ids n1, n2, ...)", "code")
for x in (30, 64, 98, 132):
    arrow((x + 0.4, row1 + H / 2), (x + 7.6, row1 + H / 2))

# Macro row 2, right to left
box(140, row2, 36, H, "Result cache lookup\nmacro/agent/cache.py\nkey = hash(prompt, model, schema)", "code")
box(106, row2, W, H, "LLM agent (gpt-4o)\nstructured output: regime,\nscore 1-3, confidence 0-100,\nreasoning per ETF", "llm")
box(72, row2, W, H, "Output validator\none rating per ETF, scores in\nrange, cited ids exist;\nretries, then neutral fallback", "code")
box(38, row2, W, H, "Saved results\nresults/macro/monthly_backtest\nratings, regimes, prompts, run log", "artifact")
arrow((158, row1 - 0.4), (158, row2 + H + 0.4))
arrow((140 - 0.4, row2 + H / 2), (132 + 0.4, row2 + H / 2))
arrow((106 - 0.4, row2 + H / 2), (98 + 0.4, row2 + H / 2))
arrow((72 - 0.4, row2 + H / 2), (64 + 0.4, row2 + H / 2))
ax.text(136, row2 + H / 2 + 1.4, "miss", fontsize=9, ha="center", color="#444444", style="italic")
# Cache hit bypasses the LLM
path([(168, row2 - 0.4), (168, 50), (58, 50), (58, row2 - 0.4)], color="#6aa84f")
ax.text(113, 51.2, "cache hit: the saved result is reused, no LLM call and no cost", fontsize=9, ha="center",
        color="#38761d", style="italic")

# Interface between the workflows
path([(44, row2 - 0.4), (44, 47), (85, 47), (85, 36.4)], color="#38761d")
ax.text(46, 48.1, "file contract: ratings.csv, regimes.csv (plus the ETF universe and regime labels)", fontsize=9,
        color="#38761d", style="italic")

# Quant row
row3 = 22
box(4, row3, W, H, "Yahoo Finance\nmonthly adjusted closes\nfor the 35-ETF universe", "data")
box(38, row3, W, H, "Features and target\nquant/dataset.py\n12-month momentum;\nnext-month return = target", "code")
box(72, row3, W, H, "Join\nquant/signals.py\nscore, confidence and regime on\nthe same month-end key", "code")
box(106, row3, W, H, "Five signals\nquant/pipeline.py\nstandardised within each month;\nno model fitting", "code")
box(140, row3, 36, H, "Evaluation\nquant/evaluate.py, regimes.py\ntop-K backtest with costs, rank IC,\nscore buckets, regime slices", "code")
for x in (30, 64, 98, 132):
    arrow((x + 0.4, row3 + H / 2), (x + 7.6, row3 + H / 2))
arrow((158, row3 - 0.4), (158, 14.4))
box(106, 4, 70, 10, "Final analysis\nnotebooks/03_final_analysis.ipynb -> results/final/\n"
    "hypothesis tests, robustness to K, tables, figures, findings", "artifact")

# Legend
ax.text(4, 14.5, "Legend", fontsize=10.5, fontweight="bold")
for i, (kind, label) in enumerate([("data", "external data or stored data"), ("code", "deterministic code"),
                                   ("llm", "LLM call"), ("artifact", "saved result / audit trail")]):
    fill, edge = KINDS[kind]
    y = 11.3 - 2.9 * i
    ax.add_patch(Rectangle((4, y - 1), 4, 2, facecolor=fill, edgecolor=edge, linewidth=1.5))
    ax.text(10, y, label, va="center", fontsize=9.5)

fig.savefig(OUT, dpi=150, bbox_inches="tight", facecolor="white")
print("wrote", OUT)
