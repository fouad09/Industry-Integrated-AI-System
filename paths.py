"""Every file location in one place, anchored to the repo root so nothing depends on the working directory.

    data/macro/news/              Parquet news store (Fed + FRED), one file per month
    data/macro/agent_cache/       cached LLM results, keyed by prompt hash
    data/quant/                   monthly prices and the quant dataset
    results/macro/monthly_backtest/   agent runs, scores, regimes, images (input to the quant workflow)
    results/quant/                quant metrics and images
    results/final/                tables and figures aggregated for the report
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA = ROOT / "data"
RESULTS = ROOT / "results"

# Macro workflow
NEWS_STORE = DATA / "macro" / "news"
AGENT_CACHE = DATA / "macro" / "agent_cache"
MACRO_RESULTS = RESULTS / "macro"
BACKTEST_DIR = MACRO_RESULTS / "monthly_backtest"

# Quant workflow
QUANT_DATA = DATA / "quant"
PRICES_PATH = QUANT_DATA / "monthly_prices.parquet"
DATASET_PATH = QUANT_DATA / "dataset.parquet"
QUANT_RESULTS = RESULTS / "quant"

# Final analysis
FINAL_RESULTS = RESULTS / "final"
