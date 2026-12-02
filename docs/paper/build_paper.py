"""Build module_summary.pdf from docs/paper/module_summary.html.

Placeholders of the form {{table:NAME}} are replaced by an HTML table rendered from
results/final/tables/NAME.csv, so every number in the paper comes straight from the saved results.
The HTML is then printed to PDF with headless Chrome (macOS path below).

Run from anywhere:  python docs/paper/build_paper.py
"""
import html
import re
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TABLES = ROOT / "results" / "final" / "tables"
SOURCE = HERE / "module_summary.html"
RENDERED = HERE / "_rendered.html"
OUT = ROOT / "module_summary.pdf"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

pct = lambda d: (lambda v: f"{float(v) * 100:.{d}f}%")
num = lambda d: (lambda v: f"{float(v):.{d}f}")


def render(df: pd.DataFrame, fmt: dict | None = None, rename: dict | None = None, cls: str = "", left: tuple = ()) -> str:
    fmt = fmt or {}
    left = {df.columns[0], *left}  # label columns are left-aligned, value columns centered (see CSS)
    cols = list(df.columns)
    head = "".join(f"<th>{html.escape(str((rename or {}).get(c, c)))}</th>" for c in cols)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if pd.isna(v):
                s = ""
            elif c in fmt:
                s = fmt[c](v)
            elif isinstance(v, float):
                s = f"{v:.3f}"
            else:
                s = str(v)
            cells.append(f'<td class="l">{html.escape(s)}</td>' if c in left else f"<td>{html.escape(s)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f'<table class="data {cls}"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


def read(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(TABLES / f"{name}.csv", **kw)


def t_key_value(name: str, left: str, right: str) -> str:
    df = read(name, index_col=0).reset_index()
    df.columns = [left, right]
    return render(df, cls="kv")


def t_running_cost() -> str:
    df = read("agent_running_cost", index_col=0).reset_index()
    df.columns = ["Scenario", "LLM runs", "Cost (USD)"]
    return render(df, fmt={"Cost (USD)": num(2)}, cls="kv")


def t_performance() -> str:
    df = read("performance_summary")
    fmt = {
        "mean_ic": num(3), "t_stat": num(2), "ann_return": pct(1), "ann_vol": pct(1), "sharpe": num(2),
        "ann_excess": pct(1), "info_ratio": num(2), "max_drawdown": pct(1), "avg_turnover": pct(0),
    }
    ren = {
        "period": "Period", "signal": "Signal", "mean_ic": "Mean rank IC", "t_stat": "IC t", "ann_return": "Ann. return",
        "ann_vol": "Ann. vol.", "sharpe": "Sharpe", "ann_excess": "Ann. excess", "info_ratio": "Info. ratio",
        "max_drawdown": "Max drawdown", "avg_turnover": "Turnover",
    }
    return render(df, fmt, ren, cls="small", left=("signal",))


def t_hypothesis() -> str:
    df = read("hypothesis_tests").set_index("signal").T.reset_index()
    df.columns = ["Statistic"] + list(df.columns[1:])
    labels = {
        "mean_ic": "Mean rank IC", "ic_t": "IC t-statistic", "ic_p": "IC p-value (raw)", "ic_ci_low": "IC 95% CI, low",
        "ic_ci_high": "IC 95% CI, high", "ic_lag1_autocorr": "IC lag-1 autocorrelation", "excess_%/mo": "Excess return (%/mo)",
        "excess_t": "Excess t-statistic", "excess_p": "Excess p-value (raw)", "excess_ci_low_%": "Excess 95% CI, low (%/mo)",
        "excess_ci_high_%": "Excess 95% CI, high (%/mo)", "info_ratio": "Information ratio", "ir_ci_low": "IR 95% CI, low",
        "ir_ci_high": "IR 95% CI, high", "ic_p_holm": "IC p-value (Holm)", "excess_p_holm": "Excess p-value (Holm)",
    }
    df["Statistic"] = df["Statistic"].map(labels)
    return render(df, {c: num(3) for c in df.columns[1:]}, cls="small")


def t_paired() -> str:
    df = read("paired_tests")
    ren = {
        "comparison": "Comparison", "return_diff_%/mo": "Return diff. (%/mo)", "return_t": "Return t", "return_p": "Return p",
        "ic_diff": "IC diff.", "ic_t": "IC t", "ic_p": "IC p", "return_p_holm": "Return p (Holm)", "ic_p_holm": "IC p (Holm)",
    }
    return render(df, {c: num(3) for c in df.columns[1:]}, ren, cls="small")


def t_k_sensitivity() -> str:
    df = read("k_sensitivity")
    fmt = {"K": str, "ann_return": pct(1), "sharpe": num(2), "ann_excess": pct(1), "info_ratio": num(2), "excess_t": num(2),
           "excess_p": num(3), "excess_p_holm": num(3)}
    ren = {"K": "K", "signal": "Signal", "ann_return": "Ann. return", "sharpe": "Sharpe", "ann_excess": "Ann. excess",
           "info_ratio": "Info. ratio", "excess_t": "Excess t", "excess_p": "Excess p", "excess_p_holm": "Excess p (Holm)"}
    return render(df, fmt, ren, cls="small tight", left=("signal",))


def t_regime() -> str:
    df = pd.read_csv(TABLES / "regime_performance.csv", header=1, index_col=0).reset_index()
    cols = [c.split(".")[0] for c in df.columns]
    short = {"momentum_12m": "mom.", "macro_signal": "macro", "combined": "comb.", "macro_conviction": "macro conv.",
             "combined_conviction": "comb. conv.", "equal-weight universe": "universe", "signal": "Regime", "evaluated months": "Months"}
    groups = [("", 2), ("Next-month return (%/mo)", 6), ("Excess vs universe (%/mo)", 5), ("Rank IC", 5)]
    top = "".join(f'<th colspan="{n}">{html.escape(g)}</th>' for g, n in groups)
    head = "".join(f"<th>{html.escape(short.get(c, c))}</th>" for c in cols)
    body = []
    for _, r in df.iterrows():
        cells = [f'<td class="l">{html.escape(str(r.iloc[0]))}</td>', f"<td>{int(r.iloc[1])}</td>"]
        cells += [f"<td>{float(v):.3f}</td>" if i >= 13 else f"<td>{float(v):.2f}</td>" for i, v in enumerate(r.iloc[2:], start=2)]
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f'<table class="data small tight"><thead><tr>{top}</tr><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>'


def t_yearly() -> str:
    df = read("yearly_returns")
    df["date"] = df["date"].astype(str)
    ren = {"date": "Year", "combined (alpha)": "combined (alpha)", "combined- conviction (alpha)": "combined conviction (alpha)"}
    return render(df, {c: pct(1) for c in df.columns[1:]}, ren, cls="small")


def t_long_short() -> str:
    df = read("long_short_summary", index_col=0).reset_index()
    df.columns = ["Signal", "Ann. return", "Ann. vol.", "Sharpe", "Max drawdown", "Turnover"]
    return render(df, {"Ann. return": pct(1), "Ann. vol.": pct(1), "Sharpe": num(2), "Max drawdown": pct(1), "Turnover": pct(0)}, cls="small")


def t_buckets() -> str:
    df = read("score_bucket_spreads")
    df["mean_spread"] = df["mean_spread"] * 100
    df["positive_rate"] = df["positive_rate"] * 100
    ren = {"input": "Input", "period": "Period", "months": "Months", "mean_spread": "Top minus bottom bucket (%/mo)",
           "t_stat": "t", "positive_rate": "Months positive (%)"}
    return render(df, {"mean_spread": num(2), "t_stat": num(2), "positive_rate": num(1)}, ren, cls="small", left=("period",))


def t_confidence_by_k() -> str:
    df = read("confidence_by_k")
    ren = {"K": "K", "comparison": "Comparison", "return_diff_%/mo": "Return diff. (%/mo)", "p": "p", "p_holm": "p (Holm)"}
    return render(df, {"K": str, "return_diff_%/mo": num(3), "p": num(3), "p_holm": num(3)}, ren, cls="small tight", left=("comparison",))


def t_live_ranking() -> str:
    df = read("live_ranking").drop(columns=["date"])
    ren = {"rank": "Rank", "ticker": "ETF", "pred": "Combined-conviction score", "macro_score": "Agent score",
           "macro_confidence": "Confidence", "ret_12m": "12-month return", "reasoning": "Agent reasoning"}
    fmt = {"rank": str, "pred": num(2), "macro_score": num(0), "macro_confidence": num(0), "ret_12m": pct(1)}
    return render(df, fmt, ren, cls="small tight", left=("ticker", "reasoning"))


TABLE_BUILDERS = {
    "setup": lambda: t_key_value("setup", "Item", "Value"),
    "macro_workflow": lambda: t_key_value("macro_workflow", "Measure", "Value"),
    "agent_running_cost": t_running_cost,
    "performance_summary": t_performance,
    "hypothesis_tests": t_hypothesis,
    "paired_tests": t_paired,
    "k_sensitivity": t_k_sensitivity,
    "regime_performance": t_regime,
    "yearly_returns": t_yearly,
    "long_short_summary": t_long_short,
    "score_bucket_spreads": t_buckets,
    "confidence_by_k": t_confidence_by_k,
    "live_ranking": t_live_ranking,
}


class WordCounter(HTMLParser):
    """Counts words of running text in the counted sections (not tables, figures, captions or the appendix)."""

    def __init__(self):
        super().__init__()
        self.skip = 0
        self.active = False
        self.words = 0

    def handle_starttag(self, tag, attrs):
        if tag == "section" and dict(attrs).get("class") == "counted":
            self.active = True
        if self.active and tag in {"table", "figure", "style"}:
            self.skip += 1

    def handle_endtag(self, tag):
        if tag == "section":
            self.active = False
        if self.active and tag in {"table", "figure", "style"}:
            self.skip = max(0, self.skip - 1)

    def handle_data(self, data):
        if self.active and not self.skip:
            self.words += len(re.findall(r"[\w'’-]+", data))


def main() -> int:
    text = SOURCE.read_text(encoding="utf-8")
    text = re.sub(r"\{\{table:(\w+)\}\}", lambda m: TABLE_BUILDERS[m.group(1)](), text)

    counter = WordCounter()
    counter.feed(text)
    print(f"Words in sections 1-6 (tables, figures and captions excluded): {counter.words}")

    RENDERED.write_text(text, encoding="utf-8")
    try:
        subprocess.run(
            [CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={OUT}", RENDERED.as_uri()],
            check=True, capture_output=True, timeout=180,
        )
    finally:
        RENDERED.unlink(missing_ok=True)
    print(f"Wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
