from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from macro import viz
from macro.agent import macro_fallback

ETFS = ["SPY", "TLT", "GLD"]


def _signals():
    out = []
    for month, scores in ((5, [1, 2, 3]), (6, [3, 2, 1])):
        s = macro_fallback(datetime(2024, month, 28, 21, tzinfo=timezone.utc), ETFS, "test")
        s = s.model_copy(update={"etf_ratings": [r.model_copy(update={"score": v}) for r, v in zip(s.etf_ratings, scores)]})
        out.append(s)
    return out


def test_plots_handle_the_three_point_scale():
    sigs = _signals()
    ax = viz.plot_signal(sigs[0])
    assert [t.get_text() for t in ax.get_xticklabels()] == ["1\nsell", "2\nhold", "3\nbuy"]
    viz.plot_score_heatmap(sigs)
    assert viz.signal_frame(sigs[0])["label"].tolist() == ["sell", "hold", "buy"]
    plt.close("all")
