"""Extreme situations: today's signals far outside anything in the price history.

Tested on 2019-2026 (check_extremes.py, 205,052 stock-days, NSE): when five or
more price/volume signals were beyond their usual 1%-99% range, the model was
not over-confident (those stocks rose *more* often than it predicted), but they
crashed more often: among the model's top-10 picks, 16.5% fell over 10% within
20 days, against 5.4% for the other picks. So this is a caution shown next to
the stock, not a cut to its probability.

A heavy-volume sell-off (volume 5x the 50-day average with a 3%+ fall that day)
is also flagged for 5 trading days: one big seller is often behind it, and the
model saw too few such days (302 in eight years) to be relied on there.
"""
from __future__ import annotations

import pandas as pd

from .features import FEATURE_COLUMNS, FEATURE_LABELS

MIN_SIGNALS = 5          # 5+ signals beyond the usual range
SPIKE, DROP, DAYS = 5.0, -0.03, 5


def cautions(panel: pd.DataFrame, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """One row per symbol on the latest date: n_extreme, extreme (the signal
    names) and cautions (a list of sentences)."""
    panel = panel.sort_values(["symbol", "date"])
    as_of = pd.Timestamp(as_of if as_of is not None else panel["date"].max())
    history = panel[panel["date"] < as_of]
    cols = [c for c in FEATURE_COLUMNS if c in panel.columns]
    lo, hi = history[cols].quantile(0.01), history[cols].quantile(0.99)

    ret_1d = panel.groupby("symbol")["close"].pct_change()
    selloff = (panel["vol_spike_today"] >= SPIKE) & (ret_1d <= DROP)
    recent = panel.groupby("symbol").tail(DAYS)

    rows = []
    for sym, today in panel[panel["date"] == as_of].set_index("symbol").iterrows():
        out = [c for c in cols if pd.notna(today[c]) and (today[c] < lo[c] or today[c] > hi[c])]
        notes = []
        if len(out) >= MIN_SIGNALS:
            names = ", ".join(FEATURE_LABELS.get(c, c) for c in out[:6])
            notes.append(f"Extreme situation: {len(out)} price/volume signals beyond their usual range "
                         f"({names}). In past tests such stocks rose more often than predicted, but "
                         "about 1 in 6 top picks like this fell over 10% within 20 days (1 in 18 normally)")
        r = recent[recent["symbol"] == sym]
        hits = r[selloff.loc[r.index]]
        if len(hits):
            last = hits.iloc[-1]
            notes.append(f"Heavy-volume sell-off on {last['date']:%d %b} ({last['vol_spike_today']:.0f}x normal "
                         f"volume, {ret_1d.loc[last.name]:+.1%} that day): often one big seller; "
                         "the model has seen few days like this, so treat its probability with care")
        rows.append({"symbol": sym, "n_extreme": len(out), "extreme": out, "cautions": notes})
    return pd.DataFrame(rows, columns=["symbol", "n_extreme", "extreme", "cautions"])
