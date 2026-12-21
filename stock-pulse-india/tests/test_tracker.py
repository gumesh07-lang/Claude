import numpy as np
import pandas as pd

from stockpulse import tracker
from stockpulse.forecast import HORIZONS


def _prices(n=120, start="2026-01-01"):
    idx = pd.bdate_range(start, periods=n)
    close = pd.Series(100 * 1.01 ** np.arange(n), index=idx)
    return pd.DataFrame({"Open": close * 0.995, "Close": close, "High": close, "Low": close, "Volume": 1})


def _log(as_of, symbols, top=("A",)):
    rows = []
    for i, s in enumerate(symbols):
        r = {"as_of": as_of, "logged_at": "x", "exchange": "NSE", "symbol": s, "close": 1.0,
             "researched": True, "rank": i + 1, "top10": s in top, "p_technical": .55, "p_final": .56,
             "agree_count": 3, "red_flags": 0, "quality": 50.0}
        for h in HORIZONS:
            r.update({f"exp_ret_{h}": 0.01 * (len(symbols) - i), f"p_up_{h}": 0.55, f"ret_{h}": np.nan})
        rows.append(r)
    return pd.DataFrame(rows)


def test_grade_buys_next_open_and_sells_close_h_days_later():
    px = _prices()
    as_of = px.index[10].strftime("%Y-%m-%d")
    log = tracker.grade(_log(as_of, ["A", "B"]), {"A": px, "B": px}, "NSE")
    expect = px["Close"].iloc[10 + 5] / px["Open"].iloc[11] - 1
    assert np.isclose(log.loc[0, "ret_5"], expect)
    assert log.loc[0, "ret_60"] == log.loc[0, "ret_60"]          # 60 days available too
    late = px.index[100].strftime("%Y-%m-%d")
    log2 = tracker.grade(_log(late, ["A"]), {"A": px}, "NSE")
    assert not np.isnan(log2.loc[0, "ret_5"]) and np.isnan(log2.loc[0, "ret_30"])  # not yet


def test_append_keeps_first_record_for_a_date():
    first = _log("2026-03-02", ["A", "B"])
    again = _log("2026-03-02", ["A", "B"]).assign(p_final=.9)
    log = tracker.append(tracker.append(None, first), again)
    assert len(log) == 2 and (log["p_final"] == .56).all()
    log = tracker.append(log, _log("2026-03-03", ["A", "B"]))
    assert log["as_of"].nunique() == 2


def test_summary_compares_top10_with_all(tmp_path):
    px = _prices()
    rows = [_log(px.index[i].strftime("%Y-%m-%d"), [f"S{j}" for j in range(25)], top=("S0",)) for i in (5, 6)]
    log = pd.concat(rows, ignore_index=True)
    up = px.copy()
    up["Close"] = up["Close"] * 1.2 ** (np.arange(len(up)) > 8)   # S0 jumps, others don't
    prices = {f"S{j}": (up if j == 0 else px) for j in range(25)}
    log = tracker.grade(log, prices, "NSE")
    tracker.save(log, tmp_path / "picks.csv")
    log = tracker.load(tmp_path / "picks.csv")
    s = tracker.summary(log).set_index("Period")
    assert s.loc["5 days", "Days graded"] == 2
    assert s.loc["5 days", "Edge"] > 0.1
    assert s.loc["5 days", "Days top 10 beat all"] == 1.0
    assert not tracker.daily(log, 5).empty
