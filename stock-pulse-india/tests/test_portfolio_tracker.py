import json

import pandas as pd
import pytest

import portfolio_tracker as pt

BASE = {"close": 100, "sma50": 95, "sma200": 90, "rsi": 55, "hi52": 110, "lo52": 70, "lo20": 80}


def sig(stance="core", weight=0.05, **kw):
    return pt.signal({**BASE, **kw}, stance, weight)


@pytest.mark.parametrize("kw,stance,weight,action,trend", [
    ({}, "core", .05, "HOLD", "up"),
    ({"close": 95.5}, "core", .05, "ADD ON DIP", "up"),
    ({"close": 95.5}, "trade", .05, "HOLD", "up"),        # never add to a trade
    ({"close": 120}, "core", .05, "HOLD", "up"),          # stretched alone is no reason to sell
    ({"close": 120}, "core", .12, "TRIM", "up"),          # too big is
    ({"close": 85, "sma50": 88}, "core", .05, "WAIT", "down"),
    ({"close": 85, "sma50": 88}, "trade", .05, "REDUCE", "down"),
    ({"close": 71, "sma50": 80}, "core", .05, "REVIEW", "down"),
    ({"close": 71, "sma50": 80}, "diversifier", .05, "HOLD", "down"),
    ({"sma200": None}, "core", .05, "HOLD", "new"),
    ({"close": 71}, "exit", .05, "SELL", "weakening"),
])
def test_actions(kw, stance, weight, action, trend):
    s = sig(stance, weight, **kw)
    assert (s["action"], s["trend"]) == (action, trend)
    assert s["why"]


def test_levels_sit_on_the_right_side_of_the_price():
    s = sig()
    assert s["stop"] < s["buy"] < 100
    d = sig(close=85, sma50=88)
    assert d["stop"] < 85 < 90 < d["buy"]              # add only above the 200-day average
    assert sig("trade", close=85, sma50=82)["stop"] == 82
    assert sig("trade", close=85, sma50=88)["stop"] < 80


def test_changes_reports_new_actions_and_crossed_levels_once():
    old = {"stocks": {"A": {"date": "1", "close": 100, "action": "HOLD", "stop": 90, "sell": None}}}
    n = {"date": "2", "close": 89, "prev": 100, "action": "WAIT", "why": "w", "stop": 80, "sell": None}
    assert len(pt.changes(old, {"stocks": {"A": n}})) == 3        # action, exit level, big move
    assert pt.changes(old, {"stocks": {"A": {**n, "date": "1"}}}) == []   # same day: nothing new
    assert pt.changes(None, {"stocks": {"A": n}}) == []


def test_rsi_extremes():
    assert pt.rsi(pd.Series(range(1, 60), dtype=float)).iloc[-1] == 100
    assert pt.rsi(pd.Series(range(60, 1, -1), dtype=float)).iloc[-1] < 1


def test_run_keeps_going_when_one_source_fails():
    idx = pd.bdate_range("2025-01-01", periods=300)
    c = pd.Series(range(100, 400), index=idx, dtype=float)
    df = pd.DataFrame({"High": c, "Low": c, "Close": c})

    def prices(t):
        if t == "BAD.NS":
            raise ValueError("no data")
        return df
    out = pt.run({"stocks": [{"sym": "BAD", "qty": 1}, {"sym": "OK", "qty": 1}],
                  "funds": [{"key": "f", "code": 1, "units": 2}]},
                 prices, lambda code: ("Fund", c), lambda codes, since: {})
    assert list(out["stocks"]) == ["OK"] and len(out["failed"]) == 1
    assert out["funds"]["f"]["drawdown"] == 0 and len(out["history"]["OK"]["d"]) == 250
    assert out["total"] == 399 * 3
    json.dumps(out, allow_nan=False)


def test_snapshot_counts_a_failed_price_at_cost():
    m = {"stocks": {"A": {"date": "2026-01-02", "close": 10, "action": "HOLD"}}, "funds": {},
         "history": {}, "failed": ["B"]}
    s = pt.snapshot({"stocks": [{"sym": "A", "qty": 2, "avg": 5}, {"sym": "B", "qty": 3, "avg": 7}],
                     "funds": [{"key": "f", "units": 1, "invested": 50}]}, m)
    assert (s["stocks"], s["funds"], s["total"], s["invested"]) == (41, 50, 91, 81)
    assert s["date"] == "2026-01-02"


def test_empty_latest_close_is_filled_only_from_the_same_day():
    day = 86400
    res = {"timestamp": [1797997500, 1798083900],
           "indicators": {"quote": [{k: [1.0, 2.0] for k in ("open", "high", "low", "volume")}
                                    | {"close": [1.5, None]}]},
           "meta": {"regularMarketPrice": 1.8, "regularMarketTime": 1798106400}}
    assert list(pt.parse_yahoo(res)["Close"]) == [1.5, 1.8]
    res["meta"]["regularMarketTime"] -= day
    assert list(pt.parse_yahoo(res)["Close"]) == [1.5]


def test_older_prices_are_not_news():
    row = {"close": 100, "prev": 100, "action": "HOLD", "why": "w", "stop": 90, "sell": None}
    assert pt.changes({"stocks": {"A": {**row, "date": "2026-01-02"}}},
                      {"stocks": {"A": {**row, "date": "2026-01-01", "action": "WAIT"}}}) == []


AMFI = """Scheme Code;Scheme Name;Plan;Option;ISIN Div Payout/ISIN Growth;ISIN Div Reinvestment;Net Asset Value;Date

Open Ended Schemes ( Equity Scheme - Small Cap Fund )
1;Fund;Regular Plan;Growth;X;;11.5;30-Dec-2026
1;Fund;Regular Plan;Growth;X;;12.0;31-Dec-2026
1;Fund;Regular Plan;Growth;X;;N.A.;01-Jan-2027
2;Other;Regular Plan;Growth;X;;99;31-Dec-2026
"""


def test_amfi_report_is_read_by_column_name():
    got = pt.parse_amfi(AMFI, {1})
    assert list(got) == [1] and list(got[1]) == [11.5, 12.0]
    assert got[1].index[-1] == pd.Timestamp("2026-12-31")
    moved = "Scheme Code;Net Asset Value;Date\n1;12.0;31-Dec-2026"
    assert pt.parse_amfi(moved, {1})[1].iloc[-1] == 12.0
    with pytest.raises(ValueError):
        pt.parse_amfi("<html>blocked</html>", {1})


def test_amfi_fills_in_days_the_history_source_is_missing():
    old = pd.Series([10.0, 11.0], index=pd.to_datetime(["2026-12-24", "2026-12-30"]))
    run = lambda recent: pt.run(  # noqa: E731
        {"stocks": [], "funds": [{"key": "f", "code": 1, "units": 2}]},
        lambda t: pd.DataFrame({"Close": old}), lambda code: ("Fund", old), recent)
    out = run(lambda codes, since: pt.parse_amfi(AMFI, codes))
    f = out["funds"]["f"]
    assert (f["date"], f["nav"], f["prev"]) == ("2026-12-31", 12.0, 11.5) and not out["failed"]
    assert out["history"]["f"]["c"] == [10.0, 11.5, 12.0]

    def down(codes, since):
        raise TimeoutError("slow")
    out = run(down)
    assert out["funds"]["f"]["nav"] == 11.0 and out["failed"][0].startswith("AMFI")
