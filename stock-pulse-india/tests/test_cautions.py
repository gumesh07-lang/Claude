import datetime as dt

import numpy as np
import pandas as pd

from stockpulse import extremes, research
from stockpulse.combine import combine_one
from stockpulse.features import FEATURE_COLUMNS


def test_routine_filings_are_neutral_and_clarifications_a_caution():
    routine = ["Acquisition: Incorporation of a wholly owned subsidiary",
               "Change in Director(s): Resignation of independent director",
               "Trading Window: Closure of trading window"]
    r = research.score_filings(routine)
    assert r.score == 0 and not r.cautions
    assert research.filing_kind("Updates: The Exchange has sought clarification on news item") == "clarification"
    c = research.score_filings(routine + ["News Verification: clarification sought on news item"])
    assert c.score < 0 and c.cautions
    e = research.score_filings(["Bagging/Receiving of orders: Company bags large order from NHAI"])
    assert e.score > 0


def test_analyst_upside_measured_from_last_month_after_a_fall():
    info = {"currentPrice": 700, "targetMeanPrice": 1000, "numberOfAnalystOpinions": 10,
            "recommendationMean": 2.0}
    fresh = research.score_analysts(info)
    after_fall = research.score_analysts(info, month_ago=1000)
    assert after_fall.score < fresh.score
    assert after_fall.confidence == fresh.confidence / 2 and after_fall.cautions
    steady = research.score_analysts(info, month_ago=690)
    assert steady.score == fresh.score and not steady.cautions


def test_block_deal_caution_and_delivery_not_counted():
    day = dt.date(2026, 12, 19)
    deals = research._deal_frame([{"BD_DT_DATE": "19-Dec-2026", "BD_SYMBOL": "ADANIENT",
                                   "BD_CLIENT_NAME": "Big Holder LLP", "BD_BUY_SELL": "SELL",
                                   "BD_QTY_TRD": "40000000", "BD_TP_WATP": "2600"}], "Block")
    table = pd.DataFrame({"latest": [85.0], "average": [40.0]}, index=["ADANIENT"])
    table.attrs["day"] = day
    r = research.fetch_delivery(table, "ADANIENT", deals)
    assert r.confidence == 0 and any("Block deal on 19 Dec" in c and "sold" in c for c in r.cautions)
    assert research.fetch_delivery(table, "ADANIENT", None).confidence > 0
    combo = combine_one(0.6, 0.55, {"delivery": r}, cautions=["x"])
    plain = combine_one(0.6, 0.55, {"delivery": r})
    assert combo["p_final"] == plain["p_final"] and len(combo["cautions"]) == 2


def test_extreme_situation_flagged():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2024-01-01", periods=300)
    rows = []
    for sym in ("AAA", "BBB"):
        for i, d in enumerate(dates):
            row = {c: rng.normal() for c in FEATURE_COLUMNS}
            row.update(symbol=sym, date=d, close=100 + i, vol_spike_today=1.0)
            rows.append(row)
    panel = pd.DataFrame(rows)
    last = (panel["symbol"] == "AAA") & (panel["date"] == dates[-1])
    for c in FEATURE_COLUMNS[:6]:
        panel.loc[last, c] = 50.0
    panel.loc[last, "vol_spike_today"] = 12.0
    panel.loc[last, "close"] = 300.0   # down from 398: a big fall on huge volume
    out = extremes.cautions(panel).set_index("symbol")
    assert out.loc["AAA", "n_extreme"] >= 5 and len(out.loc["AAA", "cautions"]) == 2
    assert out.loc["BBB", "cautions"] == []


def test_deals_kept_between_scans(tmp_path, monkeypatch):
    keep = tmp_path / "deals.csv"
    monkeypatch.setenv("STOCKPULSE_DEALS_FILE", str(keep))
    today = dt.date.today().strftime("%d-%b-%Y")

    class Fake:
        def __init__(self, sym):
            self.sym = sym

        def get(self, path, **_):
            if "block" in path:
                return {"data": [{"BD_DT_DATE": today, "BD_SYMBOL": self.sym, "BD_BUY_SELL": "SELL",
                                  "BD_QTY_TRD": "100", "BD_TP_WATP": "10", "BD_CLIENT_NAME": "X"}]}
            return {"data": []}

    research.fetch_deals_table(Fake("AAA"))
    t = research.fetch_deals_table(Fake("BBB"))
    assert set(t["symbol"]) == {"AAA", "BBB"} and len(t) == 2
