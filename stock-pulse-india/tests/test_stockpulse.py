import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stockpulse import research  # noqa: E402
from stockpulse.combine import combine_all, combine_one  # noqa: E402
from stockpulse.data import demo_prices  # noqa: E402
from stockpulse.features import FEATURE_COLUMNS, build_panel, rsi, stock_features  # noqa: E402
from stockpulse.pipeline import run_scan  # noqa: E402
from stockpulse.research import SourceResult  # noqa: E402


def test_rsi_bounds_and_trend():
    up = pd.Series(np.linspace(100, 200, 100))
    assert rsi(up).iloc[-1] == pytest.approx(100)
    noisy = pd.Series(100 + np.random.default_rng(0).normal(0, 1, 300).cumsum())
    r = rsi(noisy).dropna()
    assert ((r >= 0) & (r <= 100)).all()


def test_features_have_no_lookahead():
    prices, idx, _ = demo_prices(["A", "B"], days=400)
    full = stock_features(prices["A"], idx)
    cut = stock_features(prices["A"].iloc[:300], idx.iloc[:300])
    pd.testing.assert_frame_equal(full.iloc[:300], cut, check_exact=False)


def test_panel_targets():
    prices, idx, _ = demo_prices(["A", "B", "C"], days=400)
    panel = build_panel(prices, idx, horizon=20)
    assert set(FEATURE_COLUMNS) <= set(panel.columns)
    last = panel[panel["symbol"] == "A"].tail(20)
    assert last["target"].isna().all()  # future unknown for the latest 20 days
    lab = panel.dropna(subset=["target"])
    assert ((lab["fwd_ret"] > 0) == (lab["target"] == 1)).all()


def test_sentiment_and_red_flags():
    s, flags = research.text_sentiment(["Company bags record order, shares surge"])
    assert s > 0 and not flags
    s, flags = research.text_sentiment(["SEBI probe into fraud; promoter pledged shares"])
    assert "Fraud / scam allegation" in flags and "Promoter share pledging" in flags


def test_debt_scoring():
    good = research.score_debt({"debtToEquity": 10, "currentRatio": 2.0}, 20)
    bad = research.score_debt({"debtToEquity": 350, "currentRatio": 0.6}, 1.1)
    assert good.score > 0 > bad.score
    assert any("High debt" in f for f in bad.red_flags)
    assert research.score_debt({"debtToEquity": 900}, None, "Banks").confidence == 0


def test_combine_direction_and_flags():
    bull = {"news": SourceResult("news", 1.0, 1.0)}
    bear = {"news": SourceResult("news", -1.0, 1.0)}
    flagged = {"news": SourceResult("news", 0.0, 1.0, red_flags=["Fraud / scam allegation"])}
    assert combine_one(0.5, 0.5, bull)["p_final"] > 0.5 > combine_one(0.5, 0.5, bear)["p_final"]
    assert combine_one(0.5, 0.5, flagged)["p_final"] < 0.5
    # A source with no data must not move anything
    assert combine_one(0.55, 0.5, {"forums": SourceResult("forums")})["p_final"] == pytest.approx(0.55)


def test_demo_scan_end_to_end():
    scan = run_scan("demo", top_k=10, symbols=None)
    rep = scan.report
    assert rep.test_start > rep.train_end  # tested on unseen, later dates
    assert 0.4 < rep.base_rate < 0.65
    assert scan.scores["p_technical"].between(0, 1).all()
    table = combine_all(scan.scores, rep.base_rate, scan.research)
    assert table["researched"].sum() >= 10
    top = table[table["researched"]]
    assert top["conviction"].is_monotonic_decreasing
    assert top["agree_count"].le(8).all()
